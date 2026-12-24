#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define SIMD16 __attribute__((intel_reqd_sub_group_size(16)))

// Match qat_quant_g256 through rounding, including padded rows. Transpose
// eight rows in SLM so each subgroup writes one contiguous K32 fragment.
SIMD16 __attribute__((reqd_work_group_size(128,1,1)))
kernel void qat_quant_g256_prefill(global const ushort *x, global short8 *a,
                                   global float *act_scale, global ushort *rs,
                                   uint m, uint groups) {
    local short tile[8][8][16];
    uint wg = get_group_id(0), sg = get_local_id(0) / 16, lane = get_sub_group_local_id();
    uint row = wg / groups * 8 + sg, idx = row * groups + wg % groups;
    float2 v[8];
    float sum = 0, peak = 0;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        ushort2 pair = row < m ? vload2(idx * 128 + i * 16 + lane, x) : (ushort2)0;
        v[i] = as_float2(convert_uint2(pair) << 16);
        peak = fmax(peak, fmax(fabs(v[i].s0), fabs(v[i].s1)));
        sum += v[i].s0 + v[i].s1;
    }
    peak = sub_group_reduce_max(peak);
    sum = sub_group_reduce_add(sum);
    if (!lane && row < m) {
        uint u = as_uint(sum);
        rs[idx] = isnan(sum) ? 0x7fc0 : (u + 0x7fffu + ((u >> 16) & 1)) >> 16;
        act_scale[idx] = peak / 127.0f;
    }
    // Normalize by the power of two first to avoid overflow of x * 127.
    float norm = as_float(clamp(254 - (int)(as_uint(peak) >> 23), 1, 254) << 23);
    float denom = peak * norm;
    bool valid = peak > 0 && isfinite(sum);
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        char2 q = valid ? convert_char2_sat_rte((v[i] * norm * 127.0f) / denom) : (char2)0;
        tile[i][sg][lane] = as_short(q);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    short8 out;
    #pragma unroll
    for (uint r = 0; r < 8; ++r)
        out[r] = tile[sg][r][lane];
    a[(wg * 8 + sg) * 16 + lane] = out;
}

// B1a: 2 x 8 SIMD16 subgroups. B1b and B2 share B as well as A,
// trading a second barrier for fewer global loads.
#ifdef CE_QAT_SQUARE
#define BM 128u
#define BN 128u
#else
#define BM 64u
#define BN 256u
#endif
#ifdef CE_QAT_SLM_B
#define STAGES 1u
#else
#define STAGES 2u
#endif
// The delayed fold still reads g-1 while faster subgroups may already
// publish g+1. Give metadata one more slot, without duplicating A.
#ifdef CE_QAT_INTERLEAVE
#define META_STAGES (STAGES + 1u)
#else
#define META_STAGES STAGES
#endif

#ifdef CE_QAT_INTERLEAVE
__attribute__((always_inline))
inline float8 fold(float8 acc, int8 dot, local const float *sa, local const float *rs,
                   float sw, float c) {
    // Preserve the expression and ascending group order of qat_gemv.
    #pragma unroll
    for (uint r = 0; r < 8; ++r)
        acc[r] += (float)dot[r] * (sa[r] * sw) + rs[r] * c;
    return acc;
}
#endif

SIMD16 __attribute__((reqd_work_group_size(256,1,1)))
kernel void qat_gemm(global const short8 *a, global const int4 *weights,
    global const float *act_scale, global const ushort *rs,
    global const half *scales, global const ushort *corr,
    global float *y, uint M, uint N, uint groups) {
    local short8 stage_a[STAGES][BM * 16];
    local float stage_sa[META_STAGES][BM], stage_rs[META_STAGES][BM];
#ifdef CE_QAT_SLM_B
    local int4 stage_b[BN * 8];
#endif
    uint sg = get_local_id(0) / 16, lane = get_sub_group_local_id();
    uint sg_m = sg / (BN / 32), sg_n = sg % (BN / 32);

    // Walk up to eight M tiles per N tile, including the last short band.
    uint id = get_group_id(0), band_size = 8 * ((N + BN - 1) / BN);
    uint first = id / band_size * 8, height = min(8u, (M + BM - 1) / BM - first);
    uint row = (first + id % band_size % height) * BM;
    uint col = id % band_size / height * BN;
    uint start = row + sg_m * 32, col0 = col + sg_n * 32 + lane;

    // Each subgroup owns four K32 fragments (eight for B2) and the
    // metadata for four (eight) rows. Only A has storage for padded rows.
    const uint count = BM / 16;
    uint a_tile = min(row / 8 + sg * count / 8, (M - 1) / 8);
    uint a_base = a_tile * groups * 8 + sg * count % 8;
    uint r = sg * count + lane, meta = min(row + r, M - 1) * groups;
    uint base[2];
    short8 next_a[BM / 16];
    float next_sa = 0, next_rs = 0, sw[2], c[2];
    int4 b[2];
    #pragma unroll
    for (uint i = 0; i < count; ++i)
        next_a[i] = a[(a_base + i) * 16 + lane];
    if (lane < count) {
        next_sa = act_scale[meta];
        next_rs = as_float((uint)rs[meta] << 16);
    }
    #pragma unroll
    for (uint j = 0; j < 2; ++j) {
        base[j] = min(col / 16 + sg_n * 2 + j, N / 16 - 1) * groups;
        uint idx = base[j] * 16 + lane;
        sw[j] = convert_float(scales[idx]);
        c[j] = as_float((uint)corr[idx] << 16);
#ifndef CE_QAT_SLM_B
        b[j] = weights[base[j] * 128 + lane];
#endif
    }

    // Interleaved B1a keeps both global B lookahead and the previous
    // group's dots live at k=0. Delay A until k=5 to stay within 256 GRFs.
#if defined(CE_QAT_INTERLEAVE) && !defined(CE_QAT_SLM_B)
    const uint load_a_at = 5;
#else
    const uint load_a_at = 0;
#endif
    float8 acc[2][4] = {0};
    int8 dot[2][4] = {0};
#ifdef CE_QAT_INTERLEAVE
    float prev_sw[2], prev_c[2];
#endif
    #pragma unroll 1
    for (uint g = 0; g < groups; ++g) {
        uint cur = g % STAGES, slot = g % META_STAGES;
        #pragma unroll
        for (uint i = 0; i < count; ++i)
            stage_a[cur][(sg * count + i) * 16 + lane] = next_a[i];
        if (lane < count) {
            stage_sa[slot][r] = next_sa;
            stage_rs[slot][r] = next_rs;
        }
#ifdef CE_QAT_SLM_B
        // Partition the N/16 stripes evenly, clamping only the source.
        const uint chunks = BN / 32;
        uint stripe = min(col / 16 + sg * chunks / 8, N / 16 - 1);
        #pragma unroll
        for (uint i = 0; i < chunks; ++i)
            stage_b[(sg * chunks + i) * 16 + lane] =
                weights[(((stripe * groups + g) * 8 + sg * chunks % 8 + i) * 16) + lane];
#endif
        barrier(CLK_LOCAL_MEM_FENCE);

        // Clamp lookahead so even a one-group K needs no padding.
        uint next = min(g + 1, groups - 1);
        float next_sw[2], next_c[2];
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            uint idx = (base[j] + next) * 16 + lane;
            next_sw[j] = convert_float(scales[idx]);
            next_c[j] = as_float((uint)corr[idx] << 16);
#ifdef CE_QAT_SLM_B
            b[j] = stage_b[(sg_n * 2 + j) * 128 + lane];
#endif
        }
#ifdef CE_QAT_PREFETCH
        // One 2 KiB stripe per subgroup, split into 128 B per lane.
        if (sg < BN / 16 && col / 16 + sg < N / 16) {
            uint ahead = (col / 16 + sg) * groups + min(g + 2, groups - 1);
            prefetch(weights + ahead * 128 + lane * 8, 8);
        }
#endif
        #pragma unroll 8
        for (uint k = 0; k < 8; ++k) {
            if (k == load_a_at) {
                #pragma unroll
                for (uint i = 0; i < count; ++i)
                    next_a[i] = a[(a_base + next * 8 + i) * 16 + lane];
                if (lane < count) {
                    next_sa = act_scale[meta + next];
                    next_rs = as_float((uint)rs[meta + next] << 16);
                }
            }
            short8 frag[4];
            #pragma unroll
            for (uint t = 0; t < 4; ++t)
                frag[t] = stage_a[cur][((sg_m * 4 + t) * 8 + k) * 16 + lane];
            int4 next_b[2];
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
#ifdef CE_QAT_SLM_B
                next_b[j] = stage_b[((sg_n * 2 + j) * 8 + (k + 1) % 8) * 16 + lane];
#else
                uint bk = k < 7 ? g * 8 + k + 1 : next * 8;
                next_b[j] = weights[(base[j] * 8 + bk) * 16 + lane];
#endif
            }
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                #pragma unroll
                for (uint t = 0; t < 4; ++t) {
#ifdef CE_QAT_INTERLEAVE
                    if (k == 0 && g) {
                        uint prev = (g - 1) % META_STAGES, off = sg_m * 32 + t * 8;
                        acc[j][t] = fold(acc[j][t], dot[j][t], stage_sa[prev] + off,
                                         stage_rs[prev] + off, prev_sw[j], prev_c[j]);
                    }
#endif
                    dot[j][t] = intel_sub_group_i8_i4_matrix_mad_k32(
                        frag[t], b[j], k ? dot[j][t] : (int8)0);
                }
                b[j] = next_b[j];
            }
        }
#ifndef CE_QAT_INTERLEAVE
        // Share each uniform SLM load across both N tiles. Preserve the
        // exact FP32 expression and ascending group order of qat_gemv.
        #pragma unroll
        for (uint t = 0; t < 4; ++t) {
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                uint off = sg_m * 32 + t * 8 + i;
                float sa = stage_sa[slot][off], sum = stage_rs[slot][off];
                acc[0][t][i] += (float)dot[0][t][i] * (sa * sw[0]) + sum * c[0];
                acc[1][t][i] += (float)dot[1][t][i] * (sa * sw[1]) + sum * c[1];
            }
        }
#endif
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
#ifdef CE_QAT_INTERLEAVE
            prev_sw[j] = sw[j];
            prev_c[j] = c[j];
#endif
            sw[j] = next_sw[j];
            c[j] = next_c[j];
        }
#ifdef CE_QAT_SLM_B
        barrier(CLK_LOCAL_MEM_FENCE); // finish reading before reusing single buffers
#endif
    }
    #pragma unroll
    for (uint t = 0; t < 4; ++t) {
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
#ifdef CE_QAT_INTERLEAVE
            uint last = (groups - 1) % META_STAGES, off = sg_m * 32 + t * 8;
            acc[j][t] = fold(acc[j][t], dot[j][t], stage_sa[last] + off,
                             stage_rs[last] + off, prev_sw[j], prev_c[j]);
#endif
            uint n = col0 + j * 16;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                uint m = start + t * 8 + i;
                if (m < M && n < N)
                    y[m * N + n] = acc[j][t][i];
            }
        }
    }
}
