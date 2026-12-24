#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define SIMD16 __attribute__((intel_reqd_sub_group_size(16)))

inline float bf(ushort x) { return as_float((uint)x << 16); }

// A[tile_m][k32][lane][row_in_tile]. Each lane supplies the two
// consecutive bytes of a short for each row. Only A has row padding.
SIMD16 kernel void qat_quant_g256(global const ushort *x, global short *a,
                                 global float *act_scale, global ushort *rs,
                                 uint m, uint groups) {
    uint lane = get_sub_group_local_id();
    uint idx = get_global_id(0) / 16;
    uint row = idx / groups, g = idx % groups;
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
        a[(((row / 8 * groups + g) * 8 + i) * 16 + lane) * 8 + row % 8] = as_short(q);
    }
}

// Compile four fixed-size register tiles. Every K32 message supplies B to
// all the active row tiles. A group contains exactly eight DPAS steps.
#define ARGS global const short8 *a, global const int4 *weights, \
             global const float *act_scale, global const ushort *rs, \
             global const half *scales, global const ushort *corr, \
             global float *y, uint m, uint n, uint groups

__attribute__((always_inline))
inline void linear(ARGS, uint tiles) {
    uint col = get_global_id(0), lane = get_sub_group_local_id();
    if (col >= n) return;
    uint base = col / 16 * groups;
    float8 acc[4] = {0};
    #pragma unroll 1
    for (uint g = 0; g < groups; ++g) {
        uint meta = (base + g) * 16 + lane;
        float sw = convert_float(scales[meta]), c = bf(corr[meta]);
        // Share each row's metadata across all output columns in this subgroup.
        // Clamp only the unused lanes in a partial tile. No group padding.
        float sa[2], sum[2];
        #pragma unroll
        for (uint h = 0; h < (tiles + 1) / 2; ++h) {
            uint idx = min(h * 16 + lane, m - 1) * groups + g;
            sa[h] = act_scale[idx];
            sum[h] = bf(rs[idx]);
        }
        int8 dot[4] = {0};
        #pragma unroll 8
        for (uint i = 0; i < 8; ++i) {
            int4 b = weights[((base + g) * 8 + i) * 16 + lane];
            #pragma unroll
            for (uint t = 0; t < tiles; ++t) {
                short8 frag = a[((t * groups + g) * 8 + i) * 16 + lane];
                dot[t] = intel_sub_group_i8_i4_matrix_mad_k32(frag, b, dot[t]);
            }
        }
        #pragma unroll
        for (uint t = 0; t < tiles; ++t) {
            #pragma unroll
            for (uint r = 0; r < 8; ++r) {
                uint src = (t % 2) * 8 + r;
                float scale = sub_group_broadcast(sa[t / 2], src);
                float rowsum = sub_group_broadcast(sum[t / 2], src);
                acc[t][r] += (float)dot[t][r] * (scale * sw) + rowsum * c;
            }
        }
    }
    #pragma unroll
    for (uint t = 0; t < tiles; ++t)
        for (uint r = 0; r < 8; ++r)
            if (t * 8 + r < m) y[(t * 8 + r) * n + col] = acc[t][r];
}

#define LINEAR(T) SIMD16 kernel void qat_linear_s8s4_##T(ARGS) { \
    linear(a, weights, act_scale, rs, scales, corr, y, m, n, groups, T); \
}
LINEAR(1)
LINEAR(2)
LINEAR(3)
LINEAR(4)
