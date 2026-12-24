#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL FP_CONTRACT OFF
#include "common.h"
#define H 6656
#define FF 19968
#define WG 256
#define WG_H 416
#define SG get_sub_group_id()
#define H_GROUPS (WG_H / 16)
#define LID get_local_id(0)
#define ROW get_group_id(0)
#define LANE get_sub_group_local_id()

inline float inv_rms(float squares, uint k, float eps, local float *tmp) {
    float s = sub_group_reduce_add(squares);
    if (!LANE) tmp[LID / 16] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    s = sub_group_reduce_add(tmp[LANE]);
    return 1.0f / sqrt(s / (float)k + eps);
}

inline float2 bf2(ushort2 x) { return as_float2(convert_uint2(x) << 16); }
inline ushort2 round_bf2(float2 x) {
    return (ushort2)(round_bf(x.s0), round_bf(x.s1));
}
inline float2 canon_bf2(float2 x) { return bf2(round_bf2(x)); }

// Coalesced QAT g256 pack matching qat_gemv.cl's exact short8[tile_m][groups][8][16] layout.
// One subgroup owns one 256-group g; v[0..7] holds the 8 (i*16 + LANE) BF16-canonical pairs.
inline void qat_quant_pairs(const float2 v[8], global short *packed, global float *scales,
                            global ushort *rs, uint m, uint groups, uint row, uint g) {
    float peak = 0.0f, sum = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        peak = fmax(peak, fmax(fabs(v[i].s0), fabs(v[i].s1)));
        sum += v[i].s0 + v[i].s1;
    }
    peak = sub_group_reduce_max(peak);
    sum = sub_group_reduce_add(sum);
    if (!LANE) {
        uint idx = row * groups + g;
        scales[idx] = peak / 127.0f;
        rs[idx] = round_bf(sum);
    }
    float norm = as_float(clamp(254 - (int)(as_uint(peak) >> 23), 1, 254) << 23);
    float denom = peak * norm;
    bool valid = peak > 0.0f && isfinite(sum);
    uint base = (row / 8 * groups + g) * 128;
    uint r0 = row % 8;
    bool whole_tail_pad = (r0 == 0) && (row + 1 == m);
    bool partial_tail_pad = (r0 != 0) && (row + 1 == m);
    global short8 *packed8 = (global short8 *)packed;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        char2 q = valid ? convert_char2_sat_rte((v[i] * norm * 127.0f) / denom) : (char2)0;
        short s = as_short(q);
        uint slot = base + i * 16 + LANE;
        if (whole_tail_pad) {
            // Write all seven padding rows along with the sole valid row.
            packed8[slot] = (short8)(s, 0, 0, 0, 0, 0, 0, 0);
        } else {
            packed[slot * 8 + r0] = s;
            if (partial_tail_pad) {
                for (uint r = r0 + 1; r < 8; ++r)
                    packed[slot * 8 + r] = 0;
            }
        }
    }
}

inline void store_row(const float2 v[8], global ushort *out, float scale) {
    uint base = ROW * (H / 2) + SG * 128 + LANE;
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        vstore2(round_bf2(v[i] * scale), base + i * 16, out);
}

inline void quant_row(float2 v[8], global short *packed, global float *scales,
                      global ushort *rs, uint m) {
    #pragma unroll
    for (uint i = 0; i < 8; ++i) v[i] = canon_bf2(v[i]);
    qat_quant_pairs(v, packed, scales, rs, m, H_GROUPS, ROW, SG);
}

// Phase 4 folds columns lane + 256*i in order before reducing 16 subgroups.
// Even a one-ULP change here can cross a BF16 midpoint and change later IDs.
inline void embed(const float v[H_GROUPS], global ushort *out, uint norm, local float *tmp) {
    float s = 0;
    #pragma unroll
    for (uint i = 0; i < H_GROUPS; ++i) s += v[i] * v[i];
    float a = norm ? inv_rms(s, H, 1.e-5f, tmp) : 1.f;
    #pragma unroll
    for (uint i = 0; i < H_GROUPS; ++i)
        out[ROW * H + LID + i * WG] = round_bf(v[i] * a);
}

SIMD16 kernel void embed_gather_bf16(global const ushort *table, global const int *ids,
                                      global ushort *out, uint norm, uint vocab) {
    float v[H_GROUPS];
    uint id = ids[ROW];
    #pragma unroll
    for (uint i = 0; i < H_GROUPS; ++i)
        v[i] = id < vocab ? bf(table[(size_t)id * H + LID + i * WG]) : NAN;
    local float tmp[16];
    embed(v, out, norm, tmp);
}

// Source checkpoint layout, even column in the low nibble.
SIMD16 kernel void embed_gather_qat_g256(global const uchar *table, global const half *scale,
    global const half *offset, global const int *ids, global ushort *out, uint norm, uint vocab) {
    float v[H_GROUPS];
    uint id = ids[ROW];
    #pragma unroll
    for (uint i = 0; i < H_GROUPS; ++i) {
        size_t g = (size_t)id * H_GROUPS + i;
        uint b = id < vocab ? table[g * 128 + LID / 2] : 0;
        float q = (b >> (4 * (LID % 2))) & 15;
        v[i] = id < vocab ? (q + (float)offset[g]) * (float)scale[g] : NAN;
    }
    local float tmp[16];
    embed(v, out, norm, tmp);
}

inline float rms_bf(global const ushort *x, uint k, float eps, local float *tmp) {
    float s = 0;
    for (uint j = LID; LID < WG && j < k; j += WG) {
        float t = bf(x[ROW * k + j]);
        s += t * t;
    }
    return inv_rms(s, k, eps, tmp);
}

SIMD16 kernel void rmsnorm_scaleless(global const ushort *x, global ushort *out, uint k) {
    local float tmp[16];
    float a = rms_bf(x, k, 1.e-5f, tmp);
    for (uint j = LID; j < k; j += WG) out[ROW*k+j] = round_bf(bf(x[ROW*k+j]) * a);
}

inline void weighted_core(global const ushort *x, global const float *w, float eps,
                          local float *tmp, float2 v[8]) {
    float2 weight[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        uint p = SG * 128 + i * 16 + LANE;
        v[i] = bf2(vload2(ROW * (H / 2) + p, x));
        weight[i] = vload2(p, w);
    }
    // The last ten subgroups only participate in output and packing.
    float a = rms_bf(x, H, eps, tmp);
    #pragma unroll
    for (uint i = 0; i < 8; ++i) v[i] = v[i] * a * weight[i];
}

SIMD16 kernel void rmsnorm_weighted(global const ushort *x, global const float *w,
                                     global ushort *out, float eps) {
    local float tmp[H_GROUPS];
    float2 v[8];
    weighted_core(x, w, eps, tmp, v);
    store_row(v, out, 1.f);
}

SIMD16 kernel void rmsnorm_weighted_qat(global const ushort *x, global const float *w,
    global short *packed, global float *scales, global ushort *rs, float eps, uint m) {
    local float tmp[H_GROUPS];
    float2 v[8];
    weighted_core(x, w, eps, tmp, v);
    quant_row(v, packed, scales, rs, m);
}

SIMD16 kernel void add_residual_bf16(global ushort *res, global const ushort *x) {
    uint i = get_global_id(0);
    res[i] = round_bf(bf(res[i]) + bf(x[i]));
}

inline float8 had128(float8 v) {
    float8 a = v.s02461357;
    a = (float8)(a.lo + a.hi, a.lo - a.hi);
    a = a.s04261537;
    a = (float8)(a.lo + a.hi, a.lo - a.hi);
    // Restore Sylvester order before the third stage.
    a = a.s01452367;
    a = (float8)(a.lo + a.hi, a.lo - a.hi);
    #pragma unroll
    for (uint m = 1; m < 16; m <<= 1) {
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            float peer = intel_sub_group_shuffle_xor(a[i], m);
            a[i] = (get_sub_group_local_id() & m) ? peer - a[i] : peer + a[i];
        }
    }
    return a;
}

// DPAS packs each adjacent pair as one short with eight interleaved rows.
// The last valid row owns the padding so no extra workgroups are needed.
inline void pack8(char8 z, global short *packed, uint row, uint m, uint k, uint col) {
    uint p = (row / 8 * k + col) * 4 + row % 8;
    short4 pairs = as_short4(z);
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        packed[p + j*8] = pairs[j];
        if (row + 1 == m)
            for (uint r = 1; r < 8 - row%8; ++r) packed[p + j*8 + r] = 0;
    }
}

// Reduce in Phase 4 order using the first 256 lanes. All 416 lanes reach
// both barriers and then regroup into one SIMD16 subgroup per QAT group.
inline void post_core(global const float *x, global ushort *res, global const float *post_w,
                      global const float *pre_w, local float *tmp, float2 out_v[8]) {
    float xv[H_GROUPS], pw[H_GROUPS];
    ushort rv[H_GROUPS];
    float2 pre[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        pre[i] = vload2(SG * 128 + i * 16 + LANE, pre_w);
    float s1 = 0.f;
    if (LID < WG) {
        #pragma unroll
        for (uint i = 0; i < H_GROUPS; ++i) {
            uint j = i * WG + LID;
            xv[i] = x[ROW * H + j];
            rv[i] = res[ROW * H + j];
            pw[i] = post_w[j];
            s1 += xv[i] * xv[i];
        }
    }
    float a1 = inv_rms(s1, H, 1.e-8f, tmp);
    float s2 = 0.f;
    if (LID < WG) {
        #pragma unroll
        for (uint i = 0; i < H_GROUPS; ++i) {
            ushort r = round_bf(bf(rv[i]) + xv[i] * a1 * pw[i]);
            res[ROW * H + i * WG + LID] = r;
            s2 += bf(r) * bf(r);
        }
    }
    // Quantization reads the rounded residual from other subgroups.
    float partial = sub_group_reduce_add(s2);
    if (!LANE) tmp[H_GROUPS + SG] = partial;
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    float sum = sub_group_reduce_add(tmp[H_GROUPS + LANE]);
    float a2 = 1.f / sqrt(sum / (float)H + 1.e-5f);
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        uint p = ROW * (H / 2) + SG * 128 + i * 16 + LANE;
        out_v[i] = bf2(vload2(p, res)) * a2 * pre[i];
    }
}

SIMD16 kernel void post_norm_res_pre_norm(global const float *x, global ushort *res,
    global const float *post_w, global const float *pre_w, global ushort *out) {
    local float tmp[2 * H_GROUPS];
    float2 v[8];
    post_core(x, res, post_w, pre_w, tmp, v);
    store_row(v, out, 1.f);
}

SIMD16 kernel void post_norm_res_pre_norm_qat(global const float *x, global ushort *res,
    global const float *post_w, global const float *pre_w,
    global short *packed, global float *scales, global ushort *rs, uint m) {
    local float tmp[2 * H_GROUPS];
    float2 v[8];
    post_core(x, res, post_w, pre_w, tmp, v);
    quant_row(v, packed, scales, rs, m);
}

inline float8 gate_value(global const float *x, global const float *gate,
                         global const uint *signs, uint i, bool mlp) {
    float8 v = vload8(i,x), g = vload8(i,gate);
    if (signs) {
        v = had128(v) * 0.08838834764831844f;
        uint bits = signs[(i%16)/4] >> (8*(i%4));
        #pragma unroll
        for (uint j = 0; j < 8; ++j)
            if (bits & (1u<<j)) v[j] = -v[j];
    }
    float8 sig = 1.0f / (1.0f + exp(-g));
    return mlp ? (g * sig) * v : v * sig;
}
inline void store_bf8(float8 v, global ushort *out, uint i) {
    ushort8 y;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) y[j] = round_bf(v[j]);
    vstore8(y,i,out);
}
SIMD16 kernel void attn_gate_apply(global const float *x, global const float *gate,
                                   global const uint *signs, global ushort *out, uint pitch) {
    uint i = get_global_id(0), r = get_global_id(1);
    store_bf8(gate_value(x+r*4096,gate+r*pitch,signs,i,false),out+r*4096,i);
}
SIMD16 kernel void swiglu_bf16(global const float *gate, global const float *up, global ushort *out,
                                uint pitch) {
    uint i = get_global_id(0), r = get_global_id(1);
    store_bf8(gate_value(up+r*pitch,gate+r*pitch,0,i,true),out+r*FF,i);
}

// had128 produces eight adjacent values per lane. Transpose the rounded
// pairs to the same reduction order as the dense qat_quant_g256 path.
inline void rotated_pairs(float8 a, float2 v[4]) {
    ushort8 bits;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) bits[i] = round_bf(a[i]);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint4 pairs = intel_sub_group_shuffle(as_uint4(bits), i * 4 + LANE / 4);
        v[i] = bf2(as_ushort2(pairs[LANE % 4]));
    }
}

SIMD16 kernel void attn_gate_qat_prequant(global const float *x, global const float *gate,
    global const uint *signs, global short *packed, global float *scales, global ushort *rs,
    uint m, uint pitch) {
    uint row = ROW / 16, g = ROW % 16;
    x += row * 4096;
    gate += row * pitch;
    float2 v[8];
    if (!signs) {
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            uint p = g * 128 + i * 16 + LANE;
            float2 sig = 1.f / (1.f + exp(-vload2(p, gate)));
            v[i] = canon_bf2(vload2(p, x) * sig);
        }
    } else {
        uint i = g * 32 + LANE;
        rotated_pairs(gate_value(x, gate, signs, i, false), v);
        rotated_pairs(gate_value(x, gate, signs, i + 16, false), v + 4);
    }
    qat_quant_pairs(v, packed, scales, rs, m, 16, row, g);
}

SIMD16 kernel void swiglu_qat_prequant(global const float *gate, global const float *up,
    global short *packed, global float *scales, global ushort *rs, uint m, uint pitch) {
    uint idx = get_global_id(0) / 16, row = idx / (FF / 256), g = idx % (FF / 256);
    float2 v[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        uint p = g * 128 + i * 16 + LANE;
        float2 gv = vload2(p, gate + row * pitch);
        float2 sig = 1.f / (1.f + exp(-gv));
        v[i] = canon_bf2((gv * sig) * vload2(p, up + row * pitch));
    }
    qat_quant_pairs(v, packed, scales, rs, m, FF / 256, row, g);
}

// Track 3B-2: wide prefill producer-side QAT prequantization.
// Exact coalesced SLM-transpose geometry of qat_quant_g256_prefill (8 SGs x 8 rows,
// 2048 B SLM, one 256-byte short8 store per lane group), fused with the exact
// BF16-canonical seam math so `a`, `act_scale`, and `rs` match
// (swiglu_bf16 / attn_gate_apply) + qat_quant_g256_prefill bit-for-bit.
// Wide prefill producer-side prequant: 8 SGs x 8 rows SLM transpose, exact swiglu_bf16 + qat_quant_g256_prefill math.
SIMD16 __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void swiglu_qat_prequant_prefill(global const float *gate, global const float *up,
                                       global short8 *a, global float *act_scale, global ushort *rs,
                                       uint m, uint pitch) {
    local short tile[8][8][16];
    uint groups = FF / 256;
    uint wg = get_group_id(0), sg = get_local_id(0) / 16, lane = get_sub_group_local_id();
    uint row = (wg / groups) * 8 + sg, idx = row * groups + (wg % groups);
    float2 v[8];
    float sum = 0, peak = 0;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        uint p = (wg % groups) * 128 + i * 16 + lane;
        float2 vpair = (float2)0;
        if (row < m) {
            float2 gv = vload2(p, gate + (size_t)row * pitch);
            float2 uv = vload2(p, up + (size_t)row * pitch);
            float2 sig = 1.f / (1.f + exp(-gv));
            vpair = canon_bf2((gv * sig) * uv);
        }
        v[i] = vpair;
        peak = fmax(peak, fmax(fabs(v[i].s0), fabs(v[i].s1)));
        sum += v[i].s0 + v[i].s1;
    }
    peak = sub_group_reduce_max(peak);
    sum = sub_group_reduce_add(sum);
    if (!lane && row < m) {
        rs[idx] = round_bf(sum);
        act_scale[idx] = peak / 127.0f;
    }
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

SIMD16 __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void attn_gate_qat_prequant_prefill(global const float *x, global const float *gate,
                                          global short8 *a, global float *act_scale, global ushort *rs,
                                          uint m, uint pitch) {
    local short tile[8][8][16];
    uint groups = 16;
    uint wg = get_group_id(0), sg = get_local_id(0) / 16, lane = get_sub_group_local_id();
    uint row = (wg / groups) * 8 + sg, idx = row * groups + (wg % groups);
    float2 v[8];
    float sum = 0, peak = 0;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        uint p = (wg % groups) * 128 + i * 16 + lane;
        float2 vpair = (float2)0;
        if (row < m) {
            float2 av = vload2(p, x + (size_t)row * 4096);
            float2 gv = vload2(p, gate + (size_t)row * pitch);
            float2 sig = 1.f / (1.f + exp(-gv));
            vpair = canon_bf2(av * sig);
        }
        v[i] = vpair;
        peak = fmax(peak, fmax(fabs(v[i].s0), fabs(v[i].s1)));
        sum += v[i].s0 + v[i].s1;
    }
    peak = sub_group_reduce_max(peak);
    sum = sub_group_reduce_add(sum);
    if (!lane && row < m) {
        rs[idx] = round_bf(sum);
        act_scale[idx] = peak / 127.0f;
    }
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

// EXL3 uses a single scale per row. Recompute each transformed block
// after reducing the peak instead of staging an entire row in SLM.
inline float8 norm_block(global const ushort *x, global const float *w, global const half *su,
                         float a, uint i) {
    float8 t = as_float8(convert_uint8(vload8(i, x + ROW * H)) << 16);
    return had128(t * a * vload8(i, w) * convert_float8(vload8(i, su)));
}

inline float8 down_block(global const float *gate, global const float *up,
                         global const half *sv_g, global const half *sv_u, global const half *su, uint i) {
    float8 g = had128(vload8(i, gate + ROW * FF)) * (1.f/128) * convert_float8(vload8(i, sv_g));
    float8 u = had128(vload8(i, up + ROW * FF)) * (1.f/128) * convert_float8(vload8(i, sv_u));
    return had128((g / (1.f + exp(-g))) * u * convert_float8(vload8(i, su)));
}

inline float block_peak(float peak, float8 a) {
    #pragma unroll
    for (uint j = 0; j < 8; ++j)
        peak = isfinite(a[j]) ? fmax(peak, fabs(a[j])) : INFINITY;
    return peak;
}

inline float row_scale(float peak, local float *tmp) {
    peak = sub_group_reduce_max(peak);
    if (!LANE) tmp[SG] = peak;
    barrier(CLK_LOCAL_MEM_FENCE);
    return sub_group_reduce_max(tmp[LANE]) / 127.0f;
}

inline int store_a8(float8 v, float scale, global char *q, global short *packed,
                    uint m, uint k, uint i) {
    float8 a = scale > 0 && isfinite(scale) ? v / scale : (float8)0;
    char8 z = convert_char8_sat_rte(clamp(a, -127.f, 127.f));
    vstore8(z, i, q + ROW * k);
    if (packed) pack8(z, packed, ROW, m, k, i * 8);
    int sum = 0;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) sum += z[j];
    return sum;
}

inline void finish_a8(int sum, float scale, local int *tmp, global float *scales, global int *sums) {
    sum = sub_group_reduce_add(sum);
    if (!LANE) tmp[SG] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    sum = sub_group_reduce_add(tmp[LANE]);
    if (!LID) {
        scales[ROW] = isfinite(scale) ? scale : NAN;
        sums[ROW] = sum;
    }
}

SIMD16 kernel void norm_rot_in_a8(global const ushort *x, global const float *w,
    global const half *su, global char *q, global short *packed, global float *scales, global int *sums, uint m) {
    local float tmp[32];
    local int partial[16];
    float a = rms_bf(x, H, 1.e-5f, tmp);
    float peak = 0;
    for (uint i = LID; i < H/8; i += WG)
        peak = block_peak(peak, norm_block(x, w, su, a, i));
    float scale = row_scale(peak, tmp + 16);
    int sum = 0;
    for (uint i = LID; i < H/8; i += WG)
        sum += store_a8(norm_block(x, w, su, a, i), scale, q, packed, m, H, i);
    finish_a8(sum, scale, partial, scales, sums);
}

SIMD16 kernel void rot_out_swiglu_rot_in_a8(global const float *gate, global const float *up,
    global const half *sv_g, global const half *sv_u, global const half *su,
    global char *q, global short *packed, global float *scales, global int *sums, uint m) {
    local float tmp[16];
    local int partial[16];
    float peak = 0;
    for (uint i = LID; i < FF/8; i += WG)
        peak = block_peak(peak, down_block(gate, up, sv_g, sv_u, su, i));
    float scale = row_scale(peak, tmp);
    int sum = 0;
    for (uint i = LID; i < FF/8; i += WG) {
        float8 v = down_block(gate, up, sv_g, sv_u, su, i);
        sum += store_a8(v, scale, q, packed, m, FF, i);
    }
    finish_a8(sum, scale, partial, scales, sums);
}
