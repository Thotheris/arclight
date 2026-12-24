// Muse Glimmer 1.5. One SIMD16 subgroup owns a head, dimension lane + 16*i.
// Slots are [K0,K1,V0,V1]. Compressed heads keep payload first, metadata last.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#include "common.h"
#define INV_SQRT_D 0.08838834764831845f
#define RING 2080u
// Dispatch by bytes per head (all five layouts have distinct strides).
#define BF16 256u
#define FP8 128u
#define I8 136u
#define G32 80u
#define G64 72u

typedef struct { uint mask[32]; } Ancestors;
typedef struct { uchar row[32]; } Rows;

// Keep this layout in sync with ze_graph.hpp.
typedef struct {
    int token_ids[32];
    uint pos, m, tree_mode, split_k;
    uchar depths[32];
    char parent[32];
    uint anc_mask[32];
} StepState;
SIMD16 kernel void expand_step(global StepState *s) {
    uint i = get_global_id(0);
    if (i >= s->m || !s->tree_mode) return;
    uint mask = 0;
    for (int j = i; j >= 0; j = s->parent[j]) mask |= 1u << j;
    s->anc_mask[i] = mask;
}

// E4M3FN, bias 7. Round directly from float (including subnormals).
inline uchar e4m3(float x) {
    float a = fmin(fabs(x), 448.0f);
    uint bits = as_uint(a);
    uint mag = a < 0x1p-6f ? convert_uint_rte(a * 512.0f)
        : ((bits + 0x7ffffu + ((bits >> 20) & 1u)) >> 20) - 960u;
    return isnan(x) ? 127 : (uchar)(mag | ((as_uint(x) >> 24) & 128u));
}
inline float from_e4m3(uchar b) {
    uint mag = b & 127u;
    float x = mag < 8 ? mag * 0x1p-9f : as_float((mag + 960u) << 20);
    return mag == 127 ? NAN : (b & 128 ? -x : x);
}

inline float8 signs(float8 x, uint lane) {
    const ulong kRotMaskLo = 0xa4edd986d2cf1984UL, kRotMaskHi = 0xf68a3b3890a6c375UL;
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        if (((i < 4 ? kRotMaskLo : kRotMaskHi) >> (lane + 16*(i%4))) & 1UL) x[i] = -x[i];
    return x;
}
inline float8 hadamard(float8 x, uint lane) {
    #pragma unroll
    for (uint m = 1; m < 16; m *= 2) {
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            float peer = intel_sub_group_shuffle_xor(x[i], m);
            x[i] = (lane & m) ? peer - x[i] : x[i] + peer;
        }
    }
    #pragma unroll
    for (uint m = 1; m < 8; m *= 2) {
        float8 a = x;
        #pragma unroll
        for (uint i = 0; i < 8; ++i)
            x[i] = (i & m) ? a[i^m] - a[i] : a[i] + a[i^m];
    }
    return x * INV_SQRT_D;
}

// Each lane owns both nibbles of a byte (dims d and d+16).
inline void store_head(global uchar *p, uint bytes, float8 x, uint l) {
    if (bytes == BF16 || bytes == FP8) {
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            if (bytes == BF16) ((global ushort*)p)[l+16*i] = round_bf(x[i]);
            else p[l+16*i] = e4m3(x[i]);
        }
        return;
    }
    #pragma unroll
    for (uint g = 0; g < 4; ++g) {
        if (bytes == G64 && (g & 1)) continue;
        uint i = 2*g;
        float lo = fmin(x[i],x[i+1]), hi = fmax(x[i],x[i+1]);
        int bad = !isfinite(x[i]) || !isfinite(x[i+1]);
        if (bytes == G64) {
            lo = fmin(lo,fmin(x[i+2],x[i+3]));
            hi = fmax(hi,fmax(x[i+2],x[i+3]));
            bad |= !isfinite(x[i+2]) || !isfinite(x[i+3]);
        }
        lo = sub_group_reduce_min(lo);
        hi = sub_group_reduce_max(hi);
        if (sub_group_any(bad)) lo = hi = NAN;
        if (bytes == I8) {
            half s = convert_half_rte(fmax(fabs(lo),fabs(hi))/127.0f);
            if (!l) ((global half*)(p+128))[g] = s;
            float inv = s > 0 ? 1.0f/(float)s : 0;
            ((global char*)p)[32*g+l] = convert_char_sat_rte(x[i]*inv);
            ((global char*)p)[32*g+l+16] = convert_char_sat_rte(x[i+1]*inv);
        } else {
            float s = (hi-lo)/15.0f;
            if (!l && bytes == G64)
                vstore2((ushort2)(round_bf(s),round_bf(lo)),g/2,(global ushort*)(p+64));
            if (!l && bytes == G32) {
                // Fractional offset: decode as (q + offset) * scale.
                if (hi == lo) s = 1.0f;
                ((global half*)(p+64))[2*g] = convert_half_rte(s);
                ((global half*)(p+64))[2*g+1] = convert_half_rte(lo/s);
            }
            float inv = hi > lo ? 15.0f/(hi-lo) : 0;
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                if (j && bytes != G64) break;
                uint a = convert_uint_sat_rte(clamp((x[i+2*j]-lo)*inv,0.0f,15.0f));
                uint b = convert_uint_sat_rte(clamp((x[i+2*j+1]-lo)*inv,0.0f,15.0f));
                p[16*(g+j)+l] = (uchar)(a | (b<<4));
            }
        }
    }
}
inline float8 load_head(global const uchar *p, uint bytes, uint l) {
    float8 x;
    if (bytes == BF16) {
        #pragma unroll
        for (uint i=0; i<8; ++i) x[i] = bf(((global const ushort*)p)[l+16*i]);
    } else if (bytes == FP8) {
        #pragma unroll
        for (uint i=0; i<8; ++i) x[i] = from_e4m3(p[l+16*i]);
    } else {
        #pragma unroll
        for (uint g=0; g<4; ++g) {
            if (bytes == I8) {
                float s = ((global const half*)(p+128))[g];
                x[2*g] = ((global const char*)p)[32*g+l]*s;
                x[2*g+1] = ((global const char*)p)[32*g+l+16]*s;
            } else {
                uint u = p[16*g+l];
                float2 q = (float2)(u&15u,u>>4);
                if (bytes == G64) {
                    ushort2 m = vload2(g/2,(global const ushort*)(p+64));
                    q = fma(q,(float2)bf(m.x),(float2)bf(m.y));
                } else {
                    float2 m = convert_float2(vload2(g,(global const half*)(p+64)));
                    q = (q+m.y)*m.x;
                }
                x[2*g] = q.x;
                x[2*g+1] = q.y;
            }
        }
    }
    return x;
}

inline float8 read8(global const float *p, uint l) {
    float8 x;
    #pragma unroll
    for (uint i=0; i<8; ++i) x[i] = p[l+16*i];
    return x;
}
inline void write8(global float *p, uint l, float8 x) {
    #pragma unroll
    for (uint i=0; i<8; ++i) p[l+16*i] = x[i];
}
inline float product(float8 a, float8 b) {
    return sub_group_reduce_add(dot(a.lo,b.lo)+dot(a.hi,b.hi));
}

// 500000^(-i/64) split into nearest FP32 and residual. Compensate the
// product before sin/cos so large absolute positions retain relative phase.
constant float2 inv_freq[64] = {
    (float2)(1.000000000e+0f, 0.000000000e+0f), (float2)(8.146172166e-1f, 1.726947807e-8f),
    (float2)(6.636012197e-1f, 1.804200522e-8f), (float2)(5.405809879e-1f, 1.670546912e-8f),
    (float2)(4.403665960e-1f, 6.688275211e-9f), (float2)(3.587302268e-1f, -3.003852334e-9f),
    (float2)(2.922278345e-1f, -1.189010440e-8f), (float2)(2.380538136e-1f, 6.903652428e-9f),
    (float2)(1.939227432e-1f, 1.547429962e-9f), (float2)(1.579728127e-1f, -2.743544697e-9f),
    (float2)(1.286873668e-1f, 6.589426949e-9f), (float2)(1.048309505e-1f, 1.679389031e-9f),
    (float2)(8.539710194e-2f, -1.652958909e-9f), (float2)(6.956595182e-2f, -2.210027911e-9f),
    (float2)(5.666962266e-2f, -1.214392177e-9f), (float2)(4.616405070e-2f, -4.328198147e-10f),
    (float2)(3.760603070e-2f, 2.282729908e-10f), (float2)(3.063452058e-2f, 3.178198746e-10f),
    (float2)(2.495540865e-2f, 2.290225301e-11f), (float2)(2.032910660e-2f, -6.181223311e-10f),
    (float2)(1.656044088e-2f, -8.020459817e-10f), (float2)(1.349041983e-2f, 5.537452961e-11f),
    (float2)(1.098952815e-2f, 3.851734470e-10f), (float2)(8.952259086e-3f, 2.501219544e-10f),
    (float2)(7.292664610e-3f, 1.273676564e-10f), (float2)(5.940730218e-3f, 1.578307190e-10f),
    (float2)(4.839421250e-3f, 9.579380258e-11f), (float2)(3.942275885e-3f, 1.446240931e-10f),
    (float2)(3.211446106e-3f, -1.116812775e-10f), (float2)(2.616099315e-3f, -6.183910675e-11f),
    (float2)(2.131119603e-3f, -6.637918860e-11f), (float2)(1.736046746e-3f, -4.419631089e-11f),
    (float2)(1.414213562e-3f, -1.115275407e-14f), (float2)(1.152042765e-3f, -2.490755497e-11f),
    (float2)(9.384738514e-4f, 1.893739495e-11f), (float2)(7.644969737e-4f, 1.460145210e-11f),
    (float2)(6.227724371e-4f, -1.514006791e-11f), (float2)(5.073211505e-4f, -2.845568724e-12f),
    (float2)(4.132725589e-4f, -8.958783314e-12f), (float2)(3.366589372e-4f, 4.339979006e-12f),
    (float2)(2.742481884e-4f, -1.268531824e-11f), (float2)(2.234072890e-4f, 1.246289178e-12f),
    (float2)(1.819914323e-4f, -3.513151684e-12f), (float2)(1.482533553e-4f, -9.651015881e-13f),
    (float2)(1.207697351e-4f, 2.335000330e-12f), (float2)(9.838111146e-5f, -2.032838023e-12f),
    (float2)(8.014294872e-5f, -1.495796081e-12f), (float2)(6.528582890e-5f, -2.916379323e-12f),
    (float2)(5.318295734e-5f, 1.624761408e-12f), (float2)(4.332375465e-5f, 2.708975893e-13f),
    (float2)(3.529227615e-5f, 1.244290451e-12f), (float2)(2.874969687e-5f, 5.224824242e-13f),
    (float2)(2.341999971e-5f, -7.452659570e-13f), (float2)(1.907833393e-5f, 8.359809766e-13f),
    (float2)(1.554154005e-5f, 2.462875620e-13f), (float2)(1.266040636e-5f, 2.118468517e-13f),
    (float2)(1.031338525e-5f, 1.309491083e-13f), (float2)(8.401461855e-6f, -3.874195835e-13f),
    (float2)(6.843975370e-6f, -6.927476154e-14f), (float2)(5.575220257e-6f, -2.860539530e-14f),
    (float2)(4.541670478e-6f, 2.687890499e-15f), (float2)(3.699723038e-6f, 5.847682534e-15f),
    (float2)(3.013858077e-6f, 7.525569125e-14f), (float2)(2.455140702e-6f, 8.883614254e-14f),
};

SIMD16 kernel void qk_norm_rope_kv_store(global const float *q, global const float *k,
    global const float *v, global float *prepared, global uchar *kv, uint pos,
    uint stride, uint bytes, uint sliding, uint staged, Rows depth, global const StepState *state) {
    if (state) pos = state->pos;
    uint h = get_group_id(0), r = get_group_id(1), l = get_local_id(0);
    global const float *src = h < 32 ? q : (h < 34 ? k : v);
    uint pitch = stride ? stride : (h < 32 ? 4096 : 256);
    float8 x = read8(src + (size_t)r*pitch + (h < 32 ? h : h%2)*128,l);
    if (h < 34) {
        x *= rsqrt(product(x,x)/128.0f+1e-5f);
        if (h < 32) x *= 3.87f;
        if (sliding) {
            uint logical = pos + (staged ? r : state ? state->depths[r] : depth.row[r]);
            #pragma unroll
            for (uint i=0; i<4; ++i) {
                float2 freq = inv_freq[l+16*i];
                float angle = logical*freq.x;
                float delta = fma((float)logical,freq.x,-angle) + logical*freq.y;
                float cosine, sine = sincos(angle,&cosine);
                float c = cosine - sine*delta, s = sine + cosine*delta;
                float a = x[i], b = x[i+4];
                x[i] = a*c-b*s;
                x[i+4] = a*s+b*c;
            }
        }
    }
    if (bytes == G64) x = hadamard(signs(x,l),l);
    if (h < 32) write8(prepared+(r*32+h)*128,l,x);
    else {
        uint t = sliding ? (staged ? r : (pos+r)%RING) : pos+r;
        store_head(kv+(4*t+h-32)*bytes,bytes,x,l);
    }
}

// KV-only twin of qk_norm_rope_kv_store for h=0..3 (K0,K1,V0,V1): identical
// RMS norm, RoPE (local layers, unstaged) and store_head math, no Q read.
SIMD16 kernel void kv_store_only(global const float *k, global const float *v,
    global uchar *kv, uint pos, uint stride, uint bytes, uint sliding) {
    uint h = get_group_id(0), r = get_group_id(1), l = get_local_id(0);
    global const float *src = h < 2 ? k : v;
    uint pitch = stride ? stride : 256;
    float8 x = read8(src + (size_t)r*pitch + (h%2)*128, l);
    if (h < 2) x *= rsqrt(product(x,x)/128.0f+1e-5f);
    if (sliding && h < 2) {
        uint logical = pos + r;
        #pragma unroll
        for (uint i=0; i<4; ++i) {
            float2 freq = inv_freq[l+16*i];
            float angle = logical*freq.x;
            float delta = fma((float)logical,freq.x,-angle) + logical*freq.y;
            float cosine, sine = sincos(angle,&cosine);
            float c = cosine - sine*delta, s = sine + cosine*delta;
            float a = x[i], b = x[i+4];
            x[i] = a*c-b*s;
            x[i+4] = a*s+b*c;
        }
    }
    if (bytes == G64) x = hadamard(signs(x,l),l);
    uint t = sliding ? (pos+r)%RING : pos+r;
    store_head(kv+(4*t+h)*bytes, bytes, x, l);
}

typedef struct { float m, sum; float8 acc; } State;
inline State empty_state(void) { return (State){-INFINITY,0,(float8)0}; }
// N5: one-exponential online softmax. For finite m/score one exponent is exp(0)=1;
// non-finite states take the original two-exp path. 0-ULP identical to two-exp add.
inline State add(State a, float score, float weight, float8 v) {
    float m = fmax(a.m, score);
    float left, right;
    if (isfinite(a.m) && isfinite(score)) {
        bool higher = score > a.m;
        float e = exp((higher ? a.m : score) - m);
        left  = higher ? e : 1.0f;
        right = higher ? 1.0f : e;
    } else {
        left  = exp(a.m - m);
        right = exp(score - m);
    }
    a.acc = fma(v, (float8)right, a.acc * left);
    a.sum = fma(weight, right, a.sum * left);
    a.m = m;
    return a;
}

// Contract-test helper (never dispatched in production): compares N5 add vs
// the original two-exponential recurrence bit-for-bit on supplied states.
inline State add_twexp_ref(State a, float score, float weight, float8 v) {
    float m = fmax(a.m,score);
    float left = exp(a.m-m), right = exp(score-m);
    a.acc = fma(v,(float8)right,a.acc*left);
    a.sum = fma(weight,right,a.sum*left);
    a.m = m;
    return a;
}
SIMD16 kernel void glimmer_test_state_add(global const float *in, global float *out, uint n) {
    uint i = get_global_id(0);
    if (i >= n) return;
    global const float *p = in + i * 20;
    State a = (State){p[0], p[1], (float8)(p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9])};
    float8 v;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) v[j] = p[12 + j];
    State n5 = add(a, p[10], p[11], v);
    State ref = add_twexp_ref(a, p[10], p[11], v);
    global float *dst = out + i * 20;
    dst[0] = n5.m; dst[1] = n5.sum;
    dst[10] = ref.m; dst[11] = ref.sum;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) { dst[2 + j] = n5.acc[j]; dst[12 + j] = ref.acc[j]; }
}
// Reuse K and V in registers across four neighboring GQA heads.
#define HEAD_TILE 4
inline void step(State *a, const float8 *q, global const uchar *p, uint bytes, uint l) {
    float8 k = load_head(p,bytes,l), v = load_head(p+2*bytes,bytes,l);
    #pragma unroll
    for (uint i=0; i<HEAD_TILE; ++i)
        a[i] = add(a[i],product(q[i],k)*INV_SQRT_D,1.0f,v);
}
inline void finish(State a, global float *out, global const float *gate,
                   uint stride, uint idx, uint bytes, uint l) {
    float8 x = a.acc/a.sum;
    if (bytes == G64) x = signs(hadamard(x,l),l);
    if (gate) x /= 1.0f+exp(-read8(gate+(size_t)(idx/32)*stride+(idx%32)*128,l));
    write8(out+idx*128,l,x);
}

// Partition by logical token rank, independent of verify width or sibling
// placement. Identical paths therefore use the same reductions as M=1.
SIMD16 kernel void gqa_attn_decode_splitkv(global const float *q, global const uchar *kv,
    global float *parts, uint pos, uint bytes, uint sliding, uint tree,
    Rows depth, Ancestors anc, global const StepState *state) {
    if (state) { pos = state->pos; tree = state->tree_mode; }
    uint idx = HEAD_TILE*get_group_id(0), r = idx/32, part = get_group_id(1), l = get_local_id(0);
    uint end = pos+(state ? state->depths[r] : depth.row[r])+1, start = sliding ? max(end,2048u)-2048 : 0;
    uint span = max(16u,(end-start+127)/128);
    uint begin = start+part*span, stop = min(end,begin+span);
    if (begin >= stop) {
        if (!l) {
            #pragma unroll
            for (uint i = 0; i < HEAD_TILE; ++i)
                parts[((idx + i) * get_num_groups(1) + part) * 132 + 129] = 0.0f;
        }
        return;
    }
    float8 query[HEAD_TILE];
    State a[HEAD_TILE];
    #pragma unroll
    for (uint i=0; i<HEAD_TILE; ++i) {
        query[i] = read8(q+(idx+i)*128,l);
        a[i] = empty_state();
    }
    kv += ((idx%32)/16)*bytes;
    for (uint t=begin; t<min(stop,pos); ++t)
        step(a,query,kv+4*(sliding ? t%RING : t)*bytes,bytes,l);
    if (stop > pos && begin < stop) {
        for (uint j=0; j<=r; ++j) {
            if (tree && !((state ? state->anc_mask[r] : anc.mask[r]) & (1u<<j))) continue;
            uint rank = pos+(state ? state->depths[j] : depth.row[j]);
            if (rank < begin || rank >= stop) continue;
            uint t = sliding ? (pos+j)%RING : pos+j;
            step(a,query,kv+4*t*bytes,bytes,l);
        }
    }
    #pragma unroll
    for (uint i=0; i<HEAD_TILE; ++i) {
        global float *p = parts+((idx+i)*get_num_groups(1)+part)*132;
        write8(p,l,a[i].acc);
        if (!l) { p[128] = a[i].m; p[129] = a[i].sum; }
    }
}
// Track 3A-2 G6: cooperative 16-head FP32 SLM Q4_g64 decode (sliding == 0).
// WG = 64 = 4 SIMD16 subgroups; each subgroup owns 4 Q heads of ONE KV head (16 Q
// heads per WG). Grid {rows*2, splits}: total subgroups = rows*8*splits, identical
// to gqa_attn_decode_splitkv at bytes==G64, and parts layout is unchanged.
// Committed keys are unpacked 4x-shared into 8 KiB SLM in groups of 8 keys in
// strict ascending t order; suffix j=0..r order matches step() unchanged.
__attribute__((reqd_work_group_size(64, 1, 1)))
SIMD16 kernel void gqa_attn_decode_splitkv_g64_coop(global const float *q, global const uchar *kv,
    global float *parts, uint pos, uint tree, Rows depth, Ancestors anc, global const StepState *state) {
    if (state) { pos = state->pos; tree = state->tree_mode; }
    uint wg = get_group_id(0), r = wg / 2u, kh = wg % 2u;
    uint part = get_group_id(1), tid = get_local_id(0), sg = tid / 16u, l = get_local_id(0) % 16u;
    uint end = pos + (state ? state->depths[r] : depth.row[r]) + 1u;
    uint span = max(16u, (end + 127u) / 128u);
    uint begin = part * span, stop = min(end, begin + span);
    uint head0 = r * 32u + kh * 16u + sg * 4u;
    if (begin >= stop) {
        if (!l) {
            #pragma unroll
            for (uint i = 0; i < HEAD_TILE; ++i)
                parts[((head0 + i) * get_num_groups(1) + part) * 132 + 129] = 0.0f;
        }
        return;
    }
    float8 query[HEAD_TILE];
    State a[HEAD_TILE];
    #pragma unroll
    for (uint i = 0; i < HEAD_TILE; ++i) {
        query[i] = read8(q + (head0 + i) * 128, l);
        a[i] = empty_state();
    }
    local float s_kv[8][2][128];
    global const uchar *kv_base = kv + kh * G64;
    uint commit_end = min(stop, pos);
    #pragma unroll 1
    for (uint t0 = begin; t0 < commit_end; t0 += 8u) {
        uint chunk_len = min(8u, commit_end - t0);
        #pragma unroll
        for (uint u = 0; u < 2; ++u) {
            uint kc = sg * 2u + u;
            if (kc < chunk_len) {
                global const uchar *pk = kv_base + 4u * (t0 + kc) * G64;
                global const uchar *pv = pk + 2u * G64;
                ushort2 mk01 = vload2(0, (global const ushort *)(pk + 64));
                ushort2 mk23 = vload2(1, (global const ushort *)(pk + 64));
                ushort2 mv01 = vload2(0, (global const ushort *)(pv + 64));
                ushort2 mv23 = vload2(1, (global const ushort *)(pv + 64));
                float8 kv8, vv8;
                #pragma unroll
                for (uint g = 0; g < 4; ++g) {
                    uint uk = pk[16u * g + l];
                    uint uv = pv[16u * g + l];
                    float2 qk = (float2)(uk & 15u, uk >> 4);
                    float2 qv = (float2)(uv & 15u, uv >> 4);
                    ushort2 mk = g < 2 ? mk01 : mk23;
                    ushort2 mv = g < 2 ? mv01 : mv23;
                    qk = fma(qk, (float2)bf(mk.x), (float2)bf(mk.y));
                    qv = fma(qv, (float2)bf(mv.x), (float2)bf(mv.y));
                    kv8[2 * g] = qk.x; kv8[2 * g + 1] = qk.y;
                    vv8[2 * g] = qv.x; vv8[2 * g + 1] = qv.y;
                }
                #pragma unroll
                for (uint j = 0; j < 8; ++j) {
                    s_kv[kc][0][j * 16u + l] = kv8[j];
                    s_kv[kc][1][j * 16u + l] = vv8[j];
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll 1
        for (uint kc = 0; kc < chunk_len; ++kc) {
            float8 k, v;
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                k[j] = s_kv[kc][0][j * 16u + l];
                v[j] = s_kv[kc][1][j * 16u + l];
            }
            #pragma unroll
            for (uint i = 0; i < HEAD_TILE; ++i)
                a[i] = add(a[i], product(query[i], k) * INV_SQRT_D, 1.0f, v);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (stop > pos && begin < stop) {
        for (uint j = 0; j <= r; ++j) {
            if (tree && !((state ? state->anc_mask[r] : anc.mask[r]) & (1u << j))) continue;
            uint rank = pos + (state ? state->depths[j] : depth.row[j]);
            if (rank < begin || rank >= stop) continue;
            uint t = pos + j;
            step(a, query, kv_base + 4u * t * G64, G64, l);
        }
    }
    #pragma unroll
    for (uint i = 0; i < HEAD_TILE; ++i) {
        global float *p = parts + ((head0 + i) * get_num_groups(1) + part) * 132;
        write8(p, l, a[i].acc);
        if (!l) { p[128] = a[i].m; p[129] = a[i].sum; }
    }
}

// Track 3A-2 N2: cooperative 8-SG ordered SLM SWA attention (sliding==1, BF16).
// WG = 128 = 8 subgroups; grid {rows*8, 1}: row r = gid/8, group grp = gid%8 owns
// Q heads r*32 + grp*4 .. +3. Wave loop folds parts in strict ascending order
// into persistent per-head State outer, eliminating parts global traffic and merge.
inline float8 read_slm8(local const float *p, uint l) {
    float8 x;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) x[i] = p[i * 16u + l];
    return x;
}
__attribute__((reqd_work_group_size(128, 1, 1)))
SIMD16 kernel void gqa_attn_swa_fused_slm(global const float *q, global const uchar *kv,
    global float *out, global const float *gate, uint stride, uint pos, uint splits,
    uint tree, Rows depth, Ancestors anc, global const StepState *state) {
    local float s_acc[8][4][128];
    local float s_m[8][4];
    local float s_sum[8][4];
    uint wid = get_group_id(0), r = wid / 8u, grp = wid % 8u;
    uint tid = get_local_id(0), sg = tid / 16u, l = tid % 16u;
    uint p_pos = state ? state->pos : pos;
    uint p_tree = state ? state->tree_mode : tree;
    uint end = p_pos + (state ? state->depths[r] : depth.row[r]) + 1u;
    uint start = max(end, 2048u) - 2048u;
    uint span = max(16u, (end - start + 127u) / 128u);
    uint num_parts = min(splits, (end - start + span - 1u) / span);
    uint head_base = r * 32u + grp * 4u;
    global const uchar *kv_base = kv + (grp / 4u) * BF16;
    float8 query[HEAD_TILE];
    State outer = empty_state();
    #pragma unroll
    for (uint i = 0; i < HEAD_TILE; ++i) query[i] = read8(q + (head_base + i) * 128, l);
    #pragma unroll 1
    for (uint base_part = 0; base_part < num_parts; base_part += 8u) {
        uint part = base_part + sg;
        uint begin = start + part * span, stop = min(end, begin + span);
        State a[HEAD_TILE];
        #pragma unroll
        for (uint i = 0; i < HEAD_TILE; ++i) a[i] = empty_state();
        if (begin < stop) {
            for (uint t = begin; t < min(stop, p_pos); ++t)
                step(a, query, kv_base + 4u * (t % RING) * BF16, BF16, l);
            if (stop > p_pos) {
                for (uint j = 0; j <= r; ++j) {
                    if (p_tree && !((state ? state->anc_mask[r] : anc.mask[r]) & (1u << j))) continue;
                    uint rank = p_pos + (state ? state->depths[j] : depth.row[j]);
                    if (rank < begin || rank >= stop) continue;
                    uint t = (p_pos + j) % RING;
                    step(a, query, kv_base + 4u * t * BF16, BF16, l);
                }
            }
        }
        #pragma unroll
        for (uint i = 0; i < HEAD_TILE; ++i) {
            #pragma unroll
            for (uint k = 0; k < 8; ++k) s_acc[sg][i][k * 16u + l] = a[i].acc[k];
        }
        if (!l) {
            #pragma unroll
            for (uint i = 0; i < HEAD_TILE; ++i) {
                s_m[sg][i] = a[i].m;
                s_sum[sg][i] = a[i].sum;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg < 4u) {
            uint wave_parts = min(8u, num_parts - base_part);
            #pragma unroll 1
            for (uint p = 0; p < wave_parts; ++p) {
                if (s_sum[p][sg] != 0.0f)
                    outer = add(outer, s_m[p][sg], s_sum[p][sg], read_slm8(s_acc[p][sg], l));
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (sg < 4u)
        finish(outer, out, gate, stride, head_base + sg, BF16, l);
}

SIMD16 kernel void gqa_attn_split_merge(global const float *parts, global float *out,
    global const float *gate, uint stride, uint bytes, uint splits) {
    uint idx = get_group_id(0), l = get_local_id(0);
    State a = empty_state();
    for (uint j=0; j<splits; ++j) {
        global const float *p = parts+(idx*splits+j)*132;
        if (p[129] != 0) a = add(a,p[128],p[129],read8(p,l));
    }
    finish(a,out,gate,stride,idx,bytes,l);
}

// Transpose once per layer, shared across all rows and 16 GQA heads.
// Each absolute 16-token tile holds two [K,V] pairs. Each DPAS A
// operand is contiguous across the subgroup (16 lanes x 8 shorts).
SIMD16 kernel void pack_attn_kv(global const uchar *kv, global const uchar *block,
    global ushort *tiles, uint pos, uint rows, uint bytes, uint sliding, uint base) {
    uint t = base + get_group_id(0), h = get_group_id(1), l = get_local_id(0);
    uint j = t % 16;
    tiles += ((get_group_id(0)/16)*2+h)*4096;
    float8 k = 0, v = 0;
    if (t < pos+rows) {
        global const uchar *p = sliding && t>=pos ? block+4*(t-pos)*bytes :
            kv+4*(sliding ? t%RING : t)*bytes;
        k = load_head(p+h*bytes,bytes,l);
        v = load_head(p+(h+2)*bytes,bytes,l);
    }
    #pragma unroll
    for (uint i=0; i<8; ++i) {
        tiles[i*256+(j/8)*128+l*8+j%8] = round_bf(k[i]);
        tiles[2048+i*256+(l/8)*128+j*8+l%8] = round_bf(v[i]);
    }
}

#define MAD intel_sub_group_bf16_bf16_matrix_mad_k16
// Original single-row DPAS prefill (S = K Q^T, one query head per lane) retained
// verbatim as the contract-test bit-exact reference (never dispatched in production).
// Absolute tiles keep the online reduction independent of chunk boundaries.
SIMD16 kernel void gqa_attn_prefill_ref(global const float *q, global const short8 *tiles,
    global float *out, global const float *gate, uint stride, uint pos,
    uint bytes, uint sliding, uint base) {
    uint r = get_group_id(0), h = get_group_id(1), l = get_local_id(0);
    uint idx = r*32+h*16+l, end = pos+r+1, start = sliding ? max(end,2048u)-2048 : 0;
    q += idx*128;
    float8 acc[16] = {0};
    float peak = -INFINITY, sum = 0;
    #pragma unroll 1
    for (uint t=start&~15u; t<end; t+=16) {
        global const short8 *a = tiles + (((t-base)/16)*2+h)*512 + l;
        float16 score = 0;
        #pragma unroll 1
        for (uint i=0; i<8; ++i) {
            ushort16 qt;
            #pragma unroll
            for (uint j=0; j<16; ++j) qt[j] = round_bf(q[i*16+j]);
            score.lo = MAD(a[i*32],as_int8(qt),score.lo);
            score.hi = MAD(a[i*32+16],as_int8(qt),score.hi);
        }
        score *= INV_SQRT_D;
        float next = peak;
        #pragma unroll
        for (uint j=0; j<16; ++j) {
            if (t+j<start || t+j>=end) score[j] = -INFINITY;
            next = fmax(next,score[j]);
        }
        float scale = exp(peak-next);
        sum *= scale;
        peak = next;
        ushort16 weights;
        #pragma unroll
        for (uint j=0; j<16; ++j) {
            float p = exp(score[j]-peak);
            sum += p;
            weights[j] = round_bf(p);
        }
        // V^T P^T. Zero masked V as well, since zero times Inf is NaN.
        #pragma unroll
        for (uint i=0; i<16; ++i) {
            short8 v = a[256+i*16];
            if (t+l<start || t+l>=end) v = 0;
            acc[i] = MAD(v,as_int8(weights),acc[i]*scale);
        }
    }
    // Return to the dimension-per-lane layout for the optional H128 and gate.
    local float transpose[16][128];
    #pragma unroll
    for (uint i=0; i<16; ++i) vstore8(acc[i]/sum,i,transpose[l]);
    barrier(CLK_LOCAL_MEM_FENCE);
    #pragma unroll 1
    for (uint j=0; j<16; ++j) {
        State s = empty_state();
        s.sum = 1;
        #pragma unroll
        for (uint i=0; i<8; ++i) s.acc[i] = transpose[j][16*i+l];
        finish(s,out,gate,stride,idx-l+j,bytes,l);
    }
}

// N6: 16-row cooperative prefill FlashAttention-2 (WG = 256 = 16 SIMD16 subgroups).
// Each subgroup sg owns query row r = wg_r + sg (16 consecutive query rows) for one
// KV-head group h = get_group_id(0), and Q is rounded with round_bf() once into register
// fragments q_frag[8] (64 GRFs) ahead of the key-tile loop. All 16 subgroups share one
// double-buffered 16 KiB SLM staging buffer for the packed K/V tiles (16x fewer global
// tile loads per row), and reuse the same 64 KiB union SLM for the finish() transpose.
// Per-row tile set [start_r & ~15, align16(end_r)) and all arithmetic are unchanged from
// gqa_attn_prefill_ref: tiles outside a row's range are skipped, unmasked interior tiles
// run the exact unmasked recurrence, and boundary tiles apply the exact causal/window
// masks plus masked-V zeroing. Grid is {2, (rows + 15) / 16}, group size {256, 1, 1}.
__attribute__((reqd_work_group_size(256, 1, 1)))
SIMD16 kernel void gqa_attn_prefill(global const float *q, global const short8 *tiles,
    global float *out, global const float *gate, uint stride, uint pos,
    uint bytes, uint sliding, uint base, uint rows) {
    local union __attribute__((aligned(32))) { short8 kv[2][512]; float tr[8][16][128]; } u;
    uint wg_r = get_group_id(1) * 16u, h = get_group_id(0);
    uint tid = get_local_id(0), sg = tid >> 4u, l = tid & 15u;
    uint r = wg_r + sg;
    uint r_act = r < rows ? r : 0u;
    uint end_r = pos + r + 1u, start_r = sliding ? max(end_r, 2048u) - 2048u : 0u;
    uint t0_r = start_r & ~15u;
    global const float *qp = q + (size_t)((r_act * 32u + h * 16u) * 128u + l * 128u);
    int8 q_frag[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        ushort16 qt;
        #pragma unroll
        for (uint j = 0; j < 16; ++j) qt[j] = r < rows ? round_bf(qp[i * 16u + j]) : (ushort)0;
        q_frag[i] = as_int8(qt);
    }
    float8 acc[16] = {0};
    float peak = -INFINITY, sum = 0;
    uint t_start = (sliding ? max(pos + wg_r + 1u, 2048u) - 2048u : 0u) & ~15u;
    uint r_last = min(wg_r + 15u, rows - 1u);
    uint t_end = pos + r_last + 1u;
    {
        global const short16 *g16 = (global const short16 *)(tiles + (((t_start - base) >> 4u) * 2u + h) * 512u);
        ((local short16 *)u.kv[0])[tid] = g16[tid];
    }
    uint par = 0u;
    #pragma unroll 1
    for (uint t = t_start; t < t_end; t += 16u) {
        barrier(CLK_LOCAL_MEM_FENCE);
        uint nxt = par ^ 1u;
        uint tn = (t + 16u < t_end) ? (t + 16u) : t;
        global const short16 *gn = (global const short16 *)(tiles + (((tn - base) >> 4u) * 2u + h) * 512u);
        ((local short16 *)u.kv[nxt])[tid] = gn[tid];
        if (r < rows && t >= t0_r && t < end_r) {
            local const short8 *a = u.kv[par] + l;
            float16 score = 0;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                score.lo = MAD(a[i*32], q_frag[i], score.lo);
                score.hi = MAD(a[i*32+16], q_frag[i], score.hi);
            }
            score *= INV_SQRT_D;
            float next = peak;
            if (t >= start_r && (t + 15u) < end_r) {
                #pragma unroll
                for (uint j = 0; j < 16; ++j) next = fmax(next, score[j]);
                float scale = exp(peak - next);
                sum *= scale;
                peak = next;
                ushort16 weights;
                #pragma unroll
                for (uint j = 0; j < 16; ++j) {
                    float p = exp(score[j] - peak);
                    sum += p;
                    weights[j] = round_bf(p);
                }
                #pragma unroll
                for (uint i = 0; i < 16; ++i)
                    acc[i] = MAD(a[256 + i*16], as_int8(weights), acc[i] * scale);
            } else {
                #pragma unroll
                for (uint j = 0; j < 16; ++j) {
                    if (t + j < start_r || t + j >= end_r) score[j] = -INFINITY;
                    next = fmax(next, score[j]);
                }
                float scale = exp(peak - next);
                sum *= scale;
                peak = next;
                ushort16 weights;
                #pragma unroll
                for (uint j = 0; j < 16; ++j) {
                    float p = exp(score[j] - peak);
                    sum += p;
                    weights[j] = round_bf(p);
                }
                int vmi = (t + l >= start_r && t + l < end_r) ? -1 : 0;
                #pragma unroll
                for (uint i = 0; i < 16; ++i) {
                    short8 v = as_short8(as_int4(a[256 + i*16]) & (int4)vmi);
                    acc[i] = MAD(v, as_int8(weights), acc[i] * scale);
                }
            }
        }
        par = nxt;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint idx_base = r * 32u + h * 16u;
    #pragma unroll 1
    for (uint turn = 0; turn < 2u; ++turn) {
        if ((sg >> 3u) == turn && r < rows) {
            #pragma unroll
            for (uint i = 0; i < 16; ++i) vstore8(acc[i]/sum, i, u.tr[sg & 7u][l]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if ((sg >> 3u) == turn && r < rows) {
            #pragma unroll 1
            for (uint j = 0; j < 16; ++j) {
                State s = empty_state();
                s.sum = 1;
                #pragma unroll
                for (uint i = 0; i < 8; ++i) s.acc[i] = u.tr[sg & 7u][j][16*i + l];
                finish(s, out, gate, stride, idx_base + j, bytes, l);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// A lane owns the same disjoint word offsets through the entire forward
// walk. Increasing sources cannot be clobbered, even across ring wrap.
SIMD16 kernel void kv_compact(global uint *kv, uint pos, uint sliding,
                             uint bytes, Rows path, uint keep) {
    for (uint r=0; r<keep; ++r) {
        uint from = pos+path.row[r], to = pos+r;
        if (sliding) { from %= RING; to %= RING; }
        for (uint j=get_local_id(0); j<bytes; j+=16) kv[to*bytes+j] = kv[from*bytes+j];
    }
}
