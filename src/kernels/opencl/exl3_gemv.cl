#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define SIMD16 __attribute__((intel_reqd_sub_group_size(16)))
#define LANE get_sub_group_local_id()

// Each lane owns 16 consecutive trellis positions, exactly rate2 bytes.
// Read each source word once, including for fractional rates. Default LSC.
inline uint4 load_tile(global const uint *p, uint rate2) {
    uint i = LANE, words = 4 * rate2;
    if (rate2 == 8) return (uint4)(vload2(i, p), 0, 0);
    if (rate2 == 10) {
        // Two lanes share a five-word interval. The even lane owns its middle word.
        uint base = (i / 2) * 5;
        uint2 pair = vload2(0, p + base + (i & 1) * 3);
        uint mid = (i & 1) ? 0 : p[base + 2];
        mid = intel_sub_group_shuffle(mid, i & ~1u);
        return (i & 1) ? (uint4)((mid << 16) | (pair.x >> 16),
                                 (pair.x << 16) | (pair.y >> 16), pair.y << 16, 0)
                       : (uint4)(pair, mid & 0xffff0000u, 0);
    }
    if (rate2 == 12) return (uint4)(vload3(i, p), 0);
    if (rate2 == 16) return vload4(i, p);
    uint4 raw = 0;
    #pragma unroll
    for (uint j = 0; j < 4; ++j)
        if (i + 16*j < words) raw[j] = p[i + 16*j];
    uint4 v = 0;
    uint start = i * rate2, shift = (start % 4) * 8;
    uint prev = 0;
    #pragma unroll
    for (uint j = 0; j <= 4; ++j) {
        uint w = start / 4 + j;
        uint4 t = intel_sub_group_shuffle(raw, w & 15);
        uint cur = t[(w / 16) & 3];
        if (j) v[j-1] = (prev << shift) | ((cur >> 1) >> (31 - shift));
        prev = cur;
    }
    return v;
}

// Tail-biting E(p) = floor((p+1)*rate2/2). Only the preceding 16 bits
// are needed from the previous lane, including wrap from lane 15 to 0.
inline uint16 windows(uint4 v, uint rate2) {
    uint end = rate2 * 8;
    uint last = v[(end-1)/32] >> ((32-end) & 31);
    if ((rate2 & 3) == 1) last |= v[end/32-1] << 8;
    uint prev = intel_sub_group_shuffle(last, (LANE + 15) & 15);
    uint16 result;
    #pragma unroll
    for (uint j = 0; j < 16; ++j) {
        uint e = (j + 1) * rate2 / 2, idx = (e - 1) / 32, s = (32-e) & 31;
        uint a = idx ? v[idx-1] : prev;
        result[j] = ((v[idx] >> s) | ((a << 1) << (31 - s))) & 65535;
    }
    return result;
}

// Undo tensor_core_perm. Each source lane has two groups of eight
// positions, each group spans columns n and n+8 and rows k,k+1,k+8,k+9.
// Exchange the high column with the peer lane before the final gather.
inline uint2 columns(uint low, uint high) {
    uint l = LANE;
    uint other = intel_sub_group_shuffle_xor((l & 1) ? low : high, 1);
    uint a = (l & 1) ? other : low, b = (l & 1) ? high : other;
    uint src = (l % 8) * 2 + l / 8;
    return (uint2)(intel_sub_group_shuffle(a, src), intel_sub_group_shuffle(b, src));
}

inline int byte_sum(uint w) {
    return (int)dot(as_uchar4(w * 0x83dcd12du), (uchar4)1);
}

inline int4 decode_i8(uint4 v, uint rate2) {
    uint16 w = windows(v, rate2);
    // Pack (k,k+1,k+2,k+3) directly in each dword before the
    // column exchange. Bits 2..9 encode the signed result modulo 256.
    uint4 d;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint j = (i%2)*4 + (i/2)*2;
        uint x = byte_sum(w[j]) + 515, y = byte_sum(w[j+1]) + 515;
        uint z = byte_sum(w[j+8]) + 515, h = byte_sum(w[j+9]) + 515;
        d[i] = ((x >> 2) & 255) | ((y << 6) & 0xff00) |
               ((z << 14) & 0xff0000) | ((h & 0x3fc) << 22);
    }
    return as_int4((uint4)(columns(d.x, d.y), columns(d.z, d.w)));
}

// Four consecutive positions in a column need 16+3*bpw bits.
// For b4/b5 these fit in a dword. Gather the four windows first,
// then pack directly in DPAS order with no byte shuffle afterwards.
inline int4 direct_i8(global const uint *p, uint rate) {
    uint col = LANE % 8;
    uint base = col * (rate/2);
    uint4 v = vload4(0, p+base);
    uint last = rate == 8 ? v.w : p[base+4];
    uint prev = intel_sub_group_shuffle(last, (col+7)%8);
    uint4 group;
    if (rate == 8) {
        uint4 pred = (uint4)(prev,v.xyz);
        group = LANE >= 8 ? v : (pred << 16) | (v >> 16);
    } else {
        uint4 hi = (uint4)((v.x << 8) | (v.y >> 24), (v.y << 16) | (v.z >> 16),
                           (v.z << 24) | (v.w >> 8), last);
        uint4 lo = (uint4)((prev << 20) | (v.x >> 12), (v.y >> 4) | (v.x << 28),
                           (v.z << 4) | (v.w >> 28), (v.w << 12) | (last >> 20));
        group = LANE >= 8 ? hi : lo;
    }
    uint4 d;
    #pragma unroll
    for (uint i=0; i<4; ++i) {
        uint j = 2*(i%2), s = (i<2 ? 3 : 1)*(rate/2);
        uint x = byte_sum((group[j] >> s) & 65535) + 515;
        uint y = byte_sum((group[j] >> (s-rate/2)) & 65535) + 515;
        uint z = byte_sum((group[j+1] >> s) & 65535) + 515;
        uint h = byte_sum((group[j+1] >> (s-rate/2)) & 65535) + 515;
        d[i] = ((x >> 2) & 255) | ((y << 6) & 0xff00) |
               ((z << 14) & 0xff0000) | ((h & 0x3fc) << 22);
    }
    return as_int4(d);
}

#ifndef FIXED_RATES
inline int8 decode_f16(uint4 v, uint rate2, uint cb) {
    uint16 w = windows(v, rate2);
    half16 q;
    #pragma unroll
    for (uint i = 0; i < 16; ++i) {
        if (cb == 2) {
            q[i] = convert_half_rte(fma((float)(1024 + byte_sum(w[i])),
                (float)as_half((ushort)0x1eee), (float)as_half((ushort)0xc931)));
        } else {
            uint t = cb ? w[i] * 0xcbac1fedu : w[i] * 89226354u + 64248484u;
            half2 z = as_half2((t & 0x8fff8fffu) ^ 0x3b603b60u);
            q[i] = z.x + z.y;
        }
    }
    uint8 d = as_uint8(q);
    uint2 a = columns(d.s0, d.s2), b = columns(d.s4, d.s6);
    uint2 c = columns(d.s1, d.s3), e = columns(d.s5, d.s7);
    return as_int8((uint8)(a.x,b.x,a.y,b.y,c.x,e.x,c.y,e.y));
}

inline uint tile_offset(uint n16, uint k16, uint depth, uint stride) {
    return (n16 * depth + k16) * stride;
}

SIMD16 kernel void exl3_reconstruct_i8_slice(global const uint *stream, global int8 *out,
                                             uint first16, uint K, uint rate2) {
    uint t = get_group_id(0), n16 = first16 + t / (K/32), k16 = 2*(t % (K/32));
    uint stride = 4 * rate2;
    global const uint *p = stream + tile_offset(n16, k16, K/16, stride);
    if (rate2 == 8 || rate2 == 10) {
        out[t*16 + LANE] = rate2 == 8 ?
            (int8)(direct_i8(p, 8), direct_i8(p + stride, 8)) :
            (int8)(direct_i8(p, 10), direct_i8(p + stride, 10));
        return;
    }
    uint4 a = load_tile(p, rate2), b = load_tile(p + stride, rate2);
    out[t*16 + LANE] = (int8)(decode_i8(a, rate2), decode_i8(b, rate2));
}

// A is row-major. Each lane carries two S8 or one F16 per row. Clamp
// unused tail rows to the last valid row so no activation padding is needed.
inline short8 fragment(global const short *x, uint ld, uint r, uint M) {
    short8 a;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) a[j] = x[min(r + j, M-1) * ld + LANE];
    return a;
}

inline void gemv_i8(global const uint *stream, global const short *x,
    global const float *scales, global float *y, uint M, uint N, uint K, uint rate2, float unit, global const short *residual) {
    uint n16 = get_group_id(0), stride = 4 * rate2;
    global const uint *p = stream + tile_offset(n16, 0, K/16, stride);
    int8 acc[4] = {0}, rem[4] = {0};
    uint4 next = load_tile(p, rate2);
    for (uint k = 0; k < K; k += 32) {
        uint4 a = next, b = load_tile(p + stride, rate2);
        if (k + 32 < K) {
            p += 2*stride;
            next = load_tile(p, rate2);
        }
        // Start all active A fragments while their common B is decoded.
        short8 rows[4];
        #pragma unroll
        for (uint i = 0; i < 4; ++i)
            if (8*i < M) rows[i] = fragment(x + k/2, K/2, 8*i, M);
        int8 w = (int8)(decode_i8(a, rate2), decode_i8(b, rate2));
        #pragma unroll
        for (uint i = 0; i < 4; ++i)
            if (8*i < M) {
                acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(rows[i], w, acc[i]);
                if (residual)
                    rem[i] = intel_sub_group_i8_i8_matrix_mad_k32(
                        fragment(residual + k/2, K/2, 8*i, M), w, rem[i]);
            }
    }
    #pragma unroll
    for (uint i = 0; i < 32; ++i)
        if (i < M) {
            float dot = (float)acc[i/8][i%8];
            if (residual) dot += (float)rem[i/8][i%8] / 254.0f;
            y[i*N + n16*16 + LANE] = dot * (unit * scales[i]);
        }
}

SIMD16 kernel void exl3_gemv_i8(global const uint *stream, global const short *x,
    global const float *scales, global float *y, uint M, uint N, uint K,
    uint rate2, float unit, global const short *residual) {
    gemv_i8(stream, x, scales, y, M, N, K, rate2, unit, residual);
}

SIMD16 kernel void exl3_gemv_f16(global const uint *stream, global const short *x,
    global float *y, uint M, uint N, uint K, uint rate2, uint cb) {
    uint n16 = get_group_id(0), stride = 4 * rate2;
    global const uint *p = stream + tile_offset(n16, 0, K/16, stride);
    float8 acc[4] = {0};
    uint4 next = load_tile(p, rate2);
    for (uint k = 0; k < K; k += 16) {
        uint4 v = next;
        if (k + 16 < K) {
            p += stride;
            next = load_tile(p, rate2);
        }
        int8 w = decode_f16(v, rate2, cb);
        #pragma unroll
        for (uint i = 0; i < 4; ++i)
            if (8*i < M) acc[i] = intel_sub_group_f16_f16_matrix_mad_k16(
                fragment(x + k, K, 8*i, M), w, acc[i]);
    }
    #pragma unroll
    for (uint i = 0; i < 32; ++i)
        if (i < M) y[i*N + n16*16 + LANE] = acc[i/8][i%8];
}
#else
// Eight subgroups share a column stripe (up to 16 for the one-tile sweep). Partition K into contiguous
// runs and combine exact S32 partials before the single FP32 scaling.
__attribute__((always_inline))
inline void fixed_dot(global const uint *stream, global const short8 *x,
    global const float *scales, global float *y, uint M, uint N, uint K,
    float unit, uint rate, uint tiles, local int8 *partial) {
    uint col = get_group_id(0), sg = get_local_id(0) / 16, splits = get_local_size(0) / 16;
    uint depth = K / 32, stride = 4 * rate;
    int8 acc[4] = {0};
    uint begin = depth * sg / splits, end = depth * (sg + 1) / splits;
    global const uint *p = stream + (col * depth + begin) * (2 * stride);
    #pragma unroll 1
    for (uint t = begin; t < end; ++t, p += 2*stride) {
        int8 w = rate == 12 ?
            (int8)(decode_i8(load_tile(p, rate), rate), decode_i8(load_tile(p+stride, rate), rate)) :
            (int8)(direct_i8(p, rate), direct_i8(p+stride, rate));
        #pragma unroll
        for (uint i = 0; i < tiles; ++i)
            acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(x[(i*depth+t)*16 + LANE], w, acc[i]);
    }
    #pragma unroll
    for (uint i = 0; i < tiles; ++i)
        partial[(sg * tiles + i)*16 + LANE] = acc[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg) return;
    #pragma unroll
    for (uint i = 0; i < tiles; ++i) {
        int8 sum = acc[i];
        for (uint j = 1; j < splits; ++j)
            sum += partial[(j * tiles + i)*16 + LANE];
        #pragma unroll
        for (uint r = 0; r < 8; ++r) {
            uint row = i*8 + r;
            if (row < M) y[row*N + col*16 + LANE] = (float)sum[r] * (unit * scales[row]);
        }
    }
}

#define FIXED(B,T) SIMD16 kernel void exl3_b##B##_##T(global const uint *stream, \
    global const short8 *x, global const float *scales, global float *y,       \
    uint M, uint N, uint K, float unit) {                                      \
    local int8 partial[T == 1 ? 256 : 128*T];                                  \
    fixed_dot(stream,x,scales,y,M,N,K,unit,2*B,T,partial);                      \
}
#define RATE(B) FIXED(B,1) FIXED(B,2) FIXED(B,3) FIXED(B,4)
RATE(4)
RATE(5)
RATE(6)
#endif
