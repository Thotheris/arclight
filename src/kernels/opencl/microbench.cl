// All kernels use native SIMD16. Each streaming workgroup walks a separate
// contiguous stripe. The block reads transpose a 16-lane by WIDTH tile.
#define SIMD16 __attribute__((intel_reqd_sub_group_size(16)))
#define VECTOR(W, p, lane) vload##W(lane, p)
#define BLOCK(W, p, lane) intel_sub_group_block_read##W((p) + ((lane) & ~15u) * W)
#define STREAM(NAME, W, READ)                                                   \
SIMD16 kernel void NAME(global const uint *x, global uint *out, uint rounds) {    \
    uint lane = get_local_id(0), size = get_local_size(0);                      \
    x += get_group_id(0) * rounds * size * W;                                   \
    uint##W sum = 0;                                                            \
    _Pragma("unroll 4")                                                         \
    for (uint i = 0; i < rounds; ++i) sum += READ(W, x + i * size * W, lane);   \
    uint result = 0;                                                            \
    for (uint i = 0; i < W; ++i) result += sum[i];                              \
    out[get_global_id(0)] = result;                                             \
}
STREAM(read4, 4, VECTOR)
STREAM(read8, 8, VECTOR)
STREAM(block4, 4, BLOCK)
STREAM(block8, 8, BLOCK)

#ifndef STREAM_ONLY
// cl_khr_integer_dot_product. Saturating accumulation keeps the dependency
// inside the loop. Benchmark operands are chosen to stay in signed range.
SIMD16 kernel void dp4a(global const int8 *x, global int8 *out, uint rounds) {
    uint i = get_global_id(0);
    int8 a = x[2*i], b = x[2*i+1], c = 0;
    #pragma unroll 4
    for (uint j = 0; j < rounds; ++j) {
        #pragma unroll
        for (uint r = 0; r < 8; ++r)
            c[r] = dot_acc_sat(as_char4(a[r]), as_char4(b[r]), c[r]);
    }
    out[i] = c;
}

// Four independent 8x16 tiles, each with its own loop-carried accumulator.
// Native operand sizes are per lane. All input and output traffic is outside K.
#define XMX(NAME, B, C, MAD)                                                     \
SIMD16 kernel void NAME(global const short8 *x, global const B *w,                \
                        global C *out, uint rounds) {                            \
    uint i = get_global_id(0);                                                   \
    short8 a = x[i];                                                             \
    B b0 = w[4*i], b1 = w[4*i+1], b2 = w[4*i+2], b3 = w[4*i+3];                 \
    C c0 = 0, c1 = 0, c2 = 0, c3 = 0;                                           \
    _Pragma("unroll 4")                                                          \
    for (uint k = 0; k < rounds; ++k) {                                          \
        c0 = MAD(a,b0,c0); c1 = MAD(a,b1,c1);                                   \
        c2 = MAD(a,b2,c2); c3 = MAD(a,b3,c3);                                   \
    }                                                                            \
    out[4*i] = c0; out[4*i+1] = c1; out[4*i+2] = c2; out[4*i+3] = c3;           \
}
XMX(bf16, int8, float8, intel_sub_group_bf16_bf16_matrix_mad_k16)
XMX(f16, int8, float8, intel_sub_group_f16_f16_matrix_mad_k16)
XMX(s8_s8, int8, int8, intel_sub_group_i8_i8_matrix_mad_k32)
XMX(s8_s4, int4, int8, intel_sub_group_i8_i4_matrix_mad_k32)

// A is padded to 8 rows. B is prepacked [N/16][K/32][16][32 values].
// Consecutive subgroups share B across M tiles. Report logical ops and
// unique weight bytes, excluding padded rows and cache rereads.
#define LINEAR(NAME, B, MAD)                                                     \
SIMD16 kernel void NAME(global const short8 *x, global const B *w,                \
                        global int *out, uint m, uint n, uint depth) {            \
    uint lane = get_sub_group_local_id(), tile = get_global_id(0) / 16;          \
    uint rows = (m + 7) / 8, col = tile / rows * 16 + lane;                      \
    if (col >= n) return;                                                        \
    uint row = tile % rows * 8;                                                  \
    x += (row / 8) * depth * 16 + lane;                                          \
    w += (col / 16) * depth * 16 + lane;                                         \
    int8 c = 0;                                                                  \
    _Pragma("unroll 4")                                                          \
    for (uint k = 0; k < depth; ++k) c = MAD(x[k*16], w[k*16], c);               \
    for (uint r = 0; r < 8 && row+r < m; ++r) out[(row+r)*n+col] = c[r];         \
}
LINEAR(linear_s8_s4, int4, intel_sub_group_i8_i4_matrix_mad_k32)
LINEAR(linear_s8_s8, int8, intel_sub_group_i8_i8_matrix_mad_k32)

SIMD16 kernel void launch(global uint *count) {
    if (!get_global_id(0)) ++*count;
}
#endif
