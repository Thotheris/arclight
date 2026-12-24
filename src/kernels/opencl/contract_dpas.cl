// A SIMD16 subgroup produces one 1x16 floating point row. Each lane
// supplies one A element and a whole B column in increasing K order.
// Inputs are raw words to preserve NaN payloads and subnormals.
#define SIMD16 __attribute__((intel_reqd_sub_group_size(16)))

SIMD16 kernel void bf16(global const uint *x, global uint *y) {
    uint lane = get_local_id(0);
    short a = as_short((ushort)x[lane]);
    int8 b = as_int8(convert_ushort16(vload16(1 + lane, x)));
    y[lane] = as_uint(intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, as_float(x[272 + lane])));
}

SIMD16 kernel void f16(global const uint *x, global uint *y) {
    uint lane = get_local_id(0);
    short a = as_short((ushort)x[lane]);
    int8 b = as_int8(convert_ushort16(vload16(1 + lane, x)));
    y[lane] = as_uint(intel_sub_group_f16_f16_matrix_mad_k16(a, b, as_float(x[272 + lane])));
}

SIMD16 kernel void tf32(global const uint *x, global uint *y) {
    uint lane = get_local_id(0);
    float a = as_float(x[lane % 8]);
    float8 b = as_float8(vload8(2 + 2 * lane, x));
    y[lane] = as_uint(intel_sub_group_tf32_tf32_matrix_mad_k8(a, b, as_float(x[272 + lane])));
}

// Each lane supplies two adjacent bytes of each A row, one packed B
// column and one column of C. Input matrices are row-major, with even
// B columns in the low nibble of each signed INT4 byte.
SIMD16 kernel void s8_s8(global const char *x, global int *y) {
    uint lane = get_local_id(0);
    short8 a;
    uint8 b = 0;
    int8 c;
    global const int *acc = (global const int *)(x + 256 + 512);
    for (uint r = 0; r < 8; ++r) {
        a[r] = as_short(vload2(r * 16 + lane, x));
        c[r] = acc[r * 16 + lane];
    }
    for (uint k = 0; k < 32; ++k) b[k / 4] |= (uint)(uchar)x[256 + k * 16 + lane] << (8 * (k % 4));
    int8 result = intel_sub_group_i8_i8_matrix_mad_k32(a, as_int8(b), c);
    for (uint r = 0; r < 8; ++r) y[r * 16 + lane] = result[r];
}

SIMD16 kernel void s8_s4(global const char *x, global int *y) {
    uint lane = get_local_id(0);
    short8 a;
    uint4 b = 0;
    int8 c;
    global const int *acc = (global const int *)(x + 256 + 256);
    for (uint r = 0; r < 8; ++r) {
        a[r] = as_short(vload2(r * 16 + lane, x));
        c[r] = acc[r * 16 + lane];
    }
    for (uint k = 0; k < 32; ++k) {
        uint packed = (uchar)x[256 + k * 8 + lane / 2];
        uint nibble = (packed >> (4 * (lane % 2))) & 15;
        b[k / 8] |= nibble << (4 * (k % 8));
    }
    int8 result = intel_sub_group_i8_i4_matrix_mad_k32(a, as_int4(b), c);
    for (uint r = 0; r < 8; ++r) y[r * 16 + lane] = result[r];
}
