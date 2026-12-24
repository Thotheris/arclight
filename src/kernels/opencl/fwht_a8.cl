// One SIMD16 subgroup per H128. Low three index bits are register indices,
// preserving the FP32 butterfly order even for cancellation-heavy inputs.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define SIMD16 __attribute__((intel_reqd_sub_group_size(16)))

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

inline float8 read_input(global const ushort *x, global const half *su,
                         global const uint *sign, uint i) {
    float8 v = as_float8(convert_uint8(vload8(i, x)) << 16);
    if (su) v *= convert_float8(vload8(i, su));
    if (sign) {
        uint bits = sign[i / 4] >> (8 * (i % 4));
        #pragma unroll
        for (uint j = 0; j < 8; ++j)
            if (bits & (1u << j)) v[j] = -v[j];
    }
    return v;
}

// Sixteen subgroups share a token. Recompute the
// butterflies for A8 to avoid any intermediate allocation or atomics.
// A residual, if requested, uses a second digit in base 254.
SIMD16 kernel void fwht128_in_suh_a8(global const ushort *x, global const half *su,
    global const uint *sign, global char *q, global float *scales, global int *sums,
    global half *rot, global char *residual, uint K) {
    uint row = get_group_id(0), id = get_local_id(0), lane = get_sub_group_local_id();
    local float peaks[16];
    local int sums_sg[16];
    x += row * K;
    float peak = 0;
    for (uint i = id; i < K / 8; i += 256) {
        float8 v = had128(read_input(x, su, sign, i));
        if (rot) vstore8(convert_half8_rte(v), i, rot + row * K);
        #pragma unroll
        for (uint j = 0; j < 8; ++j)
            peak = isfinite(v[j]) ? fmax(peak, fabs(v[j])) : INFINITY;
    }
    if (!q) return;
    peak = sub_group_reduce_max(peak);
    if (!lane) peaks[id/16] = peak;
    barrier(CLK_LOCAL_MEM_FENCE);
    float scale = sub_group_reduce_max(peaks[lane]) / 127.0f;
    int sum = 0;
    for (uint i = id; i < K / 8; i += 256) {
        float8 v = had128(read_input(x, su, sign, i));
        float8 t = scale > 0 && isfinite(scale) ? v / scale : (float8)0;
        char8 z = convert_char8_sat_rte(clamp(t, -127.0f, 127.0f));
        vstore8(z, i, q + row * K);
        if (residual)
            vstore8(convert_char8_sat_rte((t - convert_float8(z)) * 254.0f), i, residual + row * K);
        #pragma unroll
        for (uint j = 0; j < 8; ++j) sum += z[j];
    }
    sum = sub_group_reduce_add(sum);
    if (!lane) sums_sg[id/16] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    sum = sub_group_reduce_add(sums_sg[lane]);
    if (!id) {
        scales[row] = isfinite(scale) ? scale : NAN;
        sums[row] = sum;
    }
}

// One 256-thread group per token, K a multiple of R. The FP32 workspace
// spans all blocks so a single token scale covers even K > R.
SIMD16 kernel void fwht_slm_in_a8(global const ushort *x, global const uint *sign,
    global float *work, global char *q, global float *scales, global int *sums, uint K, uint R) {
    local float h[4096];
    uint row = get_group_id(0), id = get_local_id(0);
    x += row * K;
    work += row * K;
    q += row * K;
    float peak = 0;
    for (uint b = 0; b < K; b += R) {
        for (uint i = id; i < R / 8; i += 256)
            vstore8(had128(read_input(x, 0, sign, b / 8 + i)), i, h);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 128; s < R; s *= 2) {
            for (uint j = id; j < R / 2; j += 256) {
                uint i = j + (j & ~(s - 1));
                float a = h[i], c = h[i + s];
                h[i] = a + c;
                h[i + s] = a - c;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        for (uint i = id; i < R; i += 256) {
            float v = h[i] * rsqrt((float)R);
            work[b + i] = v;
            peak = isfinite(v) ? fmax(peak, fabs(v)) : INFINITY;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float mx = sub_group_reduce_max(peak);
    if (!(id % 16)) h[id / 16] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    float scale = sub_group_reduce_max(h[id % 16]) / 127.0f;
    int sum = 0;
    for (uint i = id; i < K; i += 256) {
        char z = scale > 0 && isfinite(scale) ?
            convert_char_sat_rte(clamp(work[i] / scale, -127.0f, 127.0f)) : 0;
        q[i] = z;
        sum += z;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    sum = sub_group_reduce_add(sum);
    if (!(id % 16)) h[id / 16] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    sum = sub_group_reduce_add((int)h[id % 16]);
    if (!id) {
        scales[row] = isfinite(scale) ? scale : NAN;
        sums[row] = sum;
    }
}

SIMD16 kernel void fwht128_out_svh(global const float *x, global const half *sv,
                                    global const half *bias, global float *y, uint N) {
    uint i = get_global_id(0), j = i % (N / 8);
    float8 v = had128(vload8(i, x)) * (1.0f / 128.0f);
    if (sv) v *= convert_float8(vload8(j, sv));
    if (bias) v += convert_float8(vload8(j, bias));
    vstore8(v, i, y);
}

// Pack once per shared activation. Preserve the row-major A8 seam for
// residual decode, rotation clients and uncommon trellis rates.
SIMD16 kernel void pack_a8(global const short *q, global short8 *a, uint M, uint K) {
    uint id = get_global_id(0), ld = K / 2, row = id / ld * 8;
    short8 v;
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        v[i] = row + i < M ? q[(row + i) * ld + id % ld] : 0;
    a[id] = v;
}
