#ifndef SPILL_CONTROL
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

kernel void drop_nan(global const float *x, global float *y, uint n) {
    uint i = get_global_id(0);
    if (i < n) y[i] = fmax(-x[i], -INFINITY);
}

kernel void clobber_guard(global const float *x, global float *y, uint n) {
    uint i = get_global_id(0);
    if (i < n) y[i] = x[i] + 1.0f;
    if (!i) y[n] = 0;
}

kernel void clobber_input(global float *x, global float *y, uint n) {
    uint i = get_global_id(0);
    if (i < n) {
        y[i] = x[i] + 1.0f;
        x[i] = 0;
    }
}

kernel void drop_tail(global const float *x, global float *y, uint n) {
    uint i = get_global_id(0);
    // A deterministic zero tail passes repeatability but fails the edge oracle.
    if (i < n) y[i] = i < (n & ~15u) ? 2.0f * x[i] - 1.0f : 0.0f;
}

kernel void reduce_fp16(global const float *x, global float *y, uint n) {
    if (get_global_id(0)) return;
    half sum = 0;
    for (uint i = 0; i < n; ++i) sum += convert_half(x[i]);
    y[0] = sum;
}

#else
// Keep more than 128 SIMD16 registers live across a work-group barrier.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void spill(global volatile const uint *x, global uint *y) {
    uint lane = get_local_id(0);
    uint live[192];
    #pragma unroll
    for (uint i = 0; i < 192; ++i) live[i] = x[i * 16 + lane];
    barrier(CLK_GLOBAL_MEM_FENCE);
    uint sum = 0;
    #pragma unroll
    for (uint i = 0; i < 192; ++i) sum ^= live[i];
    y[lane] = sum;
}
#endif
