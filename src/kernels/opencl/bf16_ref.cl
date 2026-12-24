// One SIMD16 subgroup per output, row-major BF16 [N,K] and [M,K].
// The host streams whole output-column ranges, leaving the output pitch intact.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void bf16_linear(global const ushort *x, global const ushort *w, global float *y,
                        uint k, uint n, uint count) {
    uint id = get_group_id(0), row = id/count, col = id%count;
    float sum = 0;
    for (uint j=get_local_id(0); j<k; j+=16)
        sum = fma(as_float((uint)x[row*k+j]<<16), as_float((uint)w[col*k+j]<<16), sum);
    sum = sub_group_reduce_add(sum);
    if (!get_local_id(0)) y[row*n+col] = sum;
}
