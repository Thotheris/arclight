// One SIMD16 subgroup transposes a 16-row stripe of one Meta group.
// Chunk starts and all stacked matrix boundaries are multiples of 16 rows.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__attribute__((intel_reqd_sub_group_size(16)))
kernel void repack_qat(global const uint4 *packed, global const ushort *scale,
                       global const half *offset, global uint4 *weights,
                       global ushort *scales, global ushort *corr, uint groups) {
    uint lane = get_sub_group_local_id();
    uint tile = get_global_id(0) / 16;
    uint src = (tile / groups * 16 + lane) * groups + tile % groups;
    uint dst = tile * 16 + lane;
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        weights[(tile * 8 + i) * 16 + lane] = packed[src * 8 + i] ^ 0x88888888u;

    ushort s = scale[src];
    scales[dst] = s;
    float c = (convert_float(offset[src]) + 8.0f) * convert_float(as_half(s));
    uint u = as_uint(c);
    corr[dst] = isnan(c) ? 0x7fc0 : (u + 0x7fffu + ((u >> 16) & 1)) >> 16;
}
