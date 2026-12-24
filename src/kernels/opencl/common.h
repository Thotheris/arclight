#pragma once

#ifndef SIMD16
#define SIMD16 __attribute__((intel_reqd_sub_group_size(16)))
#endif

// Decode BF16 bit pattern without canonicalizing NaNs. Encode FP32 to BF16 with
// round-to-nearest-even and canonical NaN (0x7fc0), identical across callers.
inline float bf(ushort x) { return as_float((uint)x << 16); }
inline ushort round_bf(float x) {
    uint u = as_uint(x);
    return isnan(x) ? 0x7fc0u : (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

// 32-bit top-k rank key: sentinel id (INT_MAX) -> 0, NaN -> 1, +/-0 -> 0x80000000,
// finite values monotonically mapped; padding sorts strictly below real values.
inline uint rank_key(float value, int id) {
    if (id == INT_MAX) return 0;
    if (isnan(value)) return 1;
    uint u = value == 0.0f ? 0u : as_uint(value);
    return u & 0x80000000u ? ~u : u ^ 0x80000000u;
}
inline uint2 rank_best(uint k, uint id) {
    uint mx = sub_group_reduce_max(k);
    return (uint2)(mx, sub_group_reduce_min(k == mx ? id : (uint)INT_MAX));
}
// 16-subgroup (256-thread workgroup) two-stage reduction over (rank, min id).
inline uint rank_winner(float value, int id, local uint2 *winners) {
    uint lane = get_sub_group_local_id();
    uint2 pair = rank_best(rank_key(value, id), (uint)id);
    if (!lane) winners[get_sub_group_id()] = pair;
    barrier(CLK_LOCAL_MEM_FENCE);
    uint2 v = winners[lane];
    barrier(CLK_LOCAL_MEM_FENCE);
    return rank_best(v.x, v.y).y;
}
