#define SIMD16 __attribute__((intel_reqd_sub_group_size(16)))

// Source chunks may begin anywhere on a word boundary. On disk SWAP16
// puts the MSB half at the odd address. Consume that permutation once.
// Device layout [N/16][K/16][4*rate2] in MSB-first uint words.
SIMD16 kernel void repack_exl3(global const ushort *raw, global uint *out,
    uint first, uint count, uint columns, uint depth, uint tile_words) {
    uint id = get_global_id(0);
    if (id >= count) return;
    uint pos = first + id, tile = pos / tile_words;
    uint dst = (tile % columns * depth + tile / columns) * tile_words + pos % tile_words;
    out[dst] = ((uint)raw[2*id + 1] << 16) | raw[2*id];
}

// Keep F16 bit patterns intact, including subnormals and NaN payloads.
SIMD16 kernel void exl3_channels(global const ushort *raw, global ushort *out, uint packed) {
    uint i = get_global_id(0);
    out[i] = packed ? 0x3c00u | (((raw[i / 16] >> (i % 16)) & 1u) << 15) : raw[i];
}
