#include "common.h"
#define TILE 1024
#define TOP 64
typedef struct { float value; int id; } Token;

inline float cap(float x) {
    return 20.0f * tanh((x * 0.19611613513818404f) / 20.0f);
}

SIMD16 kernel void logit_softcap_fp32(global const float *x, global float *y, uint count) {
    size_t i = get_global_id(0);
    if (i < count)
        y[i] = cap(x[i]);
}

// One 256-thread group per 1024 logits. Each thread holds four
// candidates. Only the winning thread retires an entry at each rank.
SIMD16 kernel void logit_softcap_topk64(global const float *x, global Token *partial, uint vocab, uint pitch) {
    local uint2 winners[16];
    uint tile = get_group_id(0), tiles = (vocab + TILE - 1) / TILE;
    uint base = tile % tiles * TILE + get_local_id(0);
    x += (tile / tiles) * pitch;
    Token v[4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint id = base + i * 256;
        v[i] = id < vocab ? (Token){cap(x[id]), (int)id} : (Token){0, INT_MAX};
    }
    #pragma unroll 1
    for (uint rank = 0; rank < TOP; ++rank) {
        Token t = v[0];
        #pragma unroll
        for (uint i = 1; i < 4; ++i)
            if (rank_key(v[i].value, v[i].id) > rank_key(t.value, t.id)) t = v[i];
        uint id = rank_winner(t.value, t.id, winners);
        if (id == t.id) partial[tile * TOP + rank] = t;
        #pragma unroll
        for (uint i = 0; i < 4; ++i)
            if (v[i].id == id) v[i].id = INT_MAX;
    }
}

// Each thread advances the head of one sorted run. A discarded token
// already has 64 better tokens in its own run, so cannot win globally.
SIMD16 kernel void logit_topk64_merge(global const Token *partial, global Token *out, uint tiles) {
    local uint2 winners[16];
    uint row = get_group_id(0), i = get_local_id(0);
    uint p = (row * tiles + i) * TOP;
    Token t = i < tiles ? partial[p] : (Token){0, INT_MAX};
    #pragma unroll 1
    for (uint rank = 0; rank < TOP; ++rank) {
        uint id = rank_winner(t.value, t.id, winners);
        if (t.id == id) {
            out[row * TOP + rank] = t;
            if (rank + 1 < TOP) t = partial[++p];
        }
    }
}

// Track 3A-1: greedy rank-1 selection (one winner per tile instead of 64).
SIMD16 kernel void logit_softcap_top1(global const float *x, global Token *partial, uint vocab, uint pitch) {
    local uint2 winners[16];
    uint tile = get_group_id(0), tiles = (vocab + TILE - 1) / TILE;
    uint base = tile % tiles * TILE + get_local_id(0);
    x += (tile / tiles) * pitch;
    Token v[4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint id = base + i * 256;
        v[i] = id < vocab ? (Token){cap(x[id]), (int)id} : (Token){0, INT_MAX};
    }
    Token t = v[0];
    #pragma unroll
    for (uint i = 1; i < 4; ++i)
        if (rank_key(v[i].value, v[i].id) > rank_key(t.value, t.id)) t = v[i];
    uint id = rank_winner(t.value, t.id, winners);
    if (t.id == id) partial[tile] = t;
    else if (id == INT_MAX && !get_local_id(0)) partial[tile] = (Token){0, INT_MAX};
}

// 198 active lanes (WG 256); keeps the 64-stride TopToken slot at row*64+0.
SIMD16 kernel void logit_top1_merge(global const Token *partial, global Token *out, uint tiles) {
    local uint2 winners[16];
    uint row = get_group_id(0), i = get_local_id(0);
    Token t = i < tiles ? partial[row * tiles + i] : (Token){0, INT_MAX};
    uint id = rank_winner(t.value, t.id, winners);
    if (t.id == id) out[row * TOP] = t;
    else if (id == INT_MAX && !i) out[row * TOP] = (Token){0, INT_MAX};
}

// Track 3A-1: certified N1 top-64. Per-tile top-4 + 5th-entry sentinel, then
// at most floor(63/4) = 15 flagged tiles re-selected at full depth.
// Inside partial (capacity rows*tiles*64 Tokens, for tiles >= 17):
//   [0, rows*tiles*5)                 : 5-entry per-tile partials (stride 5)
//   meta (uint*) at partial + rows*tiles*5 : rows*16 uints (slot s<15 = tile, slot 15 = count)
//   repaired (Token*) after meta      : rows*15 runs of 64 Tokens ((row*15 + slot)*64)
inline bool outranks(Token a, Token b) {
    uint ka = rank_key(a.value, a.id), kb = rank_key(b.value, b.id);
    return ka > kb || (ka == kb && (uint)a.id < (uint)b.id);
}

SIMD16 kernel void logit_softcap_topk64_cert_s1(global const float *x, global Token *partial,
                                               uint vocab, uint pitch) {
    local uint2 winners[16];
    uint tile = get_group_id(0), tiles = (vocab + TILE - 1) / TILE;
    uint base = tile % tiles * TILE + get_local_id(0);
    x += (tile / tiles) * pitch;
    Token v[4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint id = base + i * 256;
        v[i] = id < vocab ? (Token){cap(x[id]), (int)id} : (Token){0, INT_MAX};
    }
    #pragma unroll 1
    for (uint rank = 0; rank < 5; ++rank) {
        Token t = v[0];
        #pragma unroll
        for (uint i = 1; i < 4; ++i)
            if (rank_key(v[i].value, v[i].id) > rank_key(t.value, t.id)) t = v[i];
        uint id = rank_winner(t.value, t.id, winners);
        if (id == t.id) partial[tile * 5 + rank] = t;
        else if (id == INT_MAX && !get_local_id(0)) partial[tile * 5 + rank] = (Token){0, INT_MAX};
        #pragma unroll
        for (uint i = 0; i < 4; ++i)
            if (v[i].id == (int)id) v[i].id = INT_MAX;
    }
}

SIMD16 kernel void logit_softcap_topk64_cert_merge1(global Token *partial, global Token *out, uint tiles) {
    local uint2 winners[16];
    local uint s_flag[256];
    local Token s_theta;
    uint row = get_group_id(0), rows = get_num_groups(0), i = get_local_id(0);
    global Token *p_row = partial + row * tiles * 5;
    Token t = i < tiles ? p_row[i * 5] : (Token){0, INT_MAX};
    uint consumed = 0;
    #pragma unroll 1
    for (uint rank = 0; rank < TOP; ++rank) {
        uint id = rank_winner(t.value, t.id, winners);
        if (t.id == id) {
            Token won = t;
            out[row * TOP + rank] = won;
            if (rank + 1 == TOP) s_theta = won;
            if (++consumed < 4) t = p_row[i * 5 + consumed];
            else t = (Token){0, INT_MAX};
        } else if (id == INT_MAX && !i) {
            out[row * TOP + rank] = (Token){0, INT_MAX};
            if (rank + 1 == TOP) s_theta = (Token){0, INT_MAX};
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    Token th = s_theta;
    s_flag[i] = (i < tiles && outranks(p_row[i * 5 + 4], th)) ? 1u : 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    global uint *meta = (global uint *)(partial + rows * tiles * 5) + row * 16;
    if (!i) {
        uint pos = 0;
        for (uint j = 0; j < 256; ++j) {
            if (s_flag[j]) {
                if (pos < 15) meta[pos] = j;
                ++pos;
            }
        }
        meta[15] = pos < 15 ? pos : 15;
    }
}

SIMD16 kernel void logit_softcap_topk64_cert_repair(global const float *x, global Token *partial,
                                                   uint vocab, uint pitch, uint tiles) {
    local uint2 winners[16];
    uint slot = get_group_id(0), row = get_group_id(1), rows = get_num_groups(1);
    uint i = get_local_id(0);
    global const uint *meta = (global const uint *)(partial + rows * tiles * 5) + row * 16;
    uint count = meta[15];
    if (slot >= count) return;
    uint t_idx = meta[slot];
    global Token *rep = partial + rows * tiles * 5 + rows * 8 + (row * 15 + slot) * 64;
    uint base = t_idx * TILE + i;
    x += row * pitch;
    Token v[4];
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        uint id = base + j * 256;
        v[j] = id < vocab ? (Token){cap(x[id]), (int)id} : (Token){0, INT_MAX};
    }
    #pragma unroll 1
    for (uint rank = 0; rank < TOP; ++rank) {
        Token t = v[0];
        #pragma unroll
        for (uint j = 1; j < 4; ++j)
            if (rank_key(v[j].value, v[j].id) > rank_key(t.value, t.id)) t = v[j];
        uint id = rank_winner(t.value, t.id, winners);
        if (id == t.id) rep[rank] = t;
        else if (id == INT_MAX && !i) rep[rank] = (Token){0, INT_MAX};
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            if (v[j].id == (int)id) v[j].id = INT_MAX;
    }
}

SIMD16 kernel void logit_softcap_topk64_cert_merge2(global const Token *partial, global Token *out,
                                                   uint tiles) {
    local uint2 winners[16];
    uint row = get_group_id(0), rows = get_num_groups(0), i = get_local_id(0);
    global const uint *meta = (global const uint *)(partial + rows * tiles * 5) + row * 16;
    uint count = meta[15];
    if (!count) return;
    global const Token *repaired = partial + rows * tiles * 5 + rows * 8;
    int my_slot = -1;
    if (i < tiles) {
        for (uint s = 0; s < count; ++s)
            if (meta[s] == i) { my_slot = (int)s; break; }
    }
    global const Token *run = partial;
    uint len = 0;
    if (my_slot >= 0) {
        run = repaired + (row * 15 + (uint)my_slot) * 64;
        len = 64;
    } else if (i < tiles) {
        run = partial + (row * tiles + i) * 5;
        len = 4;
    }
    Token t = i < tiles ? run[0] : (Token){0, INT_MAX};
    uint consumed = 0;
    #pragma unroll 1
    for (uint rank = 0; rank < TOP; ++rank) {
        uint id = rank_winner(t.value, t.id, winners);
        if (t.id == id) {
            out[row * TOP + rank] = t;
            if (++consumed < len) t = run[consumed];
            else t = (Token){0, INT_MAX};
        } else if (id == INT_MAX && !i) {
            out[row * TOP + rank] = (Token){0, INT_MAX};
        }
    }
}
