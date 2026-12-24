#pragma once

#include "ce/model_config.hpp"

namespace ce {
struct ScratchRange {
    uint64_t offset, bytes;
};

struct TopToken {
    float value;
    int32_t token_id;
};
static_assert(sizeof(TopToken) == 8);
inline constexpr uint32_t top_count = 64, logits_per_tile = 1024;

// Bind one 256-byte aligned arena. The hidden input and projection survive
// the layer seams. Other storage is reused only after its last consumer.
// Activation ranges can be bound by either linear backend (one shared
// rotation at a time, consumed before changing the suh key).
struct ScratchPlanner {
    struct Input {
        ScratchRange bf16, activation;
    };
    struct Qkvg {
        ScratchRange q, k, v, gate;
    };
    struct Attention {
        ScratchRange output;
        Input gated;
    };
    struct Ffn {
        ScratchRange gate, up;
    };
    struct Down {
        Input swiglu;
    };
    struct Head {
        ScratchRange logits, partial, top;
    };

    ScratchRange residual, projection;
    Input hidden;
    Qkvg p1; // remains live through p2
    Attention p2;
    Ffn p3; // remains live through p4
    Down p4;
    Head head;
    uint64_t bytes;

    // A zero head_rows reserves one LM head row per input row.
    ScratchPlanner(const MuseGlimmerConfig &, uint64_t max_rows, uint64_t head_rows = 0);
};
} // namespace ce
