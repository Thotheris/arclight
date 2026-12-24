#include "model/prefix_transfer.hpp"

namespace ce::model {
PrefixSnapshot capture_prefix(const PrefixFingerprint &fp, std::span<const uint32_t> tokens,
                              const KvCache &kv, const DFlash2Drafter *draft) {
    PrefixSnapshot s;
    s.fingerprint = fp;
    s.tokens.assign(tokens.begin(), tokens.end());
    auto target = kv.export_snapshot();
    s.seq_len = target.seq_len;
    s.kv_layers = std::move(target.layers);
    s.kv_layer_lengths = target.lengths;
    s.kv_layer_oldest = target.oldest;
    if (draft) {
        auto d = draft->export_context();
        s.has_draft_context = true;
        s.draft_length = d.length;
        s.draft_k_rings = std::move(d.k_rings);
        s.draft_v_rings = std::move(d.v_rings);
    }
    return s;
}

void restore_prefix(const PrefixSnapshot &s, KvCache &kv, DFlash2Drafter *draft, unsigned layers) {
    if (s.has_draft_context != bool(draft) || (draft && s.draft_length != s.seq_len))
        throw std::invalid_argument("inconsistent cached draft context");
    KvSnapshotView v{s.fingerprint.kv_format, s.seq_len, {}, s.kv_layer_lengths, s.kv_layer_oldest};
    for (size_t i = 0; i < v.layers.size(); ++i) {
        if (s.kv_layer_lengths[i] != (i < layers ? s.seq_len : 0))
            throw std::invalid_argument("incomplete cached target context");
        v.layers[i] = s.kv_layers[i];
    }
    kv.import_snapshot(v);
    if (draft)
        draft->import_context_view(s.draft_length, s.draft_k_rings, s.draft_v_rings);
}

void restore_prefix(PrefixSnapshot &&s, KvCache &kv, DFlash2Drafter *draft, unsigned layers) {
    restore_prefix(static_cast<const PrefixSnapshot &>(s), kv, draft, layers);
}
} // namespace ce::model
