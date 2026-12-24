#include "model/dflash2.hpp"
#include "core/json_min.hpp"
#include "core/manifest.hpp"
#include "dflash2_kernels.hpp"
#include "model/dflash_kernels.hpp"
#include "model/commands.hpp"
#include "model/glimmer_ops.hpp"
#include "quant/exl3_backend.hpp"
#include "quant/ref_cpu.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <unordered_map>

namespace ce {
namespace {
using namespace ze;
using model::Commands;
using model::take;
using BF = uint16_t;
constexpr uint32_t H = 6656, F = 19968, V = 202048, B = 16, B2 = 32;
void require(bool b, const char *msg) {
    if (!b)
        throw std::invalid_argument(msg);
}
// Host mirrors of the by-value OpenCL descriptors (dflash2.cl). Passing
// them by value keeps bind_context a pure host pointer swap and needs
// zero device-table uploads in direct, batched, and captured paths.
struct D1Job {
    uint32_t logit_row[4], hp_row[4], top_row[4];
    int32_t anchor[4];
};
static_assert(sizeof(D1Job) == 64);
struct PairSlots {
    uint32_t slots = 0;
    uint32_t ctx[2]{};
    uint32_t pos[2]{};
};
} // namespace

struct DFlash2Drafter::Impl {
    std::shared_ptr<ZeContext> ctx;
    GlimmerOps ops{ctx};
    model::draft::DFlashKernels gpu{
        *ctx,
        xpu::dflash2,
        {"quantize_drafter_bf16_to_s4", "dflash_pack_s8", "dflash_linear_s8", "dflash_linear_s8_1",
         "dflash_linear_s8_2", "dflash_linear_s8_4", "dflash_concat_taps_bf16", "dflash_grouped_conv",
         "dflash_copy_bf16", "dflash_cast", "dflash_rope", "dflash_rope_pair", "dflash_attn_noncausal",
         "dflash_attn_noncausal_pair", "dflash_rope_commit_all5", "dflash_rope_commit_all5_round",
         "dflash_rope_commit_batch", "dflash_bigram_score", "dflash_build_wide_tree", "dflash_topk16",
         "dflash_concat_taps_round", "dflash_rope_round", "dflash_attn_noncausal_round",
         "dflash_bigram_score_round", "dflash_build_wide_tree_round",
         "dflash_topk16_cert_s1", "dflash_topk16_cert_merge1", "dflash_topk16_cert_repair",
         "dflash_topk16_cert_merge2", "dflash_attn_dpas_splitkv", "dflash_attn_dpas_round",
         "dflash_attn_dpas_pair", "dflash_attn_dpas_merge", "dflash_d1_cond_s1",
         "dflash_d1_cond_s1_round", "dflash_d1_cond_merge"}};
    std::unique_ptr<QatLinearBackend> qat;
    std::unique_ptr<Exl3LinearBackend> exl;
    std::deque<FracQ4G256Desc> desc;
    std::vector<ZeBuffer> storage;
    template <typename T> T *alloc(size_t elements) {
        return static_cast<T *>(
            storage.emplace_back(take(ZeBuffer::allocate(ctx, elements * sizeof(T)))).data());
    }
    ZeBuffer &transfer_buffer(size_t need) {
        // One reusable pinned stage sized for a full ring (8.125 MiB).
        need = std::max(need, size_t(2) * ring_slots * 2048);
        if (!transfer_stage || transfer_stage->size() < need)
            transfer_stage.emplace(take(ZeBuffer::allocate(ctx, need, MemoryKind::HostPinned)));
        return *transfer_stage;
    }
    struct Matrix {
        QuantTensor weight{};
        uint32_t n{}, k{};
        BF *dense{};
        int8_t *codes{};
        float *scales{};
    };
    struct Conv {
        Matrix projection;
        BF *base;
        float *norm;
    };
    struct Layer {
        Conv attn, mlp;
        Matrix q, k, v, o, gate, up, down;
        // Stacked S8-active copies (mixed QAT path only): qkv [6144x6656]
        // and gate_up [39936x6656] S4. Unused on dense/EXL3/S4-active paths.
        Matrix qkv, gate_up;
        BF *qn, *kn, *ring;
    };
    Layer layers[5];
    Matrix fc;
    // All five layers' K/V S8 codes/scales packed as one [10240x6656]
    // matrix. The per-matrix tile layout concatenates exactly, so one
    // prepare_input and one launch replace ten per commit.
    Matrix commit_kv;
    bool s8_stacked = false;
    float *hidden_norm, *norm;
    BF *pred, *succ, *selector;
#if CE_ENABLE_TELEMETRY
    mutable std::vector<BF> pred_host, succ_host;
    mutable bool codebooks_loaded = false;
    void ensure_codebooks() const {
        if (codebooks_loaded)
            return;
        auto load = [&](const BF *src, std::vector<BF> &dst) {
            // Codebook row count is not stored in Impl; read it from the
            // allocation extent only via a full-device copy would be wrong.
            // The tensors are [vocab,256] BF16 by construction (raw()).
            constexpr size_t rows = 202048;
            dst.resize(rows * 256);
            auto stage = take(ZeBuffer::allocate(ctx, size_t(16) << 20, MemoryKind::HostPinned));
            Commands cmd(*ctx);
            const auto bytes = dst.size() * sizeof(BF);
            for (size_t off = 0; off < bytes; off += stage.size()) {
                const auto n = std::min(stage.size(), bytes - off);
                cmd.copy(static_cast<uint8_t *>(stage.data()),
                         reinterpret_cast<const uint8_t *>(src) + off, n);
                cmd.flush();
                std::memcpy(dst.data() + off / sizeof(BF), stage.data(), n);
            }
        };
        load(pred, pred_host);
        load(succ, succ_host);
        codebooks_loaded = true;
    }
#endif
    struct Context {
        std::array<BF *, 5> rings{};
        uint32_t length = 0;
        std::vector<ZeBuffer> owned;
    };
    std::unordered_map<uint32_t, Context> contexts;
    uint32_t active = 0, next_context = 1;
    uint32_t pos = 0;
    // One ordered stream shares scratch between committed context and proposal.
    // Sized for a paired 32-row backbone (two 16-row slots); the single-slot
    // paths simply use the first 16 rows.
    BF *taps = alloc<BF>(B2 * 5 * H), *res = alloc<BF>(B2 * H), *normalized = alloc<BF>(B2 * H),
       *prepared = alloc<BF>(B2 * H), *converted = alloc<BF>(B2 * H), *query = alloc<BF>(B2 * 4096),
       *attention = alloc<BF>(B2 * 4096), *ff = alloc<BF>(B2 * F), *packed_norm = alloc<BF>(B2 * H);
    float *projected = alloc<float>(B2 * H), *dynamic = alloc<float>(B2 * 1664),
          *q = alloc<float>(B2 * 4096), *k = alloc<float>(B2 * 1024), *v = alloc<float>(B2 * 1024),
          *gate = alloc<float>(B2 * F), *up = alloc<float>(B2 * F), *hp = alloc<float>(B2 * 256),
          *scores = alloc<float>(4 * 15 * 256), *logits = alloc<float>(B2 * 202112),
          *qkv_out = alloc<float>(B2 * 6144), *gate_up_out = alloc<float>(B2 * 39936),
          *commit_kv_out = alloc<float>(B2 * 10240);
    TopToken *top = alloc<TopToken>(B2 * 16), *partial = alloc<TopToken>(B2 * 198 * 16);
    float *attn_partial = alloc<float>(size_t(32) * 16 * 32 * 130);
#if CE_ENABLE_TELEMETRY
    uint32_t head_pitch = 202048;
    uint32_t proj_rows = B, proj_off = 0;
#endif
    int32_t *ids = alloc<int32_t>(B2), *ids_alt = alloc<int32_t>(B2), *plan = alloc<int32_t>(4 * 128);
    uint8_t *indices = alloc<uint8_t>(B2), *indices_b = alloc<uint8_t>(4 * B2),
            *batch_owner = alloc<uint8_t>(B2);
    uint32_t *batch_pos = alloc<uint32_t>(B2);
    // Persistent {0..31} for commit_contiguous: zero per-chunk H2D.
    uint8_t *seq_indices = alloc<uint8_t>(B2);
    bool s1a = false;
    mutable std::optional<ZeBuffer> transfer_stage;
    static constexpr size_t scratch_size = 2 * B2 * 5 * H + B2 * 8;
    void *scratch = alloc<uint8_t>(scratch_size);

    Impl(std::shared_ptr<ZeContext> c, const Manifest &m, bool dense, QuantFormat target_head)
        : ctx(std::move(c)) {
        if (!m.exl3.empty())
            exl = std::make_unique<Exl3LinearBackend>(ctx);
        else if (!dense)
            qat = std::make_unique<QatLinearBackend>(ctx);
        if (const char *env = std::getenv("CE_DFLASH_S1A")) {
            std::string_view v(env);
            if (v == "0") s1a = false;
            else if (v == "1") s1a = true;
        }
        Commands cmd(*ctx);
        std::array<uint8_t, B2> sequential{};
        for (uint32_t i = 0; i < B2; ++i) sequential[i] = uint8_t(i);
        cmd.copy(seq_indices, sequential.data(), B2);
        cmd.flush();
        constexpr size_t limit = 16u << 20;
        auto stage = take(ZeBuffer::allocate(ctx, limit, MemoryKind::HostPinned));
        auto upload = [&](auto *dst, std::span<const uint8_t> src) {
            for (size_t i = 0; i < src.size(); i += limit) {
                auto len = std::min(src.size() - i, limit);
                std::memcpy(stage.data(), src.data() + i, len);
                cmd.copy(reinterpret_cast<uint8_t *>(dst) + i, stage.data(), len);
                cmd.flush();
            }
            return dst;
        };
        auto raw = [&](const std::string &name) {
            auto &t = m.text.at(name);
            auto *dst = alloc<BF>(t.bytes.size() / 2);
            for (size_t i = 0; i < t.bytes.size(); i += limit) {
                auto n = std::min(limit, t.bytes.size() - i);
                m.read_into(t.bytes.subspan(i, n), {static_cast<uint8_t *>(stage.data()), n});
                cmd.copy(dst + i / 2, stage.data(), n);
                cmd.flush();
            }
            return dst;
        };
        auto norm_weight = [&](const std::string &name) {
            auto &t = m.text.at(name + ".weight");
            std::array<float, H> w;
            for (unsigned i = 0; i < H; ++i) {
                BF x;
                std::memcpy(&x, t.bytes.data() + 2 * i, 2);
                w[i] = ref_cpu::from_bf16(x);
            }
            return upload(alloc<float>(H), {reinterpret_cast<const uint8_t *>(w.data()), sizeof(w)});
        };
        enum class Precision { S4, S8 };
        auto matrix = [&](const std::string &name, Precision precision) -> Matrix {
            if (exl)
                return {exl->load(m.exl3.at(name))};
            auto &t = m.text.at(name + ".weight");
            uint32_t n = t.shape[0], k = t.shape[1], g = k / 256;
            if (dense)
                return {{}, n, k, raw(name + ".weight")};
            const bool s4 = precision == Precision::S4;
            auto *codes = alloc<int8_t>(size_t(n) * k / (s4 ? 2 : 1));
            auto *scale = s4 ? nullptr : alloc<float>(n * g);
            auto *half_scale = s4 ? alloc<BF>(n * g) : nullptr;
            auto *corr = s4 ? alloc<BF>(n * g) : nullptr;
            uint32_t chunk = limit / (2 * k) / 16 * 16;
            for (uint32_t first = 0; first < n; first += chunk) {
                uint32_t count = std::min(chunk, n - first);
                m.read_into(t.bytes.subspan(size_t(first) * k * 2, count * k * 2),
                            {static_cast<uint8_t *>(stage.data()), count * k * 2});
                if (s4)
                    gpu.run(cmd.get(), "quantize_drafter_bf16_to_s4", count * g, stage.data(),
                            codes + first * k / 2, half_scale + first * g, corr + first * g, g);
                else
                    gpu.run(cmd.get(), "dflash_pack_s8", count * g, stage.data(), codes + first * k,
                            scale + first * g, g);
                cmd.flush();
            }
            if (!s4)
                return {{}, n, k, nullptr, codes, scale};
            QuantTensor w{.format = QuantFormat::FRAC_Q4_256,
                          .basis = WeightBasis::NK_FracQ4G256,
                          .preferred_domain = ComputeDomain::A8_W4_XMX,
                          .out_features = n,
                          .in_features = k,
                          .stream_ptr = codes};
            w.codec_desc = &desc.emplace_back(FracQ4G256Desc{256, true, corr, half_scale});
            return {w};
        };
        // EXL3's shared head costs an extra ~1.3 ms per proposal on B70.
        // Keep S8 for the committed context and reduce active weight traffic.
        // Dense references and prequantized EXL3 drafts bypass both packers.
        const auto active = target_head == QuantFormat::EXL3 ? Precision::S4 : Precision::S8;
        fc = matrix("fc", Precision::S8);
        hidden_norm = norm_weight("hidden_norm");
        norm = norm_weight("norm");
        pred = raw("candidate_selector.predecessor_codebook");
        succ = raw("candidate_selector.successor_codebook");
        if (exl) {
            auto src = m.text.at("candidate_selector.hidden_projection.weight").bytes;
            std::vector<BF> bf(H * 256);
            for (size_t i = 0; i < bf.size(); ++i) {
                BF x;
                std::memcpy(&x, src.data() + 2 * i, 2);
                bf[i] = ref_cpu::to_bf16(ref_cpu::from_f16(x));
            }
            selector =
                upload(alloc<BF>(bf.size()), {reinterpret_cast<const uint8_t *>(bf.data()), src.size()});
        } else
            selector = raw("candidate_selector.hidden_projection.weight");
        for (unsigned i = 0; i < 5; ++i) {
            auto root = "layers." + std::to_string(i) + ".";
            auto a = root + "self_attn.";
            auto &l = layers[i];
            auto conv = [&](std::string name, std::string norm) {
                return Conv{matrix(root + name + ".kernel_projection", active),
                            raw(root + name + ".base_kernel"), norm_weight(root + norm)};
            };
            l.attn = conv("attention_conv", "input_layernorm");
            l.mlp = conv("mlp_conv", "post_attention_layernorm");
            l.q = matrix(a + "q_proj", active);
            l.k = matrix(a + "k_proj", active);
            l.v = matrix(a + "v_proj", active);
            l.o = matrix(a + "o_proj", active);
            l.qn = raw(a + "q_norm.weight");
            l.kn = raw(a + "k_norm.weight");
            l.gate = matrix(root + "mlp.gate_proj", Precision::S4);
            l.up = matrix(root + "mlp.up_proj", Precision::S4);
            l.down = matrix(root + "mlp.down_proj", Precision::S4);
            l.ring = alloc<BF>(ring_slots * 2048);
            contexts[0].rings[i] = l.ring;
        }
        // Mixed QAT S8-active path only: stack q/k/v, gate/up, and all ten
        // commit K/V matrices into single contiguous tensors. Each packed
        // layout is [tile][group][...], so plain concatenation is exactly
        // the stacked layout and per-column math is unchanged.
        s8_stacked = !exl && !dense && layers[0].q.codes && layers[0].gate.weight.codec_desc &&
                     std::all_of(std::begin(layers), std::end(layers), [](const Layer &l) {
                         return l.q.codes && l.k.codes && l.v.codes && l.gate.weight.codec_desc &&
                                l.up.weight.codec_desc;
                     });
        if (s8_stacked) {
            auto concat_s8 = [&](const std::vector<const Matrix *> &parts) {
                uint32_t n = 0;
                for (auto *part : parts) n += part->n;
                const uint32_t k = parts.front()->k, g = k / 256;
                auto *codes = alloc<int8_t>(size_t(n) * k);
                auto *scales = alloc<float>(size_t(n) * g);
                size_t coff = 0, soff = 0;
                for (auto *part : parts) {
                    cmd.copy(codes + coff, part->codes, size_t(part->n) * k);
                    cmd.copy(scales + soff, part->scales, size_t(part->n) * g * sizeof(float));
                    coff += size_t(part->n) * k;
                    soff += size_t(part->n) * g;
                }
                cmd.flush();
                return Matrix{{}, n, k, nullptr, codes, scales};
            };
            std::vector<const Matrix *> kv;
            for (auto &l : layers) {
                kv.push_back(&l.k);
                kv.push_back(&l.v);
            }
            commit_kv = concat_s8(kv);
            for (auto &l : layers) {
                l.qkv = concat_s8({&l.q, &l.k, &l.v});
                const auto &gw = l.gate.weight;
                const auto &uw = l.up.weight;
                const auto *gd = static_cast<const FracQ4G256Desc *>(gw.codec_desc);
                const auto *ud = static_cast<const FracQ4G256Desc *>(uw.codec_desc);
                const uint32_t n = gw.out_features + uw.out_features, k = gw.in_features, g = k / 256;
                require(uw.out_features == gw.out_features && uw.in_features == k, "gate_up stack");
                auto *codes = alloc<int8_t>(size_t(n) * k / 2);
                auto *corr = alloc<BF>(size_t(n) * g);
                auto *half = alloc<BF>(size_t(n) * g);
                cmd.copy(codes, gw.stream_ptr, size_t(gw.out_features) * k / 2);
                cmd.copy(codes + size_t(gw.out_features) * k / 2, uw.stream_ptr,
                         size_t(uw.out_features) * k / 2);
                cmd.copy(corr, gd->corr_bf16, size_t(gw.out_features) * g * sizeof(BF));
                cmd.copy(corr + size_t(gw.out_features) * g, ud->corr_bf16,
                         size_t(uw.out_features) * g * sizeof(BF));
                cmd.copy(half, gd->weight_scale_f16, size_t(gw.out_features) * g * sizeof(BF));
                cmd.copy(half + size_t(gw.out_features) * g, ud->weight_scale_f16,
                         size_t(uw.out_features) * g * sizeof(BF));
                cmd.flush();
                QuantTensor w{.format = QuantFormat::FRAC_Q4_256,
                              .basis = WeightBasis::NK_FracQ4G256,
                              .preferred_domain = ComputeDomain::A8_W4_XMX,
                              .out_features = n,
                              .in_features = k,
                              .stream_ptr = codes};
                w.codec_desc = &desc.emplace_back(FracQ4G256Desc{256, true, corr, half});
                l.gate_up = Matrix{w};
            }
        }
        if (auto r = m.evict_mmap(); !r)
            throw r.error();
    }
    void linear_s8(List list, const Matrix &matrix, const RotatedAct &a, float *y, uint32_t rows) {
        const char *name = rows <= 8    ? "dflash_linear_s8_1"
                           : rows <= 16 ? "dflash_linear_s8_2"
                                        : "dflash_linear_s8_4";
        gpu.run(list, name, matrix.n / 32, a.data, matrix.codes, a.tok_scale, matrix.scales, y, rows,
                matrix.k / 256);
    }
    void linear(List list, const Matrix &matrix, const BF *x, float *y, uint32_t rows = B) {
        if (matrix.dense) {
            ops.bf16_linear(list, rows, x, matrix.dense, y, matrix.k, matrix.n, matrix.n);
            return;
        }
        CommandQueue queue{list};
        auto &w = matrix.weight;
        if (!exl) {
            auto k = matrix.codes ? matrix.k : w.in_features;
            auto a = QatLinearBackend::bind_input(scratch, scratch_size, rows, k);
            qat->prepare_input(x, rows, {}, a.domain, a, queue);
            if (matrix.codes)
                linear_s8(list, matrix, a, y, rows);
            else
                qat->gemv(a, w, y, queue);
            return;
        }
        auto a =
            Exl3LinearBackend::bind_input(scratch, scratch_size, rows, w.in_features, w.preferred_domain);
        exl->prepare_input(x, rows, w.rot, w.preferred_domain, a, queue);
        exl->gemv(a, w, y, queue);
    }
    void store(List list, Layer &l, const BF *x, uint32_t rows, const DeviceRoundState *rs = nullptr,
               const DeviceRoundResult *rr = nullptr, uint32_t at_pos = UINT32_MAX) {
        linear(list, l.k, x, k, rows);
        linear(list, l.v, x, v, rows);
        if (rs)
            gpu.run(list, "dflash_rope_round", rows * 8, k, v, l.kn, l.ring, rs, rr, 8u);
        else
            gpu.run(list, "dflash_rope", rows * 8, k, v, l.kn, l.ring, at_pos == UINT32_MAX ? pos : at_pos,
                    8u, 0u);
    }
    // Ring pointers travel as typed kernel arguments, never as
    // integer->pointer casts: ocloc casts fault or misdirect on some
    // allocations (verified on BMG-G31), typed args are exact.
    struct PairArgs {
        BF *ring[2];
        uint32_t pos[2];
    };
    PairArgs pair_args(const PairSlots &pair, size_t layer) const {
        PairArgs args{{contexts.at(pair.ctx[0]).rings[layer],
                       pair.slots > 1 ? contexts.at(pair.ctx[1]).rings[layer]
                                      : contexts.at(pair.ctx[0]).rings[layer]},
                      {pair.pos[0], pair.slots > 1 ? pair.pos[1] : pair.pos[0]}};
        return args;
    }
    // rows is 16 (single slot) or 32 (paired slots, slot_rows=16). The
    // captured round (rs) always keeps the legacy per-matrix layout.
    void forward(List list, const DeviceRoundState *rs, uint32_t rows = B,
                 const PairSlots *pair = nullptr) {
        auto prepare = [&](const Conv &conv) {
            ops.rmsnorm_weighted(list, rows, res, conv.norm, normalized, NormSite::FinalNorm);
            linear(list, conv.projection, normalized, dynamic, rows);
            gpu.run(list, "dflash_grouped_conv", rows * H / 16, normalized, dynamic, conv.base,
                    prepared, 0u, 16u);
        };
        auto finish = [&](const Conv &conv) {
            gpu.run(list, "dflash_cast", rows * H / 16, projected, converted);
            gpu.run(list, "dflash_grouped_conv", rows * H / 16, converted, dynamic, conv.base, prepared,
                    1u, 16u);
            ops.add_residual_bf16(list, rows, res, prepared);
        };
        for (size_t li = 0; li < std::size(layers); ++li) {
            auto &l = layers[li];
            prepare(l.attn);
            if (pair) {
                auto pa = pair_args(*pair, li);
                if (s8_stacked) {
                    linear(list, l.qkv, prepared, qkv_out, rows);
                    gpu.run(list, "dflash_rope_pair", rows * 32, qkv_out, qkv_out + 5120, l.qn,
                            query, pa.ring[0], pa.ring[1], pa.pos[0], pa.pos[1], 32u, 6144u);
                    gpu.run(list, "dflash_rope_pair", rows * 8, qkv_out + 4096, qkv_out + 5120, l.kn,
                            static_cast<BF *>(nullptr), pa.ring[0], pa.ring[1], pa.pos[0], pa.pos[1],
                            8u, 6144u);
                } else {
                    linear(list, l.q, prepared, q, rows);
                    linear(list, l.k, prepared, k, rows);
                    linear(list, l.v, prepared, v, rows);
                    gpu.run(list, "dflash_rope_pair", rows * 32, q, v, l.qn, query, pa.ring[0],
                            pa.ring[1], pa.pos[0], pa.pos[1], 32u, 0u);
                    gpu.run(list, "dflash_rope_pair", rows * 8, k, v, l.kn,
                            static_cast<BF *>(nullptr), pa.ring[0], pa.ring[1], pa.pos[0], pa.pos[1],
                            8u, 0u);
                }
                uint32_t slots = pair->slots ? pair->slots : 1u;
                constexpr uint32_t splits = 16;
                gpu.run(list, "dflash_attn_dpas_pair", 8u * splits * slots, query, attn_partial,
                        pa.ring[0], pa.ring[1], pa.pos[0], pa.pos[1], splits);
                gpu.run(list, "dflash_attn_dpas_merge", slots * 16u * 32u, attn_partial, attention,
                        splits, slots * 16u);
            } else if (rs) {
                linear(list, l.q, prepared, q, rows);
                gpu.run(list, "dflash_rope_round", rows * 32, q, v, l.qn, query, rs,
                        static_cast<const DeviceRoundResult *>(nullptr), 32u);
                store(list, l, prepared, rows, rs);
                // Fixed split count keeps the captured round graph-safe across pos changes.
                constexpr uint32_t splits = 16;
                gpu.run(list, "dflash_attn_dpas_round", 8u * splits, query, l.ring, attn_partial, rs,
                        splits);
                gpu.run(list, "dflash_attn_dpas_merge", 16u * 32u, attn_partial, attention, splits, 16u);
            } else if (s8_stacked) {
                linear(list, l.qkv, prepared, qkv_out, rows);
                gpu.run(list, "dflash_rope", rows * 32, qkv_out, qkv_out + 5120, l.qn, query, pos,
                        32u, 6144u);
                gpu.run(list, "dflash_rope", rows * 8, qkv_out + 4096, qkv_out + 5120, l.kn, l.ring,
                        pos, 8u, 6144u);
                attend_dpas_plain(list, l.ring);
            } else {
                linear(list, l.q, prepared, q, rows);
                gpu.run(list, "dflash_rope", rows * 32, q, v, l.qn, query, pos, 32u, 0u);
                store(list, l, prepared, rows);
                attend_dpas_plain(list, l.ring);
            }
            linear(list, l.o, attention, projected, rows);
            finish(l.attn);
            prepare(l.mlp);
            if (!rs && s8_stacked) {
                linear(list, l.gate_up, prepared, gate_up_out, rows);
                ops.swiglu_bf16(list, rows, gate_up_out, gate_up_out + F, ff, 2 * F);
            } else {
                linear(list, l.gate, prepared, gate, rows);
                linear(list, l.up, prepared, up, rows);
                ops.swiglu_bf16(list, rows, gate, up, ff);
            }
            linear(list, l.down, ff, projected, rows);
            finish(l.mlp);
        }
        ops.rmsnorm_weighted(list, rows, res, norm, normalized, NormSite::FinalNorm);
    }
    void attend_dpas_plain(List list, const BF *ring) {
        constexpr uint32_t splits = 16;
        gpu.run(list, "dflash_attn_dpas_splitkv", 8u * splits, query, ring, attn_partial, pos, splits);
        gpu.run(list, "dflash_attn_dpas_merge", 16u * 32u, attn_partial, attention, splits, 16u);
    }
    // Certified N1 top-16: exact same `top` output as dflash_topk16.
    void topk16(List list, const float *src, uint32_t rows, uint32_t pitch) {
        gpu.run(list, "dflash_topk16_cert_s1", rows * 198, src, partial, pitch);
        gpu.run(list, "dflash_topk16_cert_merge1", rows, partial, top);
        gpu.run(list, "dflash_topk16_cert_repair", rows * 3, src, partial, pitch);
        gpu.run(list, "dflash_topk16_cert_merge2", rows, partial, top);
    }
    // proj_rows/proj_off project only reachable rows (row 0 is never read
    // by the tree builder); the captured round passes the legacy defaults.
    void propose_rows(List list, const Target &target, const DeviceRoundState *rs = nullptr,
                      uint32_t rows = B, const PairSlots *pair = nullptr, uint32_t proj_rows = 0,
                      uint32_t proj_off = 0) {
        target.embed(list, rows, rs ? rs->draft_ids : ids, res);
        forward(list, rs, rows, pair);
        const uint32_t pr = proj_rows ? proj_rows : rows;
        target.head(list, pr, normalized + size_t(proj_off) * H, logits);
#if CE_ENABLE_TELEMETRY
        head_pitch = target.pitch;
        this->proj_rows = pr;
        this->proj_off = proj_off;
#endif
        topk16(list, logits, pr, target.pitch);
        ops.bf16_linear(list, pr, normalized + size_t(proj_off) * H, selector, hp, H, 256, 256);
    }
    void commit_rows(List list, const Taps &t, uint32_t n, const DeviceRoundState *rs = nullptr,
                     const DeviceRoundResult *rr = nullptr, uint32_t at_pos = UINT32_MAX,
                     const uint8_t *idx = nullptr) {
        if (rr)
            gpu.run(list, "dflash_concat_taps_round", n * H / 16, t[0], t[1], t[2], t[3], t[4], rr, taps);
        else
            gpu.run(list, "dflash_concat_taps_bf16", n * H / 16, t[0], t[1], t[2], t[3], t[4],
                    idx ? idx : indices, taps);
        linear(list, fc, taps, projected, n);
        gpu.run(list, "dflash_cast", n * H / 16, projected, converted);
        ops.rmsnorm_weighted(list, n, converted, hidden_norm, normalized, NormSite::FinalNorm);
        if (s8_stacked) {
            // One prepare_input and one [10240x6656] launch for all layers.
            auto a = QatLinearBackend::bind_input(scratch, scratch_size, n, H);
            CommandQueue queue{list};
            qat->prepare_input(normalized, n, {}, a.domain, a, queue);
                linear_s8(list, commit_kv, a, commit_kv_out, n);
                if (rr)
                gpu.run(list, "dflash_rope_commit_all5_round", n * 40, commit_kv_out, layers[0].kn,
                        layers[1].kn, layers[2].kn, layers[3].kn, layers[4].kn, layers[0].ring,
                        layers[1].ring, layers[2].ring, layers[3].ring, layers[4].ring, rs, rr);
            else
                gpu.run(list, "dflash_rope_commit_all5", n * 40, commit_kv_out, layers[0].kn,
                        layers[1].kn, layers[2].kn, layers[3].kn, layers[4].kn, layers[0].ring,
                        layers[1].ring, layers[2].ring, layers[3].ring, layers[4].ring,
                        at_pos == UINT32_MAX ? pos : at_pos);
            return;
        }
        for (auto &l : layers)
            store(list, l, normalized, n, rs, rr, at_pos);
    }
};
DFlash2Drafter::DFlash2Drafter(std::shared_ptr<ZeContext> ctx, const std::filesystem::path &path,
                               bool dense, QuantFormat target_head) {
    auto m = take(Manifest::open(path));
    const auto cfg = json::read(path / "config.json");
    require(ctx && m.format == CheckpointFormat::DFlash2 && m.qat.empty() &&
                (!dense || m.exl3.empty()) && !cfg.at("is_causal").as<bool>() &&
                cfg.at("sliding_window").u64() == 2048 && cfg.at("use_sliding_window").as<bool>() &&
                cfg.at("rope_parameters").at("rope_theta").number() == 500000 &&
                cfg.at("rms_norm_eps").number() == 1e-5 && cfg.at("hidden_act").str() == "silu",
            "unsupported DFlash2 model");
    if (auto gemma = cfg.find("use_gemma_norm"))
        require(!gemma->as<bool>(), "unsupported centered draft norms");
    for (auto config : {&cfg, &cfg.at("dflash_config")}) {
        if (auto scale = config->find("output_multiplier"))
            require(scale->number() == 1, "unsupported draft output multiplier");
        if (auto cap = config->find("final_logit_softcapping"))
            require(std::holds_alternative<std::nullptr_t>(cap->data) || cap->number() == 0,
                    "unsupported draft softcap");
    }
    if (auto artifact = cfg.find("specforge_artifact"))
        require(artifact->at("version").u64() == 1, "unsupported SpecForge version");
    checkpoint_id = m.identity() + (dense ? "bf16" : m.exl3.empty() ? "mixed-s4-s8" : "exl3");
    impl = std::make_unique<Impl>(std::move(ctx), m, dense, target_head);
}
DFlash2Drafter::~DFlash2Drafter() = default;
uint32_t DFlash2Drafter::length() const {
    return impl->pos;
}
uint32_t DFlash2Drafter::create_context() {
    Impl::Context context;
    for (auto &ring : context.rings) {
        auto &buffer = context.owned.emplace_back(
            take(ZeBuffer::allocate(impl->ctx, ring_slots * 2048 * sizeof(BF))));
        ring = static_cast<BF *>(buffer.data());
    }
    auto id = impl->next_context++;
    impl->contexts.emplace(id, std::move(context));
    return id;
}
void DFlash2Drafter::bind_context(uint32_t id) {
    auto &p = *impl;
    if (id == p.active) return;
    auto &context = p.contexts.at(id);
    p.contexts.at(p.active).length = p.pos;
    p.active = id;
    p.pos = context.length;
    for (size_t i = 0; i < context.rings.size(); ++i)
        p.layers[i].ring = context.rings[i];
}
void DFlash2Drafter::destroy_context(uint32_t id) {
    require(id && impl->contexts.contains(id), "invalid draft context");
    if (id == impl->active) bind_context(0);
    impl->contexts.erase(id);
}
void DFlash2Drafter::reset() {
    impl->pos = 0;
}
namespace {
// Device layout is [physical slot][K,V][8 heads][128 BF16].
constexpr size_t draft_half_bytes = 8 * 128 * sizeof(BF);
constexpr size_t draft_plane_bytes(uint32_t length) {
    return std::min(length, DFlash2Drafter::ring_slots) * draft_half_bytes;
}
static_assert(2 * draft_plane_bytes(DFlash2Drafter::ring_slots) <= (16u << 20));
} // namespace

DraftContextSnapshot DFlash2Drafter::export_context() const {
    DraftContextSnapshot snap;
    snap.length = impl->pos;
    const auto bytes = draft_plane_bytes(snap.length);
    if (!bytes)
        return snap;
    auto &stage = impl->transfer_buffer(2 * bytes);
    auto *ptr = static_cast<uint8_t *>(stage.data());
    Commands cmd(*impl->ctx);
    for (size_t i = 0; i < snap.k_rings.size(); ++i) {
        snap.k_rings[i].resize(bytes);
        snap.v_rings[i].resize(bytes);
        cmd.copy(ptr, impl->layers[i].ring, 2 * bytes);
        cmd.flush();
        for (size_t j = 0; j < bytes; j += draft_half_bytes) {
            std::memcpy(snap.k_rings[i].data() + j, ptr + 2 * j, draft_half_bytes);
            std::memcpy(snap.v_rings[i].data() + j, ptr + 2 * j + draft_half_bytes, draft_half_bytes);
        }
    }
    return snap;
}

void DFlash2Drafter::import_context(const DraftContextSnapshot &snap) {
    import_context_view(snap.length, snap.k_rings, snap.v_rings);
}

void DFlash2Drafter::import_context_view(uint32_t length,
                                         std::span<const std::vector<uint8_t>, 5> k_rings,
                                         std::span<const std::vector<uint8_t>, 5> v_rings) {
    require(length <= (1u << 20), "invalid draft context length");
    const auto bytes = draft_plane_bytes(length);
    for (size_t i = 0; i < k_rings.size(); ++i)
        require(k_rings[i].size() == bytes && v_rings[i].size() == bytes,
                "invalid draft context ring size");
    if (!bytes)
        return reset();
    auto &stage = impl->transfer_buffer(2 * bytes);
    auto *ptr = static_cast<uint8_t *>(stage.data());
    Commands cmd(*impl->ctx);
    reset();
    for (size_t i = 0; i < k_rings.size(); ++i) {
        for (size_t j = 0; j < bytes; j += draft_half_bytes) {
            std::memcpy(ptr + 2 * j, k_rings[i].data() + j, draft_half_bytes);
            std::memcpy(ptr + 2 * j + draft_half_bytes, v_rings[i].data() + j, draft_half_bytes);
        }
        cmd.copy(impl->layers[i].ring, ptr, 2 * bytes);
        cmd.flush();
    }
    impl->pos = length;
}

const uint16_t *DFlash2Drafter::hidden() const {
    return impl->normalized;
}
void DFlash2Drafter::set_s1a_rescue(bool enabled) { impl->s1a = enabled; }
bool DFlash2Drafter::s1a_rescue() const { return impl->s1a; }
void DFlash2Drafter::record_propose(List list, const Target &target, const DeviceRoundState *rs) {
    auto &p = *impl;
    p.propose_rows(list, target, rs);
    if (p.s1a) {
        D1Job job{};
        job.top_row[0] = 1;
        p.gpu.run(list, "dflash_d1_cond_s1_round", 198, p.logits, p.hp, p.pred, p.succ, rs,
                  target.pitch, p.partial);
        p.gpu.run(list, "dflash_d1_cond_merge", 1, p.partial, p.top, job);
    }
    p.gpu.run(list, "dflash_bigram_score_round", 15 * 256, p.top, 16u, rs, p.hp, p.pred, p.succ,
              p.scores);
    p.gpu.run(list, "dflash_build_wide_tree_round", 1, p.top, 16u, p.scores, rs, p.plan);
}
void DFlash2Drafter::record_commit(List list, const Taps &t, const DeviceRoundState *rs,
                                   const DeviceRoundResult *rr) {
    impl->commit_rows(list, t, B, rs, rr);
}
const int32_t *DFlash2Drafter::device_plan() const {
    return impl->plan;
}
void DFlash2Drafter::advance_length(uint32_t keep) {
    require(keep && keep <= B && impl->pos + keep <= (1u << 20), "invalid draft round");
    impl->pos += keep;
}
void DFlash2Drafter::commit(const Taps &t, uint32_t rows, std::span<const uint8_t> path) {
    auto &p = *impl;
    auto count = path.empty() ? rows : path.size();
    require(rows && rows <= 32 && count <= rows &&
                std::all_of(t.begin(), t.end(), [](auto x) { return x != nullptr; }) &&
                count + p.pos <= (1u << 20),
            "invalid draft commit");
    std::array<uint8_t, 32> map;
    for (size_t i = 0; i < count; ++i) {
        map[i] = path.empty() ? uint8_t(i) : path[i];
        require(map[i] < rows && (!i || map[i] > map[i - 1]), "invalid draft path");
    }
    Commands cmd(*p.ctx);
    for (uint32_t i = 0; i < count; i += B) {
        uint32_t n = std::min<uint32_t>(B, count - i);
        cmd.copy(p.indices, map.data() + i, n);
        p.commit_rows(cmd.get(), t, n);
        cmd.flush();
        p.pos += n;
    }
}
void DFlash2Drafter::commit_contiguous(const Taps &t, uint32_t rows) {
    auto &p = *impl;
    require(rows >= 1 && rows <= 1024 && p.pos + rows <= (1u << 20) &&
                std::all_of(t.begin(), t.end(), [](auto x) { return x != nullptr; }),
            "invalid contiguous draft commit");
    Commands cmd(*p.ctx);
    for (uint32_t offset = 0; offset < rows; offset += B) {
        uint32_t n = std::min<uint32_t>(B, rows - offset);
        Taps shifted;
        for (size_t j = 0; j < shifted.size(); ++j)
            shifted[j] = t[j] + size_t(offset) * H;
        p.commit_rows(cmd.get(), shifted, n, nullptr, nullptr, p.pos + offset, p.seq_indices);
    }
    cmd.flush();
    p.pos += rows;
}
void DFlash2Drafter::skip_dead_commit(uint32_t rows) {
    require(rows && impl->pos + rows <= (1u << 20), "invalid dead draft commit skip");
    impl->pos += rows;
}
uint32_t DFlash2Drafter::active_context() const {
    return impl->active;
}
WideTreePlan DFlash2Drafter::propose(int32_t anchor, const Target &target, const DraftOptions &o) {
    auto &p = *impl;
    require(anchor >= 0 && anchor < int(V) && target.pitch >= V && target.pitch <= 202112 &&
                target.head && target.embed && o.width <= 31 && o.width % 8 == 7 &&
                std::isfinite(o.tree_temp) && o.tree_temp > 0 && std::isfinite(o.ze_beta) &&
                o.ze_beta >= 0 &&
                (o.scoring == TreeScoringMode::BestFirstTemp ||
                 o.scoring == TreeScoringMode::ZeroEntropyGumbel) &&
                p.pos + B <= (1u << 20),
            "invalid draft proposal");
    Commands cmd(*p.ctx);
    std::array<int32_t, B> ids;
    ids.fill(mask_token);
    ids[0] = anchor;
    cmd.copy(p.ids, ids.data(), sizeof(ids));
    // Reachable rows are 1..min(width,15); row 0's projection is never
    // read by the bigram scorer or tree builder, so skip it exactly.
    const uint32_t max_depth = std::min<uint32_t>(o.width, 15);
    p.propose_rows(cmd.get(), target, nullptr, B, nullptr, max_depth, 1);
    if (p.s1a) {
        D1Job job{};
        job.anchor[0] = anchor;
        p.gpu.run(cmd.get(), "dflash_d1_cond_s1", 198, p.logits, p.hp, p.pred, p.succ, job,
                  target.pitch, p.partial);
        p.gpu.run(cmd.get(), "dflash_d1_cond_merge", 1, p.partial, p.top, job);
    }
    p.gpu.run(cmd.get(), "dflash_bigram_score", max_depth * 256, p.top, 16u, anchor, p.hp, p.pred,
              p.succ, p.scores, 0u, 0u);
    p.gpu.run(cmd.get(), "dflash_build_wide_tree", 1, p.top, 16u, p.scores, anchor, o.width,
              uint32_t(o.scoring), o.tree_temp, o.ze_beta, o.key.seed, o.key.request_id, uint64_t(p.pos),
              p.plan, 0u);
    int32_t result[128];
    cmd.copy(result, p.plan, sizeof(result));
    cmd.flush();
    WideTreePlan tree{};
    tree.m = o.width + 1;
    tree.scoring_mode = o.scoring;
    tree.tree_temp = o.tree_temp;
    tree.ze_beta = o.ze_beta;
    for (uint32_t i = 0; i < tree.m; ++i) {
        tree.parent[i] = result[i];
        tree.tokens[i] = result[32 + i];
        tree.depth[i] = result[64 + i];
        tree.anc_mask[i] = result[96 + i];
    }
    if (auto r = tree.validate(); !r)
        throw r.error();
    return tree;
}
uint32_t DFlash2Drafter::context_length(uint32_t id) const {
    auto &p = *impl;
    require(p.contexts.contains(id), "invalid draft context");
    return id == p.active ? p.pos : p.contexts.at(id).length;
}
namespace {
bool draft_options_valid(const DraftOptions &o) {
    return o.width <= 31 && o.width % 8 == 7 && std::isfinite(o.tree_temp) && o.tree_temp > 0 &&
           std::isfinite(o.ze_beta) && o.ze_beta >= 0 &&
           (o.scoring == TreeScoringMode::BestFirstTemp ||
            o.scoring == TreeScoringMode::ZeroEntropyGumbel);
}
WideTreePlan plan_from(const int32_t *result, const DraftOptions &o) {
    WideTreePlan tree{};
    tree.m = o.width + 1;
    tree.scoring_mode = o.scoring;
    tree.tree_temp = o.tree_temp;
    tree.ze_beta = o.ze_beta;
    for (uint32_t i = 0; i < tree.m; ++i) {
        tree.parent[i] = result[i];
        tree.tokens[i] = result[32 + i];
        tree.depth[i] = result[64 + i];
        tree.anc_mask[i] = result[96 + i];
    }
    return tree;
}
} // namespace
std::vector<WideTreePlan> DFlash2Drafter::propose_batch(std::span<const BatchProposalReq> reqs,
                                                        const Target &target) {
    auto &p = *impl;
    require(reqs.size() >= 1 && reqs.size() <= 4 && target.pitch >= V &&
                target.pitch <= 202112 && target.head && target.embed,
            "invalid batch draft proposal");
    struct Slot {
        const BatchProposalReq *req;
        uint32_t pos, max_depth, row_off;
    };
    std::vector<Slot> slots;
    uint32_t total = 0;
    for (size_t r = 0; r < reqs.size(); ++r) {
        const auto &req = reqs[r];
        for (size_t j = 0; j < r; ++j)
            require(reqs[j].context_id != req.context_id, "duplicate batch draft context");
        require(req.anchor >= 0 && req.anchor < int(V) && draft_options_valid(req.options) &&
                    p.contexts.contains(req.context_id),
                "invalid batch draft proposal");
        uint32_t pos = context_length(req.context_id);
        require(pos + B <= (1u << 20), "invalid batch draft proposal");
        uint32_t max_depth = std::min<uint32_t>(req.options.width, 15);
        slots.push_back({&req, pos, max_depth, total});
        total += max_depth;
    }
    require(total <= B2, "batch reachable rows exceed paired backbone");
    Commands cmd(*p.ctx);
    // Host staging must outlive the deferred flush: hoisted out of the loop.
    std::array<int32_t, B2> ids;
    // Paired backbones in chunks of two slots, one flush for the whole call.
    for (size_t base = 0; base < slots.size(); base += 2) {
        uint32_t count = uint32_t(std::min<size_t>(2, slots.size() - base));
        PairSlots pair{};
        pair.slots = count;
        ids.fill(int32_t(mask_token));
        for (uint32_t s = 0; s < count; ++s) {
            pair.ctx[s] = slots[base + s].req->context_id;
            pair.pos[s] = slots[base + s].pos;
            ids[s * B] = slots[base + s].req->anchor;
        }
        int32_t *chunk_ids = base == 0 ? p.ids : p.ids_alt;
        cmd.copy(chunk_ids, ids.data(), count * B * sizeof(int32_t));
        cmd.barrier();
        target.embed(cmd.get(), count * B, chunk_ids, p.res);
        p.forward(cmd.get(), nullptr, count * B, &pair);
        for (uint32_t s = 0; s < count; ++s) {
            auto &slot = slots[base + s];
            p.gpu.run(cmd.get(), "dflash_copy_bf16", slot.max_depth * H / 16,
                      p.normalized + size_t(s * B + 1) * H, p.packed_norm + size_t(slot.row_off) * H);
        }
        // Long single lists reorder deferred work on this driver (chunk
        // N+1 perturbs chunk N despite IN_ORDER): sync between chunks.
        if (base + count < slots.size())
            cmd.flush();
    }
    // One packed head/topk/selector pass over ALL reachable rows.
    target.head(cmd.get(), total, p.packed_norm, p.logits);
    p.topk16(cmd.get(), p.logits, total, target.pitch);
    p.ops.bf16_linear(cmd.get(), total, p.packed_norm, p.selector, p.hp, H, 256, 256);
    if (p.s1a) {
        D1Job job{};
        for (size_t s = 0; s < slots.size(); ++s) {
            job.logit_row[s] = slots[s].row_off;
            job.hp_row[s] = slots[s].row_off;
            job.top_row[s] = slots[s].row_off;
            job.anchor[s] = slots[s].req->anchor;
        }
        const uint32_t ns = uint32_t(slots.size());
        p.gpu.run(cmd.get(), "dflash_d1_cond_s1", ns * 198, p.logits, p.hp, p.pred, p.succ, job,
                  target.pitch, p.partial);
        p.gpu.run(cmd.get(), "dflash_d1_cond_merge", ns, p.partial, p.top, job);
    }
    for (size_t s = 0; s < slots.size(); ++s) {
        auto &slot = slots[s];
        const auto &o = slot.req->options;
        p.gpu.run(cmd.get(), "dflash_bigram_score", slot.max_depth * 256,
                  p.top + size_t(slot.row_off) * 16, 16u, slot.req->anchor, p.hp, p.pred, p.succ,
                  p.scores + s * 15 * 256, 0u, slot.row_off * 256);
        p.gpu.run(cmd.get(), "dflash_build_wide_tree", 1, p.top + size_t(slot.row_off) * 16, 16u,
                  p.scores + s * 15 * 256, slot.req->anchor, o.width, uint32_t(o.scoring),
                  o.tree_temp, o.ze_beta, o.key.seed, o.key.request_id, uint64_t(slot.pos),
                  p.plan + s * 128, 0u);
    }
    std::vector<int32_t> result(slots.size() * 128);
    cmd.copy(result.data(), p.plan, result.size() * sizeof(int32_t));
    cmd.flush();
    std::vector<WideTreePlan> trees;
    for (size_t s = 0; s < slots.size(); ++s) {
        auto tree = plan_from(result.data() + s * 128, slots[s].req->options);
        if (auto r = tree.validate(); !r)
            throw r.error();
        trees.push_back(tree);
    }
    return trees;
}
void DFlash2Drafter::commit_batch(std::span<const BatchCommitReq> reqs) {
    auto &p = *impl;
    require(reqs.size() >= 1 && reqs.size() <= 4, "invalid batch draft commit");
    struct Slot {
        const BatchCommitReq *req;
        uint32_t count, row_off, pos;
    };
    std::vector<Slot> slots;
    uint32_t total = 0;
    for (size_t r = 0; r < reqs.size(); ++r) {
        const auto &req = reqs[r];
        for (size_t j = 0; j < r; ++j)
            require(reqs[j].context_id != req.context_id, "duplicate batch draft context");
        uint32_t count = req.path.empty() ? req.rows : uint32_t(req.path.size());
        require(req.rows && req.rows <= B2 && count && count <= req.rows &&
                    std::all_of(req.taps.begin(), req.taps.end(), [](auto x) { return x != nullptr; }) &&
                    p.contexts.contains(req.context_id),
                "invalid batch draft commit");
        uint8_t prev = 0;
        for (size_t i = 0; i < count; ++i) {
            uint8_t idx = req.path.empty() ? uint8_t(i) : req.path[i];
            require(idx < req.rows && (!i || idx > prev), "invalid batch draft commit");
            prev = idx;
        }
        uint32_t pos = context_length(req.context_id);
        require(count + pos <= (1u << 20), "invalid batch draft commit");
        slots.push_back({&req, count, total, pos});
        total += count;
    }
    require(total <= B2, "batch commit rows exceed paired backbone");
    auto advance = [&] {
        for (auto &slot : slots) {
            if (slot.req->context_id == p.active)
                p.pos += slot.count;
            else
                p.contexts.at(slot.req->context_id).length += slot.count;
        }
    };
    Commands cmd(*p.ctx);
    if (!p.s8_stacked) {
        for (auto &slot : slots) {
            bind_context(slot.req->context_id);
            commit(slot.req->taps, slot.req->rows, slot.req->path);
        }
        return;
    }
    std::array<uint8_t, B2> owners{};
    std::array<uint32_t, B2> poss{};
    std::array<BF *, 4 * 5> rings{};
    std::array<uint8_t, B2> map{};
    for (size_t s = 0; s < slots.size(); ++s) {
        auto &slot = slots[s];
        for (uint32_t i = 0; i < slot.count; ++i) {
            map[i] = slot.req->path.empty() ? uint8_t(i) : slot.req->path[i];
            owners[slot.row_off + i] = uint8_t(s);
            poss[slot.row_off + i] = slot.pos + i;
        }
        for (uint32_t li = 0; li < 5; ++li)
            rings[s * 5 + li] = p.contexts.at(slot.req->context_id).rings[li];
        uint8_t *slot_indices = p.indices_b + s * B2;
        cmd.copy(slot_indices, map.data(), slot.count);
        cmd.flush();
        auto *dst = p.taps + size_t(slot.row_off) * 5 * H;
        p.gpu.run(cmd.get(), "dflash_concat_taps_bf16", slot.count * H / 16, slot.req->taps[0],
                  slot.req->taps[1], slot.req->taps[2], slot.req->taps[3], slot.req->taps[4],
                  slot_indices, dst);
    }
    cmd.flush();
    cmd.copy(p.batch_owner, owners.data(), total);
    cmd.copy(p.batch_pos, poss.data(), total * sizeof(uint32_t));
    cmd.flush();
    p.linear(cmd.get(), p.fc, p.taps, p.projected, total);
    p.gpu.run(cmd.get(), "dflash_cast", total * H / 16, p.projected, p.converted);
    p.ops.rmsnorm_weighted(cmd.get(), total, p.converted, p.hidden_norm, p.normalized,
                           NormSite::FinalNorm);
    auto a = QatLinearBackend::bind_input(p.scratch, Impl::scratch_size, total, H);
    CommandQueue queue{cmd.get()};
    p.qat->prepare_input(p.normalized, total, {}, a.domain, a, queue);
    p.linear_s8(cmd.get(), p.commit_kv, a, p.commit_kv_out, total);
    {
        BF *rr[20];
        for (int i = 0; i < 20; ++i)
            rr[i] = rings[std::min<size_t>(i / 5, slots.size() - 1) * 5 + i % 5];
        p.gpu.run(cmd.get(), "dflash_rope_commit_batch", total * 40, p.commit_kv_out, p.layers[0].kn,
                  p.layers[1].kn, p.layers[2].kn, p.layers[3].kn, p.layers[4].kn, rr[0], rr[1], rr[2],
                  rr[3], rr[4], rr[5], rr[6], rr[7], rr[8], rr[9], rr[10], rr[11], rr[12], rr[13],
                  rr[14], rr[15], rr[16], rr[17], rr[18], rr[19], p.batch_owner, p.batch_pos);
    }
    cmd.flush();
    advance();
}
#if CE_ENABLE_TELEMETRY
DraftDebugSnapshot DFlash2Drafter::debug_last_proposal() const {
    auto &p = *impl;
    DraftDebugSnapshot snap;
    snap.proj_rows = p.proj_rows ? p.proj_rows : B;
    snap.proj_off = p.proj_off;
    snap.top.resize(size_t(snap.proj_rows) * 16);
    snap.partial.resize(size_t(snap.proj_rows) * 198 * 16);
    snap.scores.resize(size_t(snap.proj_rows) * 256);
    snap.hp.resize(size_t(snap.proj_rows) * 256);
    // Telemetry-only rebuild of legacy 16-per-tile Stage 1 for ONLY the projected
    // packed rows into a temporary buffer: production allocations and dispatches
    // stay identical in release and diagnostic.
    Commands cmd(*p.ctx);
    ZeBuffer dbg_partial = take(ZeBuffer::allocate(p.ctx, snap.partial.size() * sizeof(TopToken)));
    auto *dbg_ptr = static_cast<TopToken *>(dbg_partial.data());
    p.gpu.run(cmd.get(), "dflash_topk16", snap.proj_rows * 198, p.logits, dbg_ptr, p.top, p.head_pitch, 0u);
    cmd.flush();
    cmd.copy(snap.top.data(), p.top, snap.top.size() * sizeof(TopToken));
    cmd.copy(snap.partial.data(), dbg_ptr, snap.partial.size() * sizeof(TopToken));
    cmd.copy(snap.scores.data(), p.scores, snap.scores.size() * sizeof(float));
    cmd.copy(snap.hp.data(), p.hp, snap.hp.size() * sizeof(float));
    cmd.flush();
    return snap;
}
void DFlash2Drafter::debug_score_candidates(int32_t pred_id, uint32_t depth,
                                            std::span<const TopToken> cands,
                                            std::span<float> out_scores) const {
    auto &p = *impl;
    require(p.proj_rows > 0 && depth >= p.proj_off && depth >= 1 && depth <= 15 &&
                (depth - p.proj_off) < p.proj_rows && cands.size() == out_scores.size() &&
                pred_id >= 0 && pred_id < int(V),
            "invalid debug scoring inputs");
    p.ensure_codebooks();
    const uint32_t packed_row = depth - p.proj_off;
    // hp lives on device; pull just this packed depth row (256 floats) host-side.
    std::array<float, 256> hp_row;
    {
        Commands cmd(*p.ctx);
        cmd.copy(hp_row.data(), p.hp + size_t(packed_row) * 256, sizeof(hp_row));
        cmd.flush();
    }
    const BF *pred_row = p.pred_host.data() + size_t(pred_id) * 256;
    for (size_t i = 0; i < cands.size(); ++i) {
        const int32_t cid = cands[i].token_id;
        require(cid >= 0 && cid < int(V), "invalid debug candidate id");
        const BF *succ_row = p.succ_host.data() + size_t(cid) * 256;
        // Match dflash_bigram_score_impl: 16 lane partial sums over j = l + 16k,
        // then Xe2 SIMD16 sub_group_reduce_add pairwise tree, then add raw value.
        std::array<float, 16> lane_sum{};
        for (unsigned l = 0; l < 16; ++l)
            for (unsigned j = l; j < 256; j += 16)
                lane_sum[l] += ref_cpu::from_bf16(pred_row[j]) * hp_row[j] *
                               ref_cpu::from_bf16(succ_row[j]);
        for (unsigned stride = 8; stride >= 1; stride /= 2)
            for (unsigned k = 0; k < stride; ++k)
                lane_sum[k] += lane_sum[k + stride];
        out_scores[i] = cands[i].value + lane_sum[0];
    }
}
#endif
} // namespace ce
