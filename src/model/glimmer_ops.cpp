#include "bf16_ref.hpp"
#include "model/glimmer_ops.hpp"
#include "glimmer_seams.hpp"
#include "lm_head.hpp"

#include <stdexcept>

namespace ce {
namespace {
using namespace ze;
constexpr MuseGlimmerConfig cfg{};
constexpr auto H = cfg.hidden_size, A = cfg.q_dim(), F = cfg.intermediate_size, V = cfg.vocab_size;
constexpr uint32_t hidden_wg = H / 256 * 16; // One SIMD16 subgroup per QAT group.
constexpr auto tiles = (V + logits_per_tile - 1) / logits_per_tile;
static_assert(tiles <= 256 && V % top_count == 0 && logits_per_tile == 1024 && top_count == 64);

void require(bool ok) {
    if (!ok)
        throw std::invalid_argument("invalid Glimmer launch");
}
void check(ze_result_t rc, const char *op) {
    if (rc)
        throw ze_error(op, rc);
}
template <class Hnd> using Handle = std::unique_ptr<std::remove_pointer_t<Hnd>, ze_result_t (*)(Hnd)>;
Handle<ze_module_handle_t> load(const ZeContext &ctx, const xpu::OclocBinary &bin) {
    ze_module_desc_t desc{ZE_STRUCTURE_TYPE_MODULE_DESC,
                          nullptr,
                          ZE_MODULE_FORMAT_NATIVE,
                          bin.size,
                          bin.data,
                          nullptr,
                          nullptr};
    ze_module_handle_t mod{};
    check(ctx.api().zeModuleCreate(ctx.handle(), ctx.device().handle, &desc, &mod, nullptr),
          "Glimmer module");
    return {mod, ctx.api().zeModuleDestroy};
}
struct Kernel {
    const ZeLoader &api;
    Handle<ze_kernel_handle_t> h;
    Kernel(const ZeLoader &a, const Handle<ze_module_handle_t> &mod, const char *name, uint32_t width = 256)
        : api(a), h(nullptr, a.zeKernelDestroy) {
        ze_kernel_desc_t d{ZE_STRUCTURE_TYPE_KERNEL_DESC, nullptr, 0, name};
        ze_kernel_handle_t raw{};
        check(api.zeKernelCreate(mod.get(), &d, &raw), name);
        h.reset(raw);
        check(api.zeKernelSetGroupSize(raw, width, 1, 1), name);
    }
    template <class... Args>
    void operator()(ze_command_list_handle_t list, uint64_t groups, const Args &...args) const {
        launch(list, groups, 1, args...);
    }
    template <class... Args>
    void launch(ze_command_list_handle_t list, uint64_t groups, uint32_t rows, const Args &...args) const {
        require(list && rows && groups && groups <= UINT32_MAX);
        uint32_t i = 0;
        (check(api.zeKernelSetArgumentValue(h.get(), i++, sizeof(args), &args), "Glimmer argument"), ...);
        ze_group_count_t grid{uint32_t(groups), rows, 1};
        check(api.zeCommandListAppendLaunchKernel(list, h.get(), &grid, nullptr, 0, nullptr),
              "Glimmer launch");
    }
};
void activation(const RotatedAct &a, uint32_t k, ComputeDomain d) {
    require(a.M && a.M <= 2048 && a.K == k && a.domain == d && a.data && a.tok_scale);
    if (d == ComputeDomain::A8_W4_XMX)
        require(a.act_group_size == 256 && a.group_rowsum_bf16);
    else
        require(a.tok_sum_a);
}
constexpr auto qat = ComputeDomain::A8_W4_XMX, exl = ComputeDomain::A8_W8_XMX;
} // namespace

struct GlimmerOps::Impl {
    std::shared_ptr<ZeContext> ctx;
    const ZeLoader &api = ctx->api();
    Handle<ze_module_handle_t> s = load(*ctx, xpu::glimmer_seams), h = load(*ctx, xpu::lm_head);
    Kernel embed{api, s, "embed_gather_bf16"}, embed_q{api, s, "embed_gather_qat_g256"};
    Kernel norm{api, s, "rmsnorm_scaleless"}, weighted{api, s, "rmsnorm_weighted", hidden_wg};
    Kernel weighted_q{api, s, "rmsnorm_weighted_qat", hidden_wg};
    Kernel add{api, s, "add_residual_bf16"}, post{api, s, "post_norm_res_pre_norm", hidden_wg};
    Kernel post_q{api, s, "post_norm_res_pre_norm_qat", hidden_wg};
    Kernel gate{api, s, "attn_gate_apply"}, gate_q{api, s, "attn_gate_qat_prequant", 16};
    Kernel swiglu{api, s, "swiglu_bf16", 64}, swiglu_q{api, s, "swiglu_qat_prequant", 32};
    Kernel gate_pre{api, s, "attn_gate_qat_prequant_prefill", 128},
        swiglu_pre{api, s, "swiglu_qat_prequant_prefill", 128};
    Kernel rotate{api, s, "norm_rot_in_a8"}, down{api, s, "rot_out_swiglu_rot_in_a8"};
    Kernel cap{api, h, "logit_softcap_fp32"}, top{api, h, "logit_softcap_topk64"},
        merge{api, h, "logit_topk64_merge"}, top1{api, h, "logit_softcap_top1"},
        top1_merge{api, h, "logit_top1_merge"}, cs1{api, h, "logit_softcap_topk64_cert_s1"},
        cm1{api, h, "logit_softcap_topk64_cert_merge1"}, crep{api, h, "logit_softcap_topk64_cert_repair"},
        cm2{api, h, "logit_softcap_topk64_cert_merge2"};
    Handle<ze_module_handle_t> ref{nullptr, api.zeModuleDestroy};
    std::unique_ptr<Kernel> bf16;
    explicit Impl(std::shared_ptr<ZeContext> c) : ctx(std::move(c)) {}
};

GlimmerOps::GlimmerOps(std::shared_ptr<ZeContext> ctx) {
    require(ctx && ctx->device().properties.deviceId == 0xe223);
    impl = std::make_unique<Impl>(std::move(ctx));
}
GlimmerOps::~GlimmerOps() = default;

void GlimmerOps::embed_gather_bf16(List l, uint32_t m, const BF *t, const int32_t *ids, BF *y, bool norm,
                                   uint32_t v) {
    require(t && ids && y && v && m <= UINT32_MAX / H);
    impl->embed(l, m, t, ids, y, uint32_t(norm), v);
}
void GlimmerOps::embed_gather_qat_g256(List l, uint32_t m, const uint8_t *t, const Half *s, const Half *o,
                                       const int32_t *ids, BF *y, bool norm, uint32_t v) {
    require(t && s && o && ids && y && v && m <= UINT32_MAX / H);
    impl->embed_q(l, m, t, s, o, ids, y, uint32_t(norm), v);
}
void GlimmerOps::rmsnorm_scaleless(List l, uint32_t m, const BF *x, BF *y, uint32_t k) {
    require(x && y && (k == H || k == cfg.head_dim) && m <= UINT32_MAX / k);
    impl->norm(l, m, x, y, k);
}
void GlimmerOps::rmsnorm_weighted(List l, uint32_t m, const BF *x, const float *w, BF *y, NormSite site) {
    auto spec = cfg.norm_spec(site);
    require(x && y && w && spec.has_weight && m <= UINT32_MAX / H);
    impl->weighted(l, m, x, w, y, float(spec.eps));
}
void GlimmerOps::rmsnorm_weighted_qat(List l, const BF *x, const float *w, const RotatedAct &a,
                                      NormSite site) {
    activation(a, H, qat);
    auto spec = cfg.norm_spec(site);
    require(x && w && spec.has_weight);
    impl->weighted_q(l, a.M, x, w, a.data, a.tok_scale, a.group_rowsum_bf16, float(spec.eps), a.M);
}
void GlimmerOps::add_residual_bf16(List l, uint32_t m, BF *r, const BF *x) {
    require(r && x && m <= UINT32_MAX / H);
    impl->add(l, m * (H / 256), r, x);
}
void GlimmerOps::post_norm_res_pre_norm(List l, uint32_t m, const float *x, BF *r, const float *post,
                                        const float *pre, BF *y) {
    require(x && r && post && pre && y && y != r && m <= UINT32_MAX / H);
    impl->post(l, m, x, r, post, pre, y);
}
void GlimmerOps::post_norm_res_pre_norm_qat(List l, const float *x, BF *r, const float *post,
                                            const float *pre, const RotatedAct &a) {
    activation(a, H, qat);
    require(x && r && post && pre);
    impl->post_q(l, a.M, x, r, post, pre, a.data, a.tok_scale, a.group_rowsum_bf16, a.M);
}
void GlimmerOps::attn_gate_apply(List l, uint32_t m, const float *x, const float *g, const uint32_t *mask,
                                 BF *y, uint32_t pitch) {
    require(x && g && y && pitch >= A && m <= UINT32_MAX / pitch);
    impl->gate.launch(l, A / 8 / 256, m, x, g, mask, y, pitch);
}
void GlimmerOps::attn_gate_qat_prequant(List l, const float *x, const float *g, const uint32_t *mask,
                                        const RotatedAct &a, uint32_t pitch) {
    activation(a, A, qat);
    require(x && g && pitch >= A && pitch % 2 == 0 && a.M <= UINT32_MAX / pitch);
    impl->gate_q(l, a.M * (A / 256), x, g, mask, a.data, a.tok_scale, a.group_rowsum_bf16, a.M, pitch);
}
void GlimmerOps::swiglu_bf16(List l, uint32_t m, const float *g, const float *up, BF *y, uint32_t pitch) {
    require(g && up && y && pitch >= F && m <= UINT32_MAX / pitch);
    impl->swiglu.launch(l, F / 8 / 64, m, g, up, y, pitch);
}
void GlimmerOps::swiglu_qat_prequant(List l, const float *g, const float *up, const RotatedAct &a,
                                     uint32_t pitch) {
    activation(a, F, qat);
    require(g && up && pitch >= F && pitch % 2 == 0 && a.M <= UINT32_MAX / pitch);
    impl->swiglu_q(l, a.M * (F / 512), g, up, a.data, a.tok_scale, a.group_rowsum_bf16, a.M, pitch);
}
void GlimmerOps::attn_gate_qat_prequant_prefill(List l, const float *x, const float *g,
                                               const RotatedAct &a, uint32_t pitch) {
    activation(a, A, qat);
    require(x && g && pitch >= A && pitch % 2 == 0 && a.M <= UINT32_MAX / pitch);
    impl->gate_pre(l, ((a.M + 7) / 8) * (A / 256), x, g, a.data, a.tok_scale, a.group_rowsum_bf16, a.M,
                   pitch);
}
void GlimmerOps::swiglu_qat_prequant_prefill(List l, const float *g, const float *up,
                                            const RotatedAct &a, uint32_t pitch) {
    activation(a, F, qat);
    require(g && up && pitch >= F && pitch % 2 == 0 && a.M <= UINT32_MAX / pitch);
    impl->swiglu_pre(l, ((a.M + 7) / 8) * (F / 256), g, up, a.data, a.tok_scale, a.group_rowsum_bf16, a.M,
                     pitch);
}
void GlimmerOps::norm_rot_in_a8(List l, const BF *x, const float *w, const Half *su, RotatedAct &a) {
    activation(a, H, exl);
    require(x && w && su);
    impl->rotate(l, a.M, x, w, su, a.data, a.packed_a8, a.tok_scale, a.tok_sum_a, a.M);
    a.sign_key = su;
}
void GlimmerOps::rot_out_swiglu_rot_in_a8(List l, const float *g, const float *up, const Half *sg,
                                          const Half *sv, const Half *su, RotatedAct &a) {
    activation(a, F, exl);
    require(g && up && sg && sv && su);
    impl->down(l, a.M, g, up, sg, sv, su, a.data, a.packed_a8, a.tok_scale, a.tok_sum_a, a.M);
    a.sign_key = su;
}
void GlimmerOps::bf16_linear(List list, uint32_t m, const BF *x, const BF *w, float *out, uint32_t k,
                             uint32_t n, uint32_t count) {
    require(m && x && w && out && k && count && count <= n && uint64_t(k) * count <= UINT32_MAX &&
            uint64_t(m) * std::max(k, n) <= UINT32_MAX);
    if (!impl->bf16) {
        impl->ref = load(*impl->ctx, xpu::bf16_ref);
        impl->bf16 = std::make_unique<Kernel>(impl->api, impl->ref, "bf16_linear", 16);
    }
    (*impl->bf16)(list, uint64_t(m) * count, x, w, out, k, n, count);
}
void GlimmerOps::logit_softcap_fp32(List l, uint32_t m, const float *x, float *y, uint32_t pitch) {
    require(x && y && pitch && m <= UINT32_MAX / pitch);
    impl->cap(l, (uint64_t(m) * pitch + 255) / 256, x, y, m * pitch);
}
void GlimmerOps::logit_softcap_topk64(List l, uint32_t m, const float *x, TopToken *partial, TopToken *out,
                                      uint32_t vocab, uint32_t pitch) {
    require(vocab && vocab <= V && vocab % 64 == 0 && pitch >= vocab && m && m <= 32 && x && partial &&
            out && partial != out);
    auto tiles = (vocab + logits_per_tile - 1) / logits_per_tile;
    impl->top(l, m * tiles, x, partial, vocab, pitch);
    impl->merge(l, m, partial, out, tiles);
}
void GlimmerOps::logit_softcap_top1(List l, uint32_t m, const float *x, TopToken *partial, TopToken *out,
                                    uint32_t vocab, uint32_t pitch) {
    require(vocab && vocab <= V && vocab % 64 == 0 && pitch >= vocab && m && m <= 32 && x && partial &&
            out && partial != out);
    auto tiles = (vocab + logits_per_tile - 1) / logits_per_tile;
    impl->top1(l, m * tiles, x, partial, vocab, pitch);
    impl->top1_merge(l, m, partial, out, tiles);
}
void GlimmerOps::logit_softcap_topk64_cert(List l, uint32_t m, const float *x, TopToken *partial,
                                           TopToken *out, uint32_t vocab, uint32_t pitch) {
    require(vocab && vocab <= V && vocab % 64 == 0 && pitch >= vocab && m && m <= 32 && x && partial &&
            out && partial != out);
    auto tiles = (vocab + logits_per_tile - 1) / logits_per_tile;
    if (tiles < 17) {
        logit_softcap_topk64(l, m, x, partial, out, vocab, pitch);
        return;
    }
    impl->cs1(l, m * tiles, x, partial, vocab, pitch);
    impl->cm1(l, m, partial, out, tiles);
    impl->crep.launch(l, 15, m, x, partial, vocab, pitch, tiles);
    impl->cm2(l, m, partial, out, tiles);
}
} // namespace ce
