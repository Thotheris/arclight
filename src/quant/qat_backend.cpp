#include "quant/qat_backend.hpp"
#include "core/manifest.hpp"
#include "qat_gemv.hpp"
#include "qat_gemm.hpp"
#include "repack_qat.hpp"

#include <algorithm>
#include <deque>
#include <stdexcept>

namespace ce {
namespace {
using namespace ze;
constexpr auto domain = ComputeDomain::A8_W4_XMX;
constexpr uint32_t max_k = QatLinearBackend::staging_limit / (16 * 132) * 256;
template <class H> using Handle = std::unique_ptr<std::remove_pointer_t<H>, ze_result_t (*)(H)>;

void check(ze_result_t rc, const char *op) {
    if (rc)
        throw ze_error(op, rc);
}
template <class T> T take(Result<T> r) {
    if (!r)
        throw r.error();
    return std::move(*r);
}
void require(bool ok, const char *what) {
    if (!ok)
        throw std::invalid_argument(what);
}
Handle<ze_module_handle_t> module(const ZeContext &ctx, const xpu::OclocBinary &b) {
    ze_module_desc_t d{
        ZE_STRUCTURE_TYPE_MODULE_DESC, nullptr, ZE_MODULE_FORMAT_NATIVE, b.size, b.data, nullptr, nullptr};
    ze_module_handle_t h{};
    check(ctx.api().zeModuleCreate(ctx.handle(), ctx.device().handle, &d, &h, nullptr), "QAT module");
    return {h, ctx.api().zeModuleDestroy};
}
struct Kernel {
    const ZeLoader &api;
    Handle<ze_kernel_handle_t> h;
    uint32_t width;
    Kernel(const ZeLoader &api, ze_module_handle_t mod, const char *name, uint32_t width = 128)
        : api(api), h(nullptr, api.zeKernelDestroy), width(width) {
        ze_kernel_desc_t d{ZE_STRUCTURE_TYPE_KERNEL_DESC, nullptr, 0, name};
        ze_kernel_handle_t raw{};
        check(api.zeKernelCreate(mod, &d, &raw), name);
        h.reset(raw);
        check(api.zeKernelSetGroupSize(raw, width, 1, 1), "QAT group size");
    }
    template <class... Args>
    void append(ze_command_list_handle_t list, uint32_t threads, const Args &...args) {
        uint32_t i = 0;
        (check(api.zeKernelSetArgumentValue(h.get(), i++, sizeof(args), &args), "QAT argument"), ...);
        ze_group_count_t count{(threads + width - 1) / width, 1, 1};
        check(api.zeCommandListAppendLaunchKernel(list, h.get(), &count, nullptr, 0, nullptr),
              "QAT launch");
    }
};
bool valid(const RotatedAct &a) {
    return a.domain == domain && a.M && a.M <= 2048 && a.K && a.K <= max_k && !(a.K % 256) &&
           a.act_group_size == 256 && a.data && a.tok_scale && a.group_rowsum_bf16;
}
} // namespace

struct QatLinearBackend::Impl {
    std::shared_ptr<ZeContext> ctx;
    const ZeLoader &api = ctx->api();
    SlabAllocator slabs{ctx, true};
    std::deque<FracQ4G256Desc> descriptors;
    ZeBuffer staging = take(ZeBuffer::allocate(ctx, staging_limit));
    Handle<ze_module_handle_t> pack = module(*ctx, xpu::repack_qat), compute = module(*ctx, xpu::qat_gemv);
    Handle<ze_module_handle_t> prefill = module(*ctx, xpu::qat_gemm);
    Kernel matrix{api, prefill.get(), "qat_gemm", gemm_wg_size};
    Kernel quant_prefill{api, prefill.get(), "qat_quant_g256_prefill", 128};
    Kernel repack{api, pack.get(), "repack_qat", 16};
    Kernel quant{api, compute.get(), "qat_quant_g256"};
    Kernel linear[4]{{api, compute.get(), "qat_linear_s8s4_1", linear_group_size},
                     {api, compute.get(), "qat_linear_s8s4_2", linear_group_size},
                     {api, compute.get(), "qat_linear_s8s4_3", linear_group_size},
                     {api, compute.get(), "qat_linear_s8s4_4", linear_group_size}};
    explicit Impl(std::shared_ptr<ZeContext> c) : ctx(std::move(c)) {}
};

QatLinearBackend::QatLinearBackend(std::shared_ptr<ZeContext> ctx) {
    require(ctx && ctx->device().properties.deviceId == 0xe223, "QAT requires BMG-G31");
    impl = std::make_unique<Impl>(std::move(ctx));
}
QatLinearBackend::~QatLinearBackend() = default;
size_t QatLinearBackend::staging_bytes() const { return impl->staging.size(); }

bool QatLinearBackend::supports(const QuantTensor &w) const noexcept {
    return w.format == QuantFormat::FRAC_Q4_256 && w.preferred_domain == domain &&
           w.basis == WeightBasis::NK_FracQ4G256 && w.in_features && w.in_features <= max_k &&
           !(w.in_features % 256) && w.out_features && !(w.out_features % 16) && !w.bias &&
           w.rot.rot_in == 1 && w.rot.rot_out == 1 && !w.rot.in_signs && !w.rot.out_signs &&
           uint64_t(w.out_features) * w.in_features / 2 <= SlabAllocator::slab_bytes;
}

QuantTensor QatLinearBackend::load(const Manifest &manifest, std::span<const std::string> names) {
    require(manifest.format == CheckpointFormat::FRAC_Q4_256, "expected QAT manifest");
    std::vector<QatLinear> parts;
    for (const auto &name : names)
        parts.push_back(manifest.qat.at(name));
    auto w = load(parts);
    if (auto r = manifest.evict_mmap(); !r)
        throw r.error();
    return w;
}

QuantTensor QatLinearBackend::load(std::span<const QatLinear> parts, const Safetensors *owner) {
    require(!parts.empty(), "empty QAT stack");
    uint32_t k = parts.front().k, groups = k / 256;
    require(groups && !(k % 256) && k <= max_k, "invalid QAT K");
    size_t n = 0;
    for (const auto &part : parts) {
        require(part.k == k && part.n && !(part.n % 16), "incompatible QAT stack");
        part.packed.require("weight_packed", "U8", {part.n, k / 2});
        part.scale.require("weight_scale", "F16", {part.n, groups});
        part.offset.require("weight_offset", "F16", {part.n, groups});
        size_t count = size_t(part.n) * groups;
        require(part.packed.bytes.size() == count * 128 && part.scale.bytes.size() == count * 2 &&
                    part.offset.bytes.size() == count * 2,
                "truncated QAT weights");
        n += part.n;
        require(n <= SlabAllocator::slab_bytes / (k / 2), "QAT stack exceeds slab");
    }

    auto &p = *impl;
    auto *w = static_cast<uint8_t *>(take(p.slabs.allocate(n * k / 2)));
    auto *s = static_cast<uint16_t *>(take(p.slabs.allocate(n * groups * 2)));
    auto *c = static_cast<uint16_t *>(take(p.slabs.allocate(n * groups * 2)));
    constexpr uint32_t in_order = 1u << 3;
    ze_command_list_desc_t d{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, p.ctx->device().compute_group,
                             in_order};
    ze_command_list_handle_t raw{};
    check(p.api.zeCommandListCreate(p.ctx->handle(), p.ctx->device().handle, &d, &raw), "QAT load list");
    Handle<ze_command_list_handle_t> list(raw, p.api.zeCommandListDestroy);
    auto *stage = static_cast<uint8_t *>(p.staging.data());
    size_t chunk = staging_bytes() / (132 * groups) / 16 * 16;
    size_t dst = 0;
    for (const auto &part : parts) {
        for (size_t first = 0; first < part.n; first += chunk) {
            size_t count = std::min(chunk, part.n - first) * groups;
            auto copy = [&](uint8_t *to, const TensorView &v, size_t width) {
                check(p.api.zeCommandListAppendMemoryCopy(raw, to, v.bytes.data() + first * groups * width,
                                                          count * width, nullptr, 0, nullptr),
                      "stage QAT");
            };
            copy(stage, part.packed, 128);
            copy(stage + count * 128, part.scale, 2);
            copy(stage + count * 130, part.offset, 2);
            p.repack.append(raw, count, stage, stage + count * 128, stage + count * 130, w + dst * 128,
                            s + dst, c + dst, groups);
            check(p.api.zeCommandListClose(raw), "close QAT load");
            check(p.api.zeCommandQueueExecuteCommandLists(p.ctx->queue(), 1, &raw, nullptr), "submit QAT");
            check(p.api.zeCommandQueueSynchronize(p.ctx->queue(), UINT64_MAX), "finish QAT");
            check(p.api.zeCommandListReset(raw), "reset QAT load");
            dst += count;
        }
    }
    if (owner) {
        if (auto r = owner->evict_mmap(); !r)
            throw r.error();
    }
    auto &desc = p.descriptors.emplace_back(FracQ4G256Desc{256, true, c, s});
    return {.format = QuantFormat::FRAC_Q4_256,
            .basis = WeightBasis::NK_FracQ4G256,
            .preferred_domain = domain,
            .out_features = uint32_t(n),
            .in_features = k,
            .stream_ptr = w,
            .codec_desc = &desc};
}

size_t QatLinearBackend::scratch_bytes(uint32_t m, uint32_t k) {
    require(m && m <= 2048 && k && !(k % 256) && k <= max_k, "invalid QAT shape");
    return size_t((m + 7) & ~7u) * k + size_t(m) * (k / 256) * 6;
}
RotatedAct QatLinearBackend::bind_input(void *ptr, size_t bytes, uint32_t m, uint32_t k) {
    require(ptr && !(uintptr_t(ptr) % 16) && bytes >= scratch_bytes(m, k), "invalid QAT scratch");
    auto *scales = reinterpret_cast<float *>(static_cast<uint8_t *>(ptr) + ((m + 7) & ~7u) * k);
    return {.domain = domain,
            .data = ptr,
            .tok_scale = scales,
            .group_rowsum_bf16 = scales + m * (k / 256),
            .M = m,
            .K = k,
            .act_group_size = 256};
}
void QatLinearBackend::prepare_input(const void *x, uint32_t m, const RotationSpec &rot,
                                     ComputeDomain requested, RotatedAct &out, CommandQueue &q) {
    require(q.list && x && requested == domain && valid(out) && m == out.M && rot.rot_in == 1 &&
                !rot.in_signs,
            "expected unrotated QAT input");
    uint32_t groups = out.K / 256;
    auto &quant = m <= 32 ? impl->quant : impl->quant_prefill;
    quant.append(q.list, ((m + 7) & ~7u) * groups * 16, x, out.data, out.tok_scale,
                 out.group_rowsum_bf16, m, groups);
}
void QatLinearBackend::gemv(const RotatedAct &a, const QuantTensor &w, void *y, CommandQueue &q) {
    require(a.M <= 32, "QAT GEMV row limit");
    gemm(a, w, y, q);
}
void QatLinearBackend::gemm(const RotatedAct &a, const QuantTensor &w, void *y, CommandQueue &q) {
    require(q.list && y && valid(a) && supports(w) && w.in_features == a.K &&
                uint64_t(a.M) * w.out_features <= UINT32_MAX && w.stream_ptr && w.codec_desc,
            "invalid QAT linear");
    const auto &d = *static_cast<const FracQ4G256Desc *>(w.codec_desc);
    require(d.group_size == 256 && d.low_nibble_even_col && d.corr_bf16 && d.weight_scale_f16,
            "invalid QAT descriptor");
    auto &kernel = a.M <= 32 ? impl->linear[(a.M - 1) / 8] : impl->matrix;
    uint32_t threads =
        a.M <= 32 ? w.out_features : gemm_groups(a.M, w.out_features) * gemm_wg_size;
    kernel.append(q.list, threads, a.data, w.stream_ptr, a.tok_scale, a.group_rowsum_bf16,
                  d.weight_scale_f16, d.corr_bf16, y, a.M, w.out_features, a.K / 256);
}
void QatLinearBackend::moe_group_linear(const RotatedAct &, const QuantTensor *const *, const uint32_t *,
                                        uint32_t, void *, CommandQueue &) {
    throw std::logic_error("QAT grouped MoE is not implemented");
}
} // namespace ce
