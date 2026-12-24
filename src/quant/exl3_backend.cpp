#include "quant/exl3_backend.hpp"
#include "core/manifest.hpp"
#include "exl3_gemv.hpp"
#include "exl3_fixed.hpp"
#include "int8_gemm.hpp"
#include "fwht_a8.hpp"
#include "repack_exl3.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <deque>
#include <stdexcept>

namespace ce {
namespace {
using namespace ze;
constexpr auto a8 = ComputeDomain::A8_W8_XMX;
constexpr auto a16 = ComputeDomain::A16_W16_XMX;
constexpr float mul1_unit = 4.0f * 1774 / 262144;
template <class H> using Handle = std::unique_ptr<std::remove_pointer_t<H>, ze_result_t (*)(H)>;

void require(bool ok, const char *msg) {
    if (!ok)
        throw std::invalid_argument(msg);
}
template <class T> T take(Result<T> r) {
    if (!r)
        throw r.error();
    return std::move(*r);
}
void check(ze_result_t rc, const char *op) {
    if (rc)
        throw ze_error(op, rc);
}
Handle<ze_module_handle_t> module(const ZeContext &ctx, const xpu::OclocBinary &bin) {
    ze_module_desc_t d{ZE_STRUCTURE_TYPE_MODULE_DESC,
                       nullptr,
                       ZE_MODULE_FORMAT_NATIVE,
                       bin.size,
                       bin.data,
                       nullptr,
                       nullptr};
    ze_module_handle_t h{};
    check(ctx.api().zeModuleCreate(ctx.handle(), ctx.device().handle, &d, &h, nullptr), "EXL3 module");
    return {h, ctx.api().zeModuleDestroy};
}
struct Kernel {
    const ZeLoader &api;
    Handle<ze_kernel_handle_t> h;
    Kernel(const ZeLoader &a, ze_module_handle_t mod, const char *name, uint32_t width = 16)
        : api(a), h(nullptr, a.zeKernelDestroy) {
        ze_kernel_desc_t d{ZE_STRUCTURE_TYPE_KERNEL_DESC, nullptr, 0, name};
        ze_kernel_handle_t raw{};
        check(api.zeKernelCreate(mod, &d, &raw), name);
        h.reset(raw);
        check(api.zeKernelSetGroupSize(raw, width, 1, 1), "EXL3 group size");
    }
    template <class... Args>
    void append(ze_command_list_handle_t list, uint32_t groups, const Args &...args) {
        uint32_t i = 0;
        (check(api.zeKernelSetArgumentValue(h.get(), i++, sizeof(args), &args), "EXL3 argument"), ...);
        ze_group_count_t dims{groups, 1, 1};
        check(api.zeCommandListAppendLaunchKernel(list, h.get(), &dims, nullptr, 0, nullptr),
              "EXL3 launch");
    }
};
bool valid(const Exl3Desc &d) {
    return d.codebook <= Exl3Codebook::Mul1 && d.rate2 >= 2 && d.rate2 <= 16 &&
           (!(d.rate2 % 2) || (d.rate2 <= 7 && d.codebook == Exl3Codebook::Mul1));
}
bool valid(const RotatedAct &a) {
    return a.data && a.M && a.M <= (a.domain == a8 ? 2048u : 32u) && a.K && a.K <= 131072 && !(a.K % 128) &&
           !a.act_group_size && (a.domain == a16 || (a.domain == a8 && a.tok_scale && a.tok_sum_a));
}
void channels(const TensorView &t, uint32_t size, bool sign) {
    bool packed = sign && t.dtype == "I16";
    uint32_t n = packed ? size / 16 : size;
    t.require("EXL3 channel", packed ? "I16" : "F16", {n});
    require(t.bytes.size() == 2ull * n, "truncated EXL3 channels");
}
} // namespace

struct Exl3LinearBackend::Impl {
    std::shared_ptr<ZeContext> ctx;
    const ZeLoader &api = ctx->api();
    SlabAllocator slabs{ctx, true};
    ZeBuffer staging = take(ZeBuffer::allocate(ctx, staging_limit, MemoryKind::HostPinned));
    std::deque<Exl3Desc> descriptors;
    // Own keys, since views may be evicted/unmapped or their addresses reused.
    std::map<std::pair<uint32_t, std::string>, const void *> inputs;
    Handle<ze_module_handle_t> pack = module(*ctx, xpu::repack_exl3), fwht = module(*ctx, xpu::fwht_a8),
                               compute = module(*ctx, xpu::exl3_gemv);
    Kernel repack{api, pack.get(), "repack_exl3", 128}, expand{api, pack.get(), "exl3_channels", 128};
    Kernel in{api, fwht.get(), "fwht128_in_suh_a8", 256}, slm{api, fwht.get(), "fwht_slm_in_a8", 256},
        out{api, fwht.get(), "fwht128_out_svh"};
    Kernel dot{api, compute.get(), "exl3_gemv_i8"}, f16{api, compute.get(), "exl3_gemv_f16"},
        slice{api, compute.get(), "exl3_reconstruct_i8_slice"};
    Handle<ze_module_handle_t> fast = module(*ctx, xpu::exl3_fixed), prefill = module(*ctx, xpu::int8_gemm);
    Kernel matrix{api, prefill.get(), "int8_gemm", 128}, fragments{api, fwht.get(), "pack_a8", 64};
    std::deque<Kernel> fixed;
    // Reuse across slices and calls on the caller's in-order stream.
    std::optional<ZeBuffer> decoded;
    explicit Impl(std::shared_ptr<ZeContext> c) : ctx(std::move(c)) {
        for (int b : {4, 5, 6})
            for (int t = 1; t <= 4; ++t) {
                auto name = "exl3_b" + std::to_string(b) + "_" + std::to_string(t);
                fixed.emplace_back(api, fast.get(), name.c_str(), split_threads);
            }
    }
};

Exl3LinearBackend::Exl3LinearBackend(std::shared_ptr<ZeContext> ctx) {
    require(ctx && ctx->device().properties.deviceId == 0xe223, "EXL3 requires BMG-G31");
    impl = std::make_unique<Impl>(std::move(ctx));
}
Exl3LinearBackend::~Exl3LinearBackend() = default;

bool Exl3LinearBackend::supports(const QuantTensor &w) const noexcept {
    if (w.format != QuantFormat::EXL3 || w.basis != WeightBasis::KN_TensorCorePerm || !w.in_features ||
        w.in_features % 128 || w.in_features > 131072 || !w.out_features || w.out_features % 128 ||
        w.rot.rot_in != 128 || w.rot.rot_out != 128 || !w.codec_desc)
        return false;
    const auto &d = *static_cast<const Exl3Desc *>(w.codec_desc);
    return valid(d) &&
           (w.preferred_domain == a16 || (w.preferred_domain == a8 && d.codebook == Exl3Codebook::Mul1));
}

QuantTensor Exl3LinearBackend::load(const Manifest &m, const std::string &name) {
    require(m.format == CheckpointFormat::EXL3, "expected EXL3 manifest");
    auto bias = m.text.find(name + ".bias");
    auto w = load(m.exl3.at(name), nullptr, bias == m.text.end() ? nullptr : &bias->second);
    if (auto r = m.evict_mmap(); !r)
        throw r.error();
    return w;
}

QuantTensor Exl3LinearBackend::load(const Exl3Linear &t, const Safetensors *owner, const TensorView *bias) {
    auto &p = *impl;
    uint32_t k = t.k, n = t.n;
    Exl3Desc d{2 * t.bits + t.half_bit, t.codebook};
    require(k && k <= 131072 && !(k % 128) && n && !(n % 128) && t.bits <= 8 && valid(d),
            "invalid EXL3 dimensions or codebook");
    t.trellis.require("trellis", "I16", {k / 16, n / 16, 8 * d.rate2});
    size_t bytes = size_t(k) * n * d.rate2 / 16;
    require(bytes == t.trellis.bytes.size() && bytes <= SlabAllocator::slab_bytes,
            "invalid EXL3 stream or slab overflow");
    channels(t.su, k, true);
    channels(t.sv, n, true);
    if (bias)
        channels(*bias, n, false);
    constexpr uint32_t in_order = 1u << 3;
    ze_command_list_desc_t ld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, p.ctx->device().compute_group,
                              in_order};
    ze_command_list_handle_t raw{};
    check(p.api.zeCommandListCreate(p.ctx->handle(), p.ctx->device().handle, &ld, &raw), "EXL3 load list");
    Handle<ze_command_list_handle_t> list(raw, p.api.zeCommandListDestroy);
    // Serialize each chunk before overwriting the same staging allocation.
    auto upload = [&](const TensorView &v, auto emit) {
        for (size_t pos = 0; pos < v.bytes.size(); pos += staging_limit) {
            size_t len = std::min(staging_limit, v.bytes.size() - pos);
            // The file mapping may be read-only and nonresident. Only expose
            // pinned USM to the GPU, never a borrowed mmap address.
            std::memcpy(p.staging.data(), v.bytes.data() + pos, len);
            emit(uint32_t(pos), uint32_t(len));
            check(p.api.zeCommandListClose(raw), "close EXL3 load");
            check(p.api.zeCommandQueueExecuteCommandLists(p.ctx->queue(), 1, &raw, nullptr), "submit EXL3");
            check(p.api.zeCommandQueueSynchronize(p.ctx->queue(), UINT64_MAX), "finish EXL3");
            check(p.api.zeCommandListReset(raw), "reset EXL3 load");
        }
    };
    void *stream = take(p.slabs.allocate(bytes));
    upload(t.trellis, [&](uint32_t pos, uint32_t len) {
        p.repack.append(raw, (len + 511) / 512, p.staging.data(), stream, pos / 4, len / 4, n / 16, k / 16,
                        4 * d.rate2);
    });
    auto vector = [&](const TensorView &v, uint32_t dim) {
        auto *dst = static_cast<uint16_t *>(take(p.slabs.allocate(2ull * dim)));
        uint32_t packed = v.dtype == "I16", mult = packed ? 8 : 1;
        upload(v, [&](uint32_t pos, uint32_t len) {
            p.expand.append(raw, (packed ? len * mult : len / 2) / 128, p.staging.data(),
                            dst + (packed ? pos * mult : pos / 2), packed);
        });
        return dst;
    };
    auto key = std::make_pair(
        k, std::string(reinterpret_cast<const char *>(t.su.bytes.data()), t.su.bytes.size()));
    auto it = p.inputs.find(key);
    if (it == p.inputs.end())
        it = p.inputs.emplace(std::move(key), vector(t.su, k)).first;
    auto *sv = vector(t.sv, n);
    auto *b = bias ? vector(*bias, n) : nullptr;
    if (owner) {
        if (auto r = owner->evict_mmap(); !r)
            throw r.error();
    }
    bool mul = d.codebook == Exl3Codebook::Mul1;
    return {.format = QuantFormat::EXL3,
            .basis = WeightBasis::KN_TensorCorePerm,
            .preferred_domain = mul ? a8 : a16,
            .out_features = n,
            .in_features = k,
            .unit = mul ? mul1_unit : 1,
            .stream_ptr = stream,
            .bias = b,
            .rot = {128, 128, it->second, sv, true, true},
            .codec_desc = &p.descriptors.emplace_back(d)};
}

size_t Exl3LinearBackend::scratch_bytes(uint32_t m, uint32_t k, ComputeDomain domain) {
    require(m && m <= (domain == a8 ? 2048u : 32u) && k && k <= 131072 && !(k % 128) &&
                (domain == a8 || domain == a16),
            "EXL3 input shape");
    return domain == a8 ? size_t(m + ((m + 7) & ~7u)) * k + m * 8 : size_t(m) * k * 2;
}
RotatedAct Exl3LinearBackend::bind_input(void *ptr, size_t bytes, uint32_t m, uint32_t k,
                                         ComputeDomain domain) {
    require(ptr && !(uintptr_t(ptr) % 16) && bytes >= scratch_bytes(m, k, domain), "EXL3 scratch");
    if (domain == a16)
        return {.domain = domain, .data = ptr, .M = m, .K = k};
    auto *packed = static_cast<uint8_t *>(ptr) + m * k;
    auto *scale = reinterpret_cast<float *>(packed + ((m + 7) & ~7u) * k);
    return {.domain = domain,
            .data = ptr,
            .tok_scale = scale,
            .tok_sum_a = reinterpret_cast<int32_t *>(scale + m),
            .M = m,
            .K = k,
            .packed_a8 = packed};
}

void Exl3LinearBackend::rotate_a8(const void *x, const RotationSpec &r, RotatedAct &a, CommandQueue &q,
                                  void *residual, void *fp16, void *work) {
    require(q.list && x && valid(a) && a.domain == a8, "EXL3 A8 input");
    uint32_t size = r.rot_in;
    if (size == 128) {
        impl->in.append(q.list, a.M, x, r.scale_before_in_had ? r.in_signs : nullptr,
                        r.scale_before_in_had ? nullptr : r.in_signs, a.data, a.tok_scale, a.tok_sum_a,
                        fp16, residual, a.K);
    } else {
        require(size >= 256 && size <= 4096 && std::has_single_bit(size) && !(a.K % size) && work &&
                    !r.scale_before_in_had && !residual && !fp16,
                "invalid SLM rotation");
        impl->slm.append(q.list, a.M, x, r.in_signs, work, a.data, a.tok_scale, a.tok_sum_a, a.K, size);
    }
    if (a.packed_a8)
        impl->fragments.append(q.list, ((a.M + 7) / 8) * (a.K / 128), a.data, a.packed_a8, a.M, a.K);
    a.sign_key = r.in_signs;
}

void Exl3LinearBackend::prepare_input(const void *x, uint32_t m, const RotationSpec &r,
                                      ComputeDomain domain, RotatedAct &a, CommandQueue &q) {
    require(q.list && x && valid(a) && m == a.M && domain == a.domain && r.rot_in == 128 &&
                r.scale_before_in_had && r.in_signs,
            "invalid EXL3 input");
    if (domain == a8)
        return rotate_a8(x, r, a, q);
    const void *none = nullptr;
    impl->in.append(q.list, m, x, r.in_signs, none, none, none, none, a.data, none, a.K);
    a.sign_key = r.in_signs;
}

void Exl3LinearBackend::prepare_shared(const void *x, const QuantTensor &w, RotatedAct &a,
                                       CommandQueue &q) {
    require(x && q.list && valid(a) && supports(w) && a.K == w.in_features && w.rot.in_signs &&
                (a.domain == a16 || w.preferred_domain == a8),
            "incompatible EXL3 cache");
    if (a.sign_key != w.rot.in_signs)
        prepare_input(x, a.M, w.rot, a.domain, a, q);
}
void Exl3LinearBackend::gemv(const RotatedAct &a, const QuantTensor &w, void *y, CommandQueue &q) {
    gemv_residual(a, nullptr, w, y, q);
}
void Exl3LinearBackend::gemv_residual(const RotatedAct &a, const void *residual, const QuantTensor &w,
                                      void *y, CommandQueue &q) {
    require(q.list && y && a.M <= 32 && valid(a) && supports(w) && a.K == w.in_features && w.stream_ptr &&
                w.rot.in_signs && a.sign_key == w.rot.in_signs && w.rot.out_signs,
            "invalid EXL3 GEMV");
    auto &d = *static_cast<const Exl3Desc *>(w.codec_desc);
    uint32_t n = w.out_features;
    if (a.domain == a8) {
        require(d.codebook == Exl3Codebook::Mul1, "INT8 requires mul1");
        if (!residual && a.packed_a8 && d.rate2 >= 8 && d.rate2 <= 12) {
            auto &dot = impl->fixed[(d.rate2 / 2 - 4) * 4 + (a.M - 1) / 8];
            dot.append(q.list, n / 16, w.stream_ptr, a.packed_a8, a.tok_scale, y, a.M, n, a.K, w.unit);
        } else
            impl->dot.append(q.list, n / 16, w.stream_ptr, a.data, a.tok_scale, y, a.M, n, a.K, d.rate2,
                             w.unit, residual);
    } else {
        require(!residual, "residual requires INT8");
        impl->f16.append(q.list, n / 16, w.stream_ptr, a.data, y, a.M, n, a.K, d.rate2,
                         uint32_t(d.codebook));
    }
    impl->out.append(q.list, a.M * (n / 128), y, w.rot.out_signs, w.bias, y, n);
}
void Exl3LinearBackend::reconstruct_i8_slice(const QuantTensor &w, uint32_t first, uint32_t count,
                                             void *dst, CommandQueue &q) {
    require(q.list && supports(w) && w.stream_ptr && dst && !(uintptr_t(dst) % 32) && count &&
                !(first % 16) && !(count % 16) && first <= w.out_features &&
                count <= w.out_features - first,
            "invalid EXL3 slice");
    auto &d = *static_cast<const Exl3Desc *>(w.codec_desc);
    require(d.codebook == Exl3Codebook::Mul1, "INT8 slice requires mul1");
    impl->slice.append(q.list, (count / 16) * (w.in_features / 32), w.stream_ptr, dst, first / 16,
                       w.in_features, d.rate2);
}
void Exl3LinearBackend::gemm(const RotatedAct &a, const QuantTensor &w, void *y, CommandQueue &q) {
    if (a.M <= 32)
        return gemv(a, w, y, q);
    require(q.list && y && valid(a) && a.domain == a8 && a.packed_a8 && supports(w) &&
                w.preferred_domain == a8 && w.in_features == a.K &&
                uint64_t(a.M) * w.out_features <= UINT32_MAX && w.stream_ptr && w.rot.in_signs &&
                a.sign_key == w.rot.in_signs && w.rot.out_signs,
            "invalid EXL3 prefill");
    auto &p = *impl;
    if (!p.decoded)
        p.decoded.emplace(take(ZeBuffer::allocate(p.ctx, slice_bytes)));
    uint32_t n = w.out_features;
    for (uint32_t first = 0; first < n; first += slice_width(a.K)) {
        auto count = std::min(n - first, slice_width(a.K));
        reconstruct_i8_slice(w, first, count, p.decoded->data(), q);
        p.matrix.append(q.list, ((a.M + 63) / 64) * (count / 128), a.packed_a8, p.decoded->data(),
                        a.tok_scale, static_cast<float *>(y) + first, a.M, n, a.K, count, w.unit);
    }
    p.out.append(q.list, a.M * (n / 128), y, w.rot.out_signs, w.bias, y, n);
}
void Exl3LinearBackend::moe_group_linear(const RotatedAct &, const QuantTensor *const *, const uint32_t *,
                                         uint32_t, void *, CommandQueue &) {
    throw std::logic_error("EXL3 grouped MoE is not implemented");
}
} // namespace ce
