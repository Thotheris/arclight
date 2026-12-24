#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace ce {

enum class QuantFormat : uint8_t {
    FRAC_Q4_256, // Official Meta INT4 QAT (gs=256, 4.125 bpw)
    EXL3,
    FITQ_V1,
    FITQ_V2, // Reserved for future FITQ container version 2 / FITQ Next
};

enum class ComputeDomain : uint8_t {
    A8_W4_XMX,   // s8 x s4 DPAS for FRAC_Q4_256 -> 279.2 TOPS measured on B70
    A8_W8_XMX,   // INT8 dp4a (decode) / dpas.s8.s8 8x16x32 (prefill) -> 367 TOPS peak on B70
    A16_W16_XMX, // FP16/BF16 vec dot (decode) / dpas.f16.f16 8x16x16 (prefill) -> 183.5 TFLOPS peak on B70
};

enum class WeightBasis : uint8_t {
    NK_FracQ4G256,     // FRAC_Q4_256: [N, K] q ^ 8 s4 + corr_bf16 = bf16((offset + 8) * scale)
    NK_RowMajorTiles,  // FITQ: [N, K], 16x16 row-major tiles
    KN_TensorCorePerm, // EXL3: [K, N], 16x16 tensor_core_perm tiles
};

// ---- Official Meta INT4 QAT (FRAC_Q4_256, 4.125 bpw) ----

struct FracQ4G256Desc {
    uint16_t group_size          = 256;
    bool low_nibble_even_col     = true;
    const void* corr_bf16        = nullptr; // [K/256, N] precomputed bf16((offset + 8) * scale)
    const void* weight_scale_f16 = nullptr; // [K/256, N] fp16 group scale
};

// ---- FITQ v1.0 (+ reserved 1.x t1p5 slot) ----

enum class FitqCode : uint8_t {
    Plain8 = 0,
    T1p5,
    T2,
    T2p5,
    T3,
    T3p5,
    T4,
    T5,
    T6,
};

enum class FitqFamily : uint8_t {
    Plain8,
    SyAv,
    SplitQ2,
    SplitQ3,
};

struct FitqCodeDesc {
    FitqCode code;
    std::string_view name;
    FitqFamily family;
    uint8_t L;           // Trellis window bits (0 for plain8)
    uint8_t kS;          // Total step bits per 4 weights (kS_c + 4*f)
    uint8_t W;           // u32 words per 16x16 tile (W_c + W_f)
    uint16_t tile_bytes; // Bytes per 16x16 tile (256 weights)
    uint8_t kS_c;        // Coarse step bits
    uint8_t W_c;         // Coarse u32 words per tile
    uint8_t f;           // Fine bits per weight
    uint8_t W_f;         // Fine u32 words per tile
    uint8_t sc;          // Split coarse multiplier
    uint8_t delta;       // Split fine multiplier
    uint8_t q_max;       // Maximum unsigned decoded code value
    int32_t c256;        // Unsigned centre * 256
    int32_t c256_s8;     // Signed int8 centre * 256 (after optional ^ 0x80)
    bool needs_xor80;    // false iff q fits in [0, 127] directly (t3p5, t4)
    bool reserved_1x;    // true for add-only FITQ 1.x RFC slots (t1p5)
};

// Exact FITQ v1.0 FORMAT.md §6 + §9.3 table (and Issue #55 t1p5 slot).
inline constexpr std::array<FitqCodeDesc, 9> kFitqCodeTable = {{
    // code             name      family               L   kS  W   bytes kS_c W_c f  W_f sc delta q_max  c256   c256_s8 xor80  rsv1x
    {FitqCode::Plain8, "plain8", FitqFamily::Plain8,   0,  0,  0,  256,  0,   0,  0,  0,  0,  0,  255, 32768,      0, true,  false},
    {FitqCode::T1p5,   "t1p5",   FitqFamily::SyAv,    32,  6, 12,   48,  6,  12,  0,  0,  0,  0,  255, 32347,   -421, true,  true },
    {FitqCode::T2,     "t2",     FitqFamily::SyAv,    32,  8, 16,   64,  8,  16,  0,  0,  0,  0,  255, 32347,   -421, true,  false},
    {FitqCode::T2p5,   "t2p5",   FitqFamily::SyAv,    32, 10, 20,   80, 10,  20,  0,  0,  0,  0,  255, 32347,   -421, true,  false},
    {FitqCode::T3,     "t3",     FitqFamily::SyAv,    32, 12, 24,   96, 12,  24,  0,  0,  0,  0,  255, 32347,   -421, true,  false},
    {FitqCode::T3p5,   "t3p5",   FitqFamily::SplitQ2, 24, 14, 28,  112,  6,  12,  2, 16,  1,  4,   42,  5376,   5376, false, false},
    {FitqCode::T4,     "t4",     FitqFamily::SplitQ3, 32, 16, 32,  128,  8,  16,  2, 16,  1,  4,   57,  7296,   7296, false, false},
    {FitqCode::T5,     "t5",     FitqFamily::SplitQ3, 32, 20, 40,  160,  8,  16,  3, 24,  4,  7,  229, 29312,  -3456, true,  false},
    {FitqCode::T6,     "t6",     FitqFamily::SplitQ3, 32, 24, 48,  192,  8,  16,  4, 32,  4,  3,  225, 28800,  -3968, true,  false},
}};

[[nodiscard]] constexpr const FitqCodeDesc& fitq_code_desc(FitqCode code) noexcept {
    return kFitqCodeTable[static_cast<uint8_t>(code)];
}

[[nodiscard]] constexpr std::optional<FitqCode> parse_fitq_code(std::string_view name) noexcept {
    for (const auto& d : kFitqCodeTable) {
        if (d.name == name) {
            return d.code;
        }
    }
    return std::nullopt;
}

// FITQ v1.0 phase multipliers (FORMAT.md §§6.2-6.3).
inline constexpr std::array<uint32_t, 4> kFitqSyAvK   = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
inline constexpr std::array<uint32_t, 4> kFitqSplitK0 = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
inline constexpr std::array<uint32_t, 4> kFitqSplitK1 = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

// ---- EXL3 Codebooks ----

enum class Exl3Codebook : uint8_t {
    Legacy3Inst = 0, // No marker present (FP16 path only)
    Mcg         = 1, // Marker .mcg = 0xCBAC1FED (FP16 path only)
    Mul1        = 2, // Marker .mul1 = 0x83DCD12D (INT8 & FP16 paths; supports half-bits 1.5/2.5/3.5)
};

inline constexpr uint32_t kExl3McgMarker     = 0xCBAC1FEDu;
inline constexpr uint32_t kExl3Mul1Marker    = 0x83DCD12Du;
inline constexpr double   kExl3CodebookScale = 1.24371088;

[[nodiscard]] constexpr std::string_view quant_format_name(QuantFormat fmt) noexcept {
    switch (fmt) {
        case QuantFormat::FRAC_Q4_256: return "FRAC_Q4_256";
        case QuantFormat::EXL3:        return "EXL3";
        case QuantFormat::FITQ_V1:     return "FITQ_V1";
        case QuantFormat::FITQ_V2:     return "FITQ_V2";
    }
    return "UNKNOWN";
}

[[nodiscard]] constexpr std::string_view compute_domain_name(ComputeDomain domain) noexcept {
    switch (domain) {
        case ComputeDomain::A8_W4_XMX:   return "A8_W4_XMX";
        case ComputeDomain::A8_W8_XMX:   return "A8_W8_XMX";
        case ComputeDomain::A16_W16_XMX: return "A16_W16_XMX";
    }
    return "UNKNOWN";
}

[[nodiscard]] constexpr std::string_view weight_basis_name(WeightBasis basis) noexcept {
    switch (basis) {
        case WeightBasis::NK_FracQ4G256:     return "NK_FracQ4G256";
        case WeightBasis::NK_RowMajorTiles:  return "NK_RowMajorTiles";
        case WeightBasis::KN_TensorCorePerm: return "KN_TensorCorePerm";
    }
    return "UNKNOWN";
}

[[nodiscard]] constexpr std::string_view exl3_codebook_name(Exl3Codebook cb) noexcept {
    switch (cb) {
        case Exl3Codebook::Legacy3Inst: return "3INST";
        case Exl3Codebook::Mcg:         return "mcg";
        case Exl3Codebook::Mul1:        return "mul1";
    }
    return "UNKNOWN";
}

// ---- Unified Rotation / Tensor / Activation / Kernel Contracts ----

struct RotationSpec {
    uint16_t rot_in           = 1;     // 1 = none; FITQ: pow2 16..4096; EXL3: 128
    uint16_t rot_out          = 1;     // 1 = none; FITQ: pow2 16..128;  EXL3: 128
    const void* in_signs      = nullptr; // FITQ: u32 bitfield (+-1); EXL3: fp16 suh[K]
    const void* out_signs     = nullptr; // FITQ: u32 bitfield (+-1); EXL3: fp16 svh[N]
    bool scale_before_in_had  = false; // false for FITQ, true for EXL3 (suh pre)
    bool scale_after_out_had  = false; // false for FITQ, true for EXL3 (svh post)
};

struct QuantTensor {
    QuantFormat format             = QuantFormat::FITQ_V1;
    WeightBasis basis              = WeightBasis::NK_RowMajorTiles;
    ComputeDomain preferred_domain = ComputeDomain::A8_W8_XMX;
    uint32_t out_features          = 0; // N
    uint32_t in_features           = 0; // K
    float unit                     = 1.0f;
    int32_t centre_q256            = 0; // FITQ s8-shifted c256' (0 for plain8); EXL3: 0 or mul1 bias
    const void* stream_ptr         = nullptr;
    const void* row_scales         = nullptr; // FITQ: fp16 s_row[N]; EXL3: nullptr
    const void* bias               = nullptr; // Optional fp16[N]
    RotationSpec rot{};
    // Format-specific descriptor (FracQ4G256Desc*, FitqCodeDesc*, EXL3 descriptor, or V2 ext).
    const void* codec_desc         = nullptr;
};

struct RotatedAct {
    ComputeDomain domain          = ComputeDomain::A8_W8_XMX;
    const void* data              = nullptr; // int8[M, K] (A8) or fp16[M, K] (A16)
    const float* tok_scale        = nullptr; // amax / 127 [M] (per-token) or [M, K/256] (QAT per-group)
    const int32_t* tok_sum_a      = nullptr; // sum_j a_j [M]
    const void* group_rowsum_bf16 = nullptr; // [M, K/256] unquantized BF16 group sum rs_bf16
    uint32_t M                    = 0;
    uint32_t K                    = 0;
    uint16_t act_group_size       = 0;       // 0 = per-token, 256 = QAT per-group
    const void* sign_key          = nullptr; // Shared sign_in / suh pointer for reuse
    const void* packed_a8 = nullptr; // optional [ceil(M/8), K/32, 16] short8 fragments
};

// Opaque backend queue handle (keeps public headers free of Level Zero / GPU deps).
struct CommandQueue;

class ILinearKernel {
public:
    virtual ~ILinearKernel() = default;

    [[nodiscard]] virtual bool supports(const QuantTensor& w) const noexcept = 0;

    virtual void prepare_weights(QuantTensor& /*w*/, CommandQueue& /*q*/) {}

    virtual void prepare_input(const void* x_bf16,
                               uint32_t M,
                               const RotationSpec& rot,
                               ComputeDomain domain,
                               RotatedAct& out,
                               CommandQueue& q) = 0;

    virtual void gemv(const RotatedAct& x,
                      const QuantTensor& w,
                      void* y_out,
                      CommandQueue& q) = 0;

    virtual void gemm(const RotatedAct& x,
                      const QuantTensor& w,
                      void* y_out,
                      CommandQueue& q) = 0;

    virtual void moe_group_linear(const RotatedAct& x,
                                  const QuantTensor* const* experts,
                                  const uint32_t* token_offsets,
                                  uint32_t num_active_experts,
                                  void* y_out,
                                  CommandQueue& q) = 0;
};

} // namespace ce
