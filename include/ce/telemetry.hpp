#pragma once

#include <array>
#include <cstdint>
#include <string_view>
#include <type_traits>

#ifndef CE_ENABLE_TELEMETRY
#define CE_ENABLE_TELEMETRY 0
#endif

namespace ce {

inline constexpr bool kTelemetryCompiledIn = (CE_ENABLE_TELEMETRY != 0);

enum class TelemetryPlan : uint8_t {
    Production   = 0, // Zero instrumentation, identical to release build
    LiveSample   = 1, // Bounded ring -> BCS DMA -> drop-on-full AF_UNIX ITAP/ITOK
    Verification = 2, // Lossless fixed-span A/B/C capture
    Profiling    = 3, // Separate timestamped / external profiler run
    Intervention = 4, // Isolated scratch/KV patch experiment
};

enum class TapPoint : uint8_t {
    Embedding = 0,
    EmbedNorm,
    PreAttnNorm,
    QNorm,
    KNorm,
    QPostScaleRope,
    KPostRope,
    VProj,
    KvWrite,
    KvReadback,
    AttnPreGate,
    AttnGate,
    AttnPostGate,
    OProj,
    PostAttnNorm,
    AttnResidual,
    PreFfnNorm,
    MlpGate,
    MlpUp,
    MlpSwiglu,
    MlpDown,
    PostFfnNorm,
    MlpResidual,
    FinalNorm,
    LogitsRaw,
    LogitsSoftcapped,
};

enum class TapPhase : uint8_t {
    Prefill = 0,
    Decode  = 1,
    Verify  = 2,
    Draft   = 3,
};

enum class TapDType : uint8_t {
    BF16  = 0,
    FP16  = 1,
    FP32  = 2,
    INT8  = 3,
    UINT8 = 4,
    INT32 = 5,
};

// Default cheap live preset (0-based block IDs): local/global transition,
// early-middle global block, and final readout boundary.
inline constexpr std::array<uint32_t, 4> kDefaultLiveBlocks = {14u, 15u, 19u, 51u};

inline constexpr uint32_t kTapMagicItap      = 0x50415449u; // "ITAP" LE
inline constexpr uint32_t kTapMagicItok      = 0x4B4F5449u; // "ITOK" LE
inline constexpr uint16_t kTapHeaderVersion  = 1u;
inline constexpr uint16_t kTapNonBlockId     = 0xFFFFu;

namespace tap_flags {
inline constexpr uint8_t kCommitted   = 1u << 0;
inline constexpr uint8_t kSpeculative = 1u << 1;
inline constexpr uint8_t kPrefixHit   = 1u << 2;
inline constexpr uint8_t kHasNonFinite = 1u << 3;
} // namespace tap_flags

// Fixed 64-byte POD wire header for ITAP/ITOK streaming and A/B/C replay records.
struct alignas(8) TapRecordHeader {
    uint32_t magic          = kTapMagicItap;
    uint16_t header_version = kTapHeaderVersion;
    uint16_t header_bytes   = 64u;
    uint64_t session_id     = 0;
    uint64_t sample_seq     = 0;
    uint32_t sequence_id    = 0;
    uint32_t logical_pos    = 0;
    int32_t  token_id       = -1;
    uint16_t block_id       = kTapNonBlockId;
    uint8_t  visit          = 0;
    uint8_t  flags          = 0;
    TapPhase phase          = TapPhase::Decode;
    TapPoint point          = TapPoint::MlpResidual;
    TapDType dtype          = TapDType::BF16;
    uint8_t  rank           = 1;
    uint32_t dim0           = 0;
    uint32_t dim1           = 0;
    uint32_t payload_bytes  = 0;
    uint32_t reserved       = 0;
};

static_assert(sizeof(TapRecordHeader) == 64, "TapRecordHeader must be exactly 64 bytes");
static_assert(std::is_trivially_copyable_v<TapRecordHeader>, "TapRecordHeader must be trivially copyable");
static_assert(std::is_standard_layout_v<TapRecordHeader>, "TapRecordHeader must be standard layout");

[[nodiscard]] constexpr std::string_view telemetry_plan_name(TelemetryPlan plan) noexcept {
    switch (plan) {
        case TelemetryPlan::Production:   return "Production";
        case TelemetryPlan::LiveSample:   return "LiveSample";
        case TelemetryPlan::Verification: return "Verification";
        case TelemetryPlan::Profiling:    return "Profiling";
        case TelemetryPlan::Intervention: return "Intervention";
    }
    return "Unknown";
}

[[nodiscard]] constexpr std::string_view tap_point_name(TapPoint point) noexcept {
    switch (point) {
        case TapPoint::Embedding:        return "Embedding";
        case TapPoint::EmbedNorm:        return "EmbedNorm";
        case TapPoint::PreAttnNorm:      return "PreAttnNorm";
        case TapPoint::QNorm:            return "QNorm";
        case TapPoint::KNorm:            return "KNorm";
        case TapPoint::QPostScaleRope:   return "QPostScaleRope";
        case TapPoint::KPostRope:        return "KPostRope";
        case TapPoint::VProj:            return "VProj";
        case TapPoint::KvWrite:          return "KvWrite";
        case TapPoint::KvReadback:       return "KvReadback";
        case TapPoint::AttnPreGate:      return "AttnPreGate";
        case TapPoint::AttnGate:         return "AttnGate";
        case TapPoint::AttnPostGate:     return "AttnPostGate";
        case TapPoint::OProj:            return "OProj";
        case TapPoint::PostAttnNorm:     return "PostAttnNorm";
        case TapPoint::AttnResidual:     return "AttnResidual";
        case TapPoint::PreFfnNorm:       return "PreFfnNorm";
        case TapPoint::MlpGate:          return "MlpGate";
        case TapPoint::MlpUp:            return "MlpUp";
        case TapPoint::MlpSwiglu:        return "MlpSwiglu";
        case TapPoint::MlpDown:          return "MlpDown";
        case TapPoint::PostFfnNorm:      return "PostFfnNorm";
        case TapPoint::MlpResidual:      return "MlpResidual";
        case TapPoint::FinalNorm:        return "FinalNorm";
        case TapPoint::LogitsRaw:        return "LogitsRaw";
        case TapPoint::LogitsSoftcapped: return "LogitsSoftcapped";
    }
    return "Unknown";
}

#if CE_ENABLE_TELEMETRY

struct TelemetryGuard {
    TelemetryPlan active_plan = TelemetryPlan::Production;
    uint64_t dropped_samples  = 0;

    [[nodiscard]] static constexpr bool compiled_in() noexcept { return true; }

    [[nodiscard]] constexpr TelemetryPlan plan() const noexcept { return active_plan; }

    [[nodiscard]] constexpr bool enabled() const noexcept {
        return active_plan != TelemetryPlan::Production;
    }

    constexpr void set_plan(TelemetryPlan p) noexcept { active_plan = p; }
    constexpr void note_drop() noexcept { ++dropped_samples; }
};

#else

// Zero-state empty guard compiled out completely when CE_ENABLE_TELEMETRY == 0.
struct TelemetryGuard {
    [[nodiscard]] static constexpr bool compiled_in() noexcept { return false; }
    [[nodiscard]] static constexpr TelemetryPlan plan() noexcept {
        return TelemetryPlan::Production;
    }
    [[nodiscard]] static constexpr bool enabled() noexcept { return false; }
    constexpr void set_plan(TelemetryPlan) noexcept {}
    constexpr void note_drop() noexcept {}
};

static_assert(std::is_empty_v<TelemetryGuard>, "TelemetryGuard must be empty in release builds");

#endif

} // namespace ce
