#pragma once
#include "model/glimmer_runner.hpp"
namespace ce {
#if CE_ENABLE_TELEMETRY
void test_faults(GlimmerRunner &, std::span<const uint32_t>);
std::array<uint32_t, 3> replay_abc(std::shared_ptr<ze::ZeContext>, const Manifest &, const Manifest &,
                                   std::span<const uint32_t>, KvFormat);
#endif
} // namespace ce
