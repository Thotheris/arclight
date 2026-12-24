#include "ce/model_config.hpp"
#include "ce/quant_backend.hpp"
#include "ce/spec_tree.hpp"
#include "ce/status.hpp"
#include "ce/telemetry.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <type_traits>

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL [line " << line << "]: " << expr << "\n";
        ++g_failures;
    }
}

#define CE_CHECK(expr) check((expr), #expr, __LINE__)

void test_status_result() {
    ce::Result<int> ok_val = 42;
    CE_CHECK(ok_val.has_value());
    CE_CHECK(static_cast<bool>(ok_val));
    CE_CHECK(ok_val.value() == 42);
    CE_CHECK(ok_val.value_or(-1) == 42);

    ce::Result<int> err_val = ce::Result<int>::err(
        ce::ErrorCode::UnsupportedVersion, "fitq.version", "expected 1");
    CE_CHECK(!err_val.has_value());
    CE_CHECK(err_val.error().code == ce::ErrorCode::UnsupportedVersion);
    CE_CHECK(err_val.error().field == "fitq.version");
    CE_CHECK(err_val.value_or(-1) == -1);
    CE_CHECK(err_val.error().format() == "UnsupportedVersion [fitq.version]: expected 1");

    ce::Result<void> ok_void = ce::Result<void>::ok();
    CE_CHECK(ok_void.has_value());
    ce::Result<void> err_void = ce::Result<void>::err(
        ce::ErrorCode::ShapeMismatch, "K", "not multiple of 128");
    CE_CHECK(!err_void.has_value());
    CE_CHECK(err_void.error().code == ce::ErrorCode::ShapeMismatch);
}

void test_muse_glimmer_config() {
    const auto cfg = ce::MuseGlimmerConfig::glimmer_1_5_30b();
    CE_CHECK(cfg.validate().has_value());
    CE_CHECK(cfg.validate_glimmer_1_5_30b().has_value());

    CE_CHECK(cfg.num_hidden_layers == 52);
    CE_CHECK(cfg.hidden_size == 6656);
    CE_CHECK(cfg.intermediate_size == 19968);
    CE_CHECK(cfg.num_attention_heads == 32);
    CE_CHECK(cfg.num_key_value_heads == 2);
    CE_CHECK(cfg.head_dim == 128);
    CE_CHECK(cfg.vocab_size == 202048);
    CE_CHECK(cfg.max_position_embeddings == 1048576);
    CE_CHECK(cfg.sliding_window == 2048);
    CE_CHECK(cfg.q_dim() == 4096);
    CE_CHECK(cfg.kv_dim() == 256);
    CE_CHECK(cfg.gqa_ratio() == 16);
    CE_CHECK(!cfg.tie_word_embeddings);
    CE_CHECK(!cfg.attention_bias);

    // 3:1 local/global NoPE schedule across all 52 layers.
    uint32_t local_count = 0;
    uint32_t global_count = 0;
    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const bool expect_global = (l % 4u) == 3u;
        CE_CHECK(cfg.layer_is_global_nope(l) == expect_global);
        CE_CHECK(cfg.layer_is_local(l) == !expect_global);
        if (expect_global) {
            CE_CHECK(cfg.layer_attention_type(l) == ce::AttentionType::Full);
            CE_CHECK(cfg.layer_rope_theta(l) == 0.0);
            ++global_count;
        } else {
            CE_CHECK(cfg.layer_attention_type(l) == ce::AttentionType::Sliding);
            CE_CHECK(cfg.layer_rope_theta(l) == 500000.0);
            ++local_count;
        }
    }
    CE_CHECK(local_count == 39 && cfg.num_local_layers() == 39);
    CE_CHECK(global_count == 13 && cfg.num_global_layers() == 13);

    // 3 distinct RMSNorm variants + epsilons.
    const auto embed_n = cfg.norm_spec(ce::NormSite::EmbedNorm);
    CE_CHECK(embed_n.variant == ce::RmsNormVariant::Scaleless && !embed_n.has_weight && embed_n.eps == 1e-5);
    const auto q_n = cfg.norm_spec(ce::NormSite::QNorm);
    CE_CHECK(q_n.variant == ce::RmsNormVariant::Scaleless && !q_n.has_weight && q_n.eps == 1e-5);
    const auto k_n = cfg.norm_spec(ce::NormSite::KNorm);
    CE_CHECK(k_n.variant == ce::RmsNormVariant::Scaleless && !k_n.has_weight && k_n.eps == 1e-5);

    const auto in_n = cfg.norm_spec(ce::NormSite::InputLayernorm);
    CE_CHECK(in_n.variant == ce::RmsNormVariant::CenteredOnePlusW && in_n.has_weight && in_n.pre_fold_one_plus_w && in_n.eps == 1e-5);
    const auto pre_ffn_n = cfg.norm_spec(ce::NormSite::PreFeedforwardLayernorm);
    CE_CHECK(pre_ffn_n.variant == ce::RmsNormVariant::CenteredOnePlusW && pre_ffn_n.has_weight && pre_ffn_n.pre_fold_one_plus_w && pre_ffn_n.eps == 1e-5);

    const auto post_attn_n = cfg.norm_spec(ce::NormSite::PostAttentionLayernorm);
    CE_CHECK(post_attn_n.variant == ce::RmsNormVariant::CenteredOnePlusW && post_attn_n.has_weight && post_attn_n.pre_fold_one_plus_w && post_attn_n.eps == 1e-8);
    const auto post_ffn_n = cfg.norm_spec(ce::NormSite::PostFeedforwardLayernorm);
    CE_CHECK(post_ffn_n.variant == ce::RmsNormVariant::CenteredOnePlusW && post_ffn_n.has_weight && post_ffn_n.pre_fold_one_plus_w && post_ffn_n.eps == 1e-8);

    const auto final_n = cfg.norm_spec(ce::NormSite::FinalNorm);
    CE_CHECK(final_n.variant == ce::RmsNormVariant::StandardW && final_n.has_weight && !final_n.pre_fold_one_plus_w && final_n.eps == 1e-5);

    // Exact scalars.
    CE_CHECK(cfg.qk_scale_factor == 3.87);
    CE_CHECK(std::abs(cfg.output_multiplier - (1.0 / std::sqrt(26.0))) < 1e-15);
    CE_CHECK(cfg.final_logit_softcapping == 20.0);
    CE_CHECK(std::abs(cfg.combined_q_sdpa_scale() - (3.87 / std::sqrt(128.0))) < 1e-12);

    // Exact parameter census (verified against BF16 safetensors headers).
    CE_CHECK(cfg.embed_params() == 1344831488ULL);
    CE_CHECK(cfg.lm_head_params() == 1344831488ULL);
    CE_CHECK(cfg.per_layer_attn_params() == 85196800ULL);
    CE_CHECK(cfg.per_layer_mlp_params() == 398721024ULL);
    CE_CHECK(cfg.total_norm_params() == 1391104ULL);
    CE_CHECK(cfg.active_linear_params_per_token() == 26508558336ULL);
    CE_CHECK(cfg.total_lm_params() == 27854780928ULL);

    // Exact KV cache bytes for local windows and global attention.
    CE_CHECK(cfg.local_swa_kv_bytes(1048576, ce::KvFormat::BF16) == 81788928ULL); // 78.00 MiB
    CE_CHECK(cfg.global_kv_bytes_per_token(ce::KvFormat::BF16) == 13312ULL);
    CE_CHECK(cfg.global_kv_bytes_per_token(ce::KvFormat::FP8_E4M3) == 6656ULL);
    CE_CHECK(cfg.global_kv_bytes_per_token(ce::KvFormat::Q4_gs32) == 4160ULL);

    CE_CHECK(cfg.kv_cache_bytes(4096, ce::KvFormat::BF16) == 136314880ULL);     // 130.00 MiB
    CE_CHECK(cfg.kv_cache_bytes(32768, ce::KvFormat::BF16) == 517996544ULL);    // 494.00 MiB
    CE_CHECK(cfg.kv_cache_bytes(131072, ce::KvFormat::BF16) == 1826619392ULL);  // 1742.00 MiB
    CE_CHECK(cfg.kv_cache_bytes(1048576, ce::KvFormat::BF16) == 14040432640ULL);// 13.08 GiB

    CE_CHECK(cfg.kv_cache_bytes(4096, ce::KvFormat::FP8_E4M3) == 68157440ULL);   // 65.00 MiB
    CE_CHECK(cfg.kv_cache_bytes(131072, ce::KvFormat::FP8_E4M3) == 913309696ULL);// 871.00 MiB

    // Hybrid: BF16 SWA-2048 + Q4_gs32 global.
    CE_CHECK(cfg.kv_cache_bytes(4096, ce::KvFormat::BF16, ce::KvFormat::Q4_gs32) == 98828288ULL);    // 94.25 MiB
    CE_CHECK(cfg.kv_cache_bytes(32768, ce::KvFormat::BF16, ce::KvFormat::Q4_gs32) == 218103808ULL);  // 208.00 MiB
    CE_CHECK(cfg.kv_cache_bytes(131072, ce::KvFormat::BF16, ce::KvFormat::Q4_gs32) == 627048448ULL); // 598.00 MiB
    CE_CHECK(cfg.kv_cache_bytes(1048576, ce::KvFormat::BF16, ce::KvFormat::Q4_gs32) == 4443865088ULL);// 4.14 GiB

    // Rotated Q4_g64 (H_128 * D, 72 B/token-head for K or V, 18 B per 32 elems).
    CE_CHECK(cfg.q4_g64_bytes_per_token_head() == 72ULL);
    CE_CHECK(cfg.global_kv_bytes_per_token(ce::KvFormat::Q4_g64) == 3744ULL);
    CE_CHECK(cfg.global_kv_bytes_per_token(ce::KvFormat::Q4_g64) < cfg.global_kv_bytes_per_token(ce::KvFormat::Q4_gs32));
    CE_CHECK(cfg.rotated_q4_g64_kv_bytes(4096) == 97124352ULL);       // 92.62 MiB (78 MiB SWA + 14.62 MiB global)
    CE_CHECK(cfg.rotated_q4_g64_kv_bytes(32768) == 204472320ULL);     // 195.00 MiB
    CE_CHECK(cfg.rotated_q4_g64_kv_bytes(131072) == 572522496ULL);    // 546.00 MiB
    CE_CHECK(cfg.rotated_q4_g64_kv_bytes(1048576) == 4007657472ULL);  // 3.73 GiB (3.66 GiB global + 78 MiB SWA)
    CE_CHECK(cfg.kv_cache_bytes(1048576, ce::KvFormat::Q4_g64) == 3948871680ULL); // 3.68 GiB uniform Q4_g64
    CE_CHECK(cfg.rotated_q4_g64_kv_bytes(1048576) < cfg.kv_cache_bytes(1048576, ce::KvFormat::BF16, ce::KvFormat::Q4_gs32));
    CE_CHECK(cfg.kv_cache_bytes(1048576, ce::KvFormat::Q4_g64) < cfg.kv_cache_bytes(1048576, ce::KvFormat::FP8_E4M3));

    // SWA capping below window boundary.
    CE_CHECK(cfg.local_swa_kv_bytes(100, ce::KvFormat::BF16) == 39ULL * 100ULL * 512ULL * 2ULL);
    CE_CHECK(cfg.local_swa_kv_bytes(2048, ce::KvFormat::BF16) == cfg.local_swa_kv_bytes(4096, ce::KvFormat::BF16));
}

void test_negative_config_validation() {
    auto bad_hidden = ce::MuseGlimmerConfig::glimmer_1_5_30b();
    bad_hidden.hidden_size = 6657; // not 128-aligned
    CE_CHECK(!bad_hidden.validate().has_value());

    auto bad_inter = ce::MuseGlimmerConfig::glimmer_1_5_30b();
    bad_inter.intermediate_size = 19904; // not 128-aligned
    CE_CHECK(!bad_inter.validate().has_value());

    auto bad_layers = ce::MuseGlimmerConfig::glimmer_1_5_30b();
    bad_layers.num_hidden_layers = 50; // not divisible by 4
    CE_CHECK(!bad_layers.validate().has_value());

    auto bad_schedule = ce::MuseGlimmerConfig::glimmer_1_5_30b();
    bad_schedule.local_layers_per_group = 4; // breaks 3:1 schedule
    CE_CHECK(!bad_schedule.validate().has_value());

    auto bad_gqa = ce::MuseGlimmerConfig::glimmer_1_5_30b();
    bad_gqa.num_key_value_heads = 3; // 32 % 3 != 0
    CE_CHECK(!bad_gqa.validate().has_value());

    auto bad_post_eps = ce::MuseGlimmerConfig::glimmer_1_5_30b();
    bad_post_eps.post_norm_eps = 1e-5; // conflated with rms_norm_eps
    CE_CHECK(!bad_post_eps.validate().has_value());

    auto bad_rope = ce::MuseGlimmerConfig::glimmer_1_5_30b();
    bad_rope.rope_theta = 0.0;
    CE_CHECK(!bad_rope.validate().has_value());

    auto bad_mult = ce::MuseGlimmerConfig::glimmer_1_5_30b();
    bad_mult.output_multiplier = 0.25;
    CE_CHECK(!bad_mult.validate().has_value());

    auto bad_bias = ce::MuseGlimmerConfig::glimmer_1_5_30b();
    bad_bias.attention_bias = true;
    CE_CHECK(!bad_bias.validate().has_value());

    auto bad_tok = ce::MuseGlimmerConfig::glimmer_1_5_30b();
    bad_tok.image_token_id = bad_tok.vocab_size;
    CE_CHECK(!bad_tok.validate().has_value());
}

void test_fitq_code_table_and_quant_contracts() {
    for (const auto& d : ce::kFitqCodeTable) {
        if (d.family == ce::FitqFamily::Plain8) {
            CE_CHECK(d.tile_bytes == 256);
            CE_CHECK(d.c256 == 32768);
            CE_CHECK(d.c256_s8 == 0);
            CE_CHECK(d.needs_xor80);
        } else {
            CE_CHECK(d.tile_bytes == static_cast<uint16_t>(d.W) * 4u);
            CE_CHECK(d.kS == static_cast<uint8_t>(d.kS_c + 4u * d.f));
            CE_CHECK(d.W == static_cast<uint8_t>(d.W_c + d.W_f));
            if (d.needs_xor80) {
                CE_CHECK(d.c256_s8 == d.c256 - 32768);
            } else {
                CE_CHECK(d.q_max <= 127);
                CE_CHECK(d.c256_s8 == d.c256);
            }
        }
        const auto parsed = ce::parse_fitq_code(d.name);
        CE_CHECK(parsed.has_value() && *parsed == d.code);
    }

    // Specific FITQ invariants required by spec.
    const auto& plain8 = ce::fitq_code_desc(ce::FitqCode::Plain8);
    CE_CHECK(plain8.c256_s8 == 0 && plain8.needs_xor80);

    const auto& t1p5 = ce::fitq_code_desc(ce::FitqCode::T1p5);
    CE_CHECK(t1p5.family == ce::FitqFamily::SyAv);
    CE_CHECK(t1p5.L == 32 && t1p5.kS == 6 && t1p5.W == 12 && t1p5.tile_bytes == 48);
    CE_CHECK(t1p5.reserved_1x);

    const auto& t3p5 = ce::fitq_code_desc(ce::FitqCode::T3p5);
    CE_CHECK(t3p5.family == ce::FitqFamily::SplitQ2);
    CE_CHECK(!t3p5.needs_xor80 && t3p5.q_max == 42 && t3p5.c256_s8 == 5376);

    const auto& t4 = ce::fitq_code_desc(ce::FitqCode::T4);
    CE_CHECK(t4.family == ce::FitqFamily::SplitQ3);
    CE_CHECK(!t4.needs_xor80 && t4.q_max == 57 && t4.c256_s8 == 7296);

    const auto& t5 = ce::fitq_code_desc(ce::FitqCode::T5);
    CE_CHECK(t5.needs_xor80 && t5.q_max == 229 && t5.c256_s8 == -3456 && t5.tile_bytes == 160);

    const auto& t6 = ce::fitq_code_desc(ce::FitqCode::T6);
    CE_CHECK(t6.needs_xor80 && t6.q_max == 225 && t6.c256_s8 == -3968 && t6.tile_bytes == 192);

    CE_CHECK(!ce::parse_fitq_code("t99").has_value());

    // EXL3 marker sanity.
    CE_CHECK(ce::kExl3McgMarker == 0xCBAC1FEDu);
    CE_CHECK(ce::kExl3Mul1Marker == 0x83DCD12Du);

    // FRAC_Q4_256 (Meta INT4 QAT) & A8_W4_XMX contracts.
    CE_CHECK(ce::quant_format_name(ce::QuantFormat::FRAC_Q4_256) == "FRAC_Q4_256");
    CE_CHECK(ce::compute_domain_name(ce::ComputeDomain::A8_W4_XMX) == "A8_W4_XMX");
    CE_CHECK(ce::weight_basis_name(ce::WeightBasis::NK_FracQ4G256) == "NK_FracQ4G256");

    ce::FracQ4G256Desc qat_desc{};
    CE_CHECK(qat_desc.group_size == 256);
    CE_CHECK(qat_desc.low_nibble_even_col);
    CE_CHECK(qat_desc.corr_bf16 == nullptr);
    CE_CHECK(qat_desc.weight_scale_f16 == nullptr);

    ce::RotatedAct act{};
    CE_CHECK(act.group_rowsum_bf16 == nullptr);
    CE_CHECK(act.act_group_size == 0);
    act.domain = ce::ComputeDomain::A8_W4_XMX;
    act.act_group_size = qat_desc.group_size;
    CE_CHECK(act.act_group_size == 256);
}

ce::WideTreePlan make_chain_tree(uint32_t m) {
    ce::WideTreePlan plan{};
    plan.m = m;
    plan.parent[0] = -1;
    plan.depth[0] = 0;
    plan.anc_mask[0] = 1u;
    plan.tokens[0] = 100;
    for (uint32_t i = 1; i < m; ++i) {
        plan.parent[i] = static_cast<int8_t>(i - 1u);
        plan.depth[i] = static_cast<uint8_t>(i);
        plan.anc_mask[i] = plan.anc_mask[i - 1u] | (1u << i);
        plan.tokens[i] = static_cast<int32_t>(100u + i);
    }
    return plan;
}

ce::WideTreePlan make_branching_tree(uint32_t m) {
    ce::WideTreePlan plan{};
    plan.m = m;
    plan.parent[0] = -1;
    plan.depth[0] = 0;
    plan.anc_mask[0] = 1u;
    plan.tokens[0] = 42;
    // Build a 3-way wide root frontier with deeper branches.
    for (uint32_t i = 1; i < m; ++i) {
        const uint32_t p = (i <= 3) ? 0u : ((i - 1u) / 2u);
        plan.parent[i] = static_cast<int8_t>(p);
        plan.depth[i] = static_cast<uint8_t>(plan.depth[p] + 1u);
        plan.anc_mask[i] = plan.anc_mask[p] | (1u << i);
        plan.tokens[i] = static_cast<int32_t>(1000u + i);
    }
    return plan;
}

void test_wide_tree_plan_contracts() {
    CE_CHECK(ce::kMaxTreeRows == 32);
    CE_CHECK(ce::kMaxTreeDepth == 15);
    CE_CHECK(std::is_trivially_copyable_v<ce::WideTreePlan>);
    CE_CHECK(std::is_standard_layout_v<ce::WideTreePlan>);

    ce::WideTreePlan defaults{};
    CE_CHECK(defaults.scoring_mode == ce::TreeScoringMode::BestFirstTemp);
    CE_CHECK(defaults.tree_temp == 1.4f);
    CE_CHECK(defaults.ze_beta == 0.25f);
    CE_CHECK(ce::tree_scoring_mode_name(ce::TreeScoringMode::BestFirstTemp) == "BestFirstTemp");
    CE_CHECK(ce::tree_scoring_mode_name(ce::TreeScoringMode::ZeroEntropyGumbel) == "ZeroEntropyGumbel");

    // Valid W=15 (m=16) linear chain (depth 0..15).
    const ce::WideTreePlan w15_chain = make_chain_tree(16);
    CE_CHECK(w15_chain.validate().has_value());

    // Valid W=23 (m=24) branching wide tree with ZeroEntropyGumbel scoring.
    ce::WideTreePlan w23 = make_branching_tree(24);
    w23.scoring_mode = ce::TreeScoringMode::ZeroEntropyGumbel;
    CE_CHECK(w23.validate().has_value());

    // Valid W=31 (m=32) max-size tree exercising bit 31 of anc_mask.
    const ce::WideTreePlan w31 = make_branching_tree(32);
    CE_CHECK((w31.anc_mask[31] & (1u << 31)) != 0u);
    CE_CHECK(w31.validate().has_value());

    // Negative: m == 0 and m > 32.
    ce::WideTreePlan bad_m0 = w23;
    bad_m0.m = 0;
    CE_CHECK(!bad_m0.validate().has_value());

    ce::WideTreePlan bad_m33 = w23;
    bad_m33.m = 33;
    CE_CHECK(!bad_m33.validate().has_value());

    // Negative: bad root invariants.
    ce::WideTreePlan bad_root_p = w15_chain;
    bad_root_p.parent[0] = 0;
    CE_CHECK(!bad_root_p.validate().has_value());

    ce::WideTreePlan bad_root_d = w15_chain;
    bad_root_d.depth[0] = 1;
    CE_CHECK(!bad_root_d.validate().has_value());

    ce::WideTreePlan bad_root_m = w15_chain;
    bad_root_m.anc_mask[0] = 3u;
    CE_CHECK(!bad_root_m.validate().has_value());

    // Negative: cycle / non-increasing parent.
    ce::WideTreePlan bad_self_cycle = w23;
    bad_self_cycle.parent[5] = 5;
    CE_CHECK(!bad_self_cycle.validate().has_value());

    ce::WideTreePlan bad_fwd_parent = w23;
    bad_fwd_parent.parent[5] = 6;
    CE_CHECK(!bad_fwd_parent.validate().has_value());

    ce::WideTreePlan bad_neg_parent = w23;
    bad_neg_parent.parent[5] = -1;
    CE_CHECK(!bad_neg_parent.validate().has_value());

    // Negative: wrong anc_mask.
    ce::WideTreePlan bad_mask_missing_anc = w23;
    bad_mask_missing_anc.anc_mask[10] ^= 1u;
    CE_CHECK(!bad_mask_missing_anc.validate().has_value());

    ce::WideTreePlan bad_mask_missing_self = w23;
    bad_mask_missing_self.anc_mask[10] &= ~(1u << 10);
    CE_CHECK(!bad_mask_missing_self.validate().has_value());

    // Negative: depth > 15 and depth mismatch.
    const ce::WideTreePlan bad_deep_chain = make_chain_tree(17);
    CE_CHECK(!bad_deep_chain.validate().has_value());

    ce::WideTreePlan bad_depth_mismatch = w23;
    bad_depth_mismatch.depth[4] = static_cast<uint8_t>(bad_depth_mismatch.depth[4] + 1u);
    CE_CHECK(!bad_depth_mismatch.validate().has_value());

    // Negative: invalid temperatures / weights.
    ce::WideTreePlan bad_temp = w23;
    bad_temp.tree_temp = 0.0f;
    CE_CHECK(!bad_temp.validate().has_value());

    ce::WideTreePlan bad_beta = w23;
    bad_beta.ze_beta = -0.1f;
    CE_CHECK(!bad_beta.validate().has_value());
}

void test_telemetry_gating() {
    CE_CHECK(ce::kDefaultLiveBlocks.size() == 4);
    CE_CHECK(ce::kDefaultLiveBlocks[0] == 14u);
    CE_CHECK(ce::kDefaultLiveBlocks[1] == 15u);
    CE_CHECK(ce::kDefaultLiveBlocks[2] == 19u);
    CE_CHECK(ce::kDefaultLiveBlocks[3] == 51u);

    CE_CHECK(sizeof(ce::TapRecordHeader) == 64);
    CE_CHECK(std::is_trivially_copyable_v<ce::TapRecordHeader>);
    CE_CHECK(std::is_standard_layout_v<ce::TapRecordHeader>);

    ce::TelemetryGuard guard;
    CE_CHECK(guard.plan() == ce::TelemetryPlan::Production);
    CE_CHECK(!guard.enabled());

#if CE_ENABLE_TELEMETRY
    CE_CHECK(ce::kTelemetryCompiledIn);
    CE_CHECK(ce::TelemetryGuard::compiled_in());
    guard.set_plan(ce::TelemetryPlan::LiveSample);
    CE_CHECK(guard.plan() == ce::TelemetryPlan::LiveSample);
    CE_CHECK(guard.enabled());
    guard.note_drop();
    CE_CHECK(guard.dropped_samples == 1);
#else
    CE_CHECK(!ce::kTelemetryCompiledIn);
    CE_CHECK(!ce::TelemetryGuard::compiled_in());
    CE_CHECK(std::is_empty_v<ce::TelemetryGuard>);
    guard.set_plan(ce::TelemetryPlan::LiveSample);
    CE_CHECK(guard.plan() == ce::TelemetryPlan::Production);
    CE_CHECK(!guard.enabled());
#endif
}

} // namespace

int main() {
    test_status_result();
    test_muse_glimmer_config();
    test_negative_config_validation();
    test_fitq_code_table_and_quant_contracts();
    test_wide_tree_plan_contracts();
    test_telemetry_gating();

    if (g_failures != 0) {
        std::cerr << g_failures << " test check(s) failed\n";
        return 1;
    }

    std::cout << "test_contracts PASSED (mode="
              << (ce::kTelemetryCompiledIn ? "diagnostic" : "release") << ")\n";
    return 0;
}
