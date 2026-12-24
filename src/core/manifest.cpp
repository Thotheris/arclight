#include "core/manifest.hpp"
#include "core/json_min.hpp"
#include "ce/model_config.hpp"

namespace ce {
namespace {
constexpr auto model = MuseGlimmerConfig::glimmer_1_5_30b();
constexpr uint32_t h = model.hidden_size, inter = model.intermediate_size, vocab = model.vocab_size;
[[noreturn]] void invalid(std::string_view key, std::string_view msg) {
    throw Error::make(ErrorCode::InvalidConfig, key, msg);
}
bool check_config(const json::Value& cfg) {
    bool draft = cfg.find("dflash_config");
    if (draft) {
        auto& arch = cfg.at("architectures").array();
        auto& d = cfg.at("dflash_config");
        if (arch.size() != 1 || arch[0].str() != "DFlash2DraftModel" || d.at("conv_group_size").u64() != 16 ||
            d.at("conv_kernel_size").u64() != 2 || d.at("selector_rank").u64() != 256 ||
            d.at("target_layer_ids").array().size() != 5 || d.at("block_size").u64() != 16 ||
            d.at("selector_top_k").u64() != 16 || d.at("mask_token_id").u64() != 201818)
            invalid("dflash_config", "unsupported assistant geometry");
        for (size_t i = 0; i < 5; ++i)
            if (d.at("target_layer_ids").array()[i].u64() != 1 + 12 * i)
                invalid("target_layer_ids", "unexpected DFlash2 target layers");
    } else if (cfg.at("model_type").str() != "muse_glimmer")
        invalid("model_type", "expected Muse Glimmer");
    const auto& c = draft ? cfg : cfg.at("text_config");
    if (c.at("hidden_size").u64() != h || c.at("intermediate_size").u64() != inter ||
        c.at("num_hidden_layers").u64() != (draft ? 5 : model.num_hidden_layers) ||
        c.at("vocab_size").u64() != vocab || c.at("num_attention_heads").u64() != model.num_attention_heads ||
        c.at("head_dim").u64() != model.head_dim ||
        c.at("num_key_value_heads").u64() != (draft ? 8 : model.num_key_value_heads))
        invalid("config.json", "incorrect Muse Glimmer geometry");
    return draft;
}
void inventory(const Safetensors& files, const Manifest& m, bool draft) {
    size_t used = 0;
    auto dense = [&](const std::string& key, Shape shape, std::string_view type = "BF16") {
        files.at(key).require(key, type, shape);
        ++used;
    };
    auto linear = [&](const std::string& key, uint32_t n, uint32_t k) {
        if (!m.qat.empty()) {
            auto it = m.qat.find(key);
            if (it == m.qat.end() || it->second.n != n || it->second.k != k)
                invalid(key, "missing or malformed QAT layer");
            used += 3;
        } else if (!m.exl3.empty()) {
            auto it = m.exl3.find(key);
            if (it == m.exl3.end() || it->second.n != (n + 127) / 128 * 128 || it->second.k != k)
                invalid(key, "missing or malformed EXL3 layer");
            used += 3 + (it->second.codebook != Exl3Codebook::Legacy3Inst);
        } else
            dense(key + ".weight", {n, k});
    };
    const std::string root = draft ? "" : "model.language_model.";
    dense(root + "norm.weight", {h});
    if (draft) {
        linear("fc", h, 5 * h);
        dense("hidden_norm.weight", {h});
        dense("candidate_selector.hidden_projection.weight", {256, h}, m.exl3.empty() ? "BF16" : "F16");
        dense("candidate_selector.predecessor_codebook", {vocab, 256});
        dense("candidate_selector.successor_codebook", {vocab, 256});
    } else {
        if (m.qat.empty())
            dense(root + "embed_tokens.weight", {vocab, h});
        else
            linear(root + "embed_tokens", vocab, h);
        linear("lm_head", vocab, h);
    }
    const uint32_t q = model.q_dim(), kv = draft ? 1024 : model.kv_dim();
    for (unsigned i = 0; i < (draft ? 5 : model.num_hidden_layers); ++i) {
        auto l = root + "layers." + std::to_string(i) + ".";
        auto a = l + "self_attn.";
        dense(l + "input_layernorm.weight", {h});
        dense(l + "post_attention_layernorm.weight", {h});
        linear(a + "q_proj", q, h);
        linear(a + "k_proj", kv, h);
        linear(a + "v_proj", kv, h);
        linear(a + "o_proj", h, q);
        linear(l + "mlp.gate_proj", inter, h);
        linear(l + "mlp.up_proj", inter, h);
        linear(l + "mlp.down_proj", h, inter);
        if (draft) {
            dense(a + "q_norm.weight", {model.head_dim});
            dense(a + "k_norm.weight", {model.head_dim});
            for (auto conv : {"attention_conv.", "mlp_conv."}) {
                dense(l + conv + "base_kernel", {2, 2, h});
                linear(l + conv + "kernel_projection", h / 4, h);
            }
        } else {
            linear(a + "gate_proj", q, h);
            dense(l + "pre_feedforward_layernorm.weight", {h});
            dense(l + "post_feedforward_layernorm.weight", {h});
        }
    }
    if (used != m.text.size()) invalid("inventory", "unexpected text tensors");
}
} // namespace
std::string_view Manifest::format_name() const {
    switch (format) {
    case CheckpointFormat::BF16:
        return "BF16";
    case CheckpointFormat::FRAC_Q4_256:
        return "FRAC_Q4_256";
    case CheckpointFormat::EXL3:
        return "EXL3";
    case CheckpointFormat::DFlash2:
        return "DFlash2";
    }
    return "unknown";
}
Result<Manifest> Manifest::open(const std::filesystem::path& dir) try {
    auto config = json::read(dir / "config.json");
    bool draft = check_config(config);
    auto files = Safetensors::open(dir);
    if (!files) return files.error();
    Manifest out;
    bool qat = std::filesystem::exists(dir / "qat_quantization_spec.json") ||
               std::filesystem::exists(dir / "packed_quant_config.json");
    bool exl = std::filesystem::exists(dir / "quantization_config.json");
    if (exl && qat) invalid("checkpoint", "conflicting formats");
    // DBlaze-P8 explicitly stores null here for its dense BF16 export.
    if (const auto* quant = config.find("quantization_config")) {
        if (std::holds_alternative<std::nullptr_t>(quant->data)) {
            if (qat || exl) invalid("quantization_config", "inconsistent quantization format");
        } else {
            if ((!qat && !exl) || quant->at("quant_method").str() != (qat ? "fractional_q4" : "exl3"))
                invalid("quant_method", "inconsistent quantization format");
            if (qat && (quant->at("group_size").u64() != 256 || quant->at("bits").u64() != 4))
                invalid("quantization_config", "inconsistent QAT geometry");
        }
    }
    if (qat) {
        auto layers = read_qat(dir, *files);
        if (!layers) return layers.error();
        out.qat = std::move(*layers);
        out.format = CheckpointFormat::FRAC_Q4_256;
    } else if (exl) {
        auto layers = read_exl3(dir, *files);
        if (!layers) return layers.error();
        out.exl3 = std::move(*layers);
        out.format = CheckpointFormat::EXL3;
    }
    if (draft) out.format = CheckpointFormat::DFlash2;
    for (auto& [name, t] : files->all()) {
        auto size = t.bytes.size();
        if (is_vision(name)) {
            ++out.vision_count;
            out.vision_bytes += size;
            continue;
        }
        out.text.emplace(name, t);
        out.text_bytes += size;
        // One row lookup for embeddings and predecessor codes. Markers are load-only.
        if (name.starts_with("model.language_model.embed_tokens.") ||
            name == "candidate_selector.predecessor_codebook")
            size /= vocab;
        if (!name.ends_with(".mcg") && !name.ends_with(".mul1")) out.active_bytes += size;
    }
    inventory(*files, out, draft);
    out.owner = std::move(*files);
    return out;
} catch (const Error& e) {
    return e;
} catch (const std::filesystem::filesystem_error& e) {
    return Result<Manifest>::err(ErrorCode::IoError, dir.string(), e.what());
}
} // namespace ce
