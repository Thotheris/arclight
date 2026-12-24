#include "core/qat_reader.hpp"
#include "core/json_min.hpp"

namespace ce {
Result<QatLayers> read_qat(const std::filesystem::path& dir, const Safetensors& files) try {
    auto spec = json::read(dir / "qat_quantization_spec.json");
    auto packed = json::read(dir / "packed_quant_config.json");
    if (spec.at("schema_version").str() != "muse_glimmer_1_5_qat_spec_v1")
        return Result<QatLayers>::err(ErrorCode::UnsupportedVersion, "schema_version",
                                      "unknown QAT specification");
    const auto& w = spec.at("weights");
    const auto& lm = packed.at("language_model");
    if (spec.at("exported_weight_dtype").str() != "packed_int4" || w.at("format").str() != "fractional_q4" ||
        w.at("bits").u64() != 4 || w.at("group_size").u64() != 256 ||
        w.at("scale_dtype").str() != "float16" || lm.at("group_size").u64() != 256 ||
        lm.at("packing_order").str() != "low_nibble_even_col" || lm.at("code_dtype").str() != "uint4" ||
        lm.at("quant_axis").as<int64_t>() != -1)
        return Result<QatLayers>::err(ErrorCode::UnsupportedFormat, "language_model",
                                      "expected fractional Q4 g256 with even columns low");
    QatLayers out;
    for (auto& [name, t] : files.all()) {
        if (is_vision(name)) continue;
        auto dot = name.rfind('.');
        auto base = name.substr(0, dot);
        if (name.ends_with(".weight_scale") || name.ends_with(".weight_offset")) {
            files.at(base + ".weight_packed");
            continue;
        }
        if (!name.ends_with(".weight_packed")) continue;
        if (t.dtype != "U8" || t.shape.size() != 2 || !t.shape[0] || t.shape[0] > UINT32_MAX || !t.shape[1] ||
            t.shape[1] > UINT32_MAX / 2 || t.shape[1] % 128)
            return Result<QatLayers>::err(ErrorCode::ShapeMismatch, name,
                                          "expected U8 [N,K/2], K divisible by 256");
        uint32_t n = t.shape[0], k = t.shape[1] * 2;
        auto& scale = files.at(base + ".weight_scale");
        auto& offset = files.at(base + ".weight_offset");
        scale.require(base + ".weight_scale", "F16", {n, k / 256});
        offset.require(base + ".weight_offset", "F16", {n, k / 256});
        out.emplace(base, QatLinear{n, k, t, scale, offset});
    }
    if (out.empty() || lm.at("num_modules").u64() != out.size())
        return Result<QatLayers>::err(ErrorCode::IntegrityError, "language_model",
                                      "QAT module census mismatch");
    return out;
} catch (const Error& e) {
    return e;
}
} // namespace ce
