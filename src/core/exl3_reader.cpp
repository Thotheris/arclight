#include "core/exl3_reader.hpp"
#include "core/json_min.hpp"
#include <cstring>

namespace ce {
namespace {
[[noreturn]] void invalid(std::string_view key, std::string_view msg) {
    throw Error::make(ErrorCode::IntegrityError, key, msg);
}
bool valid_exl3_version(std::string_view v) {
    if (!v.starts_with("1.")) return false;
    v.remove_prefix(2);
    if (v.empty()) return false;
    bool digit = false;
    for (char c : v) {
        if (c == '.') {
            if (!digit) return false;
            digit = false;
        } else if (c >= '0' && c <= '9') {
            digit = true;
        } else
            return false;
    }
    return digit;
}
const TensorView& signs(const Safetensors& files, const std::string& name, uint32_t dim) {
    auto h = files.find(name + "h");
    if (h) {
        if (files.find(name)) invalid(name, "ambiguous sign vector");
        h->require(name + "h", "F16", {dim});
        return *h;
    }
    auto& t = files.at(name);
    t.require(name, "I16", {dim / 16});
    return t;
}
bool marker(const Safetensors& files, const json::Value& meta, const std::string& base,
            const std::string& kind, uint32_t expected) {
    auto name = base + "." + kind;
    auto t = files.find(name);
    if (auto v = meta.find(kind + "_multiplier"); v && (!t || v->number() != expected))
        invalid(name, "inconsistent codebook metadata");
    if (!t) return false;
    t->require(name, "I32", {});
    uint32_t value;
    std::memcpy(&value, t->bytes.data(), 4);
    if (value != expected) invalid(name, "unknown codebook marker");
    return true;
}
void check_storage(const Safetensors& files, const std::string& base, const json::Value& meta) {
    auto records = meta.find("stored_tensors");
    if (!records) return;
    for (auto& [key, record] : records->object()) {
        if (!key.starts_with(base + ".")) invalid(key, "unrelated tensor");
        const auto& t = files.at(key);
        Shape dims;
        for (auto& d : record.at("shape").array())
            dims.push_back(d.u64());
        std::string_view dtype = t.dtype == "F16"   ? "torch.float16"
                                 : t.dtype == "I32" ? "torch.int32"
                                 : t.dtype == "I16" ? "torch.int16"
                                                    : "";
        if (dtype.empty() || record.at("dtype").str() != dtype || dims != t.shape ||
            record.at("n_bytes").u64() != t.bytes.size())
            invalid(key, "stored_tensors disagrees with header");
    }
}
} // namespace
Result<Exl3Layers> read_exl3(const std::filesystem::path& dir, const Safetensors& files) try {
    auto cfg = json::read(dir / "quantization_config.json");
    if (cfg.at("quant_method").str() != "exl3")
        return Result<Exl3Layers>::err(ErrorCode::UnsupportedFormat, "quant_method", "expected exl3");
    auto v = cfg.find("version");
    if (!v || !std::holds_alternative<std::string>(v->data) ||
        !valid_exl3_version(std::get<std::string>(v->data)))
        return Result<Exl3Layers>::err(ErrorCode::UnsupportedVersion, "version", "unsupported EXL3 version");
    const auto& storage = cfg.at("tensor_storage");
    Exl3Layers out;
    for (auto& [name, t] : files.all()) {
        if (is_vision(name) || !name.ends_with(".trellis")) continue;
        auto base = name.substr(0, name.rfind('.'));
        if (t.dtype != "I16" || t.shape.size() != 3 || !t.shape[0] || !t.shape[1] ||
            t.shape[0] > UINT32_MAX / 16 || t.shape[1] > UINT32_MAX / 16 || t.shape[0] % 8 || t.shape[1] % 8)
            invalid(name, "expected I16 [K/16,N/16,W] with H128 padding");
        uint32_t k = t.shape[0] * 16, n = t.shape[1] * 16;
        auto w = t.shape[2];
        bool half = w % 16 != 0;
        if (w < 16 || w > 128 || w % 8 || (half && w > 56)) invalid(name, "unsupported bpw");
        const auto& meta = storage.at(base);
        if (meta.at("quant_format").str() != "exl3" || meta.at("bits_per_weight").number() != w / 16.0)
            invalid(name, "quantization metadata disagrees with trellis");
        bool mul = marker(files, meta, base, "mul1", kExl3Mul1Marker);
        bool mcg = marker(files, meta, base, "mcg", kExl3McgMarker);
        if ((mcg && mul) || (half && !mul)) invalid(name, "ambiguous or incompatible codebook");
        auto cb = mul ? Exl3Codebook::Mul1 : mcg ? Exl3Codebook::Mcg : Exl3Codebook::Legacy3Inst;
        check_storage(files, base, meta);
        out.emplace(base, Exl3Linear{n, k, unsigned(w / 16), half, cb, t, signs(files, base + ".su", k),
                                     signs(files, base + ".sv", n)});
    }
    for (auto& [base, meta] : storage.object())
        if (!is_vision(base) && meta.find("quant_format") && !out.contains(base))
            invalid(base, "missing EXL3 tensor or unknown format");
    if (out.empty()) invalid("tensor_storage", "no text trellises");
    return out;
} catch (const Error& e) {
    return e;
}
} // namespace ce
