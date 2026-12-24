#include "core/manifest.hpp"
#include "core/json_min.hpp"
#include "quant/ref_cpu.hpp"
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <unistd.h>

namespace {
using namespace ce;
using namespace ce::ref_cpu;
namespace fs = std::filesystem;
#define CHECK(cond)                                                                                          \
    do {                                                                                                     \
        if (!(cond)) throw std::runtime_error(std::to_string(__LINE__) + ": " + #cond);                      \
    } while (false)
struct TempDir {
    fs::path path;
    TempDir() {
        auto s = (fs::temp_directory_path() / "ce-ref-XXXXXX").string();
        CHECK(mkdtemp(s.data()));
        path = s;
    }
    ~TempDir() { fs::remove_all(path); }
};
void raw(const fs::path& path, std::string header, std::string_view data = {}) {
    // Exercise EXL3-style unaligned payload addresses in all fixtures.
    if (header.size() % 2 == 0) header += ' ';
    std::ofstream file(path, std::ios::binary);
    uint64_t n = header.size();
    file.write(reinterpret_cast<const char*>(&n), 8) << header << data;
    CHECK(file.good());
}
struct Fixture {
    std::string header = "{", data;
    void add(std::string key, std::string type, std::string shape, std::string bytes) {
        if (header.size() > 1) header += ',';
        header += "\"" + key + "\":{\"dtype\":\"" + type + "\",\"shape\":[" + shape + "],\"data_offsets\":[" +
                  std::to_string(data.size()) + "," + std::to_string(data.size() + bytes.size()) + "]}";
        data += bytes;
    }
    void save(const fs::path& dir) { raw(dir / "model.safetensors", header + "}", data); }
};
std::string u16(uint16_t v) {
    return std::string(reinterpret_cast<const char*>(&v), 2);
}
std::string u32(uint32_t v) {
    return std::string(reinterpret_cast<const char*>(&v), 4);
}
void json_test() {
    auto a = json::parse(
        R"([null,true,false,-9223372036854775808,18446744073709551615,1.25e+2,{"x":"\uD83D\uDC31\n\t\b\f\r\\\"\/"}])");
    CHECK(a.array()[1].as<bool>() && !a.array()[2].as<bool>());
    CHECK(a.array()[3].as<int64_t>() == INT64_MIN && a.array()[4].u64() == UINT64_MAX);
    CHECK(a.array()[5].number() == 125);
    CHECK(a.array()[6].at("x").str() == "🐱\n\t\b\f\r\\\"/");
    for (auto s : {"", "[1,]", "1.0x", "1e", "01", "-", "1.", "1e309", "NaN", "-9223372036854775809",
                   "18446744073709551616", R"({"a":0,"\u0061":1})", R"("\ud800")", R"("\udc00")", R"("\x")",
                   "\"\xc0\x81\"", "\"\xed\xa0\x80\"", "\"\n\""}) {
        bool failed = false;
        try {
            json::parse(s);
        } catch (const Error&) {
            failed = true;
        }
        CHECK(failed);
    }
}
void files_test() {
    TempDir tmp;
    auto dir = tmp.path;
    auto p = dir / "a.safetensors", index = dir / "model.safetensors.index.json";
    raw(p, R"({"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}})", "XY");
    raw(dir / "b.safetensors", R"({"b":{"dtype":"I16","shape":[],"data_offsets":[0,2]}})", "AB");
    std::ofstream(index)
        << R"({"metadata":{"total_size":4},"weight_map":{"a":"a.safetensors","b":"b.safetensors"}})";
    auto files = Safetensors::open(dir);
    CHECK(files && files->all().size() == 2 && files->at("a").bytes[1] == 'Y');
    CHECK(files->evict_mmap() && files->at("b").bytes[0] == 'A');
    CHECK(!Manifest::open(dir));
    files = Safetensors{};
    for (auto invalid : {R"({"a":"b.safetensors","b":"a.safetensors"})", R"({"a":"../a.safetensors"})",
                         R"({"a":"missing.safetensors"})"}) {
        std::ofstream(index) << "{\"weight_map\":" << invalid << "}";
        CHECK(!Safetensors::open(dir));
    }
    for (
        auto h :
        {R"({"a":{"dtype":"U8","shape":[3],"data_offsets":[0,3]}})",
         R"({"a":{"dtype":"U16","shape":[4611686018427387904,2],"data_offsets":[0,0]}})",
         R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})",
         R"({"a":{"dtype":"U8","shape":[2],"data_offsets":[2,0]}})",
         R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})",
         R"({"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"I16","shape":[],"data_offsets":[0,2]}})",
         R"({"a":{"dtype":"X","shape":[2],"data_offsets":[0,2]}})", "{]"}) {
        raw(p, h, "XY");
        CHECK(!Safetensors::open(p));
    }
    raw(p,
        R"({"a":{"dtype":"U8","shape":[],"data_offsets":[0,1]},"b":{"dtype":"I16","shape":[],"data_offsets":[1,3]}})",
        "XYZ");
    CHECK(!Safetensors::open(p));
    for (uint64_t n : {9ULL, 64ULL, ~0ULL}) {
        std::ofstream(p).write(reinterpret_cast<char*>(&n), 8) << "{}       ";
        CHECK(!Safetensors::open(p));
    }
    std::ofstream(p) << "short";
    CHECK(!Safetensors::open(p));
}
void bf_test() {
    for (unsigned i = 0; i <= 65535; i++) {
        float f = from_bf16(i);
        CHECK(std::bit_cast<uint32_t>(f) == (i << 16));
        if (!std::isnan(f)) CHECK(to_bf16(f) == i);
    }
    CHECK(to_bf16(1 + 0x1p-8) == 0x3f80);
    CHECK(to_bf16(1 + 0x1p-8 + 0x1p-40) == 0x3f81);
    CHECK(to_bf16(0x1p-134) == 0 && to_bf16(0x1.1p-134) == 1);
    std::array<uint8_t, 8> bytes{0, 0x40, 0x80, 0xbf, 0, 0x3f, 0x80, 0x3f};
    CHECK(bf16_matmul({"BF16", {2, 2}, bytes}, Matrix{1, 2, 3, 4}) == Matrix({0, 2.5, 2, 5.5}));
}
void qat_test() {
    TempDir tmp;
    auto dir = tmp.path;
    std::ofstream(dir / "qat_quantization_spec.json")
        << R"({"schema_version":"muse_glimmer_1_5_qat_spec_v1","exported_weight_dtype":"packed_int4","weights":{"format":"fractional_q4","bits":4,"group_size":256,"scale_dtype":"float16"}})";
    auto config = [&](int g, std::string order = "low_nibble_even_col") {
        std::ofstream(dir / "packed_quant_config.json")
            << R"({"language_model":{"code_dtype":"uint4","quant_axis":-1,"num_modules":1,"packing_order":")"
            << order << "\",\"group_size\":" << g << "}}";
    };
    Fixture f;
    std::string packed;
    for (int i = 0; i < 512; i++)
        packed += char(i);
    f.add("w.weight_packed", "U8", "2,256", packed);
    f.add("w.weight_scale", "F16", "2,2", u16(0x3400) + u16(0x3800) + u16(0x3400) + u16(0x3800));
    f.add("w.weight_offset", "F16", "2,2", u16(0xc780) + u16(0xc840) + u16(0xc810) + u16(0xc7c0));
    f.add("model.vision_tower.x.weight_packed", "U8", "1", "Q");
    f.save(dir);
    auto files = Safetensors::open(dir);
    CHECK(files);
    config(32);
    CHECK(!read_qat(dir, *files));
    config(256, "high");
    CHECK(!read_qat(dir, *files));
    config(256);
    auto layers = read_qat(dir, *files);
    CHECK(layers && layers->size() == 1);
    auto& w = layers->at("w");
    CHECK(qat_weight(w, 0, 2) == -6.5 / 4 && qat_weight(w, 0, 3) == -7.5 / 4);
    Matrix x(1024);
    for (size_t i = 0; i < 512; i++)
        x[i] = int(i % 255) - 127;
    auto y = qat_matmul(w, x, QatMode::Naive);
    CHECK(y == qat_matmul(w, x, QatMode::ExactSplit));
    CHECK(y == qat_matmul(w, x, QatMode::A8Bf16));
    std::mt19937 rng(17);
    for (auto& v : x)
        v = from_bf16(to_bf16(std::uniform_real_distribution<double>(-1, 1)(rng)));
    y = qat_matmul(w, x, QatMode::Naive);
    auto approx = qat_matmul(w, x, QatMode::A8Bf16);
    CHECK(y == qat_matmul(w, x, QatMode::ExactSplit));
    CHECK(y != approx);
    for (size_t i = 0; i < y.size(); i++)
        CHECK(std::abs(y[i] - approx[i]) < 0.4);
}
// Golden FNV-1a over the binary64 bytes of W_hat, then separately over X @ W.
// Generated using exllamav3 4a6d9e2 tests/testlib/trellis.py dequant_rotated,
// explicit Sylvester signs (-1)^popcount(i&j), and the fixtures below.
struct Golden {
    unsigned rate2;
    Exl3Codebook cb;
    uint64_t decoded, forward, int8_forward;
};
constexpr Golden vectors[] = {
    {2, Exl3Codebook::Legacy3Inst, 0x482f1694ddb4f064ULL, 0x524c57f9cc743144ULL, 0},
    {2, Exl3Codebook::Mcg, 0xd0c52e35c968e93dULL, 0x4c255bc72699b702ULL, 0},
    {2, Exl3Codebook::Mul1, 0x806d88a625a9450aULL, 0xb9bc085014af16aeULL, 0x411145cc02ba5d95ULL},
    {3, Exl3Codebook::Mul1, 0xfd3c381ee75d9f59ULL, 0xc7058490dce3b57dULL, 0xd08e015df14b0188ULL},
    {4, Exl3Codebook::Legacy3Inst, 0x988009a1877ac76dULL, 0x12a21bfd00d3fe0aULL, 0},
    {4, Exl3Codebook::Mcg, 0x385524985ad81716ULL, 0x673aa9ba4ab7ce0bULL, 0},
    {4, Exl3Codebook::Mul1, 0x1bc227715fb7eea1ULL, 0x38b7943b2c5ea164ULL, 0x6d2effa6d64fbfbfULL},
    {5, Exl3Codebook::Mul1, 0xc2531a3d2d5aab80ULL, 0x7654b7a52c6f3c4bULL, 0x1ad68cfcb5462e0ULL},
    {6, Exl3Codebook::Legacy3Inst, 0x982a0880794b6e33ULL, 0xe39cff9bc6df77d5ULL, 0},
    {6, Exl3Codebook::Mcg, 0xea30f269ee9d0421ULL, 0xf11975305d117bbbULL, 0},
    {6, Exl3Codebook::Mul1, 0x6a0730eed0854377ULL, 0xcb594cb64ab61037ULL, 0xcc2757b2336231ebULL},
    {7, Exl3Codebook::Mul1, 0xd06a61c81fd2e717ULL, 0x751564d391440d3eULL, 0xc469451ef3eb8cc9ULL},
    {8, Exl3Codebook::Legacy3Inst, 0x5a301728df6637f6ULL, 0x6f18eed48fc4e902ULL, 0},
    {8, Exl3Codebook::Mcg, 0x883676b5168f2036ULL, 0x5d9111e3e222201fULL, 0},
    {8, Exl3Codebook::Mul1, 0xab1f1d79e751cf0ULL, 0x80bac360bb81e882ULL, 0x5088507c322de31dULL},
    {10, Exl3Codebook::Legacy3Inst, 0xf46cff253beb2585ULL, 0x7d7b2d2cd43e93eaULL, 0},
    {10, Exl3Codebook::Mcg, 0x89a31c4f9b9ae2a6ULL, 0x663d3cab7f95d73ULL, 0},
    {10, Exl3Codebook::Mul1, 0x45701b58b4dece9aULL, 0x8b4da4324bb455ddULL, 0x3c3aea07ad29bce2ULL},
    {12, Exl3Codebook::Legacy3Inst, 0x1f80fcad96257dc2ULL, 0xe0f6a9acd5c125b0ULL, 0},
    {12, Exl3Codebook::Mcg, 0x9cc598c42074940cULL, 0xec1cf38ab6e90252ULL, 0},
    {12, Exl3Codebook::Mul1, 0x77a952ca5c44aee2ULL, 0xafb3ed7bd2e7be07ULL, 0xcf54fad4aaceac3aULL},
    {14, Exl3Codebook::Legacy3Inst, 0xe00251723f7a25f9ULL, 0x703ef17744b3e672ULL, 0},
    {14, Exl3Codebook::Mcg, 0xd9d8aadaec0a5119ULL, 0x64e1c82280829a9bULL, 0},
    {14, Exl3Codebook::Mul1, 0xabcf8e1956b2edf8ULL, 0xa7b8e64c404a0ac9ULL, 0xdc6ad7470fbb4e4ULL},
    {16, Exl3Codebook::Legacy3Inst, 0x5be43e9afc56833aULL, 0xc841f6ba445e06faULL, 0},
    {16, Exl3Codebook::Mcg, 0xf428bdde2c438c69ULL, 0xc98357a1b48d695eULL, 0},
    {16, Exl3Codebook::Mul1, 0x8dbf12d8e6371939ULL, 0xf07bbe0cdc9e183dULL, 0x515fbe5740095cf1ULL},
};
uint64_t digest(const Matrix& data) {
    uint64_t h = 14695981039346656037ULL;
    for (auto b : std::as_bytes(std::span(data)))
        h = (h ^ uint8_t(b)) * 1099511628211ULL;
    return h;
}
void exl3_test() {
    constexpr uint64_t hashes[] = {0x79734d3e5461c50aULL, 0xbe697083fb057234ULL, 0x65248af2541fe19dULL,
                                   0xf1d7b1289ce8b26bULL};
    for (unsigned cb = 0; cb < 4; cb++) {
        uint64_t hash = 14695981039346656037ULL;
        for (unsigned i = 0; i < 65536; i++) {
            auto code = cb == 3 ? uint8_t(mul1_int8(i)) : codebook_fp16(Exl3Codebook(cb), i);
            hash = (hash ^ code) * 1099511628211ULL;
        }
        CHECK(hash == hashes[cb]);
    }
    TempDir tmp;
    Fixture f;
    Matrix x(256);
    for (unsigned i = 0; i < 256; i++)
        x[i] = int(i % 11) - 5;
    Matrix y = x;
    hadamard128(y);
    hadamard128(y);
    for (size_t i = 0; i < 256; i++)
        CHECK(y[i] == 128 * x[i]);
    std::string config = R"({"quant_method":"exl3","version":"1.7.4","bits":4,"tensor_storage":{)";
    for (size_t j = 0; j < std::size(vectors); j++) {
        auto [rate, cb, decoded, forward, int8_forward] = vectors[j];
        auto base = "w" + std::to_string(j);
        bool legacy = cb == Exl3Codebook::Legacy3Inst;
        bool mul = cb == Exl3Codebook::Mul1;
        if (j) config += ",";
        config += "\"" + base +
                  "\":{\"quant_format\":\"exl3\",\"bits_per_weight\":" + std::to_string(rate / 2.0) + "}";
        unsigned words = rate * 8;
        std::string data, su, sv;
        for (unsigned i = 0; i < 64 * words; i++)
            data += u16(i * 31991 + 1234 + i * i * 47);
        f.add(base + ".trellis", "I16", "8,8," + std::to_string(words), data);
        if (legacy) {
            for (int i = 0; i < 8; i++) {
                su += u16(2);
                sv += u16(4);
            }
            f.add(base + ".su", "I16", "8", su);
            f.add(base + ".sv", "I16", "8", sv);
        } else {
            f.add(base + (mul ? ".mul1" : ".mcg"), "I32", "", u32(mul ? kExl3Mul1Marker : kExl3McgMarker));
            for (int i = 0; i < 128; i++) {
                su += u16(i % 3 ? 0x3c00 : 0xc000);
                sv += u16(i % 5 ? 0x3800 : 0xbc00);
            }
            f.add(base + ".suh", "F16", "128", su);
            f.add(base + ".svh", "F16", "128", sv);
        }
    }
    auto path = tmp.path / "quantization_config.json";
    config += "}}";
    std::ofstream(path) << config;
    f.save(tmp.path);
    auto files = Safetensors::open(tmp.path);
    CHECK(files);
    auto layers = read_exl3(tmp.path, *files);
    CHECK(layers && layers->size() == std::size(vectors));
    for (size_t j = 0; j < std::size(vectors); j++) {
        const auto& w = layers->at("w" + std::to_string(j));
        auto [rate, cb, decoded, forward, int8_forward] = vectors[j];
        CHECK(w.codebook == cb && w.bpw() * 2 == rate);
        Matrix mat(128 * 128);
        for (unsigned k = 0; k < 8; k++)
            for (unsigned n = 0; n < 8; n++) {
                auto tile = exl3_tile(w, k, n);
                for (unsigned i = 0; i < 256; i++)
                    mat[(k * 16 + i / 16) * 128 + n * 16 + i % 16] = tile[i];
            }
        CHECK(digest(mat) == decoded);
        CHECK(digest(exl3_matmul(w, x)) == forward);
        if (int8_forward) CHECK(digest(exl3_matmul(w, x, true)) == int8_forward);
    }
    auto bad = config;
    bad.replace(bad.find("1.000000"), 8, "8");
    std::ofstream(path) << bad;
    CHECK(!read_exl3(tmp.path, *files));
    std::ofstream(path) << config;
    auto corrupt = f;
    corrupt.data[corrupt.data.find(u32(kExl3Mul1Marker))] ^= 1;
    TempDir other;
    corrupt.save(other.path);
    auto broken = Safetensors::open(other.path);
    CHECK(broken && !read_exl3(tmp.path, *broken));
}
void real_qat(const fs::path& dir) {
    auto m = Manifest::open(dir);
    if (!m) throw std::runtime_error(m.error().format());
    CHECK(m->format == CheckpointFormat::FRAC_Q4_256 && m->qat.size() == 418);
    CHECK(m->text.size() == 1463 && m->text_bytes == 14364686336);
    CHECK(m->vision_count == 1309 && m->vision_bytes == 1655198720);
    const auto& w = m->qat.at("model.language_model.layers.0.self_attn.q_proj");
    double sum = 0;
    for (size_t i = 0; i < w.k; ++i) {
        double v = qat_weight(w, 0, i);
        sum += v * v;
    }
    auto rms = std::sqrt(sum / w.k);
    CHECK(std::abs(rms - 0.004131532710653253) < 1e-12);
    std::cout << "FRAC_Q4_256 first q_proj row RMS=" << rms << "\n";
}
void real_models(const fs::path& root) {
    struct Model {
        std::string dir;
        CheckpointFormat format;
        size_t count, vision_count, text_bytes, vision_bytes;
        double rms;
    };
    const Model models[] = {
        {"Muse-Glimmer-1.5-30B-BF16", CheckpointFormat::BF16, 627, 809, 55709561856, 3843691520,
         0.004062953631295552},
        {"Muse-Glimmer-1.5-30B-exl3-4.0bpw", CheckpointFormat::EXL3, 1878, 1718, 16296769924, 1450427580,
         0.9098095754541847},
        {"Muse-Glimmer-1.5-30B-exl3-5.0bpw", CheckpointFormat::EXL3, 1878, 1718, 19442235780, 1450427580,
         0.8641308417145904},
        {"assistant-shark", CheckpointFormat::DFlash2, 219, 0, 1879076024, 0, 0.7033627970544707}};
    for (auto& model : models) {
        auto m = Manifest::open(root / model.dir);
        if (!m) throw std::runtime_error(model.dir + ": " + m.error().format());
        CHECK(m->format == model.format && m->text.size() == model.count &&
              m->vision_count == model.vision_count);
        CHECK(m->text_bytes == model.text_bytes && m->vision_bytes == model.vision_bytes);
        std::string key = model.format == CheckpointFormat::DFlash2 ? "" : "model.language_model.";
        key += "layers.0.self_attn.q_proj";
        Tile data;
        if (m->format == CheckpointFormat::BF16) {
            auto bytes = m->text.at(key + ".weight").bytes;
            for (size_t i = 0; i < data.size(); i++) {
                uint16_t v;
                std::memcpy(&v, bytes.data() + 2 * i, 2);
                data[i] = from_bf16(v);
            }
        } else {
            CHECK(m->exl3.size() == (model.format == CheckpointFormat::DFlash2 ? 46 : 417));
            if (model.format == CheckpointFormat::EXL3) CHECK(m->exl3.at("lm_head").bpw() == 6);
            data = exl3_tile(m->exl3.at(key), 0, 0);
        }
        double sum = 0;
        for (auto v : data)
            sum += v * v;
        double rms = std::sqrt(sum / 256);
        std::cout << model.dir << " tensors=" << model.count + model.vision_count << " q_proj RMS=" << rms
                  << "\n";
        CHECK(std::isfinite(rms) && rms > 0 && std::abs(rms - model.rms) < 1e-12);
    }
}

void exl3_edge_test() {
    TempDir tmp;
    Fixture f;
    f.add("w.trellis", "I16", "8,8,16", std::string(8 * 8 * 16 * 2, '\0'));
    f.add("w.su", "I16", "8", std::string(8 * 2, '\0'));
    f.add("w.sv", "I16", "8", std::string(8 * 2, '\0'));
    f.add("w.extra", "BF16", "2", std::string(2 * 2, '\0'));
    f.save(tmp.path);
    auto files = Safetensors::open(tmp.path);
    CHECK(files);
    auto cfg_path = tmp.path / "quantization_config.json";
    auto write_cfg = [&](std::string_view version, std::string_view extra) {
        std::string cfg = R"({"quant_method":"exl3")";
        if (!version.empty()) cfg += ",\"version\":\"" + std::string(version) + "\"";
        cfg += R"(,"tensor_storage":{"w":{"quant_format":"exl3","bits_per_weight":1.0)";
        cfg += extra;
        cfg += "}}}";
        std::ofstream(cfg_path) << cfg;
    };
    for (std::string_view version : {"1.0", "1.7.4"}) {
        write_cfg(version, "");
        auto layers = read_exl3(tmp.path, *files);
        CHECK(layers && layers->size() == 1);
    }
    write_cfg("1.7.4",
              R"(,"stored_tensors":{"w.trellis":{"dtype":"torch.int16","shape":[8,8,16],"n_bytes":2048}})");
    {
        auto layers = read_exl3(tmp.path, *files);
        CHECK(layers && layers->size() == 1);
    }
    for (std::string_view version : {"", "1.", "1.evil", "1..2", "1.7.4.", "2.0.0"}) {
        write_cfg(version, "");
        auto r = read_exl3(tmp.path, *files);
        CHECK(!r && r.error().code == ErrorCode::UnsupportedVersion && r.error().field == "version");
    }
    write_cfg("1.7.4",
              R"(,"stored_tensors":{"w.extra":{"dtype":"torch.int16","shape":[2],"n_bytes":4}})");
    auto bad = read_exl3(tmp.path, *files);
    CHECK(!bad && bad.error().code == ErrorCode::IntegrityError && bad.error().field == "w.extra");
}

void stream_edge_test() {
    TempDir tmp;
    Fixture f;
    f.add("a", "U8", "1", "X");
    f.add("z", "U8", "0", "");
    f.save(tmp.path);
    auto files = Safetensors::open(tmp.path);
    CHECK(files);
    const auto& z = files->at("z");
    CHECK(z.bytes.empty());
    files->read_into(z.bytes, std::span<uint8_t>());
    uint8_t outside = 0;
    const uint8_t* bad_ptrs[] = {nullptr, &outside};
    for (const uint8_t* p : bad_ptrs) {
        bool failed = false;
        try {
            files->read_into(std::span<const uint8_t>(p, 0), std::span<uint8_t>());
        } catch (const Error& e) {
            failed = e.code == ErrorCode::IntegrityError;
        }
        CHECK(failed);
    }
}

void manifest_quant_test() {
    const std::string dense =
        R"({"model_type":"muse_glimmer","text_config":{"hidden_size":6656,"intermediate_size":19968,"num_hidden_layers":52,"vocab_size":202048,"num_attention_heads":32,"head_dim":128,"num_key_value_heads":2}})";
    const std::string draft =
        R"({"architectures":["DFlash2DraftModel"],"dflash_config":{"conv_group_size":16,"conv_kernel_size":2,"selector_rank":256,"target_layer_ids":[1,13,25,37,49],"block_size":16,"selector_top_k":16,"mask_token_id":201818},"hidden_size":6656,"intermediate_size":19968,"num_hidden_layers":5,"vocab_size":202048,"num_attention_heads":32,"head_dim":128,"num_key_value_heads":8})";
    auto with_null = [](std::string cfg) {
        cfg.pop_back();
        cfg += ",\"quantization_config\":null}";
        return cfg;
    };
    TempDir tmp;
    auto make = [&](std::string_view name, std::string_view config) {
        auto dir = tmp.path / std::string(name);
        fs::create_directories(dir);
        std::ofstream(dir / "config.json") << config;
        Fixture f;
        f.add("model.vision_tower.dummy", "U8", "1", "X");
        f.save(dir);
        return dir;
    };
    {
        auto dir = make("qat", with_null(dense));
        std::ofstream(dir / "qat_quantization_spec.json") << "{}";
        auto r = Manifest::open(dir);
        CHECK(!r && r.error().code == ErrorCode::InvalidConfig && r.error().field == "quantization_config");
    }
    {
        auto dir = make("exl", with_null(dense));
        std::ofstream(dir / "quantization_config.json") << "{}";
        auto r = Manifest::open(dir);
        CHECK(!r && r.error().code == ErrorCode::InvalidConfig && r.error().field == "quantization_config");
    }
    auto check_allowed = [&](std::string_view name, const std::string& config) {
        auto dir = make(name, with_null(config));
        auto r = Manifest::open(dir);
        CHECK(!r && r.error().code == ErrorCode::IntegrityError);
    };
    check_allowed("dense", dense);
    check_allowed("draft", draft);
}

} // namespace
int main() try {
    json_test();
    files_test();
    bf_test();
    qat_test();
    exl3_test();
    exl3_edge_test();
    stream_edge_test();
    manifest_quant_test();
    if (auto dir = std::getenv("CE_TEST_QAT_DIR")) real_qat(dir);
    if (auto dir = std::getenv("CE_TEST_MODELS_DIR")) real_models(dir);
    std::cout << "Loaders and Run B references passed\n";
    return 0;
} catch (const ce::Error& e) {
    std::cerr << e.format() << "\n";
    return 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
