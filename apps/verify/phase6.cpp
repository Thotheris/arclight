#include "phase6.hpp"
#include "core/blake3.hpp"
#include "model/commands.hpp"
#include "model/glimmer_runner.hpp"
#include "telemetry/autobrane.hpp"
#include "text/chat_template.hpp"
#include "text/tokenizer.hpp"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <unistd.h>

namespace ce {
namespace {
using model::take;
namespace fs = std::filesystem;
constexpr auto prompts =
    std::array{"Explain recursion",     "Explain pointers",    "Explain threads", "Explain fractions",
               "Explain derivatives",   "Explain probability", "Explain gravity", "Explain photosynthesis",
               "Explain molecules",     "Check weather",       "Check calendar",  "Search flights",
               "Explain contradiction", "Explain deduction",   "Write poetry",    "Write dialogue"};
constexpr auto width = MuseGlimmerConfig{}.hidden_size;

// A branch is an independent prompt. Depth controls RoPE and the ancestor
// mask excludes siblings. Shared prefixes keep the streamed BF16 passes small.
struct Batch {
    WideTreePlan tree;
    std::vector<uint32_t> terminal;

    bool append(std::span<const uint32_t> ids) {
        if (ids.empty() || ids.size() > kMaxTreeDepth + 1)
            throw std::invalid_argument("invalid Autobrane prompt length");
        auto next = tree;
        int parent = -1;
        for (uint32_t id : ids) {
            uint32_t row = 0;
            while (row < next.m && (next.parent[row] != parent || next.tokens[row] != int32_t(id)))
                ++row;
            if (row == next.m) {
                if (row == kMaxTreeRows || (row && parent < 0))
                    return false;
                next.tokens[row] = id;
                next.parent[row] = parent;
                next.depth[row] = row ? next.depth[parent] + 1 : 0;
                next.anc_mask[row] = (row ? next.anc_mask[parent] : 0) | (1u << row);
                ++next.m;
            }
            parent = row;
        }
        tree = next;
        terminal.push_back(parent);
        return true;
    }
};

AutobraneBank capture(const std::string &path, CheckpointFormat format, const std::vector<Batch> &batches) {
    auto manifest = take(Manifest::open(path));
    if (manifest.format != format)
        throw std::invalid_argument("wrong Autobrane checkpoint format for " + path);
    auto ctx = take(ze::ZeContext::create(take(ze::ZeLoader::open())));
    GlimmerWeights weights(ctx, manifest);
    GlimmerRunner runner(weights, KvFormat::BF16);
    runner.set_plan(TelemetryPlan::Verification);
    if (weights.streamed && batches.size() > 1)
        runner.set_stream_cache_budget(29ULL << 30);

    AutobraneBank bank{path, {prompts.begin(), prompts.end()}, {}};
    for (auto block : kDefaultLiveBlocks)
        bank.layers.push_back({block, prompts.size(), width, {}});
    for (const auto &batch : batches) {
        runner.reset();
        runner.verify_rows(batch.tree);
        for (auto &layer : bank.layers) {
            const auto &taps = runner.captures();
            auto it = std::find_if(taps.begin(), taps.end(), [&](const Capture &c) {
                return c.point == TapPoint::MlpResidual && c.layer == layer.layer;
            });
            if (it == taps.end() || it->values.size() != batch.tree.m * width)
                throw std::runtime_error("missing or malformed Autobrane residual");
            for (auto row : batch.terminal) {
                auto begin = it->values.begin() + row * width;
                layer.vectors.insert(layer.vectors.end(), begin, begin + width);
            }
        }
    }
    return bank;
}

struct TemporaryBank {
    fs::path path;
    TemporaryBank() {
        auto name = (fs::temp_directory_path() / "ce-XXXXXX.ceab").string();
        int fd = mkstemps(name.data(), 5);
        if (fd < 0)
            throw std::runtime_error("cannot create temporary CEAB");
        close(fd);
        path = name;
    }
    ~TemporaryBank() {
        std::error_code ec;
        fs::remove(path, ec);
    }
};
} // namespace

int run_autobrane(const std::string &bf16, const std::string &qat, const std::string &exl3) {
    if (bf16.empty() || qat.empty() || exl3.empty())
        throw std::invalid_argument("Autobrane requires BF16, QAT and EXL3 checkpoints");
    auto tokenizer = take(text::Tokenizer::load(fs::path(bf16) / "tokenizer.json"));
    std::vector<Batch> batches(1);
    text::ChatValue::Array panel;
    for (auto prompt : prompts) {
        auto ids = tokenizer.encode(prompt);
        if (ids.empty() || ids.front() != tokenizer.bos_id())
            throw std::runtime_error("missing Autobrane prompt BOS");
        if (!batches.back().append(ids) && !batches.emplace_back().append(ids))
            throw std::runtime_error("cannot pack Autobrane prompt");
        text::ChatValue::Array tokens;
        for (auto id : ids)
            tokens.emplace_back(int(id));
        panel.emplace_back(text::ChatValue::Object{{"text", prompt}, {"token_ids", tokens}});
    }

    TemporaryBank file;
    if (auto r = save_autobrane_bank(file.path, capture(bf16, CheckpointFormat::BF16, batches)); !r)
        throw r.error();
    // The loader verifies BLAKE3 before parsing. Report that same trailer.
    const auto frozen = take(load_autobrane_bank(file.path));
    Blake3Digest digest;
    std::ifstream in(file.path, std::ios::binary);
    in.seekg(-std::streamoff(digest.size()), std::ios::end);
    if (!in.read(reinterpret_cast<char *>(digest.data()), digest.size()))
        throw std::runtime_error("missing CEAB digest");

    // 3 of 15 possible neighbors gives a 20% chance baseline.
    auto compare = [&](const std::string &path, CheckpointFormat format) {
        return take(compare_against_frozen_bank(frozen, capture(path, format, batches), 3));
    };
    auto q = compare(qat, CheckpointFormat::FRAC_Q4_256);
    auto x = compare(exl3, CheckpointFormat::EXL3);
    std::cout << R"({"bf16":)" << text::to_json(frozen.reference_model_id) << R"(,"qat_path":)"
              << text::to_json(qat) << R"(,"exl3_path":)" << text::to_json(exl3) << R"(,"ceab_blake3":")"
              << blake3_hex(digest)
              << R"(","kv":"BF16","point":"MlpResidual","position":"last_prompt_token","width":)" << width
              << R"(,"batches":)" << batches.size() << R"(,"prompts":)" << text::to_json(panel)
              << R"(,"qat":)" << autobrane_report_to_json(q) << R"(,"exl3":)" << autobrane_report_to_json(x)
              << "}\n";
    for (const auto *report : {&q, &x})
        for (const auto &layer : report->layers)
            if (layer.non_finite_count)
                return 1;
    return 0;
}
} // namespace ce
