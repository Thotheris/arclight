#include "shootout.hpp"
#include "model/commands.hpp"
#include "model/glimmer_runner.hpp"
#include "model/kv_cache.hpp"
#include "telemetry/logit_metrics.hpp"
#include "text/chat_template.hpp"
#include "text/tokenizer.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <openssl/sha.h>
#include <thread>

namespace ce {
namespace {
using namespace text;
using namespace model;
using Tokens = std::vector<uint32_t>;
using Object = ChatValue::Object;
using Array = ChatValue::Array;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
double elapsed(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
std::string digest(const Tokens &ids) {
    unsigned char hash[32];
    SHA256(reinterpret_cast<const unsigned char *>(ids.data()), ids.size() * 4, hash);
    std::ostringstream s;
    for (auto b : hash)
        s << std::hex << std::setfill('0') << std::setw(2) << unsigned(b);
    return s.str();
}
struct Case {
    std::string domain, prompt;
};
std::string render(const Case &c) {
    ChatMessage user{"user", c.prompt};
    ChatOptions opt;
    opt.add_generation_prompt = true;
    opt.current_date = "";
    opt.reasoning_strength = ReasoningStrength::Low;
    if (c.domain == "tool") {
        opt.tools.emplace_back(
            FunctionDefinition{"weather",
                               "Look up current weather in a city.",
                               {{"type", "object"},
                                {"properties", Object{{"city", Object{{"type", "string"}}}}},
                                {"required", Array{"city"}}}});
    }
    return take(render_chat({&user, 1}, opt));
}
double median(std::vector<double> x) {
    std::sort(x.begin(), x.end());
    return (x.at(x.size() / 2) + x.at((x.size() - 1) / 2)) / 2;
}
struct Samples {
    std::vector<double> mhz, watts, temp;
    int64_t peak = 0;
    void sample(ze::ZeContext &ctx) {
        auto v = ctx.sysman_vram().value();
        peak = std::max(peak, int64_t(v.total - v.free));
        auto g = ze::read_gpu_telemetry();
        mhz.push_back(g.mhz.value());
        watts.push_back(g.board_watts.value());
        temp.push_back(g.package_c.value());
    }
};
void write_step(std::ostream &out, const Prediction &p) {
    if (p.logits.size() != 202048)
        throw std::runtime_error("wrong logit width");
    auto token = uint32_t(p.top.front().token_id);
    out.write(reinterpret_cast<const char *>(&token), 4);
    out.write(reinterpret_cast<const char *>(p.logits.data()), p.logits.size() * 4);
}
Object score(GlimmerRunner &r, const Tokens &input, const Tokens &greedy, const fs::path &source,
             const std::string &hash, const Prediction &retrieval) {
    std::ifstream in(source, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    std::string header(hash.size(), ' ');
    in.read(header.data(), header.size());
    if (header != hash)
        throw std::runtime_error("unmatched input");
    r.reset();
    Tokens ref;
    double kl = 0, delta = 0, top1 = 0, top5 = 0;
    std::vector<float> logits(202048);
    unsigned count = retrieval.logits.empty() ? 32 : 1;
    for (unsigned i = 0; i < count; ++i) {
        auto p = i ? r.decode_step(ref.back(), true) : count == 1 ? retrieval : r.prefill(input, true);
        uint32_t token;
        in.read(reinterpret_cast<char *>(&token), 4);
        in.read(reinterpret_cast<char *>(logits.data()), logits.size() * 4);
        auto m = compare_logits(logits, p.logits, token);
        if (token != m.reference_top)
            throw std::runtime_error("invalid reference prediction");
        ref.push_back(token);
        kl += m.kl;
        delta += m.candidate_nll - m.reference_nll;
        top1 += m.reference_top == m.candidate_top;
        top5 += m.overlap / 5.;
    }
    auto diff = std::mismatch(ref.begin(), ref.end(), greedy.begin()).first;
    return {
        {"positions", int(count)},
        {"kl", kl / count},
        {"delta_nll", delta / count},
        {"top1", top1 / count},
        {"top5", top5 / count},
        {"parity", diff == ref.end()},
        {"first_diff", diff == ref.end() ? ChatValue(nullptr) : ChatValue(int64_t(diff - ref.begin()))}};
}

constexpr auto answer = " silver";
constexpr auto prefix = " to=user<|message|>The secret word for the Aurora archive is";
Case haystack(const Tokenizer &tok, size_t n) {
    Case c{"niah_" + std::to_string(n), "Read these field notes and remember the secret word.\n"};
    const std::string filler =
        "The survey team checked the tide gauge, logged the wind speed and returned to the harbor.\n";
    for (size_t i = 0; i < n / 100; i++)
        c.prompt += filler;
    c.prompt += "The secret word for the Aurora archive is silver.\n";
    const std::string question =
        "\nWhat is the secret word for the Aurora archive? Answer with the word alone.";
    c.prompt += question;
    auto base = tok.encode(render(c) + prefix, false).size();
    if (base >= n)
        throw std::invalid_argument("haystack too short");
    auto width = tok.encode(filler, false).size();
    std::string tail;
    for (size_t i = 0; i < (n - base) / width; i++)
        tail += filler;
    c.prompt.insert(c.prompt.size() - question.size(), tail);
    auto size = tok.encode(render(c) + prefix, false).size();
    if (size > n)
        throw std::runtime_error("haystack overflow");
    while (size < n) {
        c.prompt.insert(c.prompt.size() - question.size(), " log");
        size = tok.encode(render(c) + prefix, false).size();
        // A newline pair can split into two tokens after inserting the first word.
        if (size > n)
            throw std::runtime_error("haystack padding overflow");
    }
    return c;
}
Object measure(const Case &c, const Tokenizer &tok, GlimmerRunner &r, ze::ZeContext &ctx,
               const fs::path &dir, const fs::path &reference, KvFormat fmt) {
    bool needle = c.domain.starts_with("niah_");
    auto chat = render(c) + (needle ? prefix : "");
    auto ids = tok.encode(chat, false);
    auto hash = digest(ids);
    Object retrieval;
    if (needle) {
        auto pos = tok.encode(chat.substr(0, chat.find(answer)), false).size();
        auto expected = tok.encode(answer, false);
        if (expected.size() != 1 || pos >= ids.size() / 3 || ids.at(pos) != expected[0] ||
            ids.size() - pos <= 2048 || c.domain != "niah_" + std::to_string(ids.size()))
            throw std::runtime_error("invalid needle position, token or context");
        constexpr MuseGlimmerConfig cfg{};
        int64_t local = cfg.num_local_layers() * KvCache::ring_slots * 1024;
        int64_t global = cfg.global_kv_bytes(ids.size(), fmt);
        retrieval = {{"needle_index", int64_t(pos)},
                     {"expected", answer},
                     {"assistant_prefix", prefix},
                     {"global_bytes", global},
                     {"local_ring_bytes", local},
                     {"allocated_bytes", global + local},
                     {"allocated_after_growth_bytes", 2 * global + local},
                     {"live_bytes", int64_t(cfg.kv_cache_bytes(ids.size(), KvFormat::BF16, fmt))}};
    }
    auto file = c.domain + "-" + hash + ".bin";
    std::ofstream out(dir / file, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(hash.data(), hash.size());
    r.reset();
    std::cerr << c.domain << " prefill " << ids.size() << "\n";
    auto start = Clock::now();
    auto p = r.prefill(ids, true);
    auto prefill = elapsed(start);
    std::cerr << "prefill " << prefill << "s\n";
    Prediction first;
    if (needle)
        first = p;
    Tokens greedy;
    Samples sensors;
    std::exception_ptr sensor_error;
    std::jthread monitor([&](std::stop_token stop) {
        try {
            do {
                sensors.sample(ctx);
                std::this_thread::sleep_for(std::chrono::milliseconds(80));
            } while (!stop.stop_requested());
        } catch (...) {
            sensor_error = std::current_exception();
        }
    });
    std::vector<double> rates;
    double seconds = 0;
    for (int i = 0; i < 32; i++) {
        if (i) {
            start = Clock::now();
            p = r.decode_step(greedy.back(), true);
            auto dt = elapsed(start);
            seconds += dt;
            rates.push_back(1 / dt);
            if (i % 5 == 1)
                std::cerr << c.domain << " step " << i << " " << dt << "s\n";
        }
        greedy.push_back(p.top.front().token_id);
        write_step(out, p);
    }
    monitor.request_stop();
    monitor.join();
    if (sensor_error)
        std::rethrow_exception(sensor_error);
    out.close();

    Array tokens;
    for (auto t : greedy)
        tokens.emplace_back(int64_t(t));
    Object result{{"domain", c.domain},
                  {"prompt_tokens", int64_t(ids.size())},
                  {"prompt_sha256", hash},
                  {"prefill_s", prefill},
                  {"token_sha256", digest(greedy)},
                  {"tokens", tokens},
                  {"decode_s", seconds},
                  {"tokens_per_s_pooled", 31 / seconds},
                  {"tokens_per_s_median", median(rates)},
                  {"gpu_mhz", median(sensors.mhz)},
                  {"power_w", median(sensors.watts)},
                  {"temp_c", median(sensors.temp)},
                  {"samples", int64_t(sensors.mhz.size())},
                  {"peak_vram_bytes", sensors.peak}};
    if (needle) {
        auto actual = tok.decode({greedy.data(), 1});
        retrieval.emplace_back("actual", actual);
        retrieval.emplace_back("exact", actual == answer);
        result.emplace_back("retrieval", retrieval);
    } else {
        result.emplace_back("prompt", c.prompt);
        result.emplace_back("chat", chat);
    }
    if (!reference.empty() && !(needle && fmt == KvFormat::BF16))
        result.emplace_back("comparison", score(r, ids, greedy, reference / file, hash, first));
    return result;
}
} // namespace
void shootout(const std::string &bf, const std::string &quant, const std::string &qat, KvFormat fmt,
              const std::string &output, const std::string &reference, bool niah) {
    if ((!bf.empty() + !quant.empty() + !qat.empty()) != 1 || output.empty() || (niah && quant.empty()))
        throw std::invalid_argument("expected --output DIR and one of --bf16, --quant, --qat DIR");
    auto path = !bf.empty() ? bf : !quant.empty() ? quant : qat;
    auto m = take(Manifest::open(path));
    if (m.format != (!bf.empty()      ? CheckpointFormat::BF16
                     : !quant.empty() ? CheckpointFormat::EXL3
                                      : CheckpointFormat::FRAC_Q4_256))
        throw std::invalid_argument("wrong checkpoint format");
    auto tok = take(Tokenizer::load(fs::path(path) / "tokenizer.json"));
    auto ctx = take(ze::ZeContext::create(take(ze::ZeLoader::open())));
    auto free = ctx->sysman_vram().value().free;
    std::cerr << "free VRAM " << free << "\n";
    if (!fs::create_directories(output))
        throw std::runtime_error("output already exists");
    GlimmerWeights w(ctx, m);
    GlimmerRunner r(w, fmt);
    r.set_plan(TelemetryPlan::Production);
    if (w.streamed) {
        if (free < (31ULL << 30))
            throw std::runtime_error("insufficient free VRAM");
        r.set_stream_cache_budget(29ULL << 30);
    }
    std::vector<Case> panel{
        {"coding", "Write a concise C++20 function to check if a number is prime."},
        {"math", "A train travels 60 km at 30 km/h and returns at 60 km/h. What is its average speed for "
                 "the round trip? Explain."},
        {"prose", "Write four lines of dialogue between a lighthouse keeper and a sailor about a bell "
                  "heard in the fog."},
        {"tool", "Call weather for Kyoto using <atem:function_calls>. Do not guess the result."}};
    if (niah) {
        panel.push_back(haystack(tok, 4096));
        panel.push_back(haystack(tok, 16384));
    }
    Array results;
    for (auto &c : panel) {
        results.emplace_back(measure(c, tok, r, *ctx, output, reference, fmt));
        std::ofstream json(fs::path(output) / "run.json");
        json.exceptions(std::ios::badbit | std::ios::failbit);
        json << to_json(Object{{"checkpoint", path},
                               {"kv", std::string(kv_format_spec(fmt).name)},
                               {"results", results}})
             << "\n";
    }
}
} // namespace ce
