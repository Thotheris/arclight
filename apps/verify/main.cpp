#include "phase5.hpp"
#include "model/commands.hpp"
#include "model/glimmer_runner.hpp"
#include "model/spec_runner.hpp"
#include "text/chat_template.hpp"
#include "text/tokenizer.hpp"
#if CE_ENABLE_TELEMETRY
#include "phase6.hpp"
#include "shootout.hpp"
namespace ce { int test_tap_bcs(const std::string &checkpoint); }
#include "telemetry/replay_abc.hpp"
#endif
#include <charconv>
#include <chrono>
#include <future>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <openssl/sha.h>
#include <sstream>
#include <thread>
namespace {
using namespace ce;
using namespace ce::model;
using Tokens = std::vector<uint32_t>;
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
std::string digest(std::span<const uint32_t> ids) {
    unsigned char hash[32];
    SHA256(reinterpret_cast<const unsigned char *>(ids.data()), ids.size_bytes(), hash);
    std::ostringstream s;
    for (auto b : hash)
        s << std::hex << std::setfill('0') << std::setw(2) << unsigned(b);
    return s.str();
}
void parity(GlimmerRunner &r, std::span<const uint32_t> tokens) {
    Tokens expected;
    std::vector<float> logits;
    for (size_t chunk : {tokens.size(), size_t(3), size_t(1)}) {
        r.reset();
        Prediction p;
        for (size_t i = 0; i < tokens.size(); i += chunk)
            p = chunk == 1 ? r.decode_step(tokens[i], i + 1 == tokens.size())
                           : r.prefill(tokens.subspan(i, std::min(chunk, tokens.size() - i)),
                                       i + chunk >= tokens.size());
        Tokens out;
        if (expected.empty())
            logits = p.logits;
        else if (p.logits != logits)
            throw std::runtime_error("chunk logits mismatch");
        for (int j = 0; j < 8; j++) {
            out.push_back(p.top.front().token_id);
            if (j < 7)
                p = r.decode_step(out.back());
        }
        std::cout << "chunk=" << chunk << " token_sha256=" << digest(out) << '\n';
        if (!expected.empty() && expected != out)
            throw std::runtime_error("chunk token mismatch");
        expected = out;
    }
}
Tokens chat_input(const text::Tokenizer &tok, const std::string &prompt, unsigned prefill_count) {
    text::ChatMessage user{"user", prompt};
    text::ChatOptions opt;
    opt.add_generation_prompt = true;
    opt.current_date = "";
    opt.reasoning_strength = text::ReasoningStrength::Low;
    auto input = tok.encode(take(text::render_chat({&user, 1}, opt)), false);
    if (prefill_count) {
        const auto prompt_size = input.size();
        input.resize(prefill_count);
        for (size_t i = prompt_size; i < input.size(); ++i)
            input[i] = input[i % prompt_size];
    }
    return input;
}
void generate(GlimmerRunner &r, const text::Tokenizer &tok, const std::string &prompt, unsigned count,
              bool warm, bool full, unsigned prefill_count) {
    auto input = chat_input(tok, prompt, prefill_count);
    Tokens out;
    if (warm) {
        auto warmup = r.prefill(input, full);
        for (int i = 0; count > 1 && i < 8; ++i)
            warmup = r.decode_step(warmup.top.front().token_id, full);
        r.reset();
    }
    std::vector<double> times;
    auto sample = [] {
        return std::async(std::launch::async, [] {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            return ze::read_gpu_telemetry();
        });
    };
    std::future<ze::GpuTelemetry> sensor;
    if (count == 1)
        sensor = sample();
    auto start = Clock::now();
    auto p = r.prefill(input, full);
    double prefill = elapsed(start);
    if (count > 1)
        sensor = sample();
    for (unsigned i = 0; i < count; i++) {
        auto t = uint32_t(p.top.front().token_id);
        out.push_back(t);
        if (t == 200001 || t == 200008 || i + 1 == count)
            break;
        start = Clock::now();
        p = r.decode_step(t, full);
        times.push_back(elapsed(start));
    }
    std::cout << tok.decode(out) << "\n";
    auto gpu = sensor.get();
    auto measured = [](std::optional<double> value) {
        if (!value)
            return std::string("null");
        std::ostringstream s;
        s << std::setprecision(12) << *value;
        return s.str();
    };
    std::sort(times.begin(), times.end());
    auto mid = times.size() / 2;
    std::cout << "{\"prefill_tokens\":" << input.size() << ",\"generated_tokens\":" << out.size()
              << ",\"prefill_tok_s\":" << input.size() / prefill << ",\"tokens_per_s_pooled\":"
              << (times.empty() ? 0 : times.size() / std::accumulate(times.begin(), times.end(), 0.))
              << ",\"tokens_per_s_median\":"
              << (times.empty() ? 0 : (1 / times[mid] + 1 / times[(times.size() - 1) / 2]) / 2)
              << ",\"gpu_mhz\":" << measured(gpu.mhz) << ",\"power_w\":" << measured(gpu.board_watts)
              << ",\"temp_c\":" << measured(gpu.package_c) << ",\"vram_c\":" << measured(gpu.vram_c)
              << ",\"token_sha256\":\"" << digest(out)
              << "\"}\n";
}
Tokens decode(GlimmerRunner *serial, SpecRunner *runner, const Tokens &input, SpecOptions opt,
              unsigned count, ze::ZeContext *measure = nullptr, const text::Tokenizer *tok = nullptr,
              bool split_round = false) {
    if (!serial && !runner)
        throw std::logic_error("missing decode runner");
    Tokens out;
    std::vector<double> rates;
    double draft = 0, verify = 0, commit = 0;
    unsigned bypasses = 0;
    auto start = Clock::now();
    if (runner)
        out.push_back(runner->prefill(input, opt));
    else {
        serial->reset();
        out.push_back(target_draw(serial->prefill(input, opt.needs_logits()), input.size(), opt.sampling));
    }
    double prefill = elapsed(start);
    const bool fused = runner && !split_round && runner->can_run_fused_round();
    std::optional<uint64_t> peak;
    ze::GpuTelemetry gpu;
    std::jthread sensor;
    if (measure)
        sensor = std::jthread([&](std::stop_token stop) {
            auto sample = [&] {
                if (auto v = measure->sysman_vram())
                    peak = std::max(peak.value_or(0), v->total - v->free);
            };
            sample();
            gpu = ze::read_gpu_telemetry();
            while (!stop.stop_requested()) {
                sample();
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            sample();
        });
    start = Clock::now();
    while (out.size() < count && out.back() != 200001 && out.back() != 200008) {
        auto step = Clock::now();
        auto before = out.size();
        if (fused) {
            bool bypass = false;
            auto path = runner->step(count - out.size(), &bypass);
            bypasses += bypass;
            out.insert(out.end(), path.emitted.begin(), path.emitted.begin() + path.keep);
            verify += elapsed(step);
        } else if (runner) {
            bypasses += runner->propose();
            draft += elapsed(step);
            auto t = Clock::now();
            runner->verify();
            verify += elapsed(t);
            t = Clock::now();
            auto path = runner->commit(count - out.size());
            out.insert(out.end(), path.emitted.begin(), path.emitted.begin() + path.keep);
            commit += elapsed(t);
        } else {
            auto p = serial->decode_step(out.back(), opt.needs_logits());
            out.push_back(target_draw(p, input.size() + before, opt.sampling));
            verify += elapsed(step);
        }
        rates.push_back((out.size() - before) / elapsed(step));
    }
    double total = elapsed(start);
    if (!measure)
        return out;
    sensor.request_stop();
    sensor.join();
    auto metric = [](std::optional<double> v) { return v ? std::to_string(*v) : "null"; };
    std::sort(rates.begin(), rates.end());
    size_t n = rates.size();
    double steps = std::max<size_t>(1, n);
    if (tok)
        std::cout << tok->decode(out) << '\n';
    std::cout << "{\"prefill_tokens\":" << input.size() << ",\"prefill_tok_s\":" << input.size() / prefill
              << ",\"generated_tokens\":" << out.size() << ",\"steps\":" << n
              << ",\"width\":" << (runner ? opt.draft.width : 0)
              << ",\"temperature\":" << opt.sampling.temperature
              << ",\"ze\":" << (opt.draft.scoring == TreeScoringMode::ZeroEntropyGumbel)
              << ",\"suffix_copy\":" << opt.suffix_copy << ",\"bypasses\":" << bypasses
              << ",\"tau\":" << (out.size() - 1) / steps << ",\"decode_s\":" << total
              << ",\"tokens_per_s_pooled\":" << (n ? (out.size() - 1) / total : 0)
              << ",\"tokens_per_s_median\":" << (n ? (rates[n / 2] + rates[(n - 1) / 2]) / 2 : 0)
              << ",\"draft_ms\":" << 1000 * draft / steps << ",\"verify_ms\":" << 1000 * verify / steps
              << ",\"fused_round\":" << (fused && n > bypasses ? "true" : "false")
              << ",\"round_ms\":" << 1000 * (draft + verify + commit) / steps
              << ",\"commit_ms\":" << 1000 * commit / steps
              << ",\"peak_vram_bytes\":" << (peak ? std::to_string(*peak) : "null")
              << ",\"gpu_mhz\":" << metric(gpu.mhz) << ",\"power_w\":" << metric(gpu.board_watts)
              << ",\"temp_c\":" << metric(gpu.package_c) << ",\"vram_c\":" << metric(gpu.vram_c)
              << ",\"token_sha256\":\"" << digest(out) << "\"}" << std::endl;
    return out;
}

void check_spec(GlimmerRunner &serial, SpecRunner &runner, const Tokens &input, SpecOptions opt,
                unsigned count, bool split_round) {
    for (float temp : {0.f, 1.f}) {
        opt.sampling = {temp, 64, .95, opt.sampling.key};
        auto expected = decode(&serial, nullptr, input, opt, count);
        if (expected.size() < 2)
            throw std::runtime_error("parity needs at least one decode step");
        std::cout << "serial temp=" << temp << " token_sha256=" << digest(expected) << std::endl;
        auto check = [&] {
            auto ids = decode(nullptr, &runner, input, opt, count, nullptr, nullptr, split_round);
            std::cout << "temp=" << temp << " width=" << opt.draft.width << " suffix=" << opt.suffix_copy
                      << " scoring=" << tree_scoring_mode_name(opt.draft.scoring)
                      << " token_sha256=" << digest(ids) << std::endl;
            if (ids != expected) {
                auto mismatch = std::mismatch(ids.begin(), ids.end(), expected.begin(), expected.end());
                throw std::runtime_error("speculative mismatch at token " +
                                         std::to_string(mismatch.first - ids.begin()));
            }
        };
        for (unsigned w : {7, 15, 23}) {
            opt.draft.width = w;
            for (bool copy : {false, true}) {
                opt.suffix_copy = copy;
                opt.draft.scoring = TreeScoringMode::BestFirstTemp;
                check();
                if (temp) {
                    opt.draft.scoring = TreeScoringMode::ZeroEntropyGumbel;
                    check();
                }
            }
        }
    }
}
} // namespace
int main(int argc, char **argv) try {
    using namespace ce;
    using namespace ce::model;
    std::string mode, quant, prompt, drafter;
    std::string spill = "/tmp/ce-p5-spill";
    SpecOptions spec;
    spec.sampling = {0, 64, .95, {42, 0}};
    bool sample_options = false, tree_options = false, keep_draft_bf16 = false;
#if CE_ENABLE_TELEMETRY
    std::string bf16, qat, output, reference;
    bool niah = false;
#endif
    KvFormat fmt = KvFormat::BF16;
    unsigned count = 64, sessions = 0;
    bool warm = false, graph = true, full = false, split_round = false;
    unsigned prefill_count = 0;
    auto prediction = PredictionOutput::Top64;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc)
                throw std::invalid_argument("missing " + arg + " value");
            return argv[i];
        };
        auto number = [&](auto &x) {
            auto str = value();
            auto [end, ec] = std::from_chars(str.data(), str.data() + str.size(), x);
            if (ec != std::errc{} || end != str.data() + str.size() || !std::isfinite(x))
                throw std::invalid_argument("invalid " + arg);
        };
        if (arg == "--drafter")
            drafter = value();
        else if (arg == "--sessions")
            number(sessions);
        else if (arg == "--spill-dir")
            spill = value();
        else if (arg == "--draft-bf16")
            keep_draft_bf16 = true;
        else if (arg == "--tree-width" || arg == "--tree-temp" || arg == "--ze" ||
                 arg == "--suffix-copy") {
            tree_options = true;
            if (arg == "--tree-width")
                number(spec.draft.width);
            if (arg == "--tree-temp")
                number(spec.draft.tree_temp);
            if (arg == "--ze")
                spec.draft.scoring = TreeScoringMode::ZeroEntropyGumbel;
            if (arg == "--suffix-copy")
                spec.suffix_copy = true;
        } else if (arg == "--temp" || arg == "--seed" || arg == "--top-k" || arg == "--top-p") {
            sample_options = true;
            if (arg == "--temp")
                number(spec.sampling.temperature);
            if (arg == "--seed")
                number(spec.sampling.key.seed);
            if (arg == "--top-k")
                number(spec.sampling.top_k);
            if (arg == "--top-p")
                number(spec.sampling.top_p);
        } else if (arg == "--generate" || arg == "--check-chunk-parity" || arg == "--check-spec-parity" ||
                   arg == "--bench-spec" || arg == "--check-prefix-parity" ||
                   arg == "--bench-prefix" || arg == "--qualify-longctx") {
            mode = arg;
            quant = value();
        }
#if CE_ENABLE_TELEMETRY
        else if (arg == "--test-tap-bcs" || arg == "--autobrane" || arg == "--shootout" || arg == "--abc" || arg == "--test-faults")
            mode = arg;
        else if (arg == "--output")
            output = value();
        else if (arg == "--reference")
            reference = value();
        else if (arg == "--niah")
            niah = true;
        else if (arg == "--qat")
            qat = value();
        else if (arg == "--quant")
            quant = value();
        else if (arg == "--bf16")
            bf16 = value();
#endif
        else if (arg == "--argmax")
            prediction = PredictionOutput::Argmax;
        else if (arg == "--split-round")
            split_round = true;
        else if (arg == "--no-graph")
            graph = false;
        else if (arg == "--full-logits")
            full = true;
        else if (arg == "--prefill-tokens") {
            auto s = value();
            auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), prefill_count);
            if (ec != std::errc{} || end != s.data() + s.size() || !prefill_count ||
                prefill_count > (1u << 20))
                throw std::invalid_argument("invalid prefill token count");
        } else if (arg == "--warmup")
            warm = true;
        else if (arg == "--prompt")
            prompt = value();
        else if (arg == "--max-tokens") {
            auto s = value();
            auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), count);
            if (ec != std::errc{} || end != s.data() + s.size() || !count)
                throw std::invalid_argument("invalid token count");
        } else if (arg == "--kv")
            fmt = std::map<std::string, KvFormat>{{"bf16", KvFormat::BF16},
                                                  {"int8", KvFormat::Q8_0},
                                                  {"q4_g64", KvFormat::Q4_g64},
                                                  {"q4_gs32", KvFormat::Q4_gs32}}
                      .at(value());
        else
            throw std::invalid_argument("unsupported option " + arg);
    }
#if CE_ENABLE_TELEMETRY
    if (mode == "--test-tap-bcs") {
        if (qat.empty() && quant.empty())
            throw std::invalid_argument("expected --qat CHECKPOINT");
        return test_tap_bcs(qat.empty() ? quant : qat);
    }
    if (mode == "--autobrane") {
        if (bf16.empty() || qat.empty() || quant.empty())
            throw std::invalid_argument("expected --bf16 BF16 --qat INT4 --quant EXL3");
        return run_autobrane(bf16, qat, quant);
    }
    if (mode == "--shootout") {
        shootout(bf16, quant, qat, fmt, output, reference, niah);
        return 0;
    }
    if (mode == "--abc" && bf16.empty())
        throw std::invalid_argument("missing BF16 checkpoint");
#endif
    if (mode.empty() || quant.empty())
        throw std::invalid_argument("missing mode or checkpoint");
    const bool p5 = mode == "--check-prefix-parity" || mode == "--bench-prefix" || mode == "--qualify-longctx";
    if (sessions && (mode != "--qualify-longctx" || (sessions != 1 && sessions != 2 && sessions != 4)))
        throw std::invalid_argument("expected --qualify-longctx with --sessions 1, 2 or 4");
    if (split_round && (p5 || drafter.empty()))
        throw std::invalid_argument("--split-round requires speculative generation, parity or benchmark");
    if (p5 && (drafter.empty() || sample_options || tree_options || keep_draft_bf16 || !graph))
        throw std::invalid_argument("Phase 5 requires --drafter with default graph, precision and sampling");
    if (!p5 && (!drafter.empty() || sample_options) && mode != "--generate" && mode != "--bench-spec" &&
        mode != "--check-spec-parity")
        throw std::invalid_argument("sampling and drafting require generation or speculative modes");
    if ((tree_options || keep_draft_bf16 || mode == "--check-spec-parity" || mode == "--bench-spec") &&
        drafter.empty())
        throw std::invalid_argument("missing --drafter");
    if (spec.draft.width > 31 || spec.draft.width % 8 != 7 || spec.draft.tree_temp <= 0 ||
        spec.sampling.temperature < 0 || spec.sampling.top_p <= 0 || spec.sampling.top_p > 1)
        throw std::invalid_argument("invalid tree or sampling options");
    auto m = take(Manifest::open(quant));
    if (m.format != CheckpointFormat::EXL3 && m.format != CheckpointFormat::FRAC_Q4_256)
        throw std::invalid_argument("expected quantized target");
    auto tok = take(text::Tokenizer::load(std::filesystem::path(quant) / "tokenizer.json"));
    auto ctx = take(ze::ZeContext::create(take(ze::ZeLoader::open())));
    if (auto v = ctx->sysman_vram())
        std::cerr << "free VRAM " << v->free << "/" << v->total << '\n';
    std::cout << std::setprecision(12);
#if CE_ENABLE_TELEMETRY
    if (mode == "--abc") {
        auto ids = tok.encode(prompt.empty() ? "Hello" : prompt);
        auto tokens = replay_abc(ctx, take(Manifest::open(bf16)), m, ids, fmt);
        for (unsigned j = 0; j < 3; j++)
            std::cout << char('A' + j) << " token_sha256=" << digest({&tokens[j], 1}) << "\n";
        return 0;
    }
#endif
    GlimmerWeights w(ctx, m);
    if (p5) {
        phase5(mode, w, tok, drafter, spill, sessions);
        return 0;
    }
    if (mode == "--check-spec-parity" || mode == "--bench-spec" ||
        (mode == "--generate" && (sample_options || !drafter.empty()))) {
        spec.full_logits = full;
        std::unique_ptr<GlimmerRunner> serial;
        if (mode != "--generate" || drafter.empty()) {
            serial = std::make_unique<GlimmerRunner>(w, fmt);
            serial->set_graph(graph);
        }
        std::unique_ptr<SpecRunner> runner;
        if (!drafter.empty())
            runner = std::make_unique<SpecRunner>(w, fmt, drafter, graph, keep_draft_bf16);
        if (mode == "--bench-spec") {
            // Each line selects a trial while keeping the same weights resident.
            // A width of zero selects the serial baseline.
            std::string line;
            while (std::getline(std::cin, line)) {
                std::istringstream trial(line);
                bool ze;
                if (!(trial >> spec.draft.width >> spec.sampling.temperature >> ze >> spec.suffix_copy) ||
                    !std::getline(trial >> std::ws, prompt))
                    throw std::invalid_argument("expected width temperature ze suffix prompt");
                spec.draft.scoring =
                    ze ? TreeScoringMode::ZeroEntropyGumbel : TreeScoringMode::BestFirstTemp;
                auto input = chat_input(tok, prompt, prefill_count);
                auto *active = spec.draft.width ? runner.get() : nullptr;
                if (warm)
                    decode(serial.get(), active, input, spec, 9, nullptr, nullptr, split_round);
                decode(serial.get(), active, input, spec, count, ctx.get(), nullptr, split_round);
            }
        } else if (mode == "--check-spec-parity") {
            auto input = chat_input(
                tok,
                prompt.empty() ? "Write a concise C++20 function to check if a number is prime." : prompt,
                prefill_count);
            check_spec(*serial, *runner, input, spec, count, split_round);
        } else {
            auto input = chat_input(tok, prompt, prefill_count);
            if (warm)
                decode(serial.get(), runner.get(), input, spec, 9, nullptr, nullptr, split_round);
            decode(serial.get(), runner.get(), input, spec, count, ctx.get(), &tok, split_round);
        }
        return 0;
    }
    GlimmerRunner r(w, fmt, prediction);
    r.set_graph(graph);
    if (mode == "--generate")
        generate(r, tok, prompt, count, warm, full, prefill_count);
    if (mode == "--check-chunk-parity")
        parity(r,
               tok.encode(prompt.empty() ? "Write a concise C++20 function to check if a number is prime."
                                         : prompt));
#if CE_ENABLE_TELEMETRY
    if (mode == "--test-faults")
        test_faults(r, tok.encode("Hello world!"));
#endif
} catch (const ce::Error &e) {
    std::cerr << e.format() << '\n';
    return 1;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
