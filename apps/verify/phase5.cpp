#include "phase5.hpp"
#include "model/commands.hpp"
#include "model/session_pool.hpp"
#include "model/spec_runner.hpp"
#include "text/chat_template.hpp"
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <openssl/sha.h>
#include <thread>
#include <unistd.h>

namespace ce {
namespace {
using namespace model;
using namespace text;
using Object = ChatValue::Object;
using Tokens = std::vector<uint32_t>;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
constexpr auto rotated = KvFormat::Q4_g64;
void check(bool ok, const char *msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
void check(Result<void> r) {
    if (!r)
        throw r.error();
}
double elapsed(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v.at((v.size() - 1) / 2) + v.at(v.size() / 2)) / 2;
}
std::string digest(const Tokens &tokens) {
    unsigned char hash[32];
    SHA256(reinterpret_cast<const unsigned char *>(tokens.data()), tokens.size() * 4, hash);
    std::ostringstream s;
    for (auto b : hash)
        s << std::hex << std::setfill('0') << std::setw(2) << unsigned(b);
    return s.str();
}

struct Sensors {
    std::vector<double> clocks, power, pkg, vram;
    int64_t peak = 0;
    ze::ZeContext &ctx;
    std::jthread worker;
    void sample() {
        auto v = ctx.sysman_vram().value();
        peak = std::max(peak, int64_t(v.total - v.free));
    }
    explicit Sensors(ze::ZeContext &c)
        : ctx(c), worker([this](std::stop_token stop) {
              std::this_thread::sleep_for(std::chrono::milliseconds(20));
              do {
                  sample();
                  auto gpu = ze::read_gpu_telemetry();
                  if (gpu.mhz.value() > 0)
                      clocks.push_back(*gpu.mhz);
                  power.push_back(gpu.board_watts.value());
                  pkg.push_back(gpu.package_c.value());
                  vram.push_back(gpu.vram_c.value());
              } while (!stop.stop_requested());
          }) {}
    void finish(Object &o) {
        worker.request_stop();
        worker.join();
        sample();
        o.insert(o.end(), {{"gpu_mhz", clocks.empty() ? 0.0 : median(clocks)},
                           {"power_w", median(power)},
                           {"temp_c", median(pkg)},
                           {"vram_c", median(vram)},
                           {"sensor_samples", int(power.size())},
                           {"peak_vram_bytes", peak}});
    }
};
struct Trial {
    Prediction boundary;
    Tokens out;
    std::vector<double> rates;
    double ttft = 0, seconds = 0;
    bool done(unsigned count) const {
        return out.size() >= count || out.back() == 200001 || out.back() == 200008;
    }
    void step(SpecRunner &r, unsigned count) {
        auto t = Clock::now();
        auto path = r.step(count - out.size());
        out.insert(out.end(), path.emitted.begin(), path.emitted.begin() + path.keep);
        auto dt = elapsed(t);
        seconds += dt;
        rates.push_back(path.keep / dt);
    }
    void compare(const Trial &gold) const {
        check(out == gold.out, "token parity failure");
        check(!std::memcmp(boundary.top.data(), gold.boundary.top.data(), sizeof(boundary.top)),
              "boundary top-64 mismatch");
        check(boundary.logits.size() == gold.boundary.logits.size() &&
                  (boundary.logits.empty() ||
                   !std::memcmp(boundary.logits.data(), gold.boundary.logits.data(),
                                boundary.logits.size() * sizeof(float))),
              "boundary logits mismatch");
    }
    Object report(const Tokens &input) const {
        check(!rates.empty(), "no decode steps");
        return {{"prefill_tokens", int(input.size())},
                {"input_sha256", digest(input)},
                {"generated_tokens", int(out.size())},
                {"decode_steps", int(rates.size())},
                {"token_sha256", digest(out)},
                {"ttft_ms", ttft},
                {"tokens_per_s_pooled", (out.size() - 1) / seconds},
                {"tokens_per_s_median", median(rates)}};
    }
};

Tokens prompt(const Tokenizer &tok, unsigned n, bool alternate) {
    auto filler =
        tok.encode("The survey team checked the tide gauge and logged the wind speed.\n", false);
    auto tail = tok.encode(alternate ? "Write a C++ function to sum a vector of integers.\n"
                                     : "Write a C++ function to sort a vector of integers.\n",
                           false);
    Tokens v{tok.bos_id()};
    while (v.size() < n - tail.size())
        v.push_back(filler[(v.size() - 1) % filler.size()]);
    v.insert(v.end(), tail.begin(), tail.end());
    if (alternate)
        v[(n - 1) / (n < 512 ? 64 : 256) * (n < 512 ? 64 : 256)] = tok.encode("However", false).front();
    return v;
}
struct SpillDir {
    fs::path path;
    explicit SpillDir(const fs::path &base) {
        fs::create_directories(base);
        auto temp = (base / "trial-XXXXXX").string();
        if (!mkdtemp(temp.data()))
            throw std::runtime_error("cannot create private spill directory");
        path = temp;
    }
    ~SpillDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    void evict(PrefixCache &cache) {
        check(cache.spill_all());
        for (auto &entry : fs::directory_iterator(path)) {
            int fd = open(entry.path().c_str(), O_RDONLY | O_CLOEXEC);
            check(fd != -1, "cannot open spill");
            auto rc = posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            close(fd);
            check(!rc, "cannot evict spill pages");
        }
    }
};
int64_t read_bytes() {
    std::ifstream in("/proc/self/io");
    int64_t n;
    for (std::string key; in >> key >> n;)
        if (key == "read_bytes:")
            return n;
    throw std::runtime_error("missing process IO counters");
}

template <class Runner>
void prefix_trials(GlimmerWeights &w, Runner &r, const Tokenizer &tok, const fs::path &dir, KvFormat fmt,
                   unsigned n, float temp, bool bench) {
    constexpr bool spec = std::is_same_v<Runner, SpecRunner>;
    const unsigned block = n < 512 ? 64 : 256, count = 16;
    const auto input = prompt(tok, n, false), other = prompt(tok, n, true);
    const unsigned shared = (n - 1) / block * block;
    check(std::equal(input.begin(), input.begin() + shared, other.begin()) && input != other,
          "invalid partial prefix fixture");
    SpillDir spill(dir);
    PrefixCache cache({4ULL << 30, spill.path});
    SpecOptions opt;
    opt.full_logits = true;
    opt.sampling = {temp, 64, .95, {42, 0}};
    auto run = [&](const char *name, const Tokens &ids, PrefixCache *active, PrefixWrite policy,
                   unsigned match, bool disk, const Trial *gold) {
        r.set_prefix_cache(active, block, policy);
        Trial trial;
        Sensors sensors(*w.ctx);
        auto bytes = read_bytes();
        auto t = Clock::now();
        if constexpr (spec)
            trial.out.push_back(r.prefill(ids, opt, &trial.boundary));
        else {
            r.reset();
            trial.boundary = r.prefill(ids, true);
            trial.out.push_back(target_draw(trial.boundary, ids.size(), opt.sampling));
        }
        trial.ttft = 1000 * elapsed(t);
        bytes = read_bytes() - bytes;
        auto stats = r.last_prefill();
        check(stats.matched_prefix_tokens == match && stats.prefix_from_spill == disk,
              "wrong prefix length or tier");
        while (!trial.done(count)) {
            if constexpr (spec)
                trial.step(r, count);
            else {
                t = Clock::now();
                auto pred = r.decode_step(trial.out.back());
                trial.out.push_back(target_draw(pred, ids.size() + trial.out.size(), opt.sampling));
                auto dt = elapsed(t);
                trial.seconds += dt;
                trial.rates.push_back(1 / dt);
            }
        }
        if (gold)
            trial.compare(*gold);
        Object o = trial.report(ids);
        sensors.finish(o);
        o.insert(o.end(), {{"case", name},
                           {"kv", fmt == rotated ? "Q4_g64" : "BF16"},
                           {"spec", spec},
                           {"temperature", double(temp)},
                           {"matched_prefix_tokens", int(match)},
                           {"prefix_from_spill", disk},
                           {"read_bytes", bytes},
                           {"restore_ms", stats.restore_ms},
                           {"suffix_prefill_ms", active ? stats.suffix_prefill_ms : trial.ttft},
                           {"speedup", gold ? gold->ttft / trial.ttft : 1.0},
                           {"compared", bool(gold)}});
        std::cout << to_json(o) << std::endl;
        return trial;
    };
    constexpr auto read = PrefixWrite::ReadOnly;
    auto cold = run("cold", input, nullptr, read, 0, false, nullptr);
    if (bench) {
        run("prime", other, &cache, PrefixWrite::Boundary, 0, false, nullptr);
        run("ram", input, &cache, read, shared, false, &cold);
        spill.evict(cache);
        run("nvme", input, &cache, read, shared, true, &cold);
    } else {
        run("insert", input, &cache, PrefixWrite::RepeatAndBoundary, 0, false, &cold);
        run("ram_full", input, &cache, read, n - 1, false, &cold);
        auto partial = run("cold_partial", other, nullptr, read, 0, false, nullptr);
        run("ram_partial", other, &cache, read, shared, false, &partial);
        spill.evict(cache);
        run("nvme_full", input, &cache, read, n - 1, true, &cold);
        run("nvme_partial", other, &cache, read, shared, true, &partial);
    }
    r.set_prefix_cache(nullptr);
}
struct Needle {
    std::string domain, word;
    Tokens input;
    unsigned position;
};
Needle needle(const Tokenizer &tok, unsigned index) {
    constexpr std::array domains{"Aurora", "Orchard", "Compiler", "Museum"};
    constexpr std::array answers{" silver", " apple", " green", " blue"};
    constexpr std::array notes{
        "The survey team checked the tide gauge, logged the wind speed and returned to the harbor.\n",
        "The gardener checked the soil and watered every row of trees before sunset.\n",
        "The engineers ran the unit tests and checked the build log for errors.\n",
        "The curator checked the accession number and catalogued the painting.\n"};
    const std::string subject = std::string("The secret word for the ") + domains[index] + " archive is";
    ChatMessage user{"user", "Read these field notes and remember the secret word.\n"};
    for (unsigned i = 0; i < 32; ++i)
        user.content += notes[index];
    user.content += subject + answers[index] + ".\n";
    for (unsigned i = 0; i < 192; ++i)
        user.content += notes[index];
    user.content += std::string("\nWhat is the secret word for the ") + domains[index] +
                    " archive? Give the word first, then count from one to twenty in English.";
    ChatOptions opt;
    opt.add_generation_prompt = true;
    opt.current_date = "";
    opt.reasoning_strength = ReasoningStrength::Low;
    auto chat = take(render_chat({&user, 1}, opt)) + " to=user<|message|>" + subject;
    auto ids = tok.encode(chat, false);
    auto expected = tok.encode(answers[index], false);
    auto pos = tok.encode(chat.substr(0, chat.find(answers[index])), false).size();
    check(expected.size() == 1 && ids.at(pos) == expected[0] && ids.size() > pos + 2080 &&
              std::count(ids.begin(), ids.end(), expected[0]) == 1,
          "invalid recall fixture");
    return {domains[index], answers[index], std::move(ids), unsigned(pos)};
}

// A reservation alone can leave the device pages unbacked. Materialize
// every physical byte without advancing the logical prompt cursor.
void materialize(ze::ZeContext &ctx, KvCache &kv) {
    Commands cmd(ctx);
    const uint32_t zero = 0;
    for (unsigned layer = 0; layer < 52; ++layer) {
        size_t slots = layer % 4 == 3 ? kv.capacity() : KvCache::ring_slots;
        auto rc = ctx.api().zeCommandListAppendMemoryFill(
            cmd.get(), const_cast<void *>(kv.data(layer)), &zero, sizeof(zero),
            slots * kv.slot_bytes(layer), nullptr, 0, nullptr);
        if (rc)
            throw ze::ze_error("materialize reserved KV", rc);
    }
    cmd.flush();
}

void qualify(GlimmerWeights &w, SpecRunner &r, const Tokenizer &tok, unsigned count) {
    const unsigned cap = KvCache::context_limit / count;
    const uint64_t budget = count * kv_bytes_for_slot(rotated, cap);
    constexpr unsigned limit = 32;
    struct Request {
        Needle needle;
        Trial baseline, pooled;
        uint64_t id = 0;
        std::optional<SpecSession> state;
    };
    std::vector<Request> sessions(count);
    SpecOptions opt;
    opt.full_logits = true;
    auto prefill = [&](Trial &trial, const Needle &n) {
        auto t = Clock::now();
        trial.out.push_back(r.prefill(n.input, opt, &trial.boundary));
        trial.ttft = elapsed(t) * 1000;
    };
    for (unsigned i = 0; i < count; ++i) {
        auto &s = sessions[i];
        s.needle = needle(tok, i);
        prefill(s.baseline, s.needle);
        while (!s.baseline.done(limit))
            s.baseline.step(r, limit);
    }

    // Permit one extra logical session to test the byte budget independently
    // of the resident slot count. Reserve the full shape before any requests.
    SessionPool pool(w.ctx, {rotated, count + 1, cap, cap, budget});
    auto before = w.ctx->sysman_vram().value();
    Sensors sensors(*w.ctx);
    for (auto &s : sessions)
        s.id = take(pool.create_session());
    auto stats = pool.stats();
    check(stats.active_sessions == count && stats.allocated_kv_bytes == budget, "KV budget mismatch");
    auto extra = pool.create_session();
    check(!extra && extra.error().code == ErrorCode::OutOfMemory &&
              pool.stats().allocated_kv_bytes == budget,
          "over-budget session admitted");
    for (auto &s : sessions)
        materialize(*w.ctx, *take(pool.get_kv(s.id)));
    auto reserved = w.ctx->sysman_vram().value();
    for (auto &s : sessions) {
        r.bind_session(&pool, s.id);
        prefill(s.pooled, s.needle);
        s.state = r.suspend();
    }
    std::optional<KvSnapshot> host;
    if (count == 2) {
        host = take(pool.offload_session(sessions[1].id));
        check(pool.stats().offloaded_sessions == 1 && pool.stats().allocated_kv_bytes == budget / 2,
              "offload accounting");
    }
    bool pending;
    do {
        pending = false;
        for (auto &s : sessions) {
            if (!s.state)
                continue;
            if (host && &s == &sessions[1]) {
                check(pool.reload_session(s.id, *host));
                auto restored = take(pool.get_kv(s.id))->export_snapshot();
                check(restored.layers == host->layers && restored.lengths == host->lengths &&
                          restored.oldest == host->oldest && restored.seq_len == host->seq_len &&
                          pool.stats().allocated_kv_bytes == budget,
                      "reload changed KV bytes");
                host.reset();
            }
            r.resume(pool, std::move(*s.state));
            s.state.reset();
            s.pooled.step(r, limit);
            if (!s.pooled.done(limit)) {
                s.state = r.suspend();
                pending = true;
            }
        }
    } while (pending);
    r.bind_session();
    Object report{{"sessions", int(count)},
                  {"capacity_each", int(cap)},
                  {"pool_kv_bytes", int64_t(budget)},
                  {"before_pool_bytes", int64_t(before.total - before.free)},
                  {"reserved_vram_bytes", int64_t(reserved.total - reserved.free)},
                  {"budget_rejected", true},
                  {"session_b_reloaded", count == 2}};
    sensors.finish(report);
    ChatValue::Array rows;
    for (auto &s : sessions) {
        s.pooled.compare(s.baseline);
        // The model may emit the Markdown opener as its first token. Score
        // only the first complete word, never a later mention of the answer.
        auto answer = tok.decode(s.pooled.out, true);
        auto matches = [&](const std::string &prefix) {
            return answer.starts_with(prefix) &&
                   (answer.size() == prefix.size() ||
                    std::string_view(" .,;:!\n\r\t").find(answer[prefix.size()]) != std::string_view::npos);
        };
        if (!matches(s.needle.word) && !matches(" **" + s.needle.word.substr(1) + "**"))
            throw std::runtime_error(s.needle.domain + " recall failed, got " + answer);
        rows.emplace_back(Object{{"domain", s.needle.domain},
                                 {"needle_position", int(s.needle.position)},
                                 {"word", s.needle.word},
                                 {"completion", answer},
                                 {"first_token_exact", tok.decode({s.pooled.out.data(), 1}) == s.needle.word},
                                 {"recall", true},
                                 {"standalone", s.baseline.report(s.needle.input)},
                                 {"pooled", s.pooled.report(s.needle.input)}});
    }
    report.emplace_back("requests", std::move(rows));
    std::cout << to_json(report) << std::endl;
}
} // namespace

void phase5(std::string_view mode, GlimmerWeights &w, const Tokenizer &tok, const fs::path &drafter,
            const fs::path &spill, unsigned sessions) {
    check(bool(w.qat), "expected Meta INT4 QAT");
    if (mode == "--check-prefix-parity") {
        for (auto fmt : {KvFormat::BF16, rotated}) {
            GlimmerRunner serial(w, fmt);
            SpecRunner spec(w, fmt, drafter);
            for (auto n : {96u, 2336u})
                for (auto temp : {0.f, 1.f}) {
                    prefix_trials(w, serial, tok, spill, fmt, n, temp, false);
                    prefix_trials(w, spec, tok, spill, fmt, n, temp, false);
                }
        }
    } else {
        SpecRunner runner(w, rotated, drafter);
        if (mode == "--bench-prefix")
            for (auto n : {16384u, 32768u, 45056u})
                prefix_trials(w, runner, tok, spill, rotated, n, 0, true);
        else
            for (auto count : {1u, 2u, 4u})
                if (!sessions || sessions == count)
                    qualify(w, runner, tok, count);
    }
}
} // namespace ce
