#include "model/commands.hpp"
#include "model/glimmer_runner.hpp"
#include "quant/ref_cpu.hpp"
#include "telemetry/live_tap.hpp"
#include "text/chat_template.hpp"
#include "text/tokenizer.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <future>
#include <iostream>
#include <openssl/sha.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>

namespace ce {
namespace {
using model::take;
using Clock = std::chrono::steady_clock;
using Object = text::ChatValue::Object;
using Tokens = std::vector<uint32_t>;
constexpr auto blocks = kDefaultLiveBlocks;
constexpr auto width = MuseGlimmerConfig{}.hidden_size;
constexpr unsigned samples = 32, steps = 64;

void check(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
struct Client {
    int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    Client() = default;
    Client(const Client &) = delete;
    ~Client() { ::close(fd); }
    void connect(const std::string &path, bool stalled) {
        sockaddr_un address{};
        address.sun_family = AF_UNIX;
        check(fd >= 0 && path.size() < sizeof(address.sun_path), "tap client socket");
        std::memcpy(address.sun_path, path.c_str(), path.size() + 1);
        int bytes = 1024;
        timeval timeout{3, 0};
        check(!::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)), "socket timeout");
        if (stalled)
            check(!::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &bytes, sizeof(bytes)), "small viewer buffer");
        check(!::connect(fd, reinterpret_cast<sockaddr *>(&address), sizeof(address)), "tap connect");
    }
    void receive(void *dest, size_t bytes) {
        check(::recv(fd, dest, bytes, MSG_WAITALL) == ssize_t(bytes), "missing or partial tap frame");
    }
};

void clients(const LiveTap &tap, unsigned count) {
    auto end = Clock::now() + std::chrono::seconds(2);
    while (tap.stats().connected_clients != count) {
        check(Clock::now() < end, "tap client transition timeout");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

std::string digest(const Tokens &ids) {
    unsigned char hash[32];
    SHA256(reinterpret_cast<const unsigned char *>(ids.data()), ids.size() * sizeof(uint32_t), hash);
    std::ostringstream s;
    for (auto b : hash)
        s << std::hex << std::setfill('0') << std::setw(2) << unsigned(b);
    return s.str();
}

// Force the same committed input IDs in both passes, checking each prediction too.
Tokens parity(GlimmerRunner &runner, const Tokens &prompt, Client &client) {
    runner.set_plan(TelemetryPlan::Verification);
    runner.reset();
    auto pred = runner.prefill(prompt);
    Tokens tokens;
    for (unsigned i = 0; i < samples; ++i) {
        tokens.push_back(pred.top[0].token_id);
        pred = runner.decode_step(tokens.back());
    }
    std::vector<uint16_t> expected;
    for (auto &capture : runner.captures()) {
        if (capture.point != TapPoint::MlpResidual || capture.position < prompt.size() ||
            std::find(blocks.begin(), blocks.end(), capture.layer) == blocks.end())
            continue;
        auto row = expected.size() / width;
        check(capture.position == prompt.size() + row / blocks.size() &&
                  capture.layer == blocks[row % blocks.size()] && capture.values.size() == width,
              "incorrect verification residual shape");
        for (auto x : capture.values)
            expected.push_back(ref_cpu::to_bf16(x));
    }
    check(expected.size() == samples * blocks.size() * width, "missing verification residuals");

    runner.set_plan(TelemetryPlan::LiveSample);
    runner.reset();
    pred = runner.prefill(prompt);
    uint64_t seq = 0;
    size_t index = 0;
    for (unsigned i = 0; i < samples; ++i) {
        int32_t id = tokens[i];
        check(pred.top[0].token_id == id, "verification and live predictions differ");
        pred = runner.decode_step(id);
        auto header = [&] {
            TapRecordHeader h;
            client.receive(&h, sizeof(h));
            check(h.header_bytes == 64 && h.header_version == 1 && h.session_id == 1 &&
                      h.sample_seq == seq++ && h.logical_pos == prompt.size() + i && h.token_id == id &&
                      h.flags == tap_flags::kCommitted && h.phase == TapPhase::Decode,
                  "bad tap metadata");
            return h;
        };
        auto token = header();
        check(token.magic == kTapMagicItok && token.block_id == kTapNonBlockId && !token.payload_bytes,
              "bad ITOK");
        for (auto block : blocks) {
            auto h = header();
            std::array<uint16_t, width> payload;
            check(h.magic == kTapMagicItap && h.block_id == block && h.dtype == TapDType::BF16 &&
                      h.sequence_id == token.sequence_id && h.point == TapPoint::MlpResidual && h.rank == 1 &&
                      h.dim0 == width && h.payload_bytes == sizeof(payload),
                  "bad ITAP");
            client.receive(payload.data(), sizeof(payload));
            for (auto x : payload)
                check(std::isfinite(ref_cpu::from_bf16(x)) && x == expected[index++],
                      "live BF16 residual differs from verification");
        }
    }
    return tokens;
}

struct Trial {
    Tokens ids;
    double seconds;
    Object report;
};

Trial measure(GlimmerRunner &runner, const Tokens &prompt, TelemetryPlan plan) {
    runner.set_plan(plan);
    runner.reset();
    auto pred = runner.prefill(prompt);
    auto sensor = std::async(std::launch::async, [] {
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        return ze::read_gpu_telemetry();
    });
    Trial trial;
    trial.ids.reserve(steps);
    std::array<double, steps> rates{};
    auto start = Clock::now(), last = start;
    for (auto &rate : rates) {
        trial.ids.push_back(pred.top[0].token_id);
        pred = runner.decode_step(trial.ids.back());
        auto now = Clock::now();
        rate = 1 / std::chrono::duration<double>(now - last).count();
        last = now;
    }
    trial.seconds = std::chrono::duration<double>(last - start).count();
    std::sort(rates.begin(), rates.end());
    auto gpu = sensor.get();
    trial.report = {{"tokens", int(steps)},
                    {"token_sha256", digest(trial.ids)},
                    {"tokens_per_s_pooled", steps / trial.seconds},
                    {"tokens_per_s_median", (rates[steps / 2 - 1] + rates[steps / 2]) / 2},
                    {"decode_ms", trial.seconds * 1000},
                    {"gpu_mhz", gpu.mhz.value()},
                    {"power_w", gpu.board_watts.value()},
                    {"temp_c", gpu.package_c.value()},
                    {"vram_c", gpu.vram_c.value()}};
    return trial;
}
} // namespace

int test_tap_bcs(const std::string &checkpoint) {
    auto manifest = take(Manifest::open(checkpoint));
    check(manifest.format == CheckpointFormat::FRAC_Q4_256, "expected Meta INT4 QAT");
    auto tok = take(text::Tokenizer::load(std::filesystem::path(checkpoint) / "tokenizer.json"));
    auto prompt = tok.encode("A recursive binary search in C++ can be implemented as follows:\n");
    auto ctx = take(ze::ZeContext::create(take(ze::ZeLoader::open())));
    check(ctx->device().copy_group == 1, "expected B70 copy-only cqg[1]");
    GlimmerWeights weights(ctx, manifest);
    auto path = "/tmp/ce-tap-" + std::to_string(::getpid()) + ".sock";
    LiveTap tap(*ctx, path);
    GlimmerRunner runner(weights);
    runner.set_live_tap(&tap);
    Tokens verified;
    {
        Client viewer;
        viewer.connect(path, false);
        clients(tap, 1);
        verified = parity(runner, prompt, viewer);
    }
    clients(tap, 0);
    auto before = tap.stats();
    check(before.completed_dma == samples * blocks.size() && before.emitted_socket == samples * 5,
          "incorrect BCS or frame count");

    // Warm the production graph separately. Both live graphs were replayed
    // during the parity pass. No client reads during either timed interval.
    runner.set_plan(TelemetryPlan::Production);
    runner.reset();
    auto first = runner.prefill(prompt);
    runner.decode_step(first.top[0].token_id);
    Client stalled;
    stalled.connect(path, true);
    clients(tap, 1);
    auto production = measure(runner, prompt, TelemetryPlan::Production);
    auto live = measure(runner, prompt, TelemetryPlan::LiveSample);
    tap.stop();
    auto end = tap.stats();
    check(production.ids == live.ids, "stalled viewer affected token IDs");
    check(end.dropped_socket_backpressure && !end.dropped_dma, "viewer failed to exercise backpressure");
    auto ratio = production.seconds / live.seconds;
    Object report{{"copy_group", 1},
                  {"itap_verified", int(before.completed_dma)},
                  {"itok_verified", int(samples)},
                  {"verified_token_sha256", digest(verified)},
                  {"finite_bf16_values_matched", int(samples * blocks.size() * width)},
                  {"production", production.report},
                  {"stalled", live.report},
                  {"stalled_speed_ratio", ratio},
                  {"elapsed_delta_ms", (live.seconds - production.seconds) * 1000},
                  {"dropped_socket_backpressure", int64_t(end.dropped_socket_backpressure)},
                  {"dropped_ring_full", int64_t(end.dropped_ring_full)},
                  {"dropped_dma", int64_t(end.dropped_dma)},
                  {"completed_dma", int64_t(end.completed_dma)}};
    std::cout << text::to_json(report) << std::endl;
    check(ratio >= 0.95, "stalled viewer slowed decode by over 5%");
    return 0;
}
} // namespace ce
