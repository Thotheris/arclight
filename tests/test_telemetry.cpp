#include "telemetry/autobrane.hpp"
#include "telemetry/tap_recorder.hpp"

#if CE_ENABLE_TELEMETRY == 1
#include "core/blake3.hpp"
#include "core/json_min.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>

namespace {
using namespace ce;
namespace fs = std::filesystem;
using namespace std::chrono_literals;

#define CHECK(expr)                                                                                          \
    do {                                                                                                     \
        if (!(expr))                                                                                         \
            throw std::runtime_error(#expr);                                                                 \
    } while (false)

struct TempDir {
    fs::path path;
    TempDir() {
        char name[] = "/tmp/ce-telemetry-XXXXXX";
        CHECK(::mkdtemp(name));
        path = name;
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

bool near(double x, double y) { return std::abs(x - y) < 1e-12; }

// Paired +/- basis vectors give a centered, flat, rank-r singular spectrum.
AutobraneBank bank(uint32_t r) {
    AutobraneBank b;
    b.reference_model_id = "BF16";
    AutobraneLayerBank l{0, 2 * r, r, {}};
    l.vectors.resize(l.count * r);
    for (size_t i = 0; i < l.count; ++i) {
        b.concept_labels.push_back("concept-" + std::to_string(i));
        l.vectors[i * r + i / 2] = (i % 2 ? -1 : 1);
    }
    for (auto id : kDefaultLiveBlocks) {
        l.layer = id;
        b.layers.push_back(l);
    }
    return b;
}

AutobraneBank scaled_bank(float magnitude, uint32_t dim) {
    AutobraneBank b;
    b.reference_model_id = "BF16";
    AutobraneLayerBank l{0, 6, dim, {}};
    l.vectors.resize(l.count * dim);
    for (size_t i = 0; i < l.count; ++i) {
        b.concept_labels.push_back("concept-" + std::to_string(i));
        for (size_t j = 0; j < dim; ++j) {
            const int pattern = int((i * 7 + j * 13) % 11) - 5;
            l.vectors[i * dim + j] = float(double(magnitude) * pattern / 5.0);
        }
    }
    b.layers.push_back(std::move(l));
    return b;
}

void test_extreme_scales() {
    const float magnitudes[] = {1e38f, 1e-30f};
    for (float magnitude : magnitudes) {
        auto b = scaled_bank(magnitude, 64);
        auto report = compare_against_frozen_bank(b, b);
        CHECK(report && report->layers.size() == 1);
        const auto &m = report->layers.front();
        CHECK(!m.non_finite_count);
        CHECK(std::isfinite(m.linear_cka) && near(m.linear_cka, 1));
        CHECK(std::isfinite(m.mean_cosine_sim) && near(m.mean_cosine_sim, 1));
        CHECK(std::isfinite(m.min_cosine_sim) && near(m.min_cosine_sim, 1));
        CHECK(m.delta_ij_mean_abs == 0 && m.delta_ij_rms == 0);
        CHECK(near(m.mnn_at_k, 1));
        CHECK(std::isfinite(m.ref_effective_rank) && m.ref_effective_rank > 0);
        CHECK(near(m.ref_effective_rank, m.cand_effective_rank));
    }
}

void test_geometry() {
    auto ref = bank(16);
    const auto id = compare_against_frozen_bank(ref, ref);
    CHECK(id && id->mnn_k == 25 && id->layers.size() == 4);
    for (const auto &m : id->layers) {
        CHECK(!m.non_finite_count && m.delta_ij_mean_abs == 0 && m.delta_ij_rms == 0);
        CHECK(m.mnn_at_k == 1 && m.linear_cka == 1);
        CHECK(near(m.ref_effective_rank, 16) && near(m.cand_effective_rank, 16));
        CHECK(m.mean_cosine_sim == 1 && m.min_cosine_sim == 1);
    }
    auto cand = ref;
    std::reverse(cand.layers.begin(), cand.layers.end());
    for (auto &l : cand.layers)
        for (size_t i = 0; i < l.vectors.size(); i += 2) {
            float x = l.vectors[i];
            l.vectors[i] = -l.vectors[i + 1];
            l.vectors[i + 1] = x;
        }
    auto rot = compare_against_frozen_bank(ref, cand);
    CHECK(rot);
    for (const auto &m : rot->layers) {
        CHECK(m.delta_ij_mean_abs == 0 && m.delta_ij_rms == 0);
        CHECK(m.mnn_at_k == 1 && m.linear_cka == 1);
        CHECK(m.mean_cosine_sim == 0 && m.min_cosine_sim == 0);
    }
    cand = ref;
    auto &l = cand.layers.front();
    std::fill(l.vectors.begin(), l.vectors.end(), 0);
    for (size_t i = 0; i < l.count; ++i)
        l.vectors[i * l.dim] = (i % 2 ? -1 : 1);
    auto collapsed = compare_against_frozen_bank(ref, cand);
    CHECK(collapsed);
    const auto &c = collapsed->layers[0];
    CHECK(near(c.cand_effective_rank, 1) && near(c.linear_cka, 0.25));
    CHECK(near(c.delta_ij_mean_abs, 30. / 31) && near(c.delta_ij_rms, std::sqrt(30. / 31)));
    CHECK(c.mnn_at_k < 1 && collapsed->layers[1].linear_cka == 1);

    auto small = bank(2);
    // Spectrum ratio 2:1, entropy rank 3 / 2^(2/3). The constant offset
    // changes cosines but cancels out of centered CKA and effective rank.
    for (auto &layer : small.layers)
        for (size_t j = 0; j < layer.vectors.size(); j += 2)
            layer.vectors[j] *= 2;
    auto shifted = small;
    for (float &x : shifted.layers[0].vectors)
        x += 3;
    auto offset = compare_against_frozen_bank(small, shifted);
    CHECK(offset && offset->mnn_k == 3);
    CHECK(near(offset->layers[0].cand_effective_rank, 3 / std::pow(2., 2. / 3)));
    CHECK(near(offset->layers[0].linear_cka, 1) && offset->layers[0].delta_ij_mean_abs > 0);
    auto shuffled = small;
    auto &v = shuffled.layers[0].vectors;
    std::swap_ranges(v.begin(), v.begin() + 2, v.begin() + 4);
    auto perm = compare_against_frozen_bank(small, shuffled, 1);
    CHECK(perm && perm->layers[0].delta_ij_mean_abs > 0 && perm->layers[0].linear_cka < 1);
    // Lowest-index top neighbors change from [2,2,0,0] to [1,0,0,1].
    CHECK(perm->layers[0].mnn_at_k == 0.25 && perm->layers[0].mean_cosine_sim == 0.5);

    v[0] = std::numeric_limits<float>::quiet_NaN();
    auto bad = compare_against_frozen_bank(small, shuffled);
    CHECK(bad && bad->layers[0].non_finite_count == 1 && bad->layers[1].non_finite_count == 0);
    CHECK(std::isnan(bad->layers[0].linear_cka));
    auto json = json::parse(autobrane_report_to_json(*bad));
    const auto &row = json.at("layers").array()[0];
    CHECK(row.at("non_finite_count").u64() == 1);
    CHECK(std::holds_alternative<std::nullptr_t>(row.at("linear_cka").data));
    CHECK(!compare_against_frozen_bank(small, small, 0));
    std::swap(shuffled.concept_labels[0], shuffled.concept_labels[1]);
    CHECK(!compare_against_frozen_bank(small, shuffled));
    auto sweep = bank(2);
    auto first = sweep.layers.front();
    sweep.layers.assign(52, first);
    for (uint32_t i = 0; i < 52; ++i)
        sweep.layers[i].layer = i;
    auto all = compare_against_frozen_bank(sweep, sweep);
    CHECK(all && all->layers.size() == 52 && all->layers.back().layer == 51);
    std::cout << "identity rank=" << id->layers.front().ref_effective_rank
              << " rotation CKA=" << rot->layers.front().linear_cka
              << " collapse rank=" << c.cand_effective_rank << " CKA=" << c.linear_cka << '\n';
}

std::vector<uint8_t> read_bytes(const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    CHECK(in);
    return {std::istreambuf_iterator<char>(in), {}};
}

void test_bank(const fs::path &dir) {
    auto a = dir / "a.ceab", b = dir / "b.ceab";
    auto ref = bank(16);
    CHECK(save_autobrane_bank(a, ref));
    auto loaded = load_autobrane_bank(a);
    CHECK(loaded && loaded->reference_model_id == ref.reference_model_id);
    CHECK(loaded->concept_labels == ref.concept_labels && loaded->layers.size() == ref.layers.size());
    CHECK(save_autobrane_bank(b, *loaded));
    auto raw = read_bytes(a);
    CHECK(raw == read_bytes(b) && std::memcmp(raw.data(), "CEAB", 4) == 0);
    auto rewrite = [&] {
        std::ofstream out(b, std::ios::binary);
        CHECK(out.write(reinterpret_cast<const char *>(raw.data()), raw.size()));
    };
    raw[raw.size() - 33] ^= 1;
    rewrite();
    auto bad = load_autobrane_bank(b);
    CHECK(!bad && bad.error().code == ErrorCode::IntegrityError);
    // Even a correctly hashed file with a forged layer dimension must fail.
    size_t offset = raw.size() - 32 - ref.layers.back().vectors.size() * sizeof(float) - 4;
    std::fill_n(raw.begin() + offset, 4, 0xff);
    auto digest = blake3_hash(std::span(raw).first(raw.size() - 32));
    std::copy(digest.begin(), digest.end(), raw.end() - 32);
    rewrite();
    CHECK(!load_autobrane_bank(b));
    raw.resize(10);
    rewrite();
    CHECK(!load_autobrane_bank(b));
    ref.layers[0].count++;
    CHECK(!save_autobrane_bank(b, ref) && !compare_against_frozen_bank(*loaded, ref));
    ref = *loaded;
    ref.layers[0].dim++;
    CHECK(!save_autobrane_bank(b, ref));
    ref = *loaded;
    ref.layers[0].layer = ref.layers[1].layer;
    CHECK(!save_autobrane_bank(b, ref));
}

void await_clients(const TapRecorder &r, uint64_t count) {
    auto end = std::chrono::steady_clock::now() + 2s;
    while (r.stats().connected_clients != count) {
        CHECK(std::chrono::steady_clock::now() < end);
        std::this_thread::sleep_for(1ms);
    }
}

struct Viewer {
    int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    explicit Viewer(const std::string &path) {
        CHECK(fd >= 0);
        int tiny = 256;
        CHECK(::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &tiny, sizeof(tiny)) == 0);
        timeval timeout{2, 0};
        CHECK(::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) == 0);
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        CHECK(path.size() < sizeof(addr.sun_path));
        std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
        CHECK(::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0);
    }
    ~Viewer() { ::close(fd); }
    std::vector<uint8_t> read(size_t n) const {
        std::vector<uint8_t> buf(n);
        CHECK(::recv(fd, buf.data(), n, MSG_WAITALL) == ssize_t(n));
        return buf;
    }
};

void test_wire(const fs::path &dir) {
    TapRecorderConfig cfg;
    cfg.unix_socket_path = dir / "wire.sock";
    cfg.capture_file_path = dir / "wire.trace";
    cfg.session_id = 74;
    cfg.max_payload_bytes = 8;
    cfg.max_capture_bytes = 2 * 64 + 8;
    TapRecorder r;
    CHECK(r.start(cfg));
    CHECK(!r.try_record_token(1, 2, 3, 0));
    CHECK(!fs::exists(cfg.unix_socket_path) && !fs::exists(cfg.capture_file_path));
    r.stop();
    cfg.plan = TelemetryPlan::LiveSample;
    CHECK(r.start(cfg));
    TapRecorder duplicate;
    CHECK(!duplicate.start(cfg));
    Viewer viewer(cfg.unix_socket_path);
    await_clients(r, 1);
    TapRecordHeader h{};
    h.session_id = cfg.session_id;
    h.sample_seq = 17;
    h.block_id = 14;
    h.sequence_id = 12;
    h.logical_pos = 456;
    h.phase = TapPhase::Verify;
    h.point = TapPoint::AttnResidual;
    h.flags = tap_flags::kSpeculative;
    h.dim0 = 4;
    h.payload_bytes = 8;
    std::array<uint8_t, 8> payload{0, 10, 20, 30, 40, 50, 60, 255};
    CHECK(!r.try_record_host(h, std::array<uint8_t, 9>{}));
    CHECK(!r.try_record_host(h, {}));
    h.block_id = 0;
    CHECK(!r.try_record_host(h, payload));
    h.block_id = 14;
    CHECK(r.try_record_host(h, payload));
    TapRecordHeader token{};
    token.magic = kTapMagicItok;
    token.session_id = cfg.session_id;
    token.sample_seq = 1;
    token.sequence_id = 12;
    token.logical_pos = 457;
    token.token_id = 12345;
    token.flags = tap_flags::kCommitted | tap_flags::kPrefixHit;
    CHECK(r.try_record_token(12, 457, 12345, token.flags));
    auto wire = viewer.read(cfg.max_capture_bytes);
    // v1 ends with four zero bytes, independent of ABI padding contents.
    auto expected = [](const TapRecordHeader &header) {
        std::array<uint8_t, 64> data{};
        std::memcpy(data.data(), &header, 60);
        return data;
    };
    CHECK(std::memcmp(wire.data(), expected(h).data(), 64) == 0);
    CHECK(std::memcmp(wire.data() + 64, payload.data(), payload.size()) == 0);
    CHECK(std::memcmp(wire.data() + 72, expected(token).data(), 64) == 0);
    CHECK(r.try_record_token(12, 458, 9, 0));
    r.stop();
    auto stats = r.stats();
    CHECK(stats.enqueued == 3 && stats.emitted_socket == 3 && stats.emitted_file == 2);
    CHECK(stats.dropped_oversize == 1 && stats.dropped_invalid == 1 && stats.dropped_file == 1);
    CHECK(!fs::exists(cfg.unix_socket_path) && read_bytes(cfg.capture_file_path) == wire);
}

void test_reuse(const fs::path &dir) {
    TapRecorderConfig cfg;
    cfg.plan = TelemetryPlan::LiveSample;
    cfg.unix_socket_path = dir / "reuse.sock";
    cfg.ring_slots = 3;
    TapRecorder r;
    CHECK(r.start(cfg));
    Viewer first(cfg.unix_socket_path), second(cfg.unix_socket_path);
    await_clients(r, 2);
    for (uint32_t i = 0; i < 12; ++i) {
        TapRecordHeader h{};
        h.block_id = 15;
        h.logical_pos = i;
        std::array<uint8_t, 4> data{uint8_t(i), 1, 2, 3};
        CHECK(r.try_record_host(h, data));
        data.fill(0xff);
        auto frame = first.read(68);
        CHECK(frame == second.read(68));
        TapRecordHeader received;
        std::memcpy(&received, frame.data(), sizeof(received));
        CHECK(received.sample_seq == i && received.logical_pos == i && received.session_id == 1);
        CHECK(received.payload_bytes == 4 && frame[64] == i && frame[67] == 3);
    }
    r.stop();
    CHECK(r.stats().emitted_socket == 24);
}

void test_stall(const fs::path &dir) {
    TapRecorderConfig cfg;
    cfg.plan = TelemetryPlan::LiveSample;
    cfg.unix_socket_path = dir / "stall.sock";
    TapRecorder r;
    CHECK(r.start(cfg));
    {
        Viewer viewer(cfg.unix_socket_path);
        await_clients(r, 1);
        std::vector<uint8_t> data(13 * 1024, 0x9d);
        TapRecordHeader h{};
        h.block_id = 51;
        h.dim0 = 6656;
        h.payload_bytes = data.size();
        auto start = std::chrono::steady_clock::now();
        for (unsigned i = 0; i < 2000; ++i) {
            h.logical_pos = i;
            r.try_record_host(h, data);
        }
        auto elapsed = std::chrono::steady_clock::now() - start;
        // Allow the drain to encounter a full socket even if the producer
        // filled its ring before the worker's next scheduling quantum.
        auto end = std::chrono::steady_clock::now() + 2s;
        auto s = r.stats();
        while (s.emitted_socket + s.dropped_socket_backpressure < s.enqueued && s.connected_clients &&
               std::chrono::steady_clock::now() < end) {
            std::this_thread::sleep_for(1ms);
            s = r.stats();
        }
        std::cout << "stalled viewer producer_ms="
                  << std::chrono::duration<double, std::milli>(elapsed).count() << " enqueued=" << s.enqueued
                  << " ring_full=" << s.dropped_ring_full << " socket_drops=" << s.dropped_socket_backpressure
                  << std::endl;
        CHECK(elapsed < 25ms);
        CHECK(s.enqueued + s.dropped_ring_full == 2000 && s.emitted_socket > 0);
        CHECK(s.dropped_socket_backpressure > 0);
    }
    r.try_record_token(1, 1, 1, 0);
    await_clients(r, 0);
    r.stop();
    CHECK(!fs::exists(cfg.unix_socket_path));
}
void test_stale_socket(const fs::path &dir) {
    TapRecorderConfig cfg;
    cfg.plan = TelemetryPlan::LiveSample;
    auto socket_path = dir / "stale.sock";
    cfg.unix_socket_path = socket_path;
    {
        int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        CHECK(fd >= 0);
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        CHECK(cfg.unix_socket_path.size() < sizeof(addr.sun_path));
        std::memcpy(addr.sun_path, cfg.unix_socket_path.c_str(), cfg.unix_socket_path.size() + 1);
        CHECK(::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0);
        ::close(fd);
    }
    CHECK(fs::exists(socket_path));
    TapRecorder first;
    CHECK(first.start(cfg));
    TapRecorder duplicate;
    CHECK(!duplicate.start(cfg));
    Viewer viewer(cfg.unix_socket_path);
    await_clients(first, 1);
    first.stop();
    CHECK(!fs::exists(socket_path));

    auto file_path = dir / "regular.sock";
    {
        std::ofstream out(file_path, std::ios::binary);
        out << "not a socket";
    }
    const std::vector<uint8_t> expected{'n', 'o', 't', ' ', 'a', ' ', 's', 'o', 'c', 'k', 'e', 't'};
    cfg.unix_socket_path = file_path;
    TapRecorder refused;
    CHECK(!refused.start(cfg));
    CHECK(read_bytes(file_path) == expected);
}
} // namespace

int main() try {
    TempDir tmp;
    test_geometry();
    test_extreme_scales();
    test_bank(tmp.path);
    test_wire(tmp.path);
    test_reuse(tmp.path);
    test_stall(tmp.path);
    test_stale_socket(tmp.path);
    return 0;
} catch (const std::exception &e) {
    std::cerr << "telemetry test failed: " << e.what() << '\n';
    return 1;
} catch (const ce::Error &e) {
    std::cerr << e.format() << '\n';
    return 1;
}
#else
int main() {
    using namespace ce;
    static_assert(!TelemetryGuard::compiled_in());
    static_assert(std::is_empty_v<TapRecorder> && std::is_empty_v<AutobraneBank>);
    TapRecorder r;
    auto start = r.start({});
    auto report = compare_against_frozen_bank({}, {});
    r.stop();
    return !start || !report || !autobrane_report_to_json(*report).empty() || r.try_record_host({}, {}) ||
           r.try_record_token(0, 0, 0, 0) || r.stats().enqueued;
}
#endif
