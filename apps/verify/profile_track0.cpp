// arclight-profile-track0: Track 0 diagnostic profiler (diagnostic builds only).
//
// This binary is compiled only when CE_HAS_OCLOC and CE_ENABLE_TELEMETRY are
// both on (see CMakeLists.txt). It never links into production binaries and
// its kernel-timestamp interception lives entirely in this translation unit:
// it swaps ZeLoader function pointers on the loader instance it owns, arms
// per-launch timestamp events only for explicit measurement windows, and
// restores the originals on destruction.
//
// Modes: kernels | prefill | batch | exits (default: all).
#include "core/manifest.hpp"
#include "model/commands.hpp"
#include "model/glimmer_runner.hpp"
#include "model/session_pool.hpp"
#include "model/spec_runner.hpp"
#include "text/chat_template.hpp"
#include "text/tokenizer.hpp"

#include <openssl/sha.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
using namespace ce;
using namespace ce::ze;
using model::take;
using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
double median_of(std::vector<double> v) {
    if (v.empty())
        return 0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (v[n / 2] + v[(n - 1) / 2]) / 2.0;
}
double mean_of(const std::vector<double> &v) {
    if (v.empty())
        return 0;
    return std::accumulate(v.begin(), v.end(), 0.0) / double(v.size());
}
std::string num(double x) {
    std::ostringstream os;
    os << std::setprecision(6) << x;
    return os.str();
}
std::string json_escape(const std::string &s) {
    std::string out;
    for (char c : s) {
        if (c == '"' || c == '\\')
            out += '\\';
        out += c;
    }
    return out;
}
void ze_check(ze_result_t rc, const char *what) {
    if (rc)
        throw ze_error(what, rc);
}
std::string token_digest(std::span<const int32_t> ids) {
    unsigned char hash[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char *>(ids.data()), ids.size_bytes(), hash);
    constexpr char hex[] = "0123456789abcdef";
    std::string out;
    for (unsigned char b : hash) {
        out += hex[b >> 4];
        out += hex[b & 15];
    }
    return out;
}
bool is_eos(int32_t id) {
    return id == 200001 || id == 200008;
}

// ---------------------------------------------------------------------------
// Kernel timestamp profiler (ZeLoader interception, measure.hpp pattern).
// ---------------------------------------------------------------------------
struct Bucket {
    uint64_t count = 0;
    double total_ms = 0, max_ms = 0;
};

class Profiler;
ze_result_t prof_create_hook(ze_module_handle_t, const ze_kernel_desc_t *, ze_kernel_handle_t *);
ze_result_t prof_set_arg_hook(ze_kernel_handle_t, uint32_t, size_t, const void *);
ze_result_t prof_launch_hook(ze_command_list_handle_t, ze_kernel_handle_t, const ze_group_count_t *,
                             ze_event_handle_t, uint32_t, ze_event_handle_t *);
ze_result_t prof_execute_hook(ze_command_queue_handle_t, uint32_t, ze_command_list_handle_t *,
                              ze_fence_handle_t);
ze_result_t prof_sync_hook(ze_command_queue_handle_t, uint64_t);

Profiler *g_active_profiler = nullptr;
decltype(ZeLoader::zeKernelCreate) g_orig_create_{};
decltype(ZeLoader::zeKernelSetArgumentValue) g_orig_set_arg_{};
decltype(ZeLoader::zeCommandListAppendLaunchKernel) g_orig_launch_{};
decltype(ZeLoader::zeCommandQueueExecuteCommandLists) g_orig_execute_{};
decltype(ZeLoader::zeCommandQueueSynchronize) g_orig_sync_{};

class Profiler {
  public:
    Profiler(std::shared_ptr<ZeLoader> loader, ZeContext &ctx_) : api_ref_(std::move(loader)), ctx(ctx_) {
        const auto &p = ctx.device().properties;
        timer_ns_ = p.timerResolution;
        valid_bits_ = p.kernelTimestampValidBits;
        if (!timer_ns_ || !valid_bits_ || valid_bits_ > 64)
            throw std::runtime_error("invalid BMG-G31 timestamp properties");
        mask_ = valid_bits_ == 64 ? UINT64_MAX : ((uint64_t(1) << valid_bits_) - 1);
        ZeLoader &api = *api_ref_;
        g_orig_create_ = api.zeKernelCreate;
        g_orig_set_arg_ = api.zeKernelSetArgumentValue;
        g_orig_launch_ = api.zeCommandListAppendLaunchKernel;
        g_orig_execute_ = api.zeCommandQueueExecuteCommandLists;
        g_orig_sync_ = api.zeCommandQueueSynchronize;
        g_active_profiler = this;
        api.zeKernelCreate = &prof_create_hook;
        api.zeKernelSetArgumentValue = &prof_set_arg_hook;
        api.zeCommandListAppendLaunchKernel = &prof_launch_hook;
        api.zeCommandQueueExecuteCommandLists = &prof_execute_hook;
        api.zeCommandQueueSynchronize = &prof_sync_hook;
    }
    ~Profiler() {
        ZeLoader &api = *api_ref_;
        api.zeKernelCreate = g_orig_create_;
        api.zeKernelSetArgumentValue = g_orig_set_arg_;
        api.zeCommandListAppendLaunchKernel = g_orig_launch_;
        api.zeCommandQueueExecuteCommandLists = g_orig_execute_;
        api.zeCommandQueueSynchronize = g_orig_sync_;
        if (g_active_profiler == this)
            g_active_profiler = nullptr;
        for (auto e : all_events_)
            if (api.zeEventDestroy)
                api.zeEventDestroy(e);
        if (pool_ && api.zeEventPoolDestroy)
            api.zeEventPoolDestroy(pool_);
    }
    Profiler(const Profiler &) = delete;
    Profiler &operator=(const Profiler &) = delete;

    ze_result_t create_hook(ze_module_handle_t module, const ze_kernel_desc_t *desc,
                            ze_kernel_handle_t *out) {
        auto rc = g_orig_create_(module, desc, out);
        if (!rc && out && *out)
            names_[*out] = desc && desc->pKernelName ? desc->pKernelName : "?";
        return rc;
    }
    ze_result_t set_arg_hook(ze_kernel_handle_t k, uint32_t idx, size_t size, const void *value) {
        if (size == sizeof(uint32_t) && value) {
            uint32_t v = 0;
            std::memcpy(&v, value, sizeof(v));
            args32_[k][idx] = v;
        }
        return g_orig_set_arg_(k, idx, size, value);
    }
    ze_result_t launch_hook(ze_command_list_handle_t list, ze_kernel_handle_t k,
                            const ze_group_count_t *grid, ze_event_handle_t ev, uint32_t n,
                            ze_event_handle_t *wait) {
        ze_event_handle_t use = ev;
        if (armed_ && !ev) {
            if (auto e = take_event()) {
                use = e;
                pending_.push_back({e, label(k, grid)});
            } else {
                ++overflow_;
            }
        } else if (armed_) {
            ++untimed_;
        }
        auto rc = g_orig_launch_(list, k, grid, use, n, wait);
        if (rc && use != ev) {
            for (size_t i = 0; i < pending_.size(); ++i) {
                if (pending_[i].event == use) {
                    pending_.erase(pending_.begin() + static_cast<long>(i));
                    break;
                }
            }
            if (use && api_ref_->zeEventHostReset)
                api_ref_->zeEventHostReset(use);
            free_events_.push_back(use);
        }
        return rc;
    }
    ze_result_t execute_hook(ze_command_queue_handle_t q, uint32_t n, ze_command_list_handle_t *lists,
                             ze_fence_handle_t fence) {
        ++submissions_;
        return g_orig_execute_(q, n, lists, fence);
    }
    ze_result_t sync_hook(ze_command_queue_handle_t q, uint64_t timeout) {
        auto t0 = Clock::now();
        auto rc = g_orig_sync_(q, timeout);
        sync_ms_ += elapsed_ms(t0);
        ++syncs_;
        if (armed_ && !rc)
            harvest();
        return rc;
    }

    void arm() { armed_ = true; }
    void disarm() { armed_ = false; }
    bool armed() const { return armed_; }
    void reset_stats() {
        for (const auto &p : pending_) {
            if (api_ref_->zeEventHostReset)
                api_ref_->zeEventHostReset(p.event);
            free_events_.push_back(p.event);
        }
        buckets_.clear();
        pending_.clear();
        timed_ = untimed_ = overflow_ = syncs_ = submissions_ = timestamp_errors_ = 0;
        last_decode_sliding_ = 0;
        last_decode_valid_ = false;
        sync_ms_ = 0;
    }
    double sync_ms() const { return sync_ms_; }
    uint64_t syncs() const { return syncs_; }
    uint64_t submissions() const { return submissions_; }

    std::string buckets_json(double per_iter_divisor) const {
        std::vector<std::pair<std::string, Bucket>> rows(buckets_.begin(), buckets_.end());
        std::sort(rows.begin(), rows.end(),
                  [](const auto &a, const auto &b) { return a.second.total_ms > b.second.total_ms; });
        std::ostringstream os;
        os << "[";
        bool first = true;
        for (const auto &[label, b] : rows) {
            if (!first)
                os << ",";
            first = false;
            os << "{\"kernel\":\"" << json_escape(label) << "\",\"count\":" << b.count
               << ",\"total_ms\":" << num(b.total_ms)
               << ",\"per_iter_ms\":" << num(per_iter_divisor > 0 ? b.total_ms / per_iter_divisor : 0)
               << ",\"max_ms\":" << num(b.max_ms) << "}";
        }
        os << "]";
        return os.str();
    }
    double total_ms() const {
        double s = 0;
        for (const auto &[_, b] : buckets_)
            s += b.total_ms;
        return s;
    }
    bool window_valid() const { return overflow_ == 0 && untimed_ == 0 && timestamp_errors_ == 0; }
    std::string counters_json() const {
        std::ostringstream os;
        os << "{\"timed_launches\":" << timed_ << ",\"untimed_launches\":" << untimed_
           << ",\"overflow_launches\":" << overflow_ << ",\"timestamp_query_errors\":" << timestamp_errors_
           << ",\"overflows\":" << overflow_ << ",\"untimed\":" << untimed_
           << ",\"window_valid\":" << (window_valid() ? "true" : "false")
           << ",\"syncs\":" << syncs_
           << ",\"submissions\":" << submissions_ << ",\"sync_ms\":" << num(sync_ms_)
           << ",\"gpu_timed_ms\":" << num(total_ms()) << "}";
        return os.str();
    }

  private:
    struct Pending {
        ze_event_handle_t event;
        std::string label;
    };
    std::string label(ze_kernel_handle_t k, const ze_group_count_t *grid) {
        std::string name = "?";
        if (auto it = names_.find(k); it != names_.end())
            name = it->second;
        const uint32_t gx = grid ? grid->groupCountX : 0;
        const uint32_t gy = grid ? grid->groupCountY : 0;
        std::string suffix;
        if (name.rfind("qat_linear_s8s4", 0) == 0) {
            // ARGS layout: ..., y(6), m(7), n(8), groups(9).
            std::string cat = "other";
            uint32_t n = 0, groups = 0;
            if (auto kit = args32_.find(k); kit != args32_.end()) {
                if (auto i8 = kit->second.find(8); i8 != kit->second.end())
                    n = i8->second;
                if (auto i9 = kit->second.find(9); i9 != kit->second.end())
                    groups = i9->second;
            }
            if (n == 8704)
                cat = "qkvg";
            else if (n == 6656 && groups == 16)
                cat = "o_proj";
            else if (n == 6656 && groups == 78)
                cat = "down_proj";
            else if (n == 39936)
                cat = "mlp_gu";
            else if (n == 202048)
                cat = "lm_head";
            suffix = "_" + cat + "_N" + std::to_string(n) + "_G" + std::to_string(groups);
        } else {
            // Exact per-launch classification from set-argument values (0-based
            // Level Zero arg indices) instead of modulo-52 launch counting,
            // which breaks under G6, N2 and Layer-51 kv_only.
            auto arg32 = [&](uint32_t idx) -> std::optional<uint32_t> {
                if (auto it = args32_.find(k); it != args32_.end()) {
                    if (auto jt = it->second.find(idx); jt != it->second.end())
                        return jt->second;
                }
                return std::nullopt;
            };
            if (name == "gqa_attn_decode_splitkv") {
                // q(0) kv(1) parts(2) pos(3) bytes(4) sliding(5)
                const uint32_t sliding = arg32(5).value_or(0);
                last_decode_sliding_ = sliding;
                last_decode_valid_ = true;
                suffix = sliding ? "_swa" : "_global";
            } else if (name == "gqa_attn_decode_splitkv_g64_coop") {
                // G6 cooperative Q4_g64 decode is launched only for !sliding.
                last_decode_sliding_ = 0;
                last_decode_valid_ = true;
                suffix = "_global";
            } else if (name == "gqa_attn_swa_fused_slm") {
                // N2 fused SLM attention is launched only for sliding SWA layers.
                last_decode_sliding_ = 1;
                last_decode_valid_ = true;
                suffix = "_swa";
            } else if (name == "gqa_attn_prefill") {
                // q(0) tiles(1) out(2) gate(3) stride(4) pos(5) bytes(6) sliding(7)
                const uint32_t sliding = arg32(7).value_or(0);
                suffix = sliding ? "_swa" : "_global";
            } else if (name == "gqa_attn_split_merge") {
                // parts(0) out(1) gate(2) stride(3) bytes(4) splits(5). Q4 global
                // slot words (72) are unambiguous; otherwise the immediately
                // preceding decode launch supplies this layer's sliding flag.
                const uint32_t bytes = arg32(4).value_or(0);
                const uint32_t sliding = bytes == 72u
                                             ? 0u
                                             : (last_decode_valid_ ? last_decode_sliding_ : 0u);
                suffix = sliding ? "_swa" : "_global";
            } else if (name == "kv_store_only") {
                // k(0) v(1) kv(2) pos(3) stride(4) bytes(5) sliding(6)
                const uint32_t sliding = arg32(6).value_or(0);
                suffix = sliding ? "_swa" : "_global";
            }
        }
        return name + suffix + "@" + std::to_string(gx) + "x" + std::to_string(gy);
    }
    void ensure_pool() {
        if (pool_)
            return;
        constexpr uint32_t host_visible = 1, timestamp_pool = 4;
        ze_event_pool_desc_t desc{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr,
                                  host_visible | timestamp_pool, 4096};
        auto device = ctx.device().handle;
        ze_check(api_ref_->zeEventPoolCreate(ctx.handle(), &desc, 1, &device, &pool_),
                 "timestamp event pool");
    }
    ze_event_handle_t take_event() {
        if (!free_events_.empty()) {
            auto e = free_events_.back();
            free_events_.pop_back();
            return e;
        }
        if (all_events_.size() >= 4096)
            return nullptr;
        ensure_pool();
        ze_event_desc_t desc{ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr, 0, 4, 0};
        desc.index = uint32_t(all_events_.size());
        ze_event_handle_t h{};
        ze_check(api_ref_->zeEventCreate(pool_, &desc, &h), "timestamp event");
        all_events_.push_back(h);
        return h;
    }
    void harvest() {
        for (auto &p : pending_) {
            ze_kernel_timestamp_result_t r{};
            ze_result_t qrc = api_ref_->zeEventQueryKernelTimestamp
                                  ? api_ref_->zeEventQueryKernelTimestamp(p.event, &r)
                                  : ze_result_t(1);
            if (!qrc) {
                const uint64_t ticks = (r.global.kernelEnd - r.global.kernelStart) & mask_;
                const double ms = double(ticks) * double(timer_ns_) / 1e6;
                auto &b = buckets_[p.label];
                b.count += 1;
                b.total_ms += ms;
                b.max_ms = std::max(b.max_ms, ms);
                ++timed_;
            } else {
                ++timestamp_errors_;
            }
            if (api_ref_->zeEventHostReset)
                api_ref_->zeEventHostReset(p.event);
            free_events_.push_back(p.event);
        }
        pending_.clear();
        // Query failures are counted in timestamp_errors_ (never throw through the
        // Level Zero hook); require_valid_window() fails the window at its boundary.
    }

    std::shared_ptr<ZeLoader> api_ref_;
    ZeContext &ctx;
    std::unordered_map<ze_kernel_handle_t, std::string> names_;
    std::unordered_map<ze_kernel_handle_t, std::map<uint32_t, uint32_t>> args32_;
    ze_event_pool_handle_t pool_{};
    std::vector<ze_event_handle_t> all_events_, free_events_;
    std::vector<Pending> pending_;
    uint64_t last_decode_sliding_ = 0;
    bool last_decode_valid_ = false;
    std::map<std::string, Bucket> buckets_;
    uint64_t timer_ns_ = 0;
    uint32_t valid_bits_ = 0;
    uint64_t mask_ = 0;
    bool armed_ = false;
    uint64_t timed_ = 0, untimed_ = 0, overflow_ = 0, syncs_ = 0, submissions_ = 0, timestamp_errors_ = 0;
    double sync_ms_ = 0;
};

ze_result_t prof_create_hook(ze_module_handle_t m, const ze_kernel_desc_t *d, ze_kernel_handle_t *out) {
    if (g_active_profiler)
        return g_active_profiler->create_hook(m, d, out);
    return g_orig_create_(m, d, out);
}
ze_result_t prof_set_arg_hook(ze_kernel_handle_t k, uint32_t idx, size_t size, const void *value) {
    if (g_active_profiler)
        return g_active_profiler->set_arg_hook(k, idx, size, value);
    return g_orig_set_arg_(k, idx, size, value);
}
ze_result_t prof_launch_hook(ze_command_list_handle_t list, ze_kernel_handle_t k,
                             const ze_group_count_t *grid, ze_event_handle_t ev, uint32_t n,
                             ze_event_handle_t *wait) {
    if (g_active_profiler)
        return g_active_profiler->launch_hook(list, k, grid, ev, n, wait);
    return g_orig_launch_(list, k, grid, ev, n, wait);
}
ze_result_t prof_execute_hook(ze_command_queue_handle_t q, uint32_t n, ze_command_list_handle_t *lists,
                              ze_fence_handle_t fence) {
    if (g_active_profiler)
        return g_active_profiler->execute_hook(q, n, lists, fence);
    return g_orig_execute_(q, n, lists, fence);
}
ze_result_t prof_sync_hook(ze_command_queue_handle_t q, uint64_t timeout) {
    if (g_active_profiler)
        return g_active_profiler->sync_hook(q, timeout);
    return g_orig_sync_(q, timeout);
}

struct WindowInvalidError : std::runtime_error {
    std::string detail_json;
    WindowInvalidError(const std::string &label, const std::string &counters)
        : std::runtime_error("invalid profiler timing window (" + label + "): " + counters),
          detail_json("{\"window_valid\":false,\"window\":\"" + json_escape(label) +
                      "\",\"counters\":" + counters + "}") {}
};

void require_valid_window(const Profiler &prof, const char *label) {
    if (!prof.window_valid())
        throw WindowInvalidError(label, prof.counters_json());
}

// Best-effort BMG-G31 sensors (requested device id 0xe223), mirroring the
// sysfs layout used by apps/bench/measure.hpp. Absent files yield nulls.
struct BoardSensors {
    std::filesystem::path energy, freq, pkg, vram;
    BoardSensors() {
        try {
            for (auto &card : std::filesystem::directory_iterator("/sys/class/drm")) {
                auto path = card.path() / "device";
                if (!card.path().filename().string().starts_with("card") ||
                    !std::filesystem::exists(path / "device"))
                    continue;
                uint32_t device = 0;
                if (!(std::ifstream(path / "device") >> std::hex >> device) || device != 0xe223)
                    continue;
                if (std::filesystem::exists(path / "tile0/gt0/freq0/act_freq"))
                    freq = path / "tile0/gt0/freq0/act_freq";
                for (auto &entry : std::filesystem::directory_iterator(path / "hwmon")) {
                    auto root = entry.path();
                    std::string el, pl, vl;
                    std::ifstream(root / "energy1_label") >> el;
                    std::ifstream(root / "temp2_label") >> pl;
                    std::ifstream(root / "temp3_label") >> vl;
                    if (el == "card" && pl == "pkg" && vl == "vram") {
                        energy = root / "energy1_input";
                        pkg = root / "temp2_input";
                        vram = root / "temp3_input";
                        return;
                    }
                }
            }
        } catch (...) {
        }
    }
    std::optional<double> read(const std::filesystem::path &p) const {
        double v;
        if (!p.empty() && (std::ifstream(p) >> v))
            return v;
        return std::nullopt;
    }
};

struct EnergyWindow {
    const BoardSensors &board;
    std::optional<double> start_uj, end_uj;
    Clock::time_point t0, t1;
    explicit EnergyWindow(const BoardSensors &b)
        : board(b), start_uj(b.read(b.energy)), t0(Clock::now()) {}
    void stop() {
        end_uj = board.read(board.energy);
        t1 = Clock::now();
    }
    double elapsed_us() const {
        return std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    // (energy_end_uj - energy_start_uj) / elapsed_us == average watts (uJ/us = W).
    std::optional<double> avg_watts() const {
        const double us = elapsed_us();
        if (!start_uj || !end_uj || us <= 0.0 || *end_uj < *start_uj)
            return std::nullopt;
        return (*end_uj - *start_uj) / us;
    }
};

struct Options {
    std::filesystem::path model_dir;
    std::filesystem::path drafter_dir;
    KvFormat kv = KvFormat::Q4_g64;
    std::string kv_name = "q4_g64";
    std::string mode = "all";
    std::filesystem::path json_path;
    bool lng = false, have_drafter = false;
};

std::vector<uint32_t> chat_ids(const text::Tokenizer &tok, const std::string &prompt) {
    text::ChatMessage user{"user", prompt};
    text::ChatOptions opt;
    opt.current_date = "";
    opt.add_generation_prompt = true;
    opt.reasoning_strength = text::ReasoningStrength::Low;
    return tok.encode(take(text::render_chat({&user, 1}, opt)), false);
}

const std::map<std::string, std::string> &standard_prompts() {
    static const std::map<std::string, std::string> prompts = {
        {"math",
         "A bakery makes 8 trays of 24 rolls each. It sells three quarters of them at $2 each and "
         "donates half the remaining rolls. How many rolls are left, and how much money did the "
         "bakery take in? Show the arithmetic briefly."},
        {"coding", "Write a concise C++20 function to check if a number is prime."},
        {"edit",
         "Copy this JSON tool call exactly, changing only \"dry_run\":true to \"dry_run\":false. "
         "Return only the JSON. {\"tool\":\"apply_patch\",\"arguments\":{\"path\":"
         "\"src/storage/cache.cpp\",\"action\":\"replace\",\"before\":\"return cache.lookup(request."
         "key, request.region, options.timeout);\",\"after\":\"return cache.lookup(request.key, "
         "request.region, options.timeout, options.retry);\",\"dry_run\":true,\"metadata\":"
         "{\"owner\":\"storage\",\"service\":\"inventory\",\"priority\":\"normal\","
         "\"review_required\":true}}}"},
        {"prose",
         "Write a vivid paragraph of about 90 words about a lighthouse keeper who hears a piano "
         "playing at sea. Use first person and end with a question."},
    };
    return prompts;
}

// Prefill `pos` dummy tokens into the runner's bound KV cache.
void prefill_fill(GlimmerRunner &runner, uint32_t pos) {
    std::vector<uint32_t> fill(pos, 42);
    runner.prefill(fill);
}

// ---------------------------------------------------------------------------
// Mode: kernels
// ---------------------------------------------------------------------------
std::string mode_kernels(const std::shared_ptr<ZeContext> &ctx, GlimmerWeights &weights, Profiler &prof,
                         const Options &opt) {
    std::ostringstream os;
    os << "{\"target\":[";
    {
        SessionPool pool(ctx, {opt.kv, 4, 4096, 262144, 0});
        GlimmerRunner runner(weights, opt.kv);
        const uint64_t sid = take(pool.create_session());
        KvCache *kv = take(pool.get_kv(sid));
        runner.bind_session(&pool, sid);
        std::vector<uint32_t> positions{156, 512, 2048, 16384};
        if (opt.lng)
            positions.push_back(65536);
        bool first_pos = true;
        for (uint32_t pos : positions) {
            runner.bind_session(&pool, sid);
            runner.reset();
            prefill_fill(runner, pos);
            for (uint32_t m : {1u, 24u, 32u}) {
                std::vector<uint32_t> toks(m, 42);
                auto rollback = [&] {
                    kv->rollback(pos);
                    runner.bind_session(&pool, sid);
                };
                // Graph-replayed wall time (no per-kernel timestamps).
                runner.set_graph(true);
                runner.verify_rows(std::span<const uint32_t>(toks));
                rollback();
                std::vector<double> graph_wall;
                for (int i = 0; i < 3; ++i) {
                    auto t0 = Clock::now();
                    runner.verify_rows(std::span<const uint32_t>(toks));
                    graph_wall.push_back(elapsed_ms(t0));
                    rollback();
                }
                // Ungraphed per-kernel GPU timestamp pass.
                runner.set_graph(false);
                runner.verify_rows(std::span<const uint32_t>(toks));
                rollback();
                std::vector<double> ungraphed_wall;
                prof.reset_stats();
                prof.arm();
                for (int i = 0; i < 3; ++i) {
                    auto t0 = Clock::now();
                    runner.verify_rows(std::span<const uint32_t>(toks));
                    ungraphed_wall.push_back(elapsed_ms(t0));
                    prof.disarm();
                    rollback();
                    prof.arm();
                }
                prof.disarm();
                require_valid_window(prof, "kernels.target_ungraphed");
                if (!first_pos)
                    os << ",";
                first_pos = false;
                os << "{\"pos\":" << pos << ",\"M\":" << m
                   << ",\"window_valid\":" << (prof.window_valid() ? "true" : "false")
                   << ",\"graph_wall_ms_median\":" << num(median_of(graph_wall))
                   << ",\"graph_wall_ms_mean\":" << num(mean_of(graph_wall))
                   << ",\"ungraphed_wall_ms_median\":" << num(median_of(ungraphed_wall))
                   << ",\"ungraphed_wall_ms_mean\":" << num(mean_of(ungraphed_wall))
                   << ",\"gpu_timed_ms_per_iter\":" << num(prof.total_ms() / 3.0)
                   << ",\"counters\":" << prof.counters_json()
                   << ",\"kernels\":" << prof.buckets_json(3.0) << "}";
                std::cerr << "kernels target pos=" << pos << " M=" << m
                          << " graph_ms=" << num(median_of(graph_wall))
                          << " gpu_ms=" << num(prof.total_ms() / 3.0) << "\n";
            }
        }
        runner.bind_session();
    }
    os << "],\"drafter\":[";
    if (opt.have_drafter) {
        SessionPool pool(ctx, {opt.kv, 4, 4096, 262144, 0});
        GlimmerRunner runner(weights, opt.kv);
        runner.set_graph(false);
        const uint64_t sid = take(pool.create_session());
        runner.bind_session(&pool, sid);
        DFlash2Drafter drafter(weights.ctx, opt.drafter_dir, false, weights.head.format);
        auto shared = runner.drafter_target();
        DraftOptions dopt;
        dopt.width = 23;
        dopt.tree_temp = 1.4f;
        dopt.key = {42, 0};
        bool first_pos = true;
        for (uint32_t pos : {156u, 2048u}) {
            runner.bind_session(&pool, sid);
            runner.reset();
            drafter.reset();
            const bool wide = runner.supports_wide_prefill();
            const uint32_t chunk_sz = wide ? 1024 : 32;
            std::vector<uint32_t> toks(pos, 42);
            Prediction pred;
            for (uint32_t off = 0; off < pos;) {
                const uint32_t n = std::min(chunk_sz, pos - off);
                pred = runner.prefill_chunk(std::span(toks).subspan(off, n), wide,
                                            off + n == pos, false, &drafter);
                off += n;
            }
            const int32_t anchor = pred.top[0].token_id;
            // propose() (W=23): repeatable, does not advance the drafter.
            prof.reset_stats();
            prof.arm();
            std::vector<double> propose_wall;
            for (int i = 0; i < 3; ++i) {
                auto t0 = Clock::now();
                drafter.propose(anchor, shared, dopt);
                propose_wall.push_back(elapsed_ms(t0));
            }
            prof.disarm();
            require_valid_window(prof, "kernels.drafter_propose");
            std::string propose_json = prof.buckets_json(3.0);
            double propose_gpu = prof.total_ms() / 3.0;
            std::string propose_counters = prof.counters_json();
            double propose_wall_ms = median_of(propose_wall);
            // commit(rows): restore the exported ring before each rep.
            const auto snap = drafter.export_context();
            std::string commit_json = "[";
            bool first_rows = true;
            for (uint32_t rows : {16u, 7u}) {
                prof.reset_stats();
                std::vector<double> walls;
                for (int i = 0; i < 3; ++i) {
                    drafter.import_context(snap);
                    auto taps = runner.tap_rows(0);
                    prof.arm();
                    auto t0 = Clock::now();
                    drafter.commit(taps, rows);
                    walls.push_back(elapsed_ms(t0));
                    prof.disarm();
                }
                require_valid_window(prof, "kernels.drafter_commit");
                if (!first_rows)
                    commit_json += ",";
                first_rows = false;
                commit_json += "{\"rows\":" + std::to_string(rows) +
                               ",\"window_valid\":" + (prof.window_valid() ? "true" : "false") +
                               ",\"wall_ms_median\":" + num(median_of(walls)) +
                               ",\"gpu_timed_ms_per_iter\":" + num(prof.total_ms() / 3.0) +
                               ",\"counters\":" + prof.counters_json() +
                               ",\"kernels\":" + prof.buckets_json(3.0) + "}";
            }
            commit_json += "]";
            if (!first_pos)
                os << ",";
            first_pos = false;
            os << "{\"pos\":" << pos << ",\"anchor\":" << anchor
               << ",\"window_valid\":true"
               << ",\"propose_wall_ms_median\":" << num(propose_wall_ms)
               << ",\"propose_gpu_timed_ms_per_iter\":" << num(propose_gpu)
               << ",\"propose_counters\":" << propose_counters
               << ",\"propose_kernels\":" << propose_json
               << ",\"commit\":" << commit_json << "}";
            std::cerr << "kernels drafter pos=" << pos << " propose_gpu_ms=" << num(propose_gpu)
                      << "\n";
        }
        runner.bind_session();
    }
    os << "]}";
    return os.str();
}

// ---------------------------------------------------------------------------
// Mode: prefill
// ---------------------------------------------------------------------------
std::string mode_prefill(const std::shared_ptr<ZeContext> &ctx, GlimmerWeights &weights, Profiler &prof,
                         const Options &opt) {
    GlimmerRunner runner(weights, opt.kv);
    runner.set_graph(false);
    std::unique_ptr<DFlash2Drafter> drafter;
    DFlash2Drafter::Target shared;
    if (opt.have_drafter) {
        drafter = std::make_unique<DFlash2Drafter>(weights.ctx, opt.drafter_dir, false,
                                                   weights.head.format);
        shared = runner.drafter_target();
    }
    std::ostringstream os;
    os << "[";
    bool first = true;
    for (uint32_t n_toks : {4096u, 16384u}) {
        std::vector<uint32_t> toks(n_toks, 42);
        // Target only.
        runner.reset();
        prof.reset_stats();
        prof.arm();
        auto t0 = Clock::now();
        runner.prefill(toks);
        double target_wall = elapsed_ms(t0);
        prof.disarm();
        require_valid_window(prof, "prefill.target_only");
        std::string target_kernels = prof.buckets_json(1.0);
        double target_gpu = prof.total_ms();
        std::string target_counters = prof.counters_json();

        double with_wall = 0, with_gpu = 0;
        std::string with_kernels = "[]", with_counters = "{}";
        if (drafter) {
            runner.reset();
            drafter->reset();
            const bool wide = runner.supports_wide_prefill();
            const uint32_t chunk_sz = wide ? 1024 : 32;
            prof.reset_stats();
            prof.arm();
            t0 = Clock::now();
            for (uint32_t off = 0; off < n_toks;) {
                const uint32_t n = std::min(chunk_sz, n_toks - off);
                runner.prefill_chunk(std::span(toks).subspan(off, n), wide, off + n == n_toks,
                                     false, drafter.get(), n_toks);
                off += n;
            }
            with_wall = elapsed_ms(t0);
            prof.disarm();
            require_valid_window(prof, "prefill.target_plus_drafter");
            with_kernels = prof.buckets_json(1.0);
            with_gpu = prof.total_ms();
            with_counters = prof.counters_json();
        }
        if (!first)
            os << ",";
        first = false;
        os << "{\"prefill_tokens\":" << n_toks << ",\"window_valid\":true"
           << ",\"target_only\":{\"window_valid\":true"
           << ",\"wall_ms\":" << num(target_wall)
           << ",\"gpu_timed_ms\":" << num(target_gpu) << ",\"counters\":" << target_counters
           << ",\"kernels\":" << target_kernels << "}"
           << ",\"target_plus_drafter\":{\"window_valid\":" << (drafter ? "true" : "null")
           << ",\"wall_ms\":" << num(with_wall)
           << ",\"gpu_timed_ms\":" << num(with_gpu) << ",\"counters\":" << with_counters
           << ",\"kernels\":" << with_kernels << "}"
           << ",\"draft_commit_ms_estimate\":" << num(with_gpu - target_gpu)
           << ",\"draft_commit_wall_estimate_ms\":" << num(with_wall - target_wall) << "}";
        std::cerr << "prefill N=" << n_toks << " target_ms=" << num(target_wall)
                  << " with_drafter_ms=" << num(with_wall) << "\n";
    }
    os << "]";
    (void)ctx;
    return os.str();
}

// ---------------------------------------------------------------------------
// Mode: batch (engine_adapter.cpp::step_batch sequence)
// ---------------------------------------------------------------------------
std::string mode_batch(const std::shared_ptr<ZeContext> &ctx, GlimmerWeights &weights, Profiler &prof,
                       const text::Tokenizer &tok, const Options &opt) {
    if (!opt.have_drafter)
        throw std::invalid_argument("batch mode requires --drafter");
    const auto prompt_ids = chat_ids(tok, standard_prompts().at("coding"));
    std::ostringstream os;
    os << "[";
    bool first_cfg = true;
    for (uint32_t slots_n : {1u, 2u, 4u}) {
        const uint32_t width = slots_n == 1 ? 23 : slots_n == 2 ? 15 : 7;
        SessionPool pool(ctx, {opt.kv, 4, 4096, 262144, 0});
        GlimmerRunner runner(weights, opt.kv);
        runner.set_graph(false);
        DFlash2Drafter drafter(weights.ctx, opt.drafter_dir, false, weights.head.format);
        auto shared = runner.drafter_target();

        std::vector<uint64_t> sids;
        std::vector<uint32_t> dctx;
        std::vector<KvCache *> kvs;
        std::vector<int32_t> anchors(slots_n, 0);
        std::vector<SpecProposal> props(slots_n);
        std::vector<SpecOptions> sopts(slots_n);
        TargetSampling greedy;
        greedy.temperature = 0;
        greedy.top_k = 64;
        greedy.top_p = 0.95;
        greedy.key = {42, 0};
        for (uint32_t s = 0; s < slots_n; ++s) {
            const uint64_t sid = take(pool.create_session());
            sids.push_back(sid);
            dctx.push_back(drafter.create_context());
            kvs.push_back(take(pool.get_kv(sid)));
            sopts[s].draft.width = width;
            sopts[s].draft.tree_temp = 1.4f;
            sopts[s].draft.key = {42, 0};
            sopts[s].sampling = greedy;
            sopts[s].suffix_copy = false;
        }
        // Prefill each slot through the drafter-aware chunked path.
        for (uint32_t s = 0; s < slots_n; ++s) {
            runner.bind_session(&pool, sids[s]);
            drafter.bind_context(dctx[s]);
            runner.reset();
            Prediction pred;
            for (size_t off = 0; off < prompt_ids.size();) {
                const size_t n = std::min<size_t>(32, prompt_ids.size() - off);
                pred = runner.prefill_chunk(std::span(prompt_ids).subspan(off, n), false,
                                            off + n == prompt_ids.size(), false, &drafter);
                off += n;
            }
            anchors[s] = target_draw(pred, prompt_ids.size(), greedy);
        }

        // Mirrors GlimmerBatchBackend::step_batch's packed multi-slot sequence
        // (propose_batch -> batch_forward -> commit_slot_trees -> commit_batch)
        // with suffix_copy=false and neural proposals for every slot.
        struct RoundTimes {
            double propose_ms = 0, batch_ms = 0, gpu_sync_ms = 0, host_append_ms = 0,
                   verify_ms = 0, compact_ms = 0, draft_commit_ms = 0, total_ms = 0;
            uint32_t kept_tokens = 0;
        };
        auto one_round = [&](std::vector<int32_t> *emitted_log) {
            RoundTimes rt;
            auto t_start = Clock::now();
            std::vector<DFlash2Drafter::BatchProposalReq> preqs;
            preqs.reserve(slots_n);
            for (uint32_t s = 0; s < slots_n; ++s)
                preqs.push_back(DFlash2Drafter::BatchProposalReq{dctx[s], anchors[s], sopts[s].draft});
            auto t0 = Clock::now();
            auto plans = drafter.propose_batch(preqs, shared);
            rt.propose_ms = elapsed_ms(t0);

            std::vector<BatchSlot> batch;
            batch.reserve(slots_n);
            for (uint32_t s = 0; s < slots_n; ++s) {
                props[s].copy = SuffixCache::Copy{};
                props[s].tree = plans[s];
                props[s].count = props[s].tree.m;
                std::copy_n(props[s].tree.tokens, props[s].count, props[s].ids.begin());
                batch.push_back(BatchSlot{&pool, sids[s], kvs[s], props[s].tokens(), &props[s].tree,
                                          sopts[s].needs_logits()});
            }
            const double sync0 = prof.sync_ms();
            t0 = Clock::now();
            auto rows = runner.batch_forward(batch, true);
            rt.batch_ms = elapsed_ms(t0);
            rt.gpu_sync_ms = prof.sync_ms() - sync0;
            rt.host_append_ms = std::max(0.0, rt.batch_ms - rt.gpu_sync_ms);

            t0 = Clock::now();
            std::vector<uint32_t> offsets(slots_n, 0), positions(slots_n, 0), keeps(slots_n, 0);
            std::vector<VerifiedPath> verified(slots_n);
            uint32_t offset = 0;
            for (uint32_t s = 0; s < slots_n; ++s) {
                offsets[s] = offset;
                auto slice = std::span(rows).subspan(offset, batch[s].tokens.size());
                drafter.bind_context(dctx[s]);
                positions[s] = drafter.length();
                verified[s] = props[s].verify(slice, positions[s], sopts[s].sampling);
                keeps[s] = std::min<uint32_t>(256, verified[s].keep);
                offset += uint32_t(slice.size());
            }
            rt.verify_ms = elapsed_ms(t0);

            std::vector<GlimmerRunner::SlotCommit> commits;
            std::vector<DFlash2Drafter::BatchCommitReq> dcommits;
            commits.reserve(slots_n);
            dcommits.reserve(slots_n);
            for (uint32_t s = 0; s < slots_n; ++s) {
                auto path = std::span(verified[s].path).first(keeps[s]);
                commits.push_back(
                    GlimmerRunner::SlotCommit{kvs[s], positions[s], path, batch[s].tree != nullptr});
                dcommits.push_back(DFlash2Drafter::BatchCommitReq{
                    dctx[s], runner.tap_rows(offsets[s]), uint32_t(batch[s].tokens.size()), path});
            }
            t0 = Clock::now();
            runner.commit_slot_trees(commits);
            rt.compact_ms = elapsed_ms(t0);
            t0 = Clock::now();
            drafter.commit_batch(dcommits);
            rt.draft_commit_ms = elapsed_ms(t0);
            for (uint32_t s = 0; s < slots_n; ++s) {
                drafter.bind_context(dctx[s]);
                if (kvs[s]->length(0) != drafter.length())
                    throw std::logic_error("batch draft cursor mismatch");
                anchors[s] = verified[s].emitted[keeps[s] - 1];
                rt.kept_tokens += keeps[s];
                if (emitted_log) {
                    auto sp = std::span(verified[s].emitted).first(keeps[s]);
                    emitted_log->insert(emitted_log->end(), sp.begin(), sp.end());
                }
            }
            rt.total_ms = elapsed_ms(t_start);
            return rt;
        };
        (void)one_round(nullptr); // warmup
        std::vector<double> v_propose, v_batch, v_sync, v_append, v_verify, v_compact, v_commit, v_total,
            v_tps;
        std::vector<int32_t> timed_emitted;
        double total_kept_ms = 0.0;
        uint64_t total_kept_tokens = 0;
        for (int i = 0; i < 5; ++i) {
            auto rt = one_round(&timed_emitted);
            v_propose.push_back(rt.propose_ms);
            v_batch.push_back(rt.batch_ms);
            v_sync.push_back(rt.gpu_sync_ms);
            v_append.push_back(rt.host_append_ms);
            v_verify.push_back(rt.verify_ms);
            v_compact.push_back(rt.compact_ms);
            v_commit.push_back(rt.draft_commit_ms);
            v_total.push_back(rt.total_ms);
            total_kept_ms += rt.total_ms;
            total_kept_tokens += rt.kept_tokens;
            v_tps.push_back(rt.total_ms > 0 ? double(rt.kept_tokens) / (rt.total_ms / 1e3) : 0.0);
        }
        // Armed per-kernel GPU timestamp window over the same packed rounds.
        prof.reset_stats();
        prof.arm();
        for (int i = 0; i < 5; ++i)
            (void)one_round(nullptr);
        prof.disarm();
        require_valid_window(prof, "batch.packed_rounds");
        const double gpu_timed_ms = prof.total_ms();
        const std::string batch_kernels = prof.buckets_json(5.0);
        const std::string batch_counters = prof.counters_json();
        for (uint32_t c : dctx)
            drafter.destroy_context(c);
        runner.bind_session();
        if (!first_cfg)
            os << ",";
        first_cfg = false;
        const double pooled_tps =
            total_kept_ms > 0 ? double(total_kept_tokens) / (total_kept_ms / 1e3) : 0.0;
        os << "{\"B\":" << slots_n << ",\"width\":" << width
           << ",\"path\":\"propose_batch+batch_forward+commit_slot_trees+commit_batch\""
           << ",\"window_valid\":" << (prof.window_valid() ? "true" : "false")
           << ",\"propose_ms\":" << num(median_of(v_propose))
           << ",\"batch_forward_ms\":" << num(median_of(v_batch))
           << ",\"gpu_sync_ms\":" << num(median_of(v_sync))
           << ",\"host_append_ms\":" << num(median_of(v_append))
           << ",\"verify_ms\":" << num(median_of(v_verify))
           << ",\"compact_ms\":" << num(median_of(v_compact))
           << ",\"draft_commit_ms\":" << num(median_of(v_commit))
           << ",\"total_round_ms\":" << num(median_of(v_total))
           << ",\"pooled_tok_per_s\":" << num(pooled_tps)
           << ",\"median_round_tok_per_s\":" << num(median_of(v_tps))
           << ",\"emitted_tokens\":" << timed_emitted.size()
           << ",\"token_sha256\":\"" << token_digest(timed_emitted) << "\""
           << ",\"gpu_timed_ms_per_iter\":" << num(gpu_timed_ms / 5.0)
           << ",\"counters\":" << batch_counters
           << ",\"kernels\":" << batch_kernels << "}";
        std::cerr << "batch B=" << slots_n << " total_ms=" << num(median_of(v_total))
                  << " pooled_tok_per_s=" << num(pooled_tps) << "\n";
    }
    os << "]";
    return os.str();
}

// ---------------------------------------------------------------------------
// Mode: exits (+ Anchor-Cutback DP oracle on prose greedy)
// ---------------------------------------------------------------------------
struct ExitTally {
    std::map<std::string, uint64_t> cats;
    std::vector<int> rescue_ranks; // all-depth true-parent oracle conditioned ranks
    uint64_t rounds = 0;
    // Raw unary top-16 shortlist misses (before bigram/tree selection).
    uint64_t raw_top16_misses_total = 0;
    std::vector<int> raw_miss_ranks_in_tile;
    uint64_t raw_miss_by_depth[15]{};
    // S1-A depth-1 anchor-conditioned rescue: applies ONLY to d==1 shortlist misses.
    uint64_t s1a_d1_misses = 0, s1a_d1_outside_tile = 0;
    std::vector<int> s1a_d1_ranks;
    // All-depth oracle per-depth top-16 shortlist hits (oracle, NOT S1-A).
    uint64_t oracle_top16_by_depth[15]{};
};

void classify_exit(ExitTally &tally, const WideTreePlan &tree, const VerifiedPath &acc,
                   const DraftDebugSnapshot &snap, const DFlash2Drafter &drafter,
                   uint32_t generated_before) {
    if (acc.eos || generated_before + acc.keep >= 256) {
        tally.cats["eos_or_limit"] += 1;
        return;
    }
    if (!acc.keep)
        return;
    const uint32_t node = acc.path[acc.keep - 1];
    const uint32_t exit_depth = tree.depth[node];
    const int32_t token = acc.emitted[acc.keep - 1];
    if (exit_depth >= 15) {
        tally.cats["depth_15_cap"] += 1;
        return;
    }
    const uint32_t d = exit_depth + 1; // logical next depth (1..15)
    if (d < snap.proj_off || d - snap.proj_off >= snap.proj_rows) {
        tally.cats["depth_15_cap"] += 1;
        return;
    }
    const uint32_t row = d - snap.proj_off; // packed row for logical depth d
    auto slice = std::span(snap.partial).subspan(size_t(row) * 198 * 16, 198 * 16);
    if (d == 1 && drafter.s1a_rescue()) {
        // When S1-A is active, snap.top[row] holds conditioned top-16; derive raw
        // unary top-16 membership directly from the raw tile3168 slice.
        int found_raw = -1;
        for (size_t i = 0; i < slice.size(); ++i)
            if (slice[i].token_id == token)
                found_raw = int(i);
        if (found_raw >= 0) {
            int raw_rank_check = 0;
            for (const auto &c : slice) {
                if (c.value > slice[size_t(found_raw)].value ||
                    (c.value == slice[size_t(found_raw)].value && c.token_id < token))
                    ++raw_rank_check;
            }
            if (raw_rank_check < 16) {
                tally.cats["in_top16_pruned"] += 1;
                return;
            }
        }
    } else {
        for (uint32_t i = 0; i < 16; ++i) {
            if (snap.top[row * 16 + i].token_id == token) {
                tally.cats["in_top16_pruned"] += 1;
                return;
            }
        }
    }
    ++tally.raw_top16_misses_total;
    ++tally.raw_miss_by_depth[d - 1];
    int found = -1;
    for (size_t i = 0; i < slice.size(); ++i)
        if (slice[i].token_id == token)
            found = int(i);
    if (d == 1)
        ++tally.s1a_d1_misses;
    if (found < 0) {
        tally.cats["missing_tile3168"] += 1;
        if (d == 1)
            ++tally.s1a_d1_outside_tile;
        return;
    }
    tally.cats["missing_top16_in_tile3168"] += 1;
    int raw_rank = 0;
    for (const auto &c : slice) {
        if (c.value > slice[size_t(found)].value ||
            (c.value == slice[size_t(found)].value && c.token_id < token))
            ++raw_rank;
    }
    tally.raw_miss_ranks_in_tile.push_back(raw_rank);

    // True-predecessor bigram rescore of the tile3168 pool: S1-A's exact pool at
    // d==1 (predecessor is anchor), and a non-S1-A true-parent oracle for d>1.
    std::vector<float> scores(slice.size());
    drafter.debug_score_candidates(tree.tokens[node], d, slice, scores);
    int rank = 0;
    for (size_t i = 0; i < slice.size(); ++i) {
        if (scores[i] > scores[size_t(found)] ||
            (scores[i] == scores[size_t(found)] && slice[i].token_id < token))
            ++rank;
    }
    tally.rescue_ranks.push_back(rank);
    if (rank < 16)
        ++tally.oracle_top16_by_depth[d - 1];
    if (d == 1)
        tally.s1a_d1_ranks.push_back(rank);
}

std::string tally_json(const ExitTally &tally, uint32_t generated,
                       const std::vector<int32_t> &tokens) {
    auto cat = [&](const char *name) {
        auto it = tally.cats.find(name);
        return it == tally.cats.end() ? uint64_t(0) : it->second;
    };
    auto top_hits = [](const std::vector<int> &rs) {
        uint64_t t16 = 0, t64 = 0;
        for (int r : rs) {
            if (r < 16)
                ++t16;
            if (r < 64)
                ++t64;
        }
        return std::pair<uint64_t, uint64_t>{t16, t64};
    };
    auto median_rank = [](const std::vector<int> &rs) {
        std::vector<double> v;
        v.reserve(rs.size());
        for (int r : rs)
            v.push_back(double(r));
        return num(median_of(v));
    };
    const auto all_hits = top_hits(tally.rescue_ranks);
    const auto s1a_hits = top_hits(tally.s1a_d1_ranks);
    std::ostringstream os;
    os << "{\"rounds\":" << tally.rounds << ",\"generated_tokens\":" << generated
       << ",\"token_sha256\":\"" << token_digest(tokens) << "\""
       << ",\"depth_15_cap\":" << cat("depth_15_cap") << ",\"eos_or_limit\":" << cat("eos_or_limit")
       << ",\"in_top16_pruned\":" << cat("in_top16_pruned")
       << ",\"missing_top16_in_tile3168\":" << cat("missing_top16_in_tile3168")
       << ",\"missing_tile3168\":" << cat("missing_tile3168")
       // Flat summary fields: raw unary misses vs S1-A d1 vs all-depth oracle.
       << ",\"raw_top16_shortlist_misses\":" << tally.raw_top16_misses_total
       << ",\"s1a_depth1_rescued_shortlist_hits\":" << s1a_hits.first
       << ",\"all_depth_oracle_rescued_shortlist_hits\":" << all_hits.first
       // Detailed attribution blocks, explicitly separated by scope.
       << ",\"raw_unary_shortlist\":{\"top16_shortlist_misses\":" << tally.raw_top16_misses_total
       << ",\"misses_in_tile3168\":" << cat("missing_top16_in_tile3168")
       << ",\"misses_outside_tile3168\":" << cat("missing_tile3168")
       << ",\"in_top16_shortlist_pruned\":" << cat("in_top16_pruned")
       << ",\"median_raw_rank_in_tile3168_of_misses\":" << median_rank(tally.raw_miss_ranks_in_tile) << "}"
       << ",\"s1a_depth1_rescued_shortlist\":{\"depth_scope\":\"d1_only_anchor_conditioned\""
       << ",\"depth1_raw_top16_shortlist_misses\":" << tally.s1a_d1_misses
       << ",\"misses_outside_tile3168\":" << tally.s1a_d1_outside_tile
       << ",\"eligible_misses_in_tile3168\":" << tally.s1a_d1_ranks.size()
       << ",\"rescued_top16_shortlist_hits\":" << s1a_hits.first
       << ",\"conditioned_pool_top64_hits\":" << s1a_hits.second
       << ",\"median_conditioned_rank\":" << median_rank(tally.s1a_d1_ranks) << "}"
       << ",\"all_depth_oracle_rescued_shortlist\":{\"depth_scope\":\"d1_to_15_true_parent_oracle_not_s1a\""
       << ",\"raw_top16_shortlist_misses\":" << tally.raw_top16_misses_total
       << ",\"misses_outside_tile3168\":" << cat("missing_tile3168")
       << ",\"eligible_misses_in_tile3168\":" << tally.rescue_ranks.size()
       << ",\"rescued_top16_shortlist_hits\":" << all_hits.first
       << ",\"conditioned_pool_top64_hits\":" << all_hits.second
       << ",\"median_conditioned_rank\":" << median_rank(tally.rescue_ranks)
       << ",\"raw_top16_misses_by_depth\":[";
    for (unsigned i = 0; i < 15; ++i)
        os << (i ? "," : "") << tally.raw_miss_by_depth[i];
    os << "],\"rescued_top16_by_depth\":[";
    for (unsigned i = 0; i < 15; ++i)
        os << (i ? "," : "") << tally.oracle_top16_by_depth[i];
    os << "]}}";
    return os.str();
}

std::string mode_exits(GlimmerWeights &weights, const text::Tokenizer &tok, const Options &opt,
                       Profiler &prof) {
    (void)prof;
    if (!opt.have_drafter)
        throw std::invalid_argument("exits mode requires --drafter");
    SpecRunner runner(weights, opt.kv, opt.drafter_dir, false, false);
    std::ostringstream os;
    os << "{";
    std::vector<int32_t> prose_greedy;
    bool first = true;
    for (float temp : {0.0f, 1.0f}) {
        for (const auto &[name, prompt] : standard_prompts()) {
            SpecOptions sopt;
            sopt.draft.width = 23;
            sopt.draft.tree_temp = 1.4f;
            sopt.draft.key = {42, 0};
            sopt.sampling.temperature = temp;
            sopt.sampling.top_k = 64;
            sopt.sampling.top_p = 0.95;
            sopt.sampling.key = {42, 0};
            sopt.suffix_copy = false;
            sopt.full_logits = false;
            const auto ids = chat_ids(tok, prompt);
            ExitTally tally;
            std::vector<int32_t> generated;
            int32_t anchor = runner.prefill(ids, sopt);
            generated.push_back(anchor);
            while (generated.size() < 256 && !is_eos(anchor) && tally.rounds < 1024) {
                runner.propose();
                const WideTreePlan *tree_ptr = runner.debug_tree();
                if (!tree_ptr)
                    throw std::logic_error("suffix bypass unexpected with suffix_copy=false");
                const WideTreePlan tree = *tree_ptr;
                runner.verify();
                const VerifiedPath acc = runner.debug_accepted();
                const auto &drafter = runner.debug_drafter();
                const DraftDebugSnapshot snap = drafter.debug_last_proposal();
                classify_exit(tally, tree, acc, snap, drafter, uint32_t(generated.size()));
                const uint32_t remaining = uint32_t(256 - generated.size());
                auto path = runner.commit(remaining);
                for (uint32_t i = 0; i < path.keep; ++i)
                    generated.push_back(path.emitted[i]);
                anchor = generated.back();
                tally.rounds += 1;
            }
            if (temp == 0.0f && name == "prose")
                prose_greedy = generated;
            if (!first)
                os << ",";
            first = false;
            os << "\"" << (temp == 0.0f ? "T0_" : "T1_") << name
               << "\":" << tally_json(tally, uint32_t(generated.size()), generated);
            std::cerr << "exits " << name << " T=" << temp << " rounds=" << tally.rounds
                      << " generated=" << generated.size() << "\n";
        }
    }
    // Anchor-Cutback DP oracle on the prose greedy continuation: step one
    // serial token at a time, propose fresh W=23 trees (no target tree
    // verify), match each tree against the known continuation, then solve
    // F(i) = 1 + min_{1<=k<=K_i} F(i+k).
    std::string dp_json = "{\"available\":false}";
    if (prose_greedy.size() >= 2) {
        GlimmerRunner serial(weights, opt.kv);
        serial.set_graph(false);
        DFlash2Drafter drafter(weights.ctx, opt.drafter_dir, false, weights.head.format);
        auto shared = serial.drafter_target();
        const auto ids = chat_ids(tok, standard_prompts().at("prose"));
        Prediction pred;
        for (size_t off = 0; off < ids.size();) {
            const size_t n = std::min<size_t>(32, ids.size() - off);
            pred = serial.prefill_chunk(std::span(ids).subspan(off, n), false,
                                        off + n == ids.size(), false, &drafter);
            off += n;
        }
        (void)pred;
        const size_t n_tokens = prose_greedy.size();
        std::vector<uint32_t> kvals(n_tokens - 1, 1);
        DraftOptions dopt;
        dopt.width = 23;
        dopt.tree_temp = 1.4f;
        dopt.key = {42, 0};
        for (size_t i = 0; i + 1 < n_tokens; ++i) {
            auto tree = drafter.propose(prose_greedy[i], shared, dopt);
            uint32_t node = 0, matched = 0;
            for (uint32_t step = 1; step <= 15 && i + step < n_tokens; ++step) {
                uint32_t child = node + 1;
                while (child < tree.m &&
                       (tree.parent[child] != int(node) || tree.tokens[child] != prose_greedy[i + step]))
                    ++child;
                if (child >= tree.m)
                    break;
                node = child;
                ++matched;
            }
            uint32_t k = matched + 1; // matched path + bonus draw
            k = std::min({k, 16u, uint32_t(n_tokens - 1 - i)});
            kvals[i] = std::max(1u, k);
            std::vector<uint32_t> one{uint32_t(prose_greedy[i])};
            serial.spec_verify(std::span<const uint32_t>(one), false, nullptr);
            std::array<uint8_t, 1> path{0};
            serial.spec_commit(drafter, 1, path, true);
        }
        std::vector<uint64_t> f(n_tokens, 0);
        for (long i = long(n_tokens) - 2; i >= 0; --i) {
            uint64_t best = UINT64_MAX;
            for (uint32_t k = 1; k <= kvals[size_t(i)] && size_t(i) + k < n_tokens; ++k)
                best = std::min(best, f[size_t(i) + k]);
            f[size_t(i)] = best == UINT64_MAX ? 0 : best + 1;
        }
        uint64_t greedy_rounds = 0;
        for (size_t i = 0; i + 1 < n_tokens;) {
            i += kvals[i];
            ++greedy_rounds;
        }
        std::map<uint32_t, uint64_t> khist;
        double ksum = 0;
        for (auto k : kvals) {
            khist[k] += 1;
            ksum += k;
        }
        std::ostringstream dp;
        dp << "{\"available\":true,\"positions\":" << kvals.size()
           << ",\"greedy_rounds\":" << greedy_rounds << ",\"oracle_rounds\":" << f[0]
           << ",\"mean_K\":" << num(kvals.empty() ? 0 : ksum / double(kvals.size()))
           << ",\"k_histogram\":{";
        bool first_k = true;
        for (const auto &[k, c] : khist) {
            if (!first_k)
                dp << ",";
            first_k = false;
            dp << "\"" << k << "\":" << c;
        }
        dp << "}}";
        dp_json = dp.str();
        std::cerr << "dp oracle greedy_rounds=" << greedy_rounds << " oracle_rounds=" << f[0] << "\n";
    }
    os << ",\"prose_greedy_dp_oracle\":" << dp_json << "}";
    return os.str();
}

KvFormat parse_kv(const std::string &name) {
    if (name == "bf16")
        return KvFormat::BF16;
    if (name == "int8")
        return KvFormat::Q8_0;
    if (name == "q4_g64")
        return KvFormat::Q4_g64;
    if (name == "q4_gs32")
        return KvFormat::Q4_gs32;
    throw std::invalid_argument("unsupported --kv " + name);
}

} // namespace

int main(int argc, char **argv) try {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const char *flag) -> std::string {
            if (i + 1 >= argc)
                throw std::invalid_argument(std::string("missing value for ") + flag);
            return argv[++i];
        };
        if (arg == "--drafter") {
            opt.drafter_dir = need("--drafter");
            opt.have_drafter = true;
        } else if (arg == "--kv") {
            opt.kv_name = need("--kv");
            opt.kv = parse_kv(opt.kv_name);
        } else if (arg == "--mode") {
            opt.mode = need("--mode");
        } else if (arg == "--json") {
            opt.json_path = need("--json");
        } else if (arg == "--long") {
            opt.lng = true;
        } else if (!arg.starts_with("--")) {
            if (!opt.model_dir.empty())
                throw std::invalid_argument("unexpected positional argument " + arg);
            opt.model_dir = arg;
        } else {
            throw std::invalid_argument("unsupported option " + arg);
        }
    }
    if (opt.model_dir.empty())
        throw std::invalid_argument(
            "usage: arclight-profile-track0 <int4_model_dir> --drafter <dblaze_p8_dir> "
            "[--kv q4_g64|bf16] [--mode all|kernels|batch|exits|prefill] [--json <out_path>] [--long]");
    if (opt.mode != "all" && opt.mode != "kernels" && opt.mode != "batch" &&
        opt.mode != "exits" && opt.mode != "prefill")
        throw std::invalid_argument("unsupported --mode " + opt.mode);
    if (opt.mode != "kernels" && !opt.have_drafter)
        throw std::invalid_argument("--drafter is required for mode " + opt.mode);
    if (opt.mode == "kernels" && !opt.have_drafter)
        std::cerr << "warning: kernels mode without --drafter skips the drafter section\n";

    auto manifest = take(Manifest::open(opt.model_dir));
    if (manifest.format != CheckpointFormat::EXL3 &&
        manifest.format != CheckpointFormat::FRAC_Q4_256)
        throw std::invalid_argument("expected quantized target checkpoint");
    auto tok = take(text::Tokenizer::load(opt.model_dir / "tokenizer.json"));
    auto loader = take(ZeLoader::open());
    auto ctx = take(ZeContext::create(loader));
    if (ctx->device().properties.deviceId != 0xe223)
        std::cerr << "warning: expected BMG-G31 (0xe223), deviceId=0x" << std::hex
                  << ctx->device().properties.deviceId << std::dec << "\n";
    Profiler prof(loader, *ctx);
    GlimmerWeights weights(ctx, manifest);

    const bool want_kernels = opt.mode == "all" || opt.mode == "kernels";
    const bool want_prefill = opt.mode == "all" || opt.mode == "prefill";
    const bool want_batch = opt.mode == "all" || opt.mode == "batch";
    const bool want_exits = opt.mode == "all" || opt.mode == "exits";

    std::ostringstream os;
    os << "{\"tool\":\"arclight-profile-track0\",\"mode\":\"" << json_escape(opt.mode)
       << "\",\"kv\":\"" << json_escape(opt.kv_name) << "\",\"window_valid\":true"
       << ",\"timer_resolution_ns\":" << ctx->device().properties.timerResolution
       << ",\"kernel_timestamp_valid_bits\":" << ctx->device().properties.kernelTimestampValidBits;
    BoardSensors board;
    EnergyWindow total_energy(board);
    std::vector<std::pair<std::string, std::optional<double>>> section_watts;
    auto section = [&](const char *name, auto &&body_fn) {
        EnergyWindow ew(board);
        std::string body = body_fn();
        ew.stop();
        section_watts.push_back({name, ew.avg_watts()});
        os << ",\"" << name << "\":" << body;
    };
    try {
        if (want_kernels)
            section("kernels", [&] { return mode_kernels(ctx, weights, prof, opt); });
        if (want_prefill)
            section("prefill", [&] { return mode_prefill(ctx, weights, prof, opt); });
        if (want_batch)
            section("batch", [&] { return mode_batch(ctx, weights, prof, tok, opt); });
        if (want_exits)
            section("exits", [&] { return mode_exits(weights, tok, opt, prof); });
    } catch (const WindowInvalidError &e) {
        // Never leave a partial/corrupted breakdown mistaken for a valid profile:
        // write an explicit window_valid:false receipt and exit non-zero.
        std::string fail_json =
            std::string("{\"tool\":\"arclight-profile-track0\",\"mode\":\"") + json_escape(opt.mode) +
            "\",\"kv\":\"" + json_escape(opt.kv_name) + "\",\"window_valid\":false,\"error\":\"" +
            json_escape(e.what()) + "\",\"invalid_window\":" + e.detail_json + "}\n";
        if (!opt.json_path.empty()) {
            std::ofstream out(opt.json_path);
            if (out)
                out << fail_json;
        } else {
            std::cout << fail_json;
        }
        std::cerr << e.what() << '\n';
        return 2;
    }
    total_energy.stop();
    const auto avg_w = total_energy.avg_watts();
    const auto mhz = board.read(board.freq), pkg = board.read(board.pkg), vram = board.read(board.vram);
    os << ",\"sensors\":{\"gpu_mhz\":" << (mhz ? num(*mhz) : std::string("null"))
       << ",\"avg_board_w\":" << (avg_w ? num(*avg_w) : std::string("null"))
       << ",\"energy_start_uj\":" << (total_energy.start_uj ? std::to_string(uint64_t(*total_energy.start_uj)) : std::string("null"))
       << ",\"energy_end_uj\":" << (total_energy.end_uj ? std::to_string(uint64_t(*total_energy.end_uj)) : std::string("null"))
       << ",\"energy_window_us\":" << uint64_t(total_energy.elapsed_us())
       << ",\"package_c\":" << (pkg ? num(*pkg / 1e3) : std::string("null"))
       << ",\"vram_c\":" << (vram ? num(*vram / 1e3) : std::string("null"))
       << ",\"section_avg_board_w\":{";
    for (size_t i = 0; i < section_watts.size(); ++i) {
        if (i)
            os << ",";
        os << "\"" << section_watts[i].first << "\":"
           << (section_watts[i].second ? num(*section_watts[i].second) : std::string("null"));
    }
    os << "}}}\n"; // close section_avg_board_w, sensors and root object

    if (!opt.json_path.empty()) {
        std::ofstream out(opt.json_path);
        if (!out)
            throw std::runtime_error("cannot write " + opt.json_path.string());
        out << os.str();
        std::cout << "wrote " << opt.json_path << "\n";
    } else {
        std::cout << os.str();
    }
    return 0;
} catch (const ce::Error &e) {
    std::cerr << e.format() << '\n';
    return 1;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
