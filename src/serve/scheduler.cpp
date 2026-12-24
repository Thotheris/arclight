#include "serve/scheduler.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

namespace ce::serve {
using Clock = std::chrono::steady_clock;
using Handle = ISchedulerBackend::SlotHandle;

std::vector<uint32_t> assign_batch_widths(std::span<const uint8_t> spec, SchedulerConfig cfg) {
    if (spec.size() > 4) throw std::invalid_argument("decode group exceeds four slots");
    std::vector<uint32_t> widths(spec.size());
    auto count = std::count(spec.begin(), spec.end(), 1);
    if (!cfg.has_drafter || !count) return widths;
    auto rows = (32 - (spec.size() - count)) / count;
    auto width = std::min<uint32_t>(cfg.tree_width, (rows / 8) * 8 - 1);
    for (size_t i = 0; i < spec.size(); ++i)
        if (spec[i]) widths[i] = width;
    return widths;
}

std::vector<uint32_t> assign_batch_widths(std::span<const uint8_t> spec, SchedulerConfig cfg,
                                          std::span<const double> tau) {
    auto widths = assign_batch_widths(spec, cfg);
    // Tail-aware B=3: [7,7,7] leaves 8 of 32 rows idle. Give the W15 bonus
    // to the lowest-tau slot, which needs the most remaining rounds.
    if (tau.size() != spec.size() || spec.size() != 3 || !cfg.has_drafter ||
        cfg.tree_width < 15 || std::count(spec.begin(), spec.end(), 1) != 3)
        return widths;
    size_t tail = 0;
    for (size_t i = 1; i < 3; ++i)
        if (tau[i] < tau[tail]) tail = i;
    widths = {7, 7, 7};
    widths[tail] = std::min<uint32_t>(cfg.tree_width, 15);
    return widths;
}

namespace {
Error cancelled() { return Error::make(ErrorCode::Cancelled, "generate", "request cancelled"); }
Error failure() {
    try {
        throw;
    } catch (const Error &e) {
        return e;
    } catch (const std::invalid_argument &e) {
        return Error::make(ErrorCode::InvalidArgument, "generate", e.what());
    } catch (const std::bad_alloc &) {
        return Error::make(ErrorCode::OutOfMemory, "generate", "host allocation failed");
    } catch (const std::exception &e) {
        return Error::make(ErrorCode::InternalError, "generate", e.what());
    } catch (...) {
        return Error::make(ErrorCode::InternalError, "generate", "backend failure");
    }
}

struct Request {
    // run() waits for publication even on disconnect. All borrowed data remains
    // alive through release_slot. Only the channel and cancel flag are shared.
    const ServeGenerateRequest &input;
    std::optional<PrefixCache::LookupHit> hit;
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<ServeTokenEvent> events;
    std::atomic<bool> cancel{false};
    std::optional<Result<ServeGenerateResult>> done;

    Handle handle;
    ServeGenerateResult result;
    Clock::time_point start = Clock::now(), first;
    uint32_t steps = 0;
    bool retired = false;

    Request(const ServeGenerateRequest &req, std::optional<PrefixCache::LookupHit> prefix)
        : input(req), hit(std::move(prefix)) { result.prompt_tokens = req.prompt_tokens.size(); }

    void publish(Result<ServeGenerateResult> value) {
        {
            std::lock_guard lock(mutex);
            done.emplace(std::move(value));
        }
        ready.notify_one();
    }
};
using Job = std::shared_ptr<Request>;
} // namespace

struct Scheduler::Impl {
    ISchedulerBackend &backend;
    SchedulerConfig cfg;
    std::mutex mutex;
    std::condition_variable available;
    std::deque<Job> queue;
    SchedulerStats snapshot;
    std::atomic<bool> stopping{false};
    std::once_flag join;
    // The owner alone mutates active, credits, and the decode window.
    std::vector<Job> active;
    uint32_t credits = 0;
    bool admission_blocked = false;
    std::deque<std::pair<uint32_t, double>> window;
    std::thread owner;

    Impl(ISchedulerBackend &b, SchedulerConfig c) : backend(b), cfg(c) {
        if (!c.max_concurrent || c.max_concurrent > 8 || !c.prefill_chunk ||
            !c.decode_steps_per_prefill_chunk || c.tree_width > 31 || c.tree_width % 8 != 7)
            throw std::invalid_argument("invalid scheduler config");
        active.reserve(c.max_concurrent);
        owner = std::thread([this] { loop(); });
    }

    void finish(Request &r, Error error = {}) {
        if (r.retired) return;
        r.retired = true;
        backend.release_slot(r.handle);
        admission_blocked = false;
        {
            std::lock_guard lock(mutex);
            if (!--snapshot.active_requests) {
                snapshot.aggregate_tok_s = 0;
                window.clear();
            }
        }
        if (!error.ok()) return r.publish(std::move(error));
        auto &out = r.result;
        auto decoded = out.completion_tokens - 1;
        double seconds = std::chrono::duration<double>(Clock::now() - r.first).count();
        out.decode_tok_s = seconds > 0 ? decoded / seconds : 0;
        out.accept_tau = r.steps ? double(decoded) / r.steps : 1;
        try {
            backend.finalize_metrics(out, r.steps);
            r.publish(std::move(out));
        } catch (...) {
            r.publish(failure());
        }
    }

    void emit(Request &r, int32_t id) {
        if (stopping || r.cancel) return finish(r, cancelled());
        auto &out = r.result;
        bool eos = false, stopped = false;
        std::string piece;
        bool more = backend.format_and_emit(r.handle, id, eos, stopped, piece, out.finish_reason);
        out.token_ids.push_back(id);
        out.full_text += piece;
        bool limit = ++out.completion_tokens == r.input.max_tokens;
        if (limit && !eos && !stopped) out.finish_reason = "length";
        {
            std::lock_guard lock(r.mutex);
            if (eos && !piece.empty()) r.events.push_back({-1, std::move(piece), false});
            r.events.push_back({id, eos ? std::string{} : std::move(piece), eos});
        }
        r.ready.notify_one();
        if (!more || eos || stopped || limit) finish(r);
    }

    void prefill(Request &r, uint32_t chunk_limit) try {
        int32_t anchor = 0;
        auto done = backend.step_prefill_chunk(r.handle, chunk_limit, anchor,
                                               r.result.prefix_cached_tokens);
        if (!done) return finish(r, done.error());
        if (!*done) return;
        r.first = Clock::now();
        r.result.ttft_ms = std::chrono::duration<double, std::milli>(r.first - r.start).count();
        emit(r, anchor);
    } catch (...) {
        finish(r, failure());
    }

    uint32_t decode(std::span<const Job> group) {
        std::vector<Handle> handles;
        std::vector<uint32_t> remaining;
        std::vector<uint8_t> spec;
        std::vector<double> tau;
        for (auto &job : group) {
            handles.push_back(job->handle);
            remaining.push_back(job->input.max_tokens - job->result.completion_tokens);
            spec.push_back(job->input.use_speculative);
            tau.push_back(job->steps ? double(job->result.completion_tokens - 1) / job->steps : 1.0);
        }
        std::vector<SlotStepOutcome> outputs;
        try {
            if (group.size() == 1)
                outputs.push_back(backend.step_single(handles.front(), remaining.front()));
            else
                outputs = backend.step_batch(handles, remaining, assign_batch_widths(spec, cfg, tau));
            if (outputs.size() != group.size()) throw std::logic_error("wrong decode result count");
        } catch (...) {
            for (auto &job : group) finish(*job, failure());
            return 0;
        }
        uint32_t emitted = 0;
        for (size_t i = 0; i < group.size(); ++i) {
            auto &r = *group[i];
            auto &out = outputs[i];
            try {
                if (out.failed) {
                    finish(r, out.error.ok() ? Error::make(ErrorCode::InternalError, "scheduler",
                                                          "decode step failed")
                                             : out.error);
                    continue;
                }
                if (out.emitted_tokens.empty()) throw std::logic_error("empty decode step");
                ++r.steps;
                for (auto id : out.emitted_tokens) {
                    emit(r, id);
                    ++emitted;
                    if (r.retired) break;
                }
                if (out.eos && !r.retired) finish(r);
            } catch (...) {
                finish(r, failure());
            }
        }
        return emitted;
    }

    void tick() {
        Job pending;
        std::vector<Job> decoding;
        for (auto &job : active) {
            if (job->cancel || stopping) finish(*job, cancelled());
            else if (job->result.completion_tokens) decoding.push_back(job);
            else if (!pending) pending = job;
        }
        if (pending && (decoding.empty() || !credits)) {
            const uint32_t chunk_limit =
                decoding.empty() ? cfg.prefill_chunk : std::min<uint32_t>(cfg.prefill_chunk, 256u);
            prefill(*pending, chunk_limit);
            credits = cfg.decode_steps_per_prefill_chunk;
            return;
        }
        if (decoding.empty()) return;
        if (credits) --credits;
        auto start = Clock::now();
        uint32_t n = 0;
        // At most four W7 trees fit. Give every group a turn before prefill.
        for (auto group = std::span(decoding); !group.empty() && !stopping;) {
            auto size = std::min<size_t>(4, group.size());
            n += decode(group.first(size));
            group = group.subspan(size);
        }
        std::lock_guard lock(mutex);
        if (!snapshot.active_requests) return;
        window.emplace_back(n, std::chrono::duration<double>(Clock::now() - start).count());
        if (window.size() > 16) window.pop_front();
        double tokens = 0, seconds = 0;
        for (auto [count, duration] : window) {
            tokens += count;
            seconds += duration;
        }
        snapshot.aggregate_tok_s = seconds > 0 ? tokens / seconds : 0;
    }

    void loop() {
        for (;;) {
            for (auto &r : active)
                if (r->cancel || stopping) finish(*r, cancelled());
            std::erase_if(active, [](auto &r) { return r->retired; });
            std::unique_lock lock(mutex);
            available.wait(lock, [&] { return stopping || !queue.empty() || !active.empty(); });
            std::erase_if(queue, [&](auto &r) {
                if (!stopping && !r->cancel) return false;
                admission_blocked = false;
                r->publish(cancelled());
                return true;
            });
            if (stopping && active.empty() && queue.empty()) return;
            while (!stopping && !admission_blocked && !queue.empty() && active.size() < cfg.max_concurrent) {
                auto r = queue.front();
                lock.unlock();
                auto slot = [&]() -> Result<Handle> {
                    try {
                        return backend.acquire_slot(r->input, r->hit);
                    } catch (...) {
                        return failure();
                    }
                }();
                lock.lock();
                if (!slot && slot.error().code == ErrorCode::OutOfMemory && !active.empty()) {
                    // Retry after a release, without probing VRAM on every token.
                    admission_blocked = true;
                    break;
                }
                queue.pop_front();
                if (!slot) r->publish(slot.error());
                else {
                    r->handle = *slot;
                    active.push_back(r);
                    ++snapshot.active_requests;
                }
            }
            lock.unlock();
            tick();
        }
    }
};

Scheduler::Scheduler(ISchedulerBackend &backend, SchedulerConfig cfg)
    : impl_(std::make_unique<Impl>(backend, cfg)) {}
Scheduler::~Scheduler() { shutdown(); }

void Scheduler::shutdown() {
    auto &p = *impl_;
    std::call_once(p.join, [&] {
        {
            std::lock_guard lock(p.mutex);
            p.stopping = true;
        }
        p.available.notify_one();
        p.owner.join();
    });
}

SchedulerStats Scheduler::stats() const {
    auto &p = *impl_;
    std::lock_guard lock(p.mutex);
    auto result = p.snapshot;
    result.queued_requests = p.queue.size();
    return result;
}

Result<ServeGenerateResult> Scheduler::run(const ServeGenerateRequest &req,
                                           std::optional<PrefixCache::LookupHit> hit,
                                           const std::function<bool(const ServeTokenEvent &)> &callback) {
    auto &p = *impl_;
    auto job = std::make_shared<Request>(req, std::move(hit));
    {
        std::lock_guard lock(p.mutex);
        if (p.stopping) return cancelled();
        if (!req.max_tokens) {
            job->result.finish_reason = "length";
            return std::move(job->result);
        }
        p.queue.push_back(job);
    }
    p.available.notify_one();
    std::unique_lock lock(job->mutex);
    std::exception_ptr exception;
    for (;;) {
        auto ready = [&] { return job->done || !job->events.empty(); };
        if (!req.cancelled) job->ready.wait(lock, ready);
        else job->ready.wait_for(lock, std::chrono::milliseconds(20), ready);
        if (job->done && job->events.empty()) return std::move(*job->done);
        std::deque<ServeTokenEvent> events;
        events.swap(job->events);
        lock.unlock();
        try {
            if (req.cancelled && req.cancelled()) job->cancel = true;
            for (const auto &event : events)
                if (!job->cancel && callback && !callback(event)) job->cancel = true;
        } catch (...) {
            exception = std::current_exception();
            job->cancel = true;
        }
        lock.lock();
        if (job->cancel) {
            p.available.notify_one();
            job->ready.wait(lock, [&] { return job->done.has_value(); });
            if (exception) std::rethrow_exception(exception);
            return cancelled();
        }
    }
}
} // namespace ce::serve
