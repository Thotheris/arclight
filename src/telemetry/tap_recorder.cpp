#include "telemetry/tap_recorder.hpp"

#if CE_ENABLE_TELEMETRY == 1
#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>

namespace ce {
namespace {
using Counter = std::atomic<uint64_t>;
static_assert(Counter::is_always_lock_free);
static_assert(std::endian::native == std::endian::little);
constexpr size_t header_size = sizeof(TapRecordHeader);
// The v1 POD has four bytes of tail padding. Never transmit stack contents.
constexpr size_t header_fields = offsetof(TapRecordHeader, reserved) + sizeof(TapRecordHeader::reserved);
static_assert(header_fields == 60);

Error io_error(const char *what) { return Error::make(ErrorCode::IoError, what, std::strerror(errno)); }

struct Slot {
    TapRecordHeader header;
#ifdef CE_TELEMETRY_GPU
    const void *source = nullptr;
    ze::ze_event_handle_t ready = nullptr;
#endif
};
} // namespace

struct TapRecorder::Impl {
    TapRecorderConfig config;
    std::vector<Slot> slots;
    std::vector<uint8_t> storage;
    uint8_t *bytes = nullptr;
    const size_t stride;
    alignas(64) Counter head{0};
    Counter full{0}, oversize{0}, invalid{0};
    alignas(64) Counter tail{0};
    Counter sent{0}, written{0}, backpressure{0}, connected{0}, file_drops{0};
    Counter dma_drops{0}, dma_done{0};
    std::atomic<bool> stopping{false};
    std::thread worker;
    int listener = -1, file = -1;
    bool bound = false, capture_enabled = false;
    uint64_t file_bytes = 0;
    std::array<pollfd, 8> clients{};
#ifdef CE_TELEMETRY_GPU
    void *pinned = nullptr;
    ze::ze_event_pool_handle_t pool = nullptr;
    ze::ze_event_handle_t done = nullptr;
    ze::ze_command_list_handle_t copy_list = nullptr;
    bool dma_failed = false;
#endif

    explicit Impl(const TapRecorderConfig &cfg)
        : config(cfg), slots(cfg.ring_slots), stride(header_size + cfg.max_payload_bytes) {
        for (auto &c : clients)
            c = {-1, POLLRDHUP, 0};
    }

    ~Impl() {
        if (listener >= 0)
            ::close(listener);
        if (bound)
            ::unlink(config.unix_socket_path.c_str());
        if (file >= 0)
            ::close(file);
#ifdef CE_TELEMETRY_GPU
        if (config.context) {
            auto &api = config.context->api();
            if (copy_list)
                api.zeCommandListDestroy(copy_list);
            if (done)
                api.zeEventDestroy(done);
            if (pool)
                api.zeEventPoolDestroy(pool);
            if (pinned)
                api.zeMemFree(config.context->handle(), pinned);
        }
#endif
    }

#ifdef CE_TELEMETRY_GPU
    Result<void> init_dma() {
        auto &ctx = *config.context;
        auto &api = ctx.api();
        auto device = ctx.device().handle;
        ze::ze_host_mem_alloc_desc_t host{ze::ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
        if (!config.bcs_list) {
            if (!ctx.copy_queue() || !ctx.device().copy_group)
                return Result<void>::err(ErrorCode::DeviceError, "TapRecorder", "no copy-only queue");
            ze::ze_command_list_desc_t desc{ze::ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr,
                                            *ctx.device().copy_group, 0};
            if (auto rc = api.zeCommandListCreate(ctx.handle(), device, &desc, &copy_list))
                return ze::ze_error("tap copy list", rc);
        }
        // Host-visible completion, with host scope for the copy's writes.
        ze::ze_event_pool_desc_t pd{ze::ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr, 1, 1};
        ze::ze_event_desc_t ed{ze::ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr, 0, 4, 0};
        if (api.zeMemAllocHost(ctx.handle(), &host, stride * slots.size(), 64, &pinned) ||
            api.zeEventPoolCreate(ctx.handle(), &pd, 1, &device, &pool) ||
            api.zeEventCreate(pool, &ed, &done))
            return Result<void>::err(ErrorCode::DeviceError, "TapRecorder", "cannot initialize BCS ring");
        bytes = static_cast<uint8_t *>(pinned);
        return {};
    }

    // One outstanding DMA at a time. Both submission and wait are off decode.
    bool copy_device(const Slot &slot, uint8_t *dest) {
        const auto &api = config.context->api();
        auto ready = slot.ready;
        if (dma_failed ||
            api.zeCommandListAppendMemoryCopy(copy_list ? copy_list : config.bcs_list, dest, slot.source,
                                              slot.header.payload_bytes, done, ready ? 1 : 0,
                                              ready ? &ready : nullptr) ||
            (copy_list && (api.zeCommandListClose(copy_list) ||
                           api.zeCommandQueueExecuteCommandLists(config.context->copy_queue(), 1,
                                                                 &copy_list, nullptr) ||
                           api.zeCommandQueueSynchronize(config.context->copy_queue(), UINT64_MAX) ||
                           api.zeCommandListReset(copy_list))) ||
            api.zeEventHostSynchronize(done, UINT64_MAX) || api.zeEventHostReset(done)) {
            dma_failed = true;
            ++dma_drops;
            return false;
        }
        dma_done.fetch_add(1, std::memory_order_release);
        return true;
    }
#endif

    Result<void> open_sinks() {
        if (!config.unix_socket_path.empty()) {
            sockaddr_un addr{};
            const auto &path = config.unix_socket_path;
            if (path.size() >= sizeof(addr.sun_path) || path.find('\0') != std::string::npos)
                return Result<void>::err(ErrorCode::InvalidConfig, "TapRecorder", "invalid socket path");
            addr.sun_family = AF_UNIX;
            std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
            listener = ::socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
            if (listener < 0)
                return io_error("tap socket bind");
            if (::bind(listener, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
                const int bind_errno = errno;
                bool stale = false;
                struct stat st{};
                if (bind_errno == EADDRINUSE && ::lstat(path.c_str(), &st) == 0 && S_ISSOCK(st.st_mode)) {
                    int probe = ::socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
                    if (probe >= 0) {
                        const int rc = ::connect(probe, reinterpret_cast<sockaddr *>(&addr), sizeof(addr));
                        const int connect_errno = errno;
                        ::close(probe);
                        stale = rc < 0 && connect_errno == ECONNREFUSED;
                    }
                }
                if (!stale) {
                    errno = bind_errno;
                    return io_error("tap socket bind");
                }
                if (::unlink(path.c_str()) < 0 ||
                    ::bind(listener, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0)
                    return io_error("tap socket bind");
            }
            bound = true;
            if (::chmod(path.c_str(), 0600) < 0 || ::listen(listener, clients.size()) < 0)
                return io_error("tap socket listen");
        }
        if (!config.capture_file_path.empty()) {
            file = ::open(config.capture_file_path.c_str(),
                          O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
            if (file < 0)
                return io_error("tap capture open");
            struct stat st{};
            if (::fstat(file, &st) < 0 || !S_ISREG(st.st_mode))
                return Result<void>::err(ErrorCode::IoError, "TapRecorder", "expected regular capture file");
            capture_enabled = true;
        }
        return {};
    }

    Result<void> init() {
#ifdef CE_TELEMETRY_GPU
        if (!config.context && config.bcs_list)
            return Result<void>::err(ErrorCode::InvalidConfig, "TapRecorder",
                                     "BCS list requires context");
        if (config.context) {
            auto r = init_dma();
            if (!r)
                return r;
        }
#endif
        if (!bytes) {
            storage.resize(stride * slots.size());
            bytes = storage.data();
        }
        auto result = open_sinks();
        if (result)
            worker = std::thread(&Impl::drain, this);
        return result;
    }

    uint8_t *frame(uint64_t seq) { return bytes + (seq % slots.size()) * stride; }

    // Producer owns the slot until the release store to head. Consumer returns
    // it only after the last send/write, via the release store to tail.
    Slot *reserve(const TapRecordHeader &h, size_t size, uint64_t seq) noexcept {
        if (size > config.max_payload_bytes) {
            oversize.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        if ((h.magic != kTapMagicItap && h.magic != kTapMagicItok) || h.header_version != kTapHeaderVersion ||
            h.header_bytes != header_size || (h.payload_bytes && h.payload_bytes != size) ||
            (h.magic == kTapMagicItok && size)) {
            invalid.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        const auto &blocks = config.enabled_blocks;
        if (h.magic == kTapMagicItap && h.block_id != kTapNonBlockId &&
            std::find(blocks.begin(), blocks.end(), h.block_id) == blocks.end())
            return nullptr;
        if (seq - tail.load(std::memory_order_acquire) == slots.size()) {
            full.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        auto &slot = slots[seq % slots.size()];
        slot = {h};
        if (!h.session_id)
            slot.header.session_id = config.session_id;
        if (!h.sample_seq)
            slot.header.sample_seq = seq;
        slot.header.payload_bytes = size;
        return &slot;
    }

    void disconnect(pollfd &c) {
        ::close(c.fd);
        c.fd = -1;
        --connected;
    }

    void maintain_clients() {
        if (connected && ::poll(clients.data(), clients.size(), 0) > 0)
            for (auto &c : clients)
                if (c.fd >= 0 && (c.revents & (POLLHUP | POLLERR | POLLRDHUP)))
                    disconnect(c);
        for (auto &c : clients) {
            if (c.fd >= 0)
                continue;
            c.fd = ::accept4(listener, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
            if (c.fd < 0)
                break;
            ++connected;
        }
    }

    void broadcast(const uint8_t *data, size_t size) {
        for (auto &c : clients) {
            if (c.fd < 0)
                continue;
            auto n = ::send(c.fd, data, size, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (n == ssize_t(size)) {
                ++sent;
                continue;
            }
            ++backpressure;
            // A short write leaves a frame prefix in the stream. Close that
            // stream so a later header can never be mistaken for payload.
            if (n >= 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR))
                disconnect(c);
        }
    }

    void capture(const uint8_t *data, size_t size) {
        if (file < 0 || size > config.max_capture_bytes - file_bytes) {
            ++file_drops;
            return;
        }
        size_t pos = 0;
        while (pos < size) {
            auto n = ::write(file, data + pos, size - pos);
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0) {
                if (pos && ::ftruncate(file, file_bytes) < 0) {
                    ::close(file);
                    file = -1;
                }
                file_bytes = config.max_capture_bytes;
                ++file_drops;
                return;
            }
            pos += n;
        }
        file_bytes += size;
        ++written;
    }

    void drain() {
        uint64_t seq = 0;
        for (;;) {
            if (listener >= 0)
                maintain_clients();
            bool stop = stopping.load(std::memory_order_acquire);
            if (seq == head.load(std::memory_order_acquire)) {
                if (stop)
                    break;
                std::this_thread::sleep_for(std::chrono::microseconds(100));
                continue;
            }
            const auto &slot = slots[seq % slots.size()];
            auto *data = frame(seq);
            const auto size = header_size + slot.header.payload_bytes;
            bool valid = true;
#ifdef CE_TELEMETRY_GPU
            if (slot.source)
                valid = copy_device(slot, data + header_size);
#endif
            if (valid) {
                std::memcpy(data, &slot.header, header_fields);
                std::memset(data + header_fields, 0, header_size - header_fields);
                if (listener >= 0)
                    broadcast(data, size);
                if (capture_enabled)
                    capture(data, size);
            }
            tail.store(++seq, std::memory_order_release);
        }
        for (auto &c : clients)
            if (c.fd >= 0)
                disconnect(c);
    }
};

TapRecorder::TapRecorder() = default;
TapRecorder::~TapRecorder() { stop(); }

Result<void> TapRecorder::start(const TapRecorderConfig &config) try {
    if (impl_)
        return Result<void>::err(ErrorCode::InvalidConfig, "TapRecorder", "already started");
    last_ = {};
    if (config.plan == TelemetryPlan::Production)
        return {};
    if (!config.ring_slots ||
        config.ring_slots > std::vector<uint8_t>().max_size() / (header_size + config.max_payload_bytes))
        return Result<void>::err(ErrorCode::InvalidConfig, "TapRecorder", "invalid ring size");
    auto state = std::make_unique<Impl>(config);
    auto r = state->init();
    if (r)
        impl_ = std::move(state);
    return r;
} catch (const std::bad_alloc &) {
    return Result<void>::err(ErrorCode::OutOfMemory, "TapRecorder", "cannot allocate ring");
} catch (const std::system_error &e) {
    return Result<void>::err(ErrorCode::IoError, "TapRecorder", e.what());
}

bool TapRecorder::try_record_host(const TapRecordHeader &hdr, std::span<const uint8_t> payload) noexcept {
    if (!impl_)
        return false;
    auto seq = impl_->head.load(std::memory_order_relaxed);
    if (!impl_->reserve(hdr, payload.size(), seq))
        return false;
    if (!payload.empty())
        std::memcpy(impl_->frame(seq) + header_size, payload.data(), payload.size());
    impl_->head.store(seq + 1, std::memory_order_release);
    return true;
}

bool TapRecorder::try_record_token(uint32_t seq_id, uint32_t logical_pos, int32_t token_id,
                                   uint8_t flags) noexcept {
    if (!impl_)
        return false;
    TapRecordHeader h;
    h.magic = kTapMagicItok;
    h.sequence_id = seq_id;
    h.logical_pos = logical_pos;
    h.token_id = token_id;
    h.flags = flags;
    return try_record_host(h, {});
}

#ifdef CE_TELEMETRY_GPU
bool TapRecorder::try_record_device(const TapRecordHeader &hdr, const void *source,
                                    ze::ze_event_handle_t ready) noexcept {
    if (!impl_ || !impl_->pinned || !source || !hdr.payload_bytes)
        return false;
    auto seq = impl_->head.load(std::memory_order_relaxed);
    auto *slot = impl_->reserve(hdr, hdr.payload_bytes, seq);
    if (!slot)
        return false;
    slot->source = source;
    slot->ready = ready;
    impl_->head.store(seq + 1, std::memory_order_release);
    return true;
}
#endif

TapStats TapRecorder::stats() const noexcept {
    if (!impl_)
        return last_;
    const auto &s = *impl_;
    return {s.head,      s.sent,       s.written, s.full,      s.backpressure, s.oversize,
            s.connected, s.file_drops, s.invalid, s.dma_drops, s.dma_done};
}

void TapRecorder::stop() noexcept {
    if (!impl_)
        return;
    impl_->stopping.store(true, std::memory_order_release);
    impl_->worker.join();
    last_ = stats();
    impl_.reset();
}
} // namespace ce
#endif
