#include "model/prefix_cache.hpp"
#include "ce/spec_tree.hpp"
#include "core/blake3.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <list>
#include <map>
#include <mutex>
#include <set>
#include <sys/stat.h>
#include <unordered_map>
#include <unistd.h>

namespace ce {
namespace {
namespace fs = std::filesystem;
constexpr auto model = MuseGlimmerConfig::glimmer_1_5_30b();

template <class Snapshot, class Fn> void for_buffers(Snapshot &s, Fn fn) {
    for (auto &b : s.kv_layers) fn(b);
    for (auto &b : s.draft_k_rings) fn(b);
    for (auto &b : s.draft_v_rings) fn(b);
}

Result<void> validate(const PrefixFingerprint &fp, size_t count) {
    if (fp.checkpoint_id.empty() || (fp.has_drafter && fp.drafter_id.empty()) || !fp.block_tokens ||
        !kv_format_spec(fp.kv_format).bytes_per_32_elems || fp.quant_format > QuantFormat::FITQ_V2)
        return Error::make(ErrorCode::InvalidArgument, "fingerprint",
                           "invalid format, identity or block size");
    if (count > model.max_position_embeddings)
        return Error::make(ErrorCode::InvalidArgument, "tokens", "prefix exceeds context limit");
    return {};
}

Blake3Hasher fingerprint_hasher(const PrefixFingerprint &fp) {
    Blake3Hasher h;
    auto add_string = [&](std::string_view s) {
        h.update_u64(s.size());
        h.update({reinterpret_cast<const uint8_t *>(s.data()), s.size()});
    };
    add_string("ce.prefix.v1");
    add_string(fp.checkpoint_id);
    h.update_u32(static_cast<uint32_t>(fp.quant_format));
    h.update_u32(static_cast<uint32_t>(fp.kv_format));
    h.update_u32(fp.has_drafter);
    add_string(fp.drafter_id);
    h.update_u32(fp.block_tokens);
    return h;
}

// Fingerprint-isolated root bucket for sub-block unaligned endpoints.
Blake3Digest root_bucket_key(const PrefixFingerprint &fp) {
    return fingerprint_hasher(fp).finalize();
}

struct DigestHash {
    size_t operator()(const Blake3Digest &d) const noexcept {
        uint64_t h = 0;
        std::memcpy(&h, d.data(), sizeof(h));
        return static_cast<size_t>(h);
    }
};

std::optional<Blake3Digest> parse_blake3_hex(std::string_view hex) {
    if (hex.size() != 64) return std::nullopt;
    Blake3Digest out{};
    auto nibble = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        return -1;
    };
    for (size_t i = 0; i < 32; ++i) {
        const int hi = nibble(hex[2 * i]), lo = nibble(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return std::nullopt;
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return out;
}

std::vector<Blake3Digest> keys(const PrefixFingerprint &fp, std::span<const uint32_t> tokens) {
    std::vector<Blake3Digest> chain;
    chain.reserve((tokens.size() + fp.block_tokens - 1) / fp.block_tokens);
    auto h = fingerprint_hasher(fp);
    while (!tokens.empty()) {
        if (!chain.empty()) {
            h.reset();
            h.update(chain.back());
        }
        const auto block = tokens.first(std::min<size_t>(fp.block_tokens, tokens.size()));
        for (auto t : block) h.update_u32(t);
        chain.push_back(h.finalize());
        tokens = tokens.subspan(block.size());
    }
    return chain;
}

// Full lm_head.cl top-64 semantic check: valid in-vocabulary unique IDs,
// softcapped finite scores (NaNs only after all numbers), and strict
// descending key() order with canonical +-0 and ascending token_id ties.
uint32_t lm_head_key(const TopToken &t) {
    if (std::isnan(t.value)) return 1u;
    const uint32_t b = t.value == 0.0f ? 0u : std::bit_cast<uint32_t>(t.value);
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

bool valid_prediction(std::span<const TopToken, 64> top) {
    std::array<int32_t, 64> ids{};
    bool seen_nan = false;
    for (size_t i = 0; i < top.size(); ++i) {
        const auto &t = top[i];
        if (t.token_id < 0 || t.token_id >= int32_t(model.vocab_size)) return false;
        ids[i] = t.token_id;
        if (std::isnan(t.value)) {
            seen_nan = true;
        } else if (seen_nan || !std::isfinite(t.value) || std::fabs(t.value) > 20.0f) {
            return false;
        }
        if (i) {
            const uint32_t prev = lm_head_key(top[i - 1]), cur = lm_head_key(t);
            if (prev < cur || (prev == cur && top[i - 1].token_id > t.token_id)) return false;
        }
    }
    std::sort(ids.begin(), ids.end());
    return std::adjacent_find(ids.begin(), ids.end()) == ids.end();
}

// Chained digest of a partial tail block following `parent` (matches keys()
// block hashing for every non-first block).
Blake3Digest tail_digest(const Blake3Digest &parent, std::span<const uint32_t> tail) {
    Blake3Hasher h;
    h.update(parent);
    for (auto t : tail) h.update_u32(t);
    return h.finalize();
}

// CEPC v2: fixed little-endian metadata (v2 adds has_prediction flag),
// 32-byte key, 32-byte digest, then the 52 target, 5 draft K and 5 draft V
// buffers, followed by 64 fixed TopToken entries (512 B). The query supplies
// the fingerprint and token bytes, both bound to the file by its chained key.
// Each individual layer is at most 1 GiB even at the 1M context limit.
constexpr size_t buffer_count = 52 + 5 + 5;
constexpr size_t lengths = 8, oldest_slots = lengths + 52, sizes = oldest_slots + 52;
constexpr size_t prediction_disk_bytes = 64 * sizeof(TopToken);
static_assert(prediction_disk_bytes == 512);
struct Header {
    std::array<uint8_t, 4 * (sizes + buffer_count)> bytes{};
    void put(size_t i, uint32_t value) {
        for (int j = 0; j < 4; ++j) bytes[4 * i + j] = uint8_t(value >> (8 * j));
    }
    uint32_t get(size_t i) const {
        uint32_t value = 0;
        for (int j = 0; j < 4; ++j) value |= uint32_t(bytes[4 * i + j]) << (8 * j);
        return value;
    }
};
constexpr size_t header_size = Header{}.bytes.size() + 2 * Blake3Digest{}.size();
constexpr uint32_t magic = 0x43504543; // CEPC

Header encode(const PrefixSnapshot &s) {
    Header header;
    header.put(0, magic);
    header.put(1, 2);
    header.put(2, s.seq_len);
    header.put(3, static_cast<uint32_t>(s.fingerprint.kv_format));
    header.put(4, std::bit_cast<uint32_t>(s.last_predicted_token));
    header.put(5, s.has_draft_context);
    header.put(6, s.draft_length);
    header.put(7, s.has_prediction ? 1u : 0u);
    for (size_t i = 0; i < s.kv_layer_lengths.size(); ++i) {
        header.put(lengths + i, s.kv_layer_lengths[i]);
        header.put(oldest_slots + i, s.kv_layer_oldest[i]);
    }
    size_t i = sizes;
    for_buffers(s, [&](const auto &b) { header.put(i++, uint32_t(b.size())); });
    return header;
}

// Limit allocations even if a damaged file happens to have a matching extent.
// The physical rings have 32 extra slots for speculation. DFlash uses 1024
// BF16 elements per slot per K or V ring.
uint64_t buffer_limit(size_t i, uint32_t count) {
    constexpr auto slots = model.sliding_window + kMaxTreeRows;
    if (i >= model.num_hidden_layers) return slots * 1024ULL * 2;
    return (model.layer_is_local(i) ? slots : count) * model.kv_elements_per_layer_token() * 2;
}

Error io_error() { return Error::make(ErrorCode::IoError, "spill", "prefix cache file operation failed"); }
Error corrupt() {
    return Error::make(ErrorCode::IntegrityError, "spill", "invalid CEPC header, extent, key or digest");
}

// Write and fsync a unique temp file next to `path` without renaming it.
// Callers hold writer_mutex across rename and metadata publication so a
// temp can never be renamed over a newer generation after clear().
Result<fs::path> save_tmp(const fs::path &path, const Blake3Digest &key, const PrefixSnapshot &s) {
    const auto header = encode(s);
    auto tmp = path.string() + ".XXXXXX.tmp";
    int fd = ::mkstemps(tmp.data(), 4);
    if (fd == -1) return io_error();
    FILE *file = ::fdopen(fd, "wb");
    if (!file) {
        ::close(fd);
        ::unlink(tmp.c_str());
        return io_error();
    }

    // Hash while streaming directly from the snapshot. Backfill the digest
    // before publishing, avoiding a second payload-sized allocation or pass.
    Blake3Hasher hash;
    auto write = [&](std::span<const uint8_t> bytes) {
        if (bytes.empty()) return true;
        hash.update(bytes);
        return std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size();
    };
    bool ok = write(header.bytes) && write(key) && std::fseek(file, key.size(), SEEK_CUR) == 0;
    for_buffers(s, [&](const auto &b) { ok = ok && write(b); });
    ok = ok && write(std::span(reinterpret_cast<const uint8_t *>(s.prediction_top.data()),
                               prediction_disk_bytes));
    const auto digest = hash.finalize();
    ok = ok && std::fseek(file, header.bytes.size() + key.size(), SEEK_SET) == 0 &&
         std::fwrite(digest.data(), 1, digest.size(), file) == digest.size() && std::fflush(file) == 0 &&
         ::fsync(fd) == 0;
    const int close_rc = std::fclose(file);
    if (!ok || close_rc != 0) {
        ::unlink(tmp.c_str());
        return io_error();
    }
    return fs::path(tmp);
}

Result<PrefixSnapshot> load(const fs::path &path, uint64_t expected_size, const Blake3Digest &key,
                            const PrefixFingerprint &fp, std::span<const uint32_t> tokens) {
    int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd == -1) return io_error();
    std::unique_ptr<FILE, int (*)(FILE *)> file(::fdopen(fd, "rb"), std::fclose);
    if (!file) {
        ::close(fd);
        return io_error();
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) return io_error();
    if (!S_ISREG(st.st_mode) || expected_size < header_size || uint64_t(st.st_size) != expected_size)
        return corrupt();

    Header header;
    Blake3Digest stored_key, digest;
    Blake3Hasher hash;
    auto read = [&](std::span<uint8_t> b) {
        if (b.empty()) return true;
        if (std::fread(b.data(), 1, b.size(), file.get()) != b.size()) return false;
        hash.update(b);
        return true;
    };
    if (!read(header.bytes) || !read(stored_key) ||
        std::fread(digest.data(), 1, digest.size(), file.get()) != digest.size())
        return std::ferror(file.get()) ? io_error() : corrupt();
    if (stored_key != key || header.get(0) != magic || header.get(1) != 2 ||
        header.get(2) != tokens.size() || header.get(3) != static_cast<uint32_t>(fp.kv_format) ||
        header.get(5) > 1 || header.get(7) > 1)
        return corrupt();
    uint64_t total = header_size + prediction_disk_bytes;
    for (size_t i = 0; i < buffer_count; ++i) {
        const auto n = header.get(sizes + i);
        if (n > buffer_limit(i, header.get(2))) return corrupt();
        total += n;
    }
    if (total != expected_size) return corrupt();

    PrefixSnapshot s;
    s.fingerprint = fp;
    s.tokens.assign(tokens.begin(), tokens.end());
    s.seq_len = header.get(2);
    s.last_predicted_token = std::bit_cast<int32_t>(header.get(4));
    s.has_draft_context = header.get(5);
    s.draft_length = header.get(6);
    s.has_prediction = header.get(7) != 0;
    for (size_t i = 0; i < s.kv_layer_lengths.size(); ++i) {
        s.kv_layer_lengths[i] = header.get(lengths + i);
        s.kv_layer_oldest[i] = header.get(oldest_slots + i);
    }
    size_t i = sizes;
    bool ok = true;
    for_buffers(s, [&](auto &b) {
        if (!ok) return;
        b.resize(header.get(i++));
        ok = read(b);
    });
    if (ok)
        ok = read(std::span(reinterpret_cast<uint8_t *>(s.prediction_top.data()), prediction_disk_bytes));
    if (!ok) return std::ferror(file.get()) ? io_error() : corrupt();
    if (hash.finalize() != digest) return corrupt();
    if (s.has_prediction && !valid_prediction(s.prediction_top)) return corrupt();
    return s;
}

} // namespace

uint64_t PrefixSnapshot::payload_bytes() const {
    uint64_t n = tokens.size() * sizeof(uint32_t);
    n += has_prediction ? sizeof(prediction_top) : 0;
    for_buffers(*this, [&](const auto &b) { n += b.size(); });
    return n;
}

bool PrefixSnapshot::operator==(const PrefixSnapshot &o) const {
    return fingerprint == o.fingerprint && tokens == o.tokens && seq_len == o.seq_len &&
           last_predicted_token == o.last_predicted_token && has_prediction == o.has_prediction &&
           std::memcmp(prediction_top.data(), o.prediction_top.data(), sizeof(prediction_top)) == 0 &&
           kv_layers == o.kv_layers && kv_layer_lengths == o.kv_layer_lengths &&
           has_draft_context == o.has_draft_context && draft_length == o.draft_length &&
           draft_k_rings == o.draft_k_rings && draft_v_rings == o.draft_v_rings &&
           kv_layer_oldest == o.kv_layer_oldest;
}

struct PrefixCache::Impl {
    struct Entry {
        Blake3Digest key;
        std::shared_ptr<const PrefixSnapshot> snapshot;
    };
    struct Spill {
        uint64_t bytes;
        fs::file_time_type last_used;
        uint64_t generation = 0;
    };

    PrefixCacheConfig config;
    // Serializes all write-side and disk-lifecycle operations (admit,
    // promotion, spill_all, clear, corrupt removal). RAM lookups take only
    // `mutex` and never block on disk I/O. Lock order: writer_mutex -> mutex.
    mutable std::mutex writer_mutex;
    mutable std::mutex mutex;
    uint64_t clear_epoch = 0;     // guarded by mutex; bumped under writer_mutex
    uint64_t next_generation = 1; // guarded by writer_mutex
    Stats counters;
    std::list<Entry> lru; // Most recent first.
    std::unordered_map<Blake3Digest, std::list<Entry>::iterator, DigestHash> ram;
    std::unordered_map<Blake3Digest, Spill, DigestHash> disk;
    // Secondary index for unaligned endpoints: keyed by 32-byte digest of the
    // preceding aligned block (or the fingerprint-specific root bucket key
    // when seq_len < block_tokens). Buckets stay sorted descending by seq_len
    // and hold at most 16 entries.
    struct Secondary {
        uint32_t seq_len;
        Blake3Digest key;
    };
    std::unordered_map<Blake3Digest, std::vector<Secondary>, DigestHash> secondary;
    std::unordered_map<Blake3Digest, Blake3Digest, DigestHash> secondary_parent;
    std::error_code init_error;

    explicit Impl(PrefixCacheConfig cfg) : config(std::move(cfg)) {
        if (config.spill_dir.empty()) return;
        fs::create_directories(config.spill_dir, init_error);
        if (init_error) return;

        // Reopen existing entries lazily. Only manage regular files with our
        // exact name scheme. Ignore interrupted writes and unrelated files.
        fs::directory_iterator it(config.spill_dir, init_error);
        for (; !init_error && it != fs::directory_iterator{}; it.increment(init_error)) {
            const auto name = it->path().filename().string();
            if (name.size() != 69 || !name.ends_with(".cepc")) continue;
            const auto parsed = parse_blake3_hex(std::string_view(name).substr(0, 64));
            if (!parsed) continue;
            std::error_code ec;
            if (!fs::is_regular_file(it->symlink_status(ec))) continue;
            const auto size = it->file_size(ec);
            if (ec) {
                init_error = ec;
                return;
            }
            const auto when = it->last_write_time(ec);
            if (ec) {
                init_error = ec;
                return;
            }
            disk.emplace(*parsed, Spill{size, when, next_generation++});
            counters.spill_bytes += size;
        }
        if (!init_error && !trim_disk()) init_error = std::make_error_code(std::errc::io_error);
    }

    fs::path path(const Blake3Digest &key) const { return config.spill_dir / (blake3_hex(key) + ".cepc"); }

    bool erase_disk(const Blake3Digest &key) {
        auto it = disk.find(key);
        if (it == disk.end()) return true;
        std::error_code ec;
        fs::remove(path(key), ec);
        if (ec) return false;
        counters.spill_bytes -= it->second.bytes;
        disk.erase(it);
        return true;
    }

    bool trim_disk() {
        while (config.spill_budget_bytes && counters.spill_bytes > config.spill_budget_bytes) {
            auto oldest = std::min_element(disk.begin(), disk.end(), [](const auto &a, const auto &b) {
                return a.second.last_used < b.second.last_used;
            });
            if (!erase_disk(oldest->first)) return false;
        }
        return true;
    }

    // Lock held. Removes an unaligned endpoint from the secondary index only
    // once it has left both RAM and disk tiers.
    void erase_secondary_locked(const Blake3Digest &key) {
        auto it = secondary_parent.find(key);
        if (it == secondary_parent.end()) return;
        auto b = secondary.find(it->second);
        if (b != secondary.end()) {
            auto &v = b->second;
            std::erase_if(v, [&](const Secondary &e) { return e.key == key; });
            if (v.empty()) secondary.erase(b);
        }
        secondary_parent.erase(it);
    }

    void erase_secondary_if_absent(const Blake3Digest &key) {
        if (!ram.contains(key) && !disk.contains(key)) erase_secondary_locked(key);
    }

    void add_secondary_locked(const PrefixSnapshot &s, const Blake3Digest &key,
                              const Blake3Digest &parent_key) {
        if (s.seq_len % s.fingerprint.block_tokens == 0) return;
        erase_secondary_locked(key);
        auto &bucket = secondary[parent_key];
        const Secondary entry{s.seq_len, key};
        auto pos = std::upper_bound(bucket.begin(), bucket.end(), entry.seq_len,
                                    [](uint32_t u, const Secondary &e) { return u > e.seq_len; });
        bucket.insert(pos, entry);
        secondary_parent.emplace(key, parent_key);
        constexpr size_t max_children = 16;
        while (bucket.size() > max_children) {
            const auto &drop = bucket.back();
            secondary_parent.erase(drop.key);
            bucket.pop_back();
        }
    }

    // Write a temp spill file (no rename, no mutex). Requires writer_mutex.
    Result<void> spill_tmp(const Blake3Digest &key, const PrefixSnapshot &s, fs::path &tmp_out,
                           uint64_t &size_out) {
        uint64_t buffers = 0;
        for_buffers(s, [&](const auto &b) { buffers += b.size(); });
        size_out = header_size + prediction_disk_bytes + buffers;
        if (config.spill_dir.empty() ||
            (config.spill_budget_bytes && size_out > config.spill_budget_bytes))
            return Error::make(ErrorCode::OutOfMemory, "prefix", "snapshot exceeds cache budgets");
        auto tmp = save_tmp(path(key), key, s);
        if (!tmp) return tmp.error();
        tmp_out = std::move(*tmp);
        return {};
    }

    static void remove_temp(const fs::path &tmp) {
        std::error_code ec;
        fs::remove(tmp, ec);
    }

    // Unlinks keys already removed from `disk` under mutex. Requires
    // writer_mutex held (and mutex not held) so no newer generation can appear.
    void remove_files_now(const std::vector<Blake3Digest> &remove_files) {
        for (const auto &key : remove_files) {
            std::error_code ec;
            fs::remove(path(key), ec);
            if (ec) {
                std::lock_guard lock(mutex);
                ++counters.removal_failures;
            }
        }
    }

    // Locks held (writer_mutex + mutex). Records a renamed spill and queues
    // over-budget files for removal before writer_mutex is released.
    void publish_disk(const Blake3Digest &key, uint64_t size, std::vector<Blake3Digest> &remove_files) {
        auto &record = disk[key];
        counters.spill_bytes -= record.bytes;
        record = {size, fs::file_time_type::clock::now(), next_generation++};
        counters.spill_bytes += size;
        while (config.spill_budget_bytes && counters.spill_bytes > config.spill_budget_bytes) {
            auto oldest = std::min_element(disk.begin(), disk.end(), [](const auto &a, const auto &b) {
                return a.second.last_used < b.second.last_used;
            });
            const auto oldest_key = oldest->first;
            counters.spill_bytes -= oldest->second.bytes;
            remove_files.push_back(oldest_key);
            disk.erase(oldest);
            erase_secondary_if_absent(oldest_key);
        }
    }

    void erase_disk_locked(const Blake3Digest &key, std::vector<Blake3Digest> &remove_files) {
        auto it = disk.find(key);
        if (it == disk.end()) return;
        counters.spill_bytes -= it->second.bytes;
        remove_files.push_back(key);
        disk.erase(it);
    }

    void erase_ram(std::list<Entry>::iterator it) {
        counters.ram_bytes -= it->snapshot->payload_bytes();
        ram.erase(it->key);
        lru.erase(it);
    }

    // Requires writer_mutex. Admission runs start to finish under
    // writer_mutex so ram_bytes never exceeds ram_budget_bytes and concurrent
    // writers cannot double-count free space or break out on busy victims.
    Result<void> admit_locked(const Blake3Digest &key, std::shared_ptr<const PrefixSnapshot> s) {
        // A predictionless boundary/Last checkpoint must never overwrite a
        // complete prediction already stored for the identical prefix.
        if (!s->has_prediction) {
            {
                std::lock_guard lock(mutex);
                if (init_error) return io_error();
                if (const auto existing = ram.find(key); existing != ram.end()) {
                    const auto &cur = *existing->second->snapshot;
                    if (cur.has_prediction && cur.fingerprint == s->fingerprint &&
                        cur.tokens == s->tokens) {
                        lru.splice(lru.begin(), lru, existing->second);
                        return {};
                    }
                }
            }
            // writer_mutex excludes all cache writers/unlinkers for `key`, so
            // disk[key] and its file are stable while load() runs off `mutex`.
            std::optional<uint64_t> disk_bytes;
            {
                std::lock_guard lock(mutex);
                if (const auto it = disk.find(key); it != disk.end())
                    disk_bytes = it->second.bytes;
            }
            if (disk_bytes) {
                auto on_disk = load(path(key), *disk_bytes, key, s->fingerprint, s->tokens);
                if (!on_disk) {
                    if (on_disk.error().code != ErrorCode::IntegrityError)
                        return on_disk.error();
                } else if (on_disk->has_prediction) {
                    auto merged = std::make_shared<PrefixSnapshot>(*s);
                    merged->has_prediction = true;
                    merged->prediction_top = on_disk->prediction_top;
                    s = std::move(merged);
                }
            }
        }
        const auto bytes = s->payload_bytes();
        const bool oversized = bytes > config.ram_budget_bytes;
        const bool unaligned = s->seq_len % s->fingerprint.block_tokens != 0 && s->seq_len > 0;
        Blake3Digest parent_key{};
        if (unaligned) {
            const auto c = keys(s->fingerprint, s->tokens);
            const uint32_t n = s->seq_len / s->fingerprint.block_tokens;
            parent_key = n > 0 ? c[n - 1] : root_bucket_key(s->fingerprint);
        }

        std::vector<Entry> victims;
        if (!oversized) {
            std::lock_guard lock(mutex);
            if (init_error) return io_error();
            const auto existing = ram.find(key);
            const uint64_t replaced =
                existing == ram.end() ? 0 : existing->second->snapshot->payload_bytes();
            uint64_t projected = counters.ram_bytes - replaced + bytes;
            for (auto it = lru.end(); it != lru.begin() && projected > config.ram_budget_bytes;) {
                --it;
                if (it->key == key) continue;
                const uint64_t vbytes = it->snapshot->payload_bytes();
                projected = projected > vbytes ? projected - vbytes : 0;
                victims.push_back(*it);
            }
        }

        // Stage all victim temps before touching RAM or disk metadata. A real
        // I/O failure aborts with RAM completely unchanged.
        std::vector<fs::path> victim_tmps(victims.size());
        std::vector<uint64_t> victim_sizes(victims.size());
        std::vector<bool> victim_spill(victims.size(), false);
        auto cleanup_temps = [&] {
            for (size_t i = 0; i < victim_tmps.size(); ++i)
                if (victim_spill[i]) remove_temp(victim_tmps[i]);
        };
        for (size_t i = 0; i < victims.size(); ++i) {
            if (config.spill_dir.empty()) continue; // RAM-only eviction
            auto r = spill_tmp(victims[i].key, *victims[i].snapshot, victim_tmps[i], victim_sizes[i]);
            if (r) {
                victim_spill[i] = true;
            } else if (r.error().code == ErrorCode::OutOfMemory) {
                victim_spill[i] = false; // larger than disk budget: evict from RAM
            } else {
                cleanup_temps();
                return r.error();
            }
        }

        fs::path new_tmp;
        uint64_t new_size = 0;
        if (oversized) {
            auto r = spill_tmp(key, *s, new_tmp, new_size);
            if (!r) {
                cleanup_temps();
                return r.error();
            }
        }

        // Rename staged temps while holding writer_mutex (no mutex), before
        // publishing the matching disk index generation under mutex. If any
        // victim rename fails, remove both un-renamed temps and any victim
        // files already renamed in this admission so RAM/disk metadata are
        // untouched and no victim is evicted without a durable copy.
        std::vector<bool> victim_renamed(victims.size(), false);
        bool victims_renamed_ok = true;
        for (size_t i = 0; i < victims.size(); ++i) {
            if (!victim_spill[i]) continue;
            const auto final_path = path(victims[i].key);
            if (::rename(victim_tmps[i].c_str(), final_path.c_str()) != 0) {
                victims_renamed_ok = false;
                break;
            }
            victim_renamed[i] = true;
        }
        if (!victims_renamed_ok) {
            for (size_t i = 0; i < victims.size(); ++i) {
                if (!victim_spill[i]) continue;
                remove_temp(victim_renamed[i] ? path(victims[i].key) : victim_tmps[i]);
            }
            return io_error();
        }
        if (oversized && ::rename(new_tmp.c_str(), path(key).c_str()) != 0) {
            remove_temp(new_tmp);
            cleanup_temps();
            // Any already-renamed victim files must still be indexed before
            // returning so metadata matches the files on disk.
            std::vector<Blake3Digest> remove_files;
            {
                std::lock_guard lock(mutex);
                for (size_t i = 0; i < victims.size(); ++i) {
                    if (!victim_spill[i]) continue;
                    publish_disk(victims[i].key, victim_sizes[i], remove_files);
                }
            }
            remove_files_now(remove_files);
            return io_error();
        }

        std::vector<Blake3Digest> remove_files;
        {
            std::lock_guard lock(mutex);
            for (size_t i = 0; i < victims.size(); ++i) {
                const auto &vkey = victims[i].key;
                auto current = ram.find(vkey);
                const bool retired = current != ram.end() &&
                                     current->second->snapshot == victims[i].snapshot;
                if (retired) {
                    erase_ram(current->second);
                    ++counters.evictions;
                }
                if (victim_spill[i]) publish_disk(vkey, victim_sizes[i], remove_files);
                // Unspilled RAM-only victims have left both tiers: drop them
                // from the secondary index immediately so evicted ghosts never
                // occupy bucket slots and displace live unaligned entries.
                erase_secondary_if_absent(vkey);
            }
            if (oversized) {
                publish_disk(key, new_size, remove_files);
                if (auto existing = ram.find(key); existing != ram.end())
                    erase_ram(existing->second);
            } else {
                // Exclusive tiers. Replacing or promoting retires the disk copy.
                erase_disk_locked(key, remove_files);
                if (auto existing = ram.find(key); existing != ram.end())
                    erase_ram(existing->second);
                lru.push_front({key, s});
                ram.emplace(key, lru.begin());
                counters.ram_bytes += bytes;
            }
            if (unaligned)
                add_secondary_locked(*s, key, parent_key);
            else
                erase_secondary_locked(key);
            erase_secondary_if_absent(key);
        }
        remove_files_now(remove_files);
        return {};
    }

    Result<void> admit(const Blake3Digest &key, std::shared_ptr<const PrefixSnapshot> s) {
        std::lock_guard writer_lock(writer_mutex);
        return admit_locked(key, std::move(s));
    }
};

PrefixCache::PrefixCache(PrefixCacheConfig config) : impl_(std::make_unique<Impl>(std::move(config))) {}
PrefixCache::~PrefixCache() = default;

Result<void> PrefixCache::insert(PrefixSnapshot snapshot) {
    const auto &fp = snapshot.fingerprint;
    if (auto r = validate(fp, snapshot.tokens.size()); !r) return r;
    if (!snapshot.seq_len || snapshot.tokens.size() != snapshot.seq_len ||
        (snapshot.has_draft_context && !fp.has_drafter))
        return Error::make(ErrorCode::InvalidArgument, "snapshot", "inconsistent prefix metadata");
    size_t i = 0;
    bool valid = true;
    for_buffers(snapshot, [&](const auto &b) {
        if (b.size() > buffer_limit(i++, snapshot.seq_len)) valid = false;
    });
    if (!valid) return Error::make(ErrorCode::ShapeMismatch, "snapshot", "oversized layer or ring");
    if (snapshot.has_prediction && !valid_prediction(snapshot.prediction_top))
        return Error::make(ErrorCode::InvalidArgument, "prediction_top",
                           "prediction is not a valid complete top-64 distribution");
    const auto key = keys(fp, snapshot.tokens).back();
    auto lease = std::shared_ptr<const PrefixSnapshot>(std::make_shared<PrefixSnapshot>(std::move(snapshot)));
    return impl_->admit(key, std::move(lease));
}

Result<std::optional<PrefixCache::LookupHit>> PrefixCache::lookup_longest(const PrefixFingerprint &fp,
                                                                          std::span<const uint32_t> tokens) {
    if (auto r = validate(fp, tokens.size()); !r) return r.error();
    const auto chain = keys(fp, tokens);
    const Blake3Digest root_bucket = root_bucket_key(fp);
    auto &cache = *impl_;
    for (;;) {
        struct Candidate {
            Blake3Digest key;
            uint32_t count;
            uint64_t bytes;
            uint64_t generation;
            uint64_t epoch;
        };
        std::optional<Candidate> candidate;
        std::optional<LookupHit> ram_hit;
        {
            std::lock_guard lock(cache.mutex);
            if (cache.init_error) return io_error();
            auto probe = [&](const Blake3Digest &key, uint32_t count) -> bool {
                if (auto it = cache.ram.find(key);
                    it != cache.ram.end() && it->second->snapshot->fingerprint == fp) {
                    cache.lru.splice(cache.lru.begin(), cache.lru, it->second);
                    ++cache.counters.ram_hits;
                    ram_hit = LookupHit{count, false, it->second->snapshot};
                    return true;
                }
                if (auto file = cache.disk.find(key); file != cache.disk.end()) {
                    candidate = Candidate{key, count, file->second.bytes,
                                          file->second.generation, cache.clear_epoch};
                    return true;
                }
                return false;
            };
            bool found = !tokens.empty() && probe(chain.back(), uint32_t(tokens.size()));
            const size_t bsize = fp.block_tokens;
            // For aligned T, exact probe already checked block T/B. Otherwise
            // chain.back() was the partial tail, so aligned blocks start at T/B.
            const size_t top_block =
                tokens.size() % bsize == 0 ? tokens.size() / bsize : tokens.size() / bsize + 1;
            for (size_t b = top_block; !found && b > 0; --b) {
                const size_t block_idx = b - 1;
                const size_t lo = block_idx * bsize;
                if (lo >= tokens.size()) continue;
                const Blake3Digest &parent_key =
                    block_idx == 0 ? root_bucket : chain[block_idx - 1];
                if (auto sit = cache.secondary.find(parent_key); sit != cache.secondary.end()) {
                    for (const auto &e : sit->second) {
                        const uint32_t u = e.seq_len;
                        if (u <= lo || u >= tokens.size()) continue;
                        if (auto rit = cache.ram.find(e.key); rit != cache.ram.end()) {
                            const auto &snap = *rit->second->snapshot;
                            if (snap.fingerprint != fp || snap.tokens.size() != u || snap.seq_len != u)
                                continue;
                            // First lo tokens are bound by parent digest; root checks all u bytes.
                            const size_t checked = block_idx == 0 ? 0 : lo;
                            if (std::memcmp(snap.tokens.data() + checked, tokens.data() + checked,
                                            (u - checked) * sizeof(uint32_t)) != 0)
                                continue;
                            cache.lru.splice(cache.lru.begin(), cache.lru, rit->second);
                            ++cache.counters.ram_hits;
                            ram_hit = LookupHit{u, false, rit->second->snapshot};
                            found = true;
                            break;
                        }
                        if (auto dit = cache.disk.find(e.key); dit != cache.disk.end()) {
                            const auto dk =
                                block_idx == 0
                                    ? keys(fp, tokens.first(u)).back()
                                    : tail_digest(chain[block_idx - 1], tokens.subspan(lo, u - lo));
                            if (dk != e.key) continue;
                            candidate = Candidate{e.key, u, dit->second.bytes,
                                                  dit->second.generation, cache.clear_epoch};
                            found = true;
                            break;
                        }
                    }
                }
                if (!found && block_idx > 0)
                    found = probe(chain[block_idx - 1], uint32_t(lo));
            }
            if (!found) {
                ++cache.counters.misses;
                return std::nullopt;
            }
        }
        if (ram_hit)
            return ram_hit;

        // File read and BLAKE3 verification run unlocked without writer_mutex,
        // so concurrent RAM lookups proceed unimpeded during disk I/O.
        auto loaded = load(cache.path(candidate->key), candidate->bytes, candidate->key, fp,
                           tokens.first(candidate->count));
        if (!loaded) {
            std::lock_guard writer_lock(cache.writer_mutex);
            bool current = false;
            std::vector<Blake3Digest> remove_files;
            {
                std::lock_guard lock(cache.mutex);
                const auto it = cache.disk.find(candidate->key);
                current = cache.clear_epoch == candidate->epoch && it != cache.disk.end() &&
                          it->second.generation == candidate->generation;
                if (current && loaded.error().code == ErrorCode::IntegrityError) {
                    ++cache.counters.corrupt_rejects;
                    cache.erase_disk_locked(candidate->key, remove_files);
                    cache.erase_secondary_if_absent(candidate->key);
                }
            }
            if (!current)
                continue; // Re-probe current state after clear/replacement.
            if (!remove_files.empty()) {
                cache.remove_files_now(remove_files);
                continue;
            }
            return loaded.error();
        }
        auto lease = std::shared_ptr<const PrefixSnapshot>(
            std::make_shared<PrefixSnapshot>(std::move(*loaded)));
        {
            // Serialize promotion with clear(), admit(), spill_all() and
            // corrupt removal; re-check clear_epoch and file generation first.
            std::lock_guard writer_lock(cache.writer_mutex);
            {
                std::lock_guard lock(cache.mutex);
                if (cache.init_error) return io_error();
                const auto it = cache.disk.find(candidate->key);
                if (cache.clear_epoch != candidate->epoch || it == cache.disk.end() ||
                    it->second.generation != candidate->generation)
                    continue;
            }
            if (lease->payload_bytes() <= cache.config.ram_budget_bytes) {
                if (auto r = cache.admit_locked(candidate->key, lease); !r) return r.error();
            } else {
                std::lock_guard lock(cache.mutex);
                if (auto file = cache.disk.find(candidate->key); file != cache.disk.end())
                    file->second.last_used = fs::file_time_type::clock::now();
            }
            {
                std::lock_guard lock(cache.mutex);
                ++cache.counters.spill_hits;
            }
            return LookupHit{candidate->count, true, std::move(lease)};
        }
    }
}

PrefixCache::Stats PrefixCache::stats() const {
    std::lock_guard lock(impl_->mutex);
    auto result = impl_->counters;
    result.ram_entries = impl_->ram.size();
    result.spill_entries = impl_->disk.size();
    return result;
}

Result<void> PrefixCache::spill_all() {
    auto &cache = *impl_;
    std::lock_guard writer_lock(cache.writer_mutex);
    std::vector<Impl::Entry> batch;
    {
        std::lock_guard lock(cache.mutex);
        if (cache.init_error) return io_error();
        batch.reserve(cache.lru.size());
        for (auto it = cache.lru.rbegin(); it != cache.lru.rend(); ++it) batch.push_back(*it);
    }
    for (const auto &victim : batch) {
        fs::path tmp;
        uint64_t size = 0;
        if (auto r = cache.spill_tmp(victim.key, *victim.snapshot, tmp, size); !r) return r.error();
        if (::rename(tmp.c_str(), cache.path(victim.key).c_str()) != 0) {
            Impl::remove_temp(tmp);
            return io_error();
        }
        std::vector<Blake3Digest> remove_files;
        {
            std::lock_guard lock(cache.mutex);
            auto current = cache.ram.find(victim.key);
            if (current != cache.ram.end() && current->second->snapshot == victim.snapshot) {
                cache.erase_ram(current->second);
                ++cache.counters.evictions;
            }
            cache.publish_disk(victim.key, size, remove_files);
            cache.erase_secondary_if_absent(victim.key);
        }
        cache.remove_files_now(remove_files);
    }
    return {};
}

void PrefixCache::clear(bool remove_spill_files) {
    // clear(false) also forgets the unaligned secondary index; an oversized
    // (disk-only) unaligned entry is then only discoverable by exact/aligned
    // probes until a hit promotes and re-indexes its bucket.
    auto &cache = *impl_;
    std::vector<Blake3Digest> remove_files;
    {
        std::lock_guard writer_lock(cache.writer_mutex);
        {
            std::lock_guard lock(cache.mutex);
            ++cache.clear_epoch;
            cache.ram.clear();
            cache.lru.clear();
            cache.secondary.clear();
            cache.secondary_parent.clear();
            if (remove_spill_files) {
                for (const auto &[key, entry] : cache.disk) {
                    (void)entry;
                    remove_files.push_back(key);
                }
                cache.disk.clear();
            }
            const auto remaining = remove_spill_files ? 0 : cache.counters.spill_bytes;
            cache.counters = {};
            cache.counters.spill_bytes = remaining;
        }
        // Unlink before releasing writer_mutex: no concurrent writer can
        // rename a new generation between index removal and unlink.
        cache.remove_files_now(remove_files);
    }
}

} // namespace ce
