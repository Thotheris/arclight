#include "core/safetensors.hpp"
#include "core/json_min.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ce {
namespace fs = std::filesystem;
static_assert(std::endian::native == std::endian::little);
namespace {
[[noreturn]] void invalid(std::string_view key, std::string_view why) {
    throw Error::make(ErrorCode::IntegrityError, key, why);
}
size_t width(std::string_view type) {
    if (type == "BOOL" || type == "I8" || type == "U8" || type == "F8_E4M3" || type == "F8_E5M2") return 1;
    if (type == "I16" || type == "U16" || type == "BF16" || type == "F16") return 2;
    if (type == "I32" || type == "U32" || type == "F32") return 4;
    if (type == "I64" || type == "U64" || type == "F64") return 8;
    throw Error::make(ErrorCode::UnsupportedFormat, type, "unsupported safetensors dtype");
}
} // namespace
bool is_vision(std::string_view name) {
    return name.starts_with("model.vision_tower.") || name.starts_with("model.vision_adapter.") ||
           name.starts_with("model.vision_projection.");
}
void TensorView::require(std::string_view name, std::string_view type, const Shape& dims) const {
    if (dtype != type || shape != dims)
        throw Error::make(ErrorCode::ShapeMismatch, name, "unexpected dtype or dimensions");
}
struct Safetensors::Mapping {
    int fd = -1;
    void* base = MAP_FAILED;
    size_t size = 0;
    ~Mapping() {
        if (base != MAP_FAILED) munmap(base, size);
        if (fd >= 0) close(fd);
    }
};
void Safetensors::read_into(std::span<const uint8_t> src, std::span<uint8_t> dst) const {
    if (src.size() != dst.size()) invalid("stream", "incorrect staging size");
    for (const auto& m : mappings) {
        auto offset = uintptr_t(src.data()) - uintptr_t(m->base);
        if (offset > m->size || src.size() > m->size - offset) continue;
        if (dst.empty()) return;
        while (!dst.empty()) {
            auto n = pread(m->fd, dst.data(), dst.size(), offset);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) throw Error::make(ErrorCode::IoError, "stream", "short checkpoint read");
            dst = dst.subspan(n);
            offset += n;
        }
        return;
    }
    invalid("stream", "unmapped checkpoint range");
}
Result<void> Safetensors::sequential_reads() const {
    for (const auto& m : mappings)
        if (madvise(m->base, m->size, MADV_SEQUENTIAL))
            return Result<void>::err(ErrorCode::IoError, "sequential_reads", "readahead failed");
    return {};
}
Result<void> Safetensors::evict_mmap() const {
    for (const auto& m : mappings) {
        if (madvise(m->base, m->size, MADV_DONTNEED) || posix_fadvise(m->fd, 0, 0, POSIX_FADV_DONTNEED))
            return Result<void>::err(ErrorCode::IoError, "evict_mmap", "cache eviction failed");
    }
    return {};
}
const TensorView* Safetensors::find(std::string_view name) const {
    auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
}
const TensorView& Safetensors::at(std::string_view name) const {
    if (auto p = find(name)) return *p;
    invalid(name, "missing tensor");
}
void Safetensors::add_shard(const fs::path& path) {
    auto m = std::make_shared<Mapping>();
    m->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    struct stat st{};
    if (m->fd < 0 || fstat(m->fd, &st) || !S_ISREG(st.st_mode))
        throw Error::make(ErrorCode::IoError, path.string(), "cannot open regular file");
    if (st.st_size < 16) invalid(path.string(), "truncated header");
    // Scope local disk caches to these exact opened shard generations, even
    // when a checkpoint is replaced in place under the same directory.
    generation += std::to_string(st.st_dev) + "/" + std::to_string(st.st_ino) + "/" +
                  std::to_string(st.st_size) + "/" + std::to_string(st.st_ctim.tv_sec) + "/" +
                  std::to_string(st.st_ctim.tv_nsec) + ";";
    m->size = st.st_size;
    m->base = mmap(nullptr, m->size, PROT_READ, MAP_PRIVATE, m->fd, 0);
    if (m->base == MAP_FAILED || madvise(m->base, m->size, MADV_RANDOM))
        throw Error::make(ErrorCode::IoError, path.string(), "mmap or MADV_RANDOM failed");
    const auto* bytes = static_cast<const uint8_t*>(m->base);
    uint64_t h;
    std::memcpy(&h, bytes, 8);
    // EXL3 omits optional header padding. Check dtype alignment relative to the payload
    // and use byte spans plus memcpy for potentially unaligned mapped addresses.
    if (!h || h > json::max_bytes || h > m->size - 8 || bytes[8] != '{')
        invalid(path.string(), "invalid header length or prefix");
    auto header = json::parse({reinterpret_cast<const char*>(bytes + 8), h});
    const auto length = m->size - 8 - h;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (const auto& [name, item] : header.object()) {
        if (name == "__metadata__") {
            for (auto& entry : item.object())
                entry.second.str();
            continue;
        }
        if (name.empty() || name.find('\0') != std::string::npos || item.object().size() != 3)
            invalid(name, "invalid tensor descriptor");
        TensorView t{item.at("dtype").str(), {}, {}};
        auto align = width(t.dtype);
        uint64_t size = align;
        for (auto& d : item.at("shape").array()) {
            auto n = d.u64();
            if (n > INT64_MAX || (n && size > UINT64_MAX / n)) invalid(name, "shape overflow");
            size *= n;
            t.shape.push_back(n);
        }
        auto& offsets = item.at("data_offsets").array();
        if (offsets.size() != 2) invalid(name, "bad offset pair");
        auto begin = offsets[0].u64(), end = offsets[1].u64();
        if (end < begin || end > length || begin % align || end - begin != size)
            invalid(name, "invalid data range");
        ranges.emplace_back(begin, end);
        t.bytes = {bytes + 8 + h + begin, size};
        if (!tensors.emplace(name, std::move(t)).second) invalid(name, "duplicate tensor");
    }
    std::sort(ranges.begin(), ranges.end());
    uint64_t cursor = 0;
    for (auto [begin, end] : ranges) {
        if (begin != cursor) invalid(path.string(), "overlap or gap");
        cursor = end;
    }
    if (cursor != length || ranges.empty()) invalid(path.string(), "unclaimed payload or empty shard");
    mappings.push_back(std::move(m));
}
Result<Safetensors> Safetensors::open(const fs::path& path) try {
    Safetensors out;
    if (!fs::is_directory(path)) {
        out.add_shard(path);
        return out;
    }
    auto index = path / "model.safetensors.index.json";
    if (!fs::exists(index)) {
        out.add_shard(path / "model.safetensors");
        return out;
    }
    auto doc = json::read(index);
    auto& weights = doc.at("weight_map").object();
    std::map<std::string, std::set<std::string>> shards;
    for (auto& [name, file] : weights) {
        auto& f = file.str();
        if (f.find('\0') != std::string::npos || fs::path(f).has_parent_path() ||
            !f.ends_with(".safetensors"))
            invalid(name, "invalid shard filename");
        shards[f].insert(name);
    }
    if (shards.empty()) invalid(index.string(), "empty weight map");
    uint64_t total = 0;
    for (auto& [file, names] : shards) {
        auto before = out.tensors.size();
        for (auto& name : names)
            if (out.find(name)) invalid(name, "wrong shard");
        out.add_shard(path / file);
        if (out.tensors.size() - before != names.size()) invalid(file, "index count mismatch");
        for (auto& name : names) {
            auto n = out.at(name).bytes.size();
            if (n > UINT64_MAX - total) invalid(name, "payload overflow");
            total += n;
        }
    }
    if (auto meta = doc.find("metadata"))
        if (auto size = meta->find("total_size"); size && size->u64() != total)
            invalid(index.string(), "total_size mismatch");
    return out;
} catch (const Error& e) {
    return e;
} catch (const fs::filesystem_error& e) {
    return Result<Safetensors>::err(ErrorCode::IoError, path.string(), e.what());
}
} // namespace ce
