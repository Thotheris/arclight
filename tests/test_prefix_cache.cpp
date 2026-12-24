#include "core/blake3.hpp"
#include "model/kv_cache.hpp"
#include "model/prefix_cache.hpp"
#include "serve/prefix_policy.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <atomic>
#include <chrono>
#include <limits>
#include <iostream>
#include <numeric>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace {
using namespace ce;
namespace fs = std::filesystem;

#define CHECK(expr)                                                                                          \
    do {                                                                                                     \
        if (!(expr)) throw std::runtime_error(std::string("line ") + std::to_string(__LINE__) + ": " #expr); \
    } while (false)

struct TempDir {
    fs::path path;
    TempDir() {
        auto name = (fs::temp_directory_path() / "ce-prefix-XXXXXX").string();
        CHECK(::mkdtemp(name.data()));
        path = name;
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void verify_hash(std::span<const uint8_t> input, std::string_view expected) {
    const auto digest = blake3_hash(input);
    CHECK(blake3_hex(digest) == expected);
    Blake3Hasher stream;
    for (size_t split : {1, 7, 63, 64, 65, 1023, 1024, 1025}) {
        stream.reset();
        auto bytes = input;
        while (!bytes.empty()) {
            size_t n = std::min(bytes.size(), split);
            stream.update(bytes.first(n));
            bytes = bytes.subspan(n);
        }
        stream.update({});
        CHECK(stream.finalize() == digest);
        CHECK(stream.finalize() == digest);
    }
}

void hashes() {
    // First 32 bytes of each unkeyed hash in BLAKE3-team/BLAKE3,
    // test_vectors/test_vectors.json. Input byte i is i % 251.
    constexpr struct {
        size_t length;
        const char *hex;
    } cases[] = {
        {0, "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"},
        {1, "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213"},
        {2, "7b7015bb92cf0b318037702a6cdd81dee41224f734684c2c122cd6359cb1ee63"},
        {3, "e1be4d7a8ab5560aa4199eea339849ba8e293d55ca0a81006726d184519e647f"},
        {4, "f30f5ab28fe047904037f77b6da4fea1e27241c5d132638d8bedce9d40494f32"},
        {5, "b40b44dfd97e7a84a996a91af8b85188c66c126940ba7aad2e7ae6b385402aa2"},
        {6, "06c4e8ffb6872fad96f9aaca5eee1553eb62aed0ad7198cef42e87f6a616c844"},
        {7, "3f8770f387faad08faa9d8414e9f449ac68e6ff0417f673f602a646a891419fe"},
        {8, "2351207d04fc16ade43ccab08600939c7c1fa70a5c0aaca76063d04c3228eaeb"},
        {63, "e9bc37a594daad83be9470df7f7b3798297c3d834ce80ba85d6e207627b7db7b"},
        {64, "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98"},
        {65, "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee"},
        {127, "d81293fda863f008c09e92fc382a81f5a0b4a1251cba1634016a0f86a6bd640d"},
        {128, "f17e570564b26578c33bb7f44643f539624b05df1a76c81f30acd548c44b45ef"},
        {129, "683aaae9f3c5ba37eaaf072aed0f9e30bac0865137bae68b1fde4ca2aebdcb12"},
        {1023, "10108970eeda3eb932baac1428c7a2163b0e924c9a9e25b35bba72b28f70bd11"},
        {1024, "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"},
        {1025, "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"},
        {2048, "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a"},
        {2049, "5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030"},
        {3072, "b98cb0ff3623be03326b373de6b9095218513e64f1ee2edd2525c7ad1e5cffd2"},
        {3073, "7124b49501012f81cc7f11ca069ec9226cecb8a2c850cfe644e327d22d3e1cd3"},
        {4096, "015094013f57a5277b59d8475c0501042c0b642e531b0a1c8f58d2163229e969"},
        {4097, "9b4052b38f1c5fc8b1f9ff7ac7b27cd242487b3d890d15c96a1c25b8aa0fb995"},
        {5120, "9cadc15fed8b5d854562b26a9536d9707cadeda9b143978f319ab34230535833"},
        {5121, "628bd2cb2004694adaab7bbd778a25df25c47b9d4155a55f8fbd79f2fe154cff"},
        {6144, "3e2e5b74e048f3add6d21faab3f83aa44d3b2278afb83b80b3c35164ebeca205"},
        {6145, "f1323a8631446cc50536a9f705ee5cb619424d46887f3c376c695b70e0f0507f"},
        {7168, "61da957ec2499a95d6b8023e2b0e604ec7f6b50e80a9678b89d2628e99ada77a"},
        {7169, "a003fc7a51754a9b3c7fae0367ab3d782dccf28855a03d435f8cfe74605e7817"},
        {8192, "aae792484c8efe4f19e2ca7d371d8c467ffb10748d8a5a1ae579948f718a2a63"},
        {8193, "bab6c09cb8ce8cf459261398d2e7aef35700bf488116ceb94a36d0f5f1b7bc3b"},
        {16384, "f875d6646de28985646f34ee13be9a576fd515f76b5b0a26bb324735041ddde4"},
        {31744, "62b6960e1a44bcc1eb1a611a8d6235b6b4b78f32e7abc4fb4c6cdcce94895c47"},
        {102400, "bc3e3d41a1146b069abffad3c0d44860cf664390afce4d9661f7902e7943e085"},
        // Additional patterned length and "abc" verified independently with LLVM BLAKE3.
        {65536, "68d647e619a930e7b1082f74f334b0c65a315725569bdc123f0ee11881717bfe"},
    };
    static_assert(std::size(cases) == 36);
    std::vector<uint8_t> input(102400);
    for (size_t i = 0; i < input.size(); ++i) input[i] = i % 251;
    for (const auto &c : cases) verify_hash({input.data(), c.length}, c.hex);
    constexpr uint8_t abc[]{'a', 'b', 'c'};
    verify_hash(abc, "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85");
    Blake3Hasher h;
    h.update_u32(0x03020100);
    CHECK(h.finalize() == blake3_hash({input.data(), 4}));
    h.update_u64(0x0b0a090807060504ULL);
    CHECK(h.finalize() == blake3_hash({input.data(), 12}));
}

PrefixSnapshot sample(uint32_t count, uint32_t seed = 0) {
    PrefixSnapshot s;
    s.fingerprint = {"glimmer", QuantFormat::FRAC_Q4_256, KvFormat::Q4_g64, true, "dflash:bf16", 256};
    s.seq_len = count;
    s.tokens.resize(count);
    std::iota(s.tokens.begin(), s.tokens.end(), seed);
    s.last_predicted_token = 123456;
    s.has_draft_context = true;
    s.draft_length = count - 1;
    // Small, unequal byte counts distinguish every buffer and slot.
    auto fill = [&](auto &buffers, unsigned base) {
        for (size_t i = 0; i < buffers.size(); ++i) {
            buffers[i].resize(base + i);
            std::iota(buffers[i].begin(), buffers[i].end(), base + seed + i);
        }
    };
    fill(s.kv_layers, 87);
    fill(s.draft_k_rings, 151);
    fill(s.draft_v_rings, 171);
    for (size_t i = 0; i < s.kv_layer_lengths.size(); ++i) {
        s.kv_layer_lengths[i] = count - i % 3;
        if (count > 2080 && i % 4 != 3) s.kv_layer_oldest[i] = count - 2080 + i % 16;
    }
    return s;
}

void hit(PrefixCache &cache, const PrefixSnapshot &expected, std::span<const uint32_t> query,
         bool disk = false) {
    auto r = cache.lookup_longest(expected.fingerprint, query);
    CHECK(r && r->has_value());
    CHECK((*r)->matched_tokens == expected.seq_len);
    CHECK((*r)->from_spill == disk);
    CHECK(*(*r)->snapshot == expected);
}

void miss(PrefixCache &cache, const PrefixFingerprint &fp, std::span<const uint32_t> query) {
    auto r = cache.lookup_longest(fp, query);
    CHECK(r && !r->has_value());
}

void matching() {
    PrefixCache cache;
    const auto a = sample(512), b = sample(1024);
    CHECK(cache.insert(a));
    CHECK(cache.insert(b));
    hit(cache, b, b.tokens);
    auto query = sample(1300).tokens;
    hit(cache, b, query);
    query[600]++;
    hit(cache, a, query);
    query[10]++;
    miss(cache, a.fingerprint, query);
    miss(cache, a.fingerprint, {});
    const auto odd = sample(1051);
    CHECK(cache.insert(odd));
    hit(cache, odd, odd.tokens);
    hit(cache, odd, sample(1300).tokens); // unaligned 1051 beats aligned 1024
    auto large = sample(16384);
    large.fingerprint.block_tokens = 128;
    CHECK(cache.insert(large));
    hit(cache, large, sample(20480).tokens);
    CHECK(cache.stats().ram_hits == 6 && cache.stats().misses == 2);
}

void isolation() {
    PrefixCache cache;
    const auto a = sample(512);
    CHECK(cache.insert(a));
    auto different = [&](auto change) {
        auto fp = a.fingerprint;
        change(fp);
        miss(cache, fp, a.tokens);
    };
    different([](auto &fp) { fp.checkpoint_id += "v2"; });
    different([](auto &fp) { fp.kv_format = KvFormat::BF16; });
    different([](auto &fp) { fp.quant_format = QuantFormat::EXL3; });
    different([](auto &fp) { fp.has_drafter = false; });
    different([](auto &fp) { fp.drafter_id = "dflash:fp16"; });
    different([](auto &fp) { fp.block_tokens = 1024; });
    auto bad = a;
    bad.seq_len++;
    CHECK(!cache.insert(bad));
    bad = a;
    bad.fingerprint.block_tokens = 0;
    CHECK(!cache.insert(bad));
    CHECK(!cache.lookup_longest(bad.fingerprint, a.tokens));
    CHECK(cache.stats().ram_entries == 1);
}

void lru() {
    auto a = sample(512), b = sample(512, 1), c = sample(512, 2);
    const auto bytes = a.payload_bytes();
    CHECK(bytes == 512 * 4 + 52 * (87 + 138) / 2 + 5 * (153 + 173));
    PrefixCache cache({bytes * 2});
    CHECK(cache.insert(a));
    CHECK(cache.insert(b));
    hit(cache, a, a.tokens);
    CHECK(cache.insert(c));
    miss(cache, b.fingerprint, b.tokens);
    hit(cache, a, a.tokens);
    hit(cache, c, c.tokens);
    CHECK(cache.stats().evictions == 1 && cache.stats().ram_bytes == bytes * 2);
    a.last_predicted_token = -1;
    a.kv_layers[2].pop_back();
    CHECK(cache.insert(a));
    hit(cache, a, a.tokens);
    CHECK(cache.stats().ram_entries == 2 && cache.stats().ram_bytes == bytes * 2 - 1);
    cache.clear();
    CHECK(cache.stats().ram_entries == 0 && cache.stats().ram_bytes == 0);
    CHECK(!cache.insert(sample(16384)));
}

void spill() {
    TempDir tmp;
    auto a = sample(3072), b = sample(512);
    PrefixCacheConfig cfg{a.payload_bytes(), tmp.path / "cache"};
    {
        PrefixCache cache(cfg);
        CHECK(cache.insert(a));
        CHECK(cache.insert(b));
        CHECK(cache.stats().spill_entries == 1);
        CHECK(cache.stats().spill_bytes == fs::file_size(fs::directory_iterator(cfg.spill_dir)->path()));
        hit(cache, a, sample(3300).tokens, true);
        hit(cache, a, a.tokens);
        CHECK(cache.stats().spill_hits == 1 && cache.stats().ram_hits == 1);
        CHECK(cache.stats().evictions == 2 && cache.stats().ram_bytes == a.payload_bytes());
        cache.clear();
        CHECK(cache.stats().spill_entries == 1 && cache.stats().ram_entries == 0);
    }
    PrefixCache reopened(cfg);
    hit(reopened, b, b.tokens, true);
    CHECK(reopened.stats().spill_entries == 0);
    CHECK(reopened.insert(a));
    b.last_predicted_token = -1;
    CHECK(reopened.insert(b));
    hit(reopened, b, b.tokens);
    CHECK(reopened.spill_all());
    CHECK(!reopened.stats().ram_entries && reopened.stats().spill_entries == 2);
    hit(reopened, b, b.tokens, true);
    reopened.clear(true);
    CHECK(fs::is_empty(cfg.spill_dir));
}

void disk_budget() {
    TempDir tmp;
    auto a = sample(531), b = sample(531, 1);
    a.fingerprint.has_drafter = b.fingerprint.has_drafter = false;
    a.has_draft_context = b.has_draft_context = false;
    a.draft_length = b.draft_length = 0;
    a.draft_k_rings = b.draft_k_rings = {};
    a.draft_v_rings = b.draft_v_rings = {};
    uint64_t size;
    {
        PrefixCache disk({0, tmp.path});
        CHECK(disk.insert(a));
        size = disk.stats().spill_bytes;
        CHECK(size > 0);
    }
    PrefixCache cache({0, tmp.path, size});
    CHECK(cache.insert(b));
    CHECK(cache.stats().spill_bytes == size && cache.stats().ram_bytes == 0);
    miss(cache, a.fingerprint, a.tokens);
    hit(cache, b, b.tokens, true);
    CHECK(cache.stats().spill_entries == 1);
    cache.clear(true);
    CHECK(fs::is_empty(tmp.path));
}

void flip(const fs::path &file, std::streamoff offset) {
    std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
    f.seekg(offset);
    int byte = f.get();
    CHECK(byte != EOF);
    f.seekp(offset);
    f.put(char(byte ^ 1));
    f.close();
    CHECK(f);
}

void corruption() {
    TempDir tmp;
    const auto s = sample(1024);
    PrefixCache cache({0, tmp.path});
    for (int defect = 0; defect < 7; ++defect) {
        CHECK(cache.insert(s));
        const auto path = fs::directory_iterator(tmp.path)->path();
        const auto size = fs::file_size(path);
        switch (defect) {
        case 0:
            flip(path, size - 13);
            break; // draft V payload
        case 1:
            fs::resize_file(path, size - 1);
            break;
        case 2:
            flip(path, 0);
            break; // magic
        case 3:
            flip(path, 4);
            break; // version
        case 4:
            flip(path, 16);
            break; // prediction metadata
        case 5:
            flip(path, 4 * (7 + 52 + 52) + 3);
            break; // target buffer size
        case 6:
            flip(path, 1024);
            break; // target payload
        }
        miss(cache, s.fingerprint, s.tokens);
        CHECK(cache.stats().corrupt_rejects == uint64_t(defect + 1));
        CHECK(cache.stats().spill_entries == 0 && cache.stats().spill_hits == 0);
        CHECK(fs::is_empty(tmp.path));
    }
}

void spill_failure() {
    TempDir tmp;
    auto a = sample(512), b = sample(512, 1);
    const auto dir = tmp.path / "spill";
    PrefixCache cache({a.payload_bytes(), dir});
    CHECK(cache.insert(a));
    CHECK(fs::remove(dir));
    CHECK(!cache.spill_all());
    auto failed = cache.insert(b);
    CHECK(!failed && failed.error().code == ErrorCode::IoError);
    hit(cache, a, a.tokens);
    CHECK(cache.stats().evictions == 0 && cache.stats().spill_entries == 0);
    CHECK(fs::create_directory(dir));
    CHECK(cache.insert(b));
    CHECK(cache.stats().evictions == 1 && cache.stats().spill_entries == 1);
    const auto path = fs::directory_iterator(dir)->path();
    CHECK(path.extension() == ".cepc" && path.stem().string().size() == 64);
    // A valid file under the wrong key must fail even with its original digest.
    const auto saved = tmp.path / "saved";
    fs::copy_file(path, saved);
    hit(cache, a, a.tokens, true);
    fs::copy_file(saved, fs::directory_iterator(dir)->path(), fs::copy_options::overwrite_existing);
    miss(cache, b.fingerprint, b.tokens);
    CHECK(cache.stats().corrupt_rejects == 1 && fs::is_empty(dir));
}

void set_byte(const fs::path &file, std::streamoff offset, int value) {
    std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
    f.seekp(offset);
    f.put(char(value));
    f.close();
    CHECK(f);
}

PrefixSnapshot with_pred(PrefixSnapshot s, float base = 1.f) {
    s.has_prediction = true;
    for (size_t i = 0; i < s.prediction_top.size(); ++i)
        s.prediction_top[i] = {base + float(64 - i) * 0.25f, 5000 + int32_t(i)};
    return s;
}

void hit_exact_pred(PrefixCache &cache, const PrefixSnapshot &expected, uint32_t matched,
                    bool disk = false) {
    auto r = cache.lookup_longest(expected.fingerprint, expected.tokens);
    CHECK(r && r->has_value());
    auto &h = **r;
    CHECK(h.matched_tokens == matched && h.from_spill == disk);
    CHECK(h.snapshot->has_prediction == expected.has_prediction);
    CHECK(std::memcmp(h.snapshot->prediction_top.data(), expected.prediction_top.data(),
                      sizeof(expected.prediction_top)) == 0);
    CHECK(h.snapshot->tokens.size() == matched);
    if (matched == expected.seq_len) CHECK(*h.snapshot == expected);
}

void hit_unaligned_pred(PrefixCache &cache, const PrefixSnapshot &expected,
                        std::span<const uint32_t> query, bool disk = false) {
    auto r = cache.lookup_longest(expected.fingerprint, query);
    CHECK(r && r->has_value());
    auto &h = **r;
    CHECK(h.matched_tokens == expected.seq_len && h.from_spill == disk);
    CHECK(h.snapshot->has_prediction == expected.has_prediction);
    CHECK(std::memcmp(h.snapshot->prediction_top.data(), expected.prediction_top.data(),
                      sizeof(expected.prediction_top)) == 0);
    CHECK(*h.snapshot == expected);
}

void endpoint_and_unaligned() {
    auto s300 = with_pred(sample(300));
    CHECK(s300.seq_len == 300 && s300.seq_len % s300.fingerprint.block_tokens != 0);
    auto no_pred = s300;
    no_pred.has_prediction = false;
    CHECK(s300.payload_bytes() - no_pred.payload_bytes() == 512);

    std::vector<uint32_t> q410(410);
    std::iota(q410.begin(), q410.end(), 0u);

    // RAM exact endpoint + unaligned discovery + tail/prefix mismatch guards.
    PrefixCache ram;
    CHECK(ram.insert(s300));
    hit_exact_pred(ram, s300, 300);
    hit_unaligned_pred(ram, s300, q410);
    auto bad_tail = q410;
    bad_tail[280] ^= 0x55;
    miss(ram, s300.fingerprint, bad_tail); // no aligned 256 in cache -> full miss
    auto bad_prefix = q410;
    bad_prefix[10] ^= 0x55;
    miss(ram, s300.fingerprint, bad_prefix); // parent block digest differs
    // Query shorter than u=300 must never return u=300.
    miss(ram, s300.fingerprint, std::span(q410).first(290));

    // With aligned parent 256 also present, tail mismatch falls back to 256.
    auto s256 = sample(256, 0);
    CHECK(ram.insert(s256));
    auto r = ram.lookup_longest(s300.fingerprint, bad_tail);
    CHECK(r && *r && (*r)->matched_tokens == 256);
    r = ram.lookup_longest(s300.fingerprint, std::span(q410).first(290));
    CHECK(r && *r && (*r)->matched_tokens == 256);
    hit_unaligned_pred(ram, s300, q410);

    // Sub-block unaligned endpoints use the root bucket.
    PrefixCache root_cache;
    auto s100 = with_pred(sample(100));
    CHECK(root_cache.insert(s100));
    hit_unaligned_pred(root_cache, s100, std::span(q410).first(150));
    auto bad_root = std::vector<uint32_t>(q410.begin(), q410.begin() + 150);
    bad_root[50] ^= 1;
    miss(root_cache, s100.fingerprint, bad_root);

    // Disk spill tier: exact + unaligned with CEPC v2 prediction roundtrip.
    TempDir tmp;
    {
        PrefixCache disk({1ULL << 30, tmp.path / "c"});
        CHECK(disk.insert(s300));
        CHECK(disk.spill_all());
        CHECK(disk.stats().ram_entries == 0 && disk.stats().spill_entries == 1);
        hit_unaligned_pred(disk, s300, q410, true);
        CHECK(disk.stats().spill_hits == 1);
        // Hit promotion re-indexes secondary after admit; spill again for exact disk test.
        CHECK(disk.spill_all());
        hit_exact_pred(disk, s300, 300, true);
        CHECK(disk.spill_all());
        // Mismatched disk tail must miss WITHOUT corrupting or deleting the valid file.
        miss(disk, s300.fingerprint, bad_tail);
        CHECK(disk.stats().corrupt_rejects == 0);
        CHECK(disk.stats().spill_entries == 1);

        // clear(false) keeps disk bytes usable and clears secondary buckets; a disk
        // hit re-admits and restores the secondary entry.
        disk.clear(false);
        miss(disk, s300.fingerprint, q410);
        hit_exact_pred(disk, s300, 300, true);
        hit_unaligned_pred(disk, s300, q410);

        // Reject CEPC v1 and unknown CEPC v3 versions cleanly.
        for (int version : {1, 3, 99}) {
            PrefixCache vc({0, tmp.path / "ver"});
            CHECK(vc.insert(s300));
            vc.clear(false); // drop RAM copy while leaving the CEPC file on disk
            const auto path = std::filesystem::directory_iterator(tmp.path / "ver")->path();
            set_byte(path, 4, version);
            // Restore the valid digest is not possible without re-encoding, so
            // write a fresh file then set version (header digest catches tamper
            // either way; version must never be accepted).
            miss(vc, s300.fingerprint, s300.tokens);
            CHECK(vc.stats().corrupt_rejects == 1);
            vc.clear(true);
        }
    }

    // Version=1 with a VALID recomputed BLAKE3 digest must still be rejected
    // specifically by the CEPC v2 version gate.
    {
        TempDir vtmp;
        PrefixCache vc({0, vtmp.path});
        CHECK(vc.insert(s300));
        const auto path = std::filesystem::directory_iterator(vtmp.path)->path();
        const auto fsize = std::filesystem::file_size(path);
        std::vector<uint8_t> raw(fsize);
        {
            std::ifstream in(path, std::ios::binary);
            in.read(reinterpret_cast<char *>(raw.data()), fsize);
            CHECK(in);
        }
        // Locate digest slot by reading CEPC layout: buffers start after 32B key +
        // 32B digest, and file ends with 512B prediction. Header byte count is the
        // remaining prefix minus key+digest.
        // From save(): header_size = Header bytes + 64; key at Header bytes.
        // Compute Header byte count from fixed formula (lengths=8 -> sizes=8+104=112;
        // sizes+buffer_count = 112+62 = 174 words = 696 bytes).
        const size_t header_bytes_size = 174 * 4;
        const size_t digest_off = header_bytes_size + 32;
        CHECK(digest_off + 32 <= fsize);
        raw[4] = 1; // CEPC v1
        Blake3Hasher hasher;
        hasher.update(std::span(raw).first(digest_off));
        hasher.update(std::span(raw).subspan(digest_off + 32));
        const auto digest = hasher.finalize();
        std::memcpy(raw.data() + digest_off, digest.data(), 32);
        {
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char *>(raw.data()), fsize);
        }
        miss(vc, s300.fingerprint, s300.tokens);
        CHECK(vc.stats().corrupt_rejects == 1);
    }

    // Bounded secondary bucket: 16 children max, largest retained.
    {
        PrefixCache bc;
        std::vector<PrefixSnapshot> snaps;
        for (uint32_t k = 0; k < 20; ++k) {
            auto s = with_pred(sample(257 + k));
            s.tokens[256] = 100000 + k;
            CHECK(bc.insert(s));
            snaps.push_back(s);
        }
        auto query_for = [](const PrefixSnapshot &s) {
            std::vector<uint32_t> q(400);
            std::iota(q.begin(), q.end(), 0u);
            q[256] = s.tokens[256];
            return q;
        };
        auto q_big = query_for(snaps.back());
        auto r = bc.lookup_longest(snaps.back().fingerprint, q_big);
        CHECK(r && *r && (*r)->matched_tokens == 276);
        auto q_small = query_for(snaps.front()); // u = 257 evicted from secondary
        miss(bc, snaps.front().fingerprint, q_small);
        // Still exact-addressable by its full token sequence.
        auto re = bc.lookup_longest(snaps.front().fingerprint, snaps.front().tokens);
        CHECK(re && *re && (*re)->matched_tokens == 257);
    }

    // Eviction from RAM without spill removes secondary entry immediately.
    {
        PrefixCache ec({s300.payload_bytes() + 64, {}});
        CHECK(ec.insert(s300));
        hit_unaligned_pred(ec, s300, q410);
        auto filler = sample(300, 50000); // distinct tokens, fits RAM budget, evicts s300
        CHECK(filler.payload_bytes() <= ec.stats().ram_bytes ||
              filler.payload_bytes() <= s300.payload_bytes() + 64);
        CHECK(ec.insert(filler));
        CHECK(ec.stats().ram_entries == 1);
        miss(ec, s300.fingerprint, q410);

        ec.clear();
        CHECK(ec.insert(s300));
        hit_unaligned_pred(ec, s300, q410);
        ec.clear();
        miss(ec, s300.fingerprint, q410);
        CHECK(ec.insert(s300)); // clean re-admission after clear()
        hit_unaligned_pred(ec, s300, q410);
    }
}

void shared_lease() {
    PrefixCache cache;
    const auto a = sample(512);
    CHECK(cache.insert(a));
    auto first = cache.lookup_longest(a.fingerprint, a.tokens);
    auto second = cache.lookup_longest(a.fingerprint, a.tokens);
    CHECK(first && second && *first && *second);
    // Zero-copy RAM hits hand out the same immutable lease object.
    CHECK((*first)->snapshot.get() == (*second)->snapshot.get());
    CHECK(*(*first)->snapshot == a);
    cache.clear();
    // The lease outlives eviction from the RAM tier.
    CHECK(*(*first)->snapshot == a);
    miss(cache, a.fingerprint, a.tokens);
}

void cross_fingerprint_subblock() {
    // Exact P1.1 reproduction: 194 tokens (< block 256, root sub-block bucket)
    // under m/serial, queried with 520 matching tokens under m/dpas.
    const uint32_t u = 194;
    for (bool spill : {false, true}) {
        for (int direction = 0; direction < 2; ++direction) {
            TempDir tmp;
            const auto dir = tmp.path / "c";
            PrefixCacheConfig cfg{spill ? uint64_t(0) : (1ULL << 30), spill ? dir : fs::path()};
            PrefixCache cache(cfg);
            auto first = sample(u, 7);
            first.fingerprint.checkpoint_id = direction == 0 ? "m/serial" : "m/dpas";
            first.fingerprint.block_tokens = 256;
            auto other_fp = first.fingerprint;
            other_fp.checkpoint_id = direction == 0 ? "m/dpas" : "m/serial";
            CHECK(cache.insert(first));
            if (spill) {
                CHECK(cache.spill_all());
                CHECK(cache.stats().ram_entries == 0 && cache.stats().spill_entries == 1);
            }
            const auto probe_len = size_t(520);
            std::vector<uint32_t> q(probe_len, 0);
            std::iota(q.begin(), q.end(), 7u);
            miss(cache, other_fp, q); // 520 query must NOT hit 194 from other fp
            miss(cache, other_fp, std::span(q).first(511)); // N-1 style probes
            miss(cache, other_fp, std::span(q).first(512));
            // Cross-fingerprint miss must not promote foreign disk entries into RAM.
            CHECK(cache.stats().spill_hits == 0);
            if (spill) CHECK(cache.stats().ram_entries == 0);

            // has_drafter flipped (both with and without cleared drafter_id).
            for (bool clear_id : {false, true}) {
                auto f2 = first.fingerprint;
                f2.has_drafter = !f2.has_drafter;
                if (clear_id) f2.drafter_id.clear();
                miss(cache, f2, q);
            }
            // Different model / format / block size across both RAM and spill.
            for (auto mutate : {0, 1, 2, 3}) {
                auto f2 = first.fingerprint;
                if (mutate == 0) f2.quant_format = QuantFormat::EXL3;
                if (mutate == 1) f2.kv_format = KvFormat::BF16;
                if (mutate == 2) f2.block_tokens = 128;
                if (mutate == 3) f2.block_tokens = 512;
                miss(cache, f2, q);
                miss(cache, f2, std::span(q).first(u + 1));
            }
            // Foreign RAM promotion after own hit still never crosses fingerprint.
            hit(cache, first, q, spill);
            miss(cache, other_fp, q);
            // Reopen spill cache fresh: cross-fingerprint still misses on reopened metadata.
            if (spill) {
                PrefixCache reopened(cfg);
                miss(reopened, other_fp, q);
                miss(reopened, other_fp, first.tokens);
                // Reopen lazily indexes disk entries by exact/aligned keys; exact hits.
                hit(reopened, first, first.tokens, true);
                // Cross-fingerprint unaligned query still never hits after reopen.
                miss(reopened, other_fp, q);
            }
        }
    }

    // Both fingerprints coexisting: each keeps its own root bucket and quota.
    {
        PrefixCache cache;
        auto a = sample(194, 7);
        a.fingerprint.checkpoint_id = "m/serial";
        CHECK(cache.insert(a));
        auto b = sample(200, 7); // same prefix bytes [0,194) then distinct tail
        b.tokens.resize(200);
        std::iota(b.tokens.begin(), b.tokens.end(), 7u);
        b.seq_len = 200;
        b.draft_length = 199;
        b.fingerprint.checkpoint_id = "m/dpas";
        CHECK(cache.insert(b));
        std::vector<uint32_t> q(520);
        std::iota(q.begin(), q.end(), 7u);
        hit(cache, a, q);
        auto hit_b = cache.lookup_longest(b.fingerprint, q);
        CHECK(hit_b && *hit_b && (*hit_b)->matched_tokens == 200 &&
              (*hit_b)->snapshot->fingerprint.checkpoint_id == "m/dpas");
    }

    // 16-entry root bucket quota is isolated per fingerprint.
    {
        PrefixCache cache;
        auto target = sample(240, 1234);
        target.fingerprint.checkpoint_id = "m/dpas";
        CHECK(cache.insert(target));
        for (uint32_t k = 0; k < 16; ++k) {
            auto s = sample(200 + k, 50000 + 1000 * k); // distinct prefixes, same sub-block root
            s.fingerprint.checkpoint_id = "m/serial";
            CHECK(cache.insert(s));
        }
        std::vector<uint32_t> q(300);
        std::iota(q.begin(), q.end(), 1234u);
        hit(cache, target, q); // still discoverable via m/dpas root bucket
    }

    // 511/512 and N-1 probes across checkpoint, draft, and block_size identities.
    {
        PrefixCache cache;
        auto s511 = with_pred(sample(511, 42));
        s511.fingerprint.block_tokens = 256;
        CHECK(cache.insert(s511));
        auto a512 = sample(512, 42);
        a512.fingerprint.block_tokens = 256;
        CHECK(cache.insert(a512));
        std::vector<uint32_t> q512(512);
        std::iota(q512.begin(), q512.end(), 42u);
        for (bool spill : {false, true}) {
            if (spill) {
                TempDir tmp;
                PrefixCache sc({0, tmp.path});
                CHECK(sc.insert(s511));
                CHECK(sc.insert(a512));
                auto fp2 = s511.fingerprint;
                fp2.checkpoint_id = "m/dpas";
                miss(sc, fp2, q512);
                miss(sc, fp2, std::span(q512).first(511));
                fp2 = s511.fingerprint;
                fp2.block_tokens = 512;
                miss(sc, fp2, q512);
                miss(sc, fp2, std::span(q512).first(511));
            } else {
                auto fp2 = s511.fingerprint;
                fp2.has_drafter = false;
                miss(cache, fp2, q512);
                miss(cache, fp2, std::span(q512).first(511));
                fp2 = s511.fingerprint;
                fp2.block_tokens = 128;
                miss(cache, fp2, q512);
            }
        }
    }
}

void prediction_validation() {
    // Edge-valid fixture: finite softcap bounds, +-0 tie, trailing NaNs.
    PrefixSnapshot edge = sample(300);
    edge.has_prediction = true;
    for (size_t i = 0; i < 60; ++i) {
        const float v = 20.0f - float(i) * (19.5f / 59.0f); // 20.0 down to 0.5
        edge.prediction_top[i] = {v, 5000 + int32_t(i)};
    }
    edge.prediction_top[60] = {0.0f, 1000};
    edge.prediction_top[61] = {-0.0f, 1001};
    edge.prediction_top[62] = {std::numeric_limits<float>::quiet_NaN(), 1002};
    edge.prediction_top[63] = {std::numeric_limits<float>::quiet_NaN(), 1003};

    {
        PrefixCache ram;
        CHECK(ram.insert(edge));
        hit(ram, edge, edge.tokens);
        CHECK(std::memcmp((*ram.lookup_longest(edge.fingerprint, edge.tokens))->snapshot->prediction_top.data(),
                          edge.prediction_top.data(), 512) == 0);
    }

    struct BadCase {
        const char *name;
        void (*mutate)(PrefixSnapshot &);
    };
    const BadCase bad[] = {
        {"negative id", [](auto &s) { s.prediction_top[3].token_id = -1; }},
        {"id == vocab_size", [](auto &s) { s.prediction_top[3].token_id = 202048; }},
        {"id > vocab_size", [](auto &s) { s.prediction_top[63].token_id = 300000; }},
        {"duplicate id", [](auto &s) { s.prediction_top[7].token_id = s.prediction_top[6].token_id; }},
        {"score > 20", [](auto &s) { s.prediction_top[0].value = 20.0001f; }},
        {"score 1000", [](auto &s) { s.prediction_top[0].value = 1000.0f; }},
        {"score < -20", [](auto &s) { s.prediction_top[0].value = -20.5f; }},
        {"+Inf score", [](auto &s) { s.prediction_top[0].value = std::numeric_limits<float>::infinity(); }},
        {"-Inf score", [](auto &s) { s.prediction_top[10].value = -std::numeric_limits<float>::infinity(); }},
        {"NaN before finite", [](auto &s) { s.prediction_top[0].value = std::numeric_limits<float>::quiet_NaN(); }},
        {"unsorted descending", [](auto &s) { std::swap(s.prediction_top[10].value, s.prediction_top[11].value); }},
        {"equal score descending id", [](auto &s) {
            s.prediction_top[20].value = s.prediction_top[19].value;
            std::swap(s.prediction_top[20].token_id, s.prediction_top[19].token_id);
            // Ensure ids strictly reversed: put larger id first.
            if (s.prediction_top[19].token_id < s.prediction_top[20].token_id)
                std::swap(s.prediction_top[19].token_id, s.prediction_top[20].token_id);
        }},
        {"+-0 descending id tie", [](auto &s) {
            s.prediction_top[60] = {0.0f, 1005};
            s.prediction_top[61] = {-0.0f, 1001};
        }},
    };
    for (const auto &c : bad) {
        auto s = edge;
        c.mutate(s);
        PrefixCache cache;
        auto r = cache.insert(s);
        CHECK(!r && r.error().code == ErrorCode::InvalidArgument);
        CHECK(cache.stats().ram_entries == 0);
    }
    // Inverted +-0 pair with +0 first is also rejected because ids tie-break ascending.
    {
        auto s = edge;
        s.prediction_top[60] = {-0.0f, 1002}; // collides with NaN id 1002 -> also duplicate
        s.prediction_top[61] = {0.0f, 1001};
        PrefixCache cache;
        CHECK(!cache.insert(s));
        s.prediction_top[62] = {std::numeric_limits<float>::quiet_NaN(), 1009};
        CHECK(!cache.insert(s)); // keys equal for +-0, ids 1002 > 1001
    }

    // Valid-digest malformed CEPC v2 prediction files must be rejected on load.
    const size_t pred_bytes = 512;
    const size_t header_words_bytes = 174 * 4;
    const size_t digest_off = header_words_bytes + 32;
    auto read_file = [](const fs::path &path) {
        std::vector<uint8_t> raw(fs::file_size(path));
        std::ifstream in(path, std::ios::binary);
        in.read(reinterpret_cast<char *>(raw.data()), std::streamsize(raw.size()));
        CHECK(in);
        return raw;
    };
    auto write_with_valid_digest = [&](const fs::path &path, std::vector<uint8_t> raw) {
        CHECK(raw.size() > digest_off + 32 + pred_bytes);
        Blake3Hasher h;
        h.update(std::span(raw).first(digest_off));
        h.update(std::span(raw).subspan(digest_off + 32));
        const auto d = h.finalize();
        std::memcpy(raw.data() + digest_off, d.data(), 32);
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char *>(raw.data()), std::streamsize(raw.size()));
        CHECK(out);
    };
    auto set_f32 = [](std::vector<uint8_t> &raw, size_t off, float v) {
        std::memcpy(raw.data() + off, &v, sizeof(float));
    };
    auto set_i32 = [](std::vector<uint8_t> &raw, size_t off, int32_t v) {
        std::memcpy(raw.data() + off, &v, sizeof(int32_t));
    };

    for (int defect = 0; defect < 7; ++defect) {
        TempDir tmp;
        const fs::path dir = tmp.path;
        {
            PrefixCache writer({0, dir});
            CHECK(writer.insert(edge));
            CHECK(writer.stats().spill_entries == 1 && writer.stats().ram_entries == 0);
        }
        const auto path = fs::directory_iterator(dir)->path();
        auto raw = read_file(path);
        const size_t poff = raw.size() - pred_bytes;
        switch (defect) {
        case 0: set_f32(raw, poff + 0 * 8, 1000.0f); break;             // score 1000
        case 1: set_i32(raw, poff + 5 * 8 + 4, 300000); break;          // id 300000
        case 2: std::memcpy(raw.data() + poff + 8 * 8 + 4, raw.data() + poff + 4, 4); break; // dup id
        case 3: {                                                       // unsorted scores
            uint8_t tmpb[4];
            std::memcpy(tmpb, raw.data() + poff, 4);
            std::memcpy(raw.data() + poff, raw.data() + poff + 8, 4);
            std::memcpy(raw.data() + poff + 8, tmpb, 4);
            break;
        }
        case 4: set_f32(raw, poff + 0 * 8, std::numeric_limits<float>::quiet_NaN()); break; // NaN first
        case 5: {                                                       // +-0 wrong tie
            set_f32(raw, poff + 60 * 8, 0.0f);
            set_i32(raw, poff + 60 * 8 + 4, 1007);
            set_f32(raw, poff + 61 * 8, -0.0f);
            set_i32(raw, poff + 61 * 8 + 4, 1001);
            break;
        }
        case 6: {                                                       // flag has_prediction on zero pred
            // Replace directory with an unflagged prediction snapshot.
        }
        }
        if (defect == 6) {
            fs::remove(path);
            auto zero_pred = sample(300);
            PrefixCache writer({0, dir});
            CHECK(writer.insert(zero_pred));
            const auto p2 = fs::directory_iterator(dir)->path();
            auto r2 = read_file(p2);
            set_i32(r2, 28, 1); // header word 7 = has_prediction = 1
            write_with_valid_digest(p2, r2);
        } else {
            write_with_valid_digest(path, raw);
        }

        PrefixCache fresh({0, dir});
        miss(fresh, edge.fingerprint, edge.tokens);
        CHECK(fresh.stats().corrupt_rejects == 1);
        CHECK(fresh.stats().spill_entries == 0 && fresh.stats().spill_hits == 0);
        CHECK(fs::is_empty(dir));
    }

    // Positive control: recomputed digest with unmodified valid prediction loads.
    {
        TempDir tmp;
        {
            PrefixCache writer({0, tmp.path});
            CHECK(writer.insert(edge));
        }
        const auto path = fs::directory_iterator(tmp.path)->path();
        write_with_valid_digest(path, read_file(path));
        PrefixCache fresh({0, tmp.path});
        hit(fresh, edge, edge.tokens, true);
        CHECK(fresh.stats().corrupt_rejects == 0);
    }

    // Cross-mode prediction sharing at cache level: Top64 producer snapshot is
    // stored with 64 valid entries; an Argmax consumer uses top[0] only and an
    // Argmax producer stores has_prediction=false (no bogus distribution).
    {
        TempDir tmp;
        PrefixCache shared({0, tmp.path}); // disk-only CEPC tier shared across modes
        auto top64_snap = with_pred(sample(300));
        CHECK(shared.insert(top64_snap));
        CHECK(shared.spill_all());
        shared.clear(false); // drop RAM; force CEPC reload as a fresh consumer would
        auto r = shared.lookup_longest(top64_snap.fingerprint, top64_snap.tokens);
        CHECK(r && *r && (*r)->snapshot->has_prediction);
        TopToken argmax_only[64]{};
        argmax_only[0] = (*r)->snapshot->prediction_top[0];
        CHECK(argmax_only[0].token_id == top64_snap.prediction_top[0].token_id);
        for (size_t i = 1; i < 64; ++i)
            CHECK(argmax_only[i].value == 0.0f && argmax_only[i].token_id == 0);
        // A predictionless (Argmax-produced) N snapshot roundtrips with has_prediction=false.
        auto argmax_snap = sample(512); // aligned N
        argmax_snap.has_prediction = false;
        argmax_snap.last_predicted_token = int32_t(top64_snap.prediction_top[0].token_id);
        CHECK(shared.insert(argmax_snap));
        CHECK(shared.spill_all());
        shared.clear(false);
        auto r2 = shared.lookup_longest(argmax_snap.fingerprint, argmax_snap.tokens);
        CHECK(r2 && *r2 && !(*r2)->snapshot->has_prediction);
        // Its stored prediction block is unflagged and never exposed as a prediction.
    }
}

void concurrent_budget_invariant() {
    TempDir tmp;
    const auto dir = tmp.path / "spill";
    auto make_big = [](uint32_t seed) {
        auto s = sample(512, seed);
        for (size_t i = 0; i < s.kv_layers.size(); ++i) s.kv_layers[i].resize(32000 + i);
        return s;
    };
    const auto x0 = make_big(10), y0 = make_big(100000), z0 = make_big(200000);
    const uint64_t one_slot = x0.payload_bytes();
    CHECK(y0.payload_bytes() == one_slot && z0.payload_bytes() == one_slot);
    CHECK(one_slot > 1500000); // multi-MB payload like Astra's 2 MB slot

    PrefixCache cache({one_slot, dir});
    CHECK(cache.insert(x0));
    // Astra P1.3 scenario: concurrent insert(Y) + insert(Z) into a full 1-slot
    // cache (with spill writes overlapping), checked BEFORE any drain.
    for (unsigned round = 0; round < 40; ++round) {
        CHECK(cache.insert(x0));
        auto y = y0, z = z0;
        std::iota(y.tokens.begin(), y.tokens.end(), 100000u + round * 10u);
        std::iota(z.tokens.begin(), z.tokens.end(), 200000u + round * 10u);
        std::atomic<bool> go{false};
        std::atomic<bool> failed{false};
        std::jthread t1([&] {
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
            if (!cache.insert(y)) failed.store(true);
        });
        std::jthread t2([&] {
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
            if (!cache.insert(z)) failed.store(true);
        });
        go.store(true, std::memory_order_release);
        t1.join();
        t2.join();
        CHECK(!failed.load());
        // BEFORE draining/spill_all:
        const auto st = cache.stats();
        CHECK(st.ram_bytes <= one_slot);
        CHECK(st.ram_bytes == one_slot);
    }

    // Same-key replacements and oversized failures also preserve the budget.
    PrefixCache no_spill({one_slot, {}});
    CHECK(no_spill.insert(x0));
    std::vector<std::jthread> pool;
    std::atomic<bool> stop{false};
    pool.emplace_back([&] {
        while (!stop.load(std::memory_order_acquire)) {
            auto r = no_spill.lookup_longest(x0.fingerprint, x0.tokens);
            CHECK(r);
        }
    });
    for (unsigned i = 0; i < 4; ++i) {
        pool.emplace_back([&, i] {
            for (unsigned j = 0; j < 60; ++j) {
                auto s = (i & 1) ? x0 : make_big(300000 + j);
                CHECK(no_spill.insert(s));
                auto st = no_spill.stats();
                CHECK(st.ram_bytes <= one_slot);
            }
        });
    }
    stop.store(true, std::memory_order_release);
    for (auto &t : pool) t.join();
    CHECK(no_spill.stats().ram_bytes == one_slot);
    auto too_big = make_big(999999);
    too_big.tokens.resize(2048);
    too_big.seq_len = 2048;
    // Buffer sizes still legal; inflate kv_layers to exceed one_slot so it is oversized.
    too_big.kv_layers[0].resize(600000);
    CHECK(!no_spill.insert(too_big) || no_spill.stats().ram_bytes <= one_slot);
    CHECK(no_spill.stats().ram_bytes <= one_slot);
}

void concurrent_spill_clear() {
    TempDir tmp;
    const auto dir = tmp.path / "spill";
    const auto proto = sample(512);
    PrefixCache cache({8 * proto.payload_bytes(), dir});
    for (unsigned round = 0; round < 40; ++round) {
        for (unsigned k = 0; k < 4; ++k)
            CHECK(cache.insert(sample(512 + k * 7, round * 1000 + k * 17 + 1)));
        std::atomic<bool> go{false};
        std::atomic<bool> done{false};
        std::atomic<bool> failed{false};
        std::jthread reader([&] {
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
            while (!done.load(std::memory_order_acquire)) {
                auto r = cache.lookup_longest(proto.fingerprint, proto.tokens);
                if (!r) failed.store(true);
                if (*r && (*r)->snapshot->seq_len != (*r)->matched_tokens)
                    failed.store(true);
            }
        });
        std::jthread spiller([&] {
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
            if (!cache.spill_all()) failed.store(true);
        });
        std::jthread clearer([&] {
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
            cache.clear(true);
        });
        go.store(true, std::memory_order_release);
        spiller.join();
        clearer.join();
        done.store(true, std::memory_order_release);
        reader.join();
        CHECK(!failed.load());
        const auto st = cache.stats();
        CHECK(st.ram_entries == 0 && st.ram_bytes == 0);
        CHECK(st.spill_entries == 0 && st.spill_bytes == 0);
        CHECK(st.removal_failures == 0);
        CHECK(fs::exists(dir) && fs::is_empty(dir));
    }

    // Mixed lifecycle stress then reopen-and-reconcile files vs stats.
    {
        PrefixCache mixed({2 * proto.payload_bytes(), dir});
        std::vector<std::jthread> ts;
        std::atomic<bool> stop{false};
        for (unsigned t = 0; t < 3; ++t) {
            ts.emplace_back([&, t] {
                unsigned k = 0;
                while (!stop.load(std::memory_order_acquire)) {
                    auto s = sample(512 + (k % 5) * 64, 700000 + t * 100000 + k * 3);
                    if (!mixed.insert(s)) throw std::runtime_error("mixed insert failed");
                    (void)mixed.lookup_longest(s.fingerprint, s.tokens);
                    if (k % 17 == 0) (void)mixed.spill_all();
                    if (k % 53 == 0) mixed.clear(false);
                    ++k;
                }
            });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(120));
        stop.store(true, std::memory_order_release);
        for (auto &t : ts) t.join();
        CHECK(mixed.spill_all());
        CHECK(mixed.stats().removal_failures == 0);
    }
    PrefixCache reopened({1ULL << 30, dir});
    uint64_t files = 0, bytes = 0;
    for (const auto &entry : fs::directory_iterator(dir)) {
        if (entry.path().extension() == ".cepc") {
            ++files;
            bytes += fs::file_size(entry.path());
        }
    }
    CHECK(reopened.stats().spill_entries == files);
    CHECK(reopened.stats().spill_bytes == bytes);
}

void concurrent_spill() {
    TempDir tmp;
    const auto probe = sample(512);
    // One payload of RAM forces victim spills (unlocked file writes) while
    // other threads insert and load.
    PrefixCache cache({probe.payload_bytes(), tmp.path / "cache"});
    auto worker = [&](unsigned i) {
        auto s = sample(512, i * 7 + 1);
        for (int j = 0; j < 12; ++j) {
            CHECK(cache.insert(s));
            auto r = cache.lookup_longest(s.fingerprint, s.tokens);
            CHECK(r && r->has_value() && *(*r)->snapshot == s);
        }
    };
    std::vector<std::jthread> threads;
    for (unsigned i = 0; i < 4; ++i) threads.emplace_back(worker, i);
    threads.clear();
    CHECK(cache.spill_all());
    CHECK(!cache.stats().ram_entries && cache.stats().spill_entries >= 1);
    for (unsigned i = 0; i < 4; ++i) {
        auto s = sample(512, i * 7 + 1);
        auto r = cache.lookup_longest(s.fingerprint, s.tokens);
        CHECK(r && r->has_value() && (*r)->matched_tokens == s.seq_len);
        CHECK(*(*r)->snapshot == s);
    }
}

void secondary_eviction_ghosts() {
    // Astra P1 reproduction: 5,000+ distinct unaligned prefixes cycled through a
    // tiny 1,280 B RAM budget (exactly one entry) with NO spill dir. Without
    // secondary cleanup on RAM-only eviction, the 16-slot parent bucket fills
    // with the first 16 evicted ghosts (equal seq_len inserts land behind them
    // and are immediately popped themselves) and displaces the live 290 prefix.
    constexpr uint32_t n = 290;
    static_assert(n * 4 + 120 == 1280);
    auto tiny = [](uint32_t tail_seed) {
        PrefixSnapshot s;
        s.fingerprint = {"glimmer-ghost", QuantFormat::FRAC_Q4_256, KvFormat::Q4_g64,
                         false, "", 256};
        s.seq_len = n;
        s.tokens.resize(n);
        std::iota(s.tokens.begin(), s.tokens.begin() + 256, 0u); // shared aligned parent block
        for (uint32_t i = 256; i < n; ++i)
            s.tokens[i] = 1000 + tail_seed * 64 + (i - 256);
        s.kv_layers[0].assign(120, uint8_t(tail_seed)); // 1160 + 120 = 1280 B payload
        return s;
    };
    PrefixCache cache({1280, {}});
    for (uint32_t k = 0; k < 5000; ++k) {
        auto s = tiny(k);
        CHECK(s.payload_bytes() == 1280);
        CHECK(cache.insert(s));
    }
    CHECK(cache.stats().ram_entries == 1 && cache.stats().ram_bytes == 1280);
    CHECK(cache.stats().evictions == 4999);

    auto live = tiny(900000);
    CHECK(cache.insert(live));
    CHECK(cache.stats().evictions == 5000 && cache.stats().ram_entries == 1);

    // 410-token query sharing [0,290) with live: unaligned 290 is discoverable
    // inside block [0,256) only through the secondary bucket.
    std::vector<uint32_t> q(410);
    std::iota(q.begin(), q.end(), 0u);
    for (uint32_t i = 256; i < n; ++i) q[i] = live.tokens[i];
    hit(cache, live, q); // hits live at exactly 290 tokens from RAM

    // Evicted prefixes left both tiers and must never resurface via secondary.
    for (uint32_t k : {0u, 1u, 15u, 16u, 2500u, 4999u}) {
        auto qk = q;
        const auto dead = tiny(k);
        for (uint32_t i = 256; i < n; ++i) qk[i] = dead.tokens[i];
        miss(cache, live.fingerprint, qk);
    }
    CHECK(cache.stats().ram_entries == 1 && cache.stats().ram_bytes == 1280);

    // Same ghost-churn check for the sub-block (<256) fingerprint root bucket,
    // with varying seq_lens and distinct token prefixes.
    {
        auto sub = [](uint32_t seed, uint32_t len, uint32_t base_tok) {
            PrefixSnapshot s;
            s.fingerprint = {"glimmer-root-ghost", QuantFormat::FRAC_Q4_256, KvFormat::Q4_g64,
                             false, "", 256};
            s.seq_len = len;
            s.tokens.resize(len);
            std::iota(s.tokens.begin(), s.tokens.end(), base_tok);
            s.kv_layers[0].assign(336 - len * 4, uint8_t(seed));
            return s;
        };
        PrefixCache root_cache({336, {}});
        for (uint32_t k = 0; k < 5000; ++k) {
            auto s = sub(k, 32 + (k % 32), 100000 + k * 64);
            CHECK(s.payload_bytes() == 336);
            CHECK(root_cache.insert(s));
        }
        auto live_sub = sub(777777, 60, 555000);
        CHECK(root_cache.insert(live_sub));
        std::vector<uint32_t> rq(120);
        std::iota(rq.begin(), rq.end(), 555000u);
        hit(root_cache, live_sub, rq);
        CHECK(root_cache.stats().ram_entries == 1 && root_cache.stats().ram_bytes == 336);
    }
}

std::string spill_filename_of(const PrefixSnapshot &s) {
    TempDir probe_dir;
    PrefixCache probe({0, probe_dir.path});
    CHECK(probe.insert(s));
    std::string name;
    for (const auto &e : fs::directory_iterator(probe_dir.path)) {
        if (e.path().extension() == ".cepc") name = e.path().filename().string();
    }
    CHECK(name.size() == 69 && name.ends_with(".cepc"));
    return name;
}

void check_only_blocking_dir(const fs::path &dir, const fs::path &blocked) {
    uint64_t count = 0;
    for (const auto &e : fs::directory_iterator(dir)) {
        ++count;
        CHECK(e.path() == blocked);
        CHECK(fs::is_directory(e.path()));
    }
    CHECK(count == 1);
}

void victim_spill_rename_rollback() {
    auto a = sample(512), b = sample(512, 1);
    const std::string fa = spill_filename_of(a), fb = spill_filename_of(b);
    CHECK(fa != fb);

    // Single victim: directory placed at victim's .cepc target forces EISDIR on rename.
    {
        TempDir tmp;
        const fs::path dir = tmp.path / "spill";
        PrefixCache cache({a.payload_bytes(), dir});
        CHECK(cache.insert(a));
        const fs::path blocked = dir / fa;
        CHECK(fs::create_directories(blocked));

        auto r = cache.insert(b);
        CHECK(!r && r.error().code == ErrorCode::IoError);
        CHECK(cache.stats().ram_entries == 1 && cache.stats().ram_bytes == a.payload_bytes() &&
              cache.stats().evictions == 0 && cache.stats().spill_entries == 0 &&
              cache.stats().spill_bytes == 0);
        check_only_blocking_dir(dir, blocked);
        hit(cache, a, a.tokens); // victim still present and readable in RAM
        miss(cache, b.fingerprint, b.tokens);

        // Once the obstruction is gone, admission succeeds and spills cleanly.
        CHECK(fs::remove(blocked));
        CHECK(cache.insert(b));
        CHECK(cache.stats().evictions == 1 && cache.stats().spill_entries == 1);
        auto ra = cache.lookup_longest(a.fingerprint, a.tokens);
        CHECK(ra && *ra && *(*ra)->snapshot == a);
    }

    // Multi-victim rollback: victim[0] renames into place successfully, victim[1]
    // rename fails on a blocking directory. Both victims must stay intact in RAM
    // and victim[0]'s already-renamed file plus all temps must be cleaned up.
    {
        TempDir tmp;
        const fs::path dir = tmp.path / "spill";
        PrefixCache cache({2 * a.payload_bytes(), dir});
        CHECK(cache.insert(a)); // LRU
        CHECK(cache.insert(b)); // MRU (do not lookup before failed insert: preserves LRU order)
        CHECK(cache.stats().ram_entries == 2 && cache.stats().evictions == 0);
        const fs::path blocked = dir / fb;
        CHECK(fs::create_directories(blocked));

        auto big = sample(512, 99);
        big.kv_layers[0].resize(a.kv_layers[0].size() + 4000); // forces 2 victims in one admit
        auto r = cache.insert(big);
        CHECK(!r && r.error().code == ErrorCode::IoError);
        CHECK(cache.stats().ram_entries == 2 && cache.stats().ram_bytes == 2 * a.payload_bytes() &&
              cache.stats().evictions == 0 && cache.stats().spill_entries == 0 &&
              cache.stats().spill_bytes == 0);
        check_only_blocking_dir(dir, blocked);
        hit(cache, a, a.tokens);
        hit(cache, b, b.tokens);

        // Recovery: clearing the obstruction lets both victims spill durably.
        CHECK(fs::remove(blocked));
        CHECK(cache.insert(big));
        CHECK(cache.stats().evictions == 2);
        for (const auto *expected : {&a, &b, &big}) {
            auto h = cache.lookup_longest(expected->fingerprint, expected->tokens);
            CHECK(h && *h && (*h)->matched_tokens == expected->seq_len &&
                  *(*h)->snapshot == *expected);
        }
    }
}

void boundary_preserves_prediction() {
    const auto full = with_pred(sample(256, 0), 1.5f); // has_prediction == true
    const auto boundary = sample(256, 0);              // identical tokens/fp, !has_prediction
    CHECK(full.has_prediction && !boundary.has_prediction);
    CHECK(full.tokens == boundary.tokens && full.fingerprint == boundary.fingerprint);

    // RAM tier: predictionless boundary keeps complete entry and promotes MRU.
    {
        PrefixCache cache;
        CHECK(cache.insert(full));
        CHECK(cache.insert(boundary));
        hit_exact_pred(cache, full, 256, false);

        // Newer complete prediction still replaces older prediction normally.
        auto newer = with_pred(sample(256, 0), 3.0f);
        CHECK(cache.insert(newer));
        hit_exact_pred(cache, newer, 256, false);
        // Predictionless update of a predictionless entry still updates normally
        // when the existing entry does NOT carry a prediction.
        {
            PrefixCache plain_cache;
            auto b1 = boundary;
            b1.last_predicted_token = 111;
            CHECK(plain_cache.insert(b1));
            auto b2 = boundary;
            b2.last_predicted_token = 424242;
            CHECK(plain_cache.insert(b2));
            hit(plain_cache, b2, b2.tokens);
        }

        // MRU promotion proof: full is initially LRU after `other` is inserted;
        // boundary insert promotes full to MRU so the next insert evicts `other`.
        const uint64_t slot = full.payload_bytes();
        PrefixCache lru_cache({2 * slot, {}});
        auto other = sample(256, 777);
        CHECK(lru_cache.insert(full));
        CHECK(lru_cache.insert(other));   // lru: [other, full]
        CHECK(lru_cache.insert(boundary)); // promotes full -> lru: [full, other]
        CHECK(lru_cache.stats().ram_entries == 2 &&
              lru_cache.stats().ram_bytes == full.payload_bytes() + other.payload_bytes());
        CHECK(lru_cache.insert(sample(256, 888))); // evicts LRU `other`
        CHECK(lru_cache.stats().evictions == 1);
        hit_exact_pred(lru_cache, full, 256, false);
        miss(lru_cache, other.fingerprint, other.tokens);
    }

    // Disk-spill tiers: both pure disk (RAM budget 0) and spill_all-demoted entries.
    {
        TempDir tmp;
        const fs::path dir0 = tmp.path / "disk-only";
        {
            PrefixCache disk({0, dir0});
            CHECK(disk.insert(full)); // straight to disk with has_prediction == true
            CHECK(disk.stats().ram_entries == 0 && disk.stats().spill_entries == 1);
            CHECK(disk.insert(boundary)); // 300-token request's 256 boundary
            hit_exact_pred(disk, full, 256, true);
            CHECK(disk.stats().spill_entries == 1 && disk.stats().ram_entries == 0);
        }
        {
            PrefixCache reopened({0, dir0});
            hit_exact_pred(reopened, full, 256, true); // CEPC on disk still has exact prediction
        }

        const fs::path dir1 = tmp.path / "ram-demoted";
        PrefixCache c({full.payload_bytes(), dir1});
        CHECK(c.insert(full));
        CHECK(c.spill_all());
        CHECK(c.stats().ram_entries == 0 && c.stats().spill_entries == 1);
        // Transient disk read error must NOT let a predictionless boundary destroy a complete entry.
        if (::geteuid() != 0) {
            fs::path spilled_file;
            for (const auto &entry : fs::directory_iterator(dir1))
                if (entry.path().extension() == ".cepc") spilled_file = entry.path();
            CHECK(!spilled_file.empty());
            fs::permissions(spilled_file, fs::perms::none, fs::perm_options::replace);
            auto blocked = c.insert(boundary);
            fs::permissions(spilled_file, fs::perms::owner_read | fs::perms::owner_write,
                            fs::perm_options::replace);
            CHECK(!blocked && blocked.error().code == ErrorCode::IoError);
            CHECK(c.stats().ram_entries == 0 && c.stats().spill_entries == 1);
            // Re-verify the complete prediction is still intact after read access returns.
            hit_exact_pred(c, full, 256, true);
            CHECK(c.spill_all());
        }
        CHECK(c.insert(boundary)); // disk prediction merged into promoted RAM snapshot
        hit_exact_pred(c, full, 256, false);
        CHECK(c.stats().ram_entries == 1 && c.stats().spill_entries == 0);
        // Subsequent spill writes the preserved prediction back to CEPC on disk.
        CHECK(c.spill_all());
        c.clear(false);
        hit_exact_pred(c, full, 256, true);

        // Negative control: a predictionless entry on disk is not flagged as having one.
        PrefixCache plain_disk({0, tmp.path / "plain-disk"});
        auto plain = sample(256, 42);
        auto plain_next = plain;
        plain_next.last_predicted_token = 777;
        CHECK(plain_disk.insert(plain));
        CHECK(plain_disk.insert(plain_next));
        hit(plain_disk, plain_next, plain.tokens, true);
        CHECK(!(*plain_disk.lookup_longest(plain.fingerprint, plain.tokens))->snapshot->has_prediction);
    }
}

void concurrent() {
    PrefixCache cache;
    auto worker = [&](unsigned i) {
        auto s = sample(256, i);
        for (int j = 0; j < 20; ++j) {
            CHECK(cache.insert(s));
            hit(cache, s, s.tokens);
        }
    };
    std::vector<std::jthread> threads;
    for (unsigned i = 0; i < 4; ++i) threads.emplace_back(worker, i);
    threads.clear();
    CHECK(cache.stats().ram_hits == 80 && cache.stats().ram_entries == 4);
}

uint32_t ref_draft_skip(uint32_t start, uint32_t len, uint32_t earliest) {
    constexpr uint32_t ring = 2080, block = 16;
    if (earliest <= ring) return 0;
    const uint32_t dead_end = earliest - ring;
    if (dead_end <= start) return 0;
    const uint32_t cand = std::min(len, dead_end - start);
    return cand - cand % block;
}

void unified_prefix_planning_and_views() {
    using serve::PrefixCheckpointSave;
    using serve::PrefixWritePolicy;

    // 1) Non-owning KvSnapshotView and draft span views alias payload bytes.
    KvSnapshot owned;
    owned.global_format = KvFormat::Q4_g64;
    owned.seq_len = 123;
    for (size_t i = 0; i < owned.layers.size(); ++i) {
        owned.layers[i].assign(256 + i, uint8_t(i));
        owned.lengths[i] = 123;
        owned.oldest[i] = uint32_t(i);
    }
    KvSnapshotView view{owned.global_format, owned.seq_len, {}, owned.lengths, owned.oldest};
    for (size_t i = 0; i < view.layers.size(); ++i)
        view.layers[i] = owned.layers[i];
    CHECK(view.layers.size() == 52 && view.seq_len == owned.seq_len);
    for (size_t i = 0; i < view.layers.size(); ++i) {
        CHECK(view.layers[i].data() == owned.layers[i].data());
        CHECK(view.layers[i].size() == owned.layers[i].size());
        CHECK(view.lengths[i] == owned.lengths[i] && view.oldest[i] == owned.oldest[i]);
    }
    std::array<std::vector<uint8_t>, 5> dk, dv;
    for (auto &b : dk) b.assign(4096, 7);
    for (auto &b : dv) b.assign(4096, 9);
    std::span<const std::vector<uint8_t>, 5> dk_span(dk), dv_span(dv);
    for (size_t i = 0; i < 5; ++i) {
        CHECK(&dk_span[i] == &dk[i] && dk_span[i].data() == dk[i].data());
        CHECK(&dv_span[i] == &dv[i] && dv_span[i].data() == dv[i].data());
    }

    // 2) Exhaustively compare unified plan_prefix_chunk loop against the legacy
    //    GlimmerRunner::cached_prefill phase schedule (chunk endpoints,
    //    draft_earliest, draft dead-row skip, final/predict flag, checkpoints).
    struct Step {
        uint32_t end, earliest, skip;
        bool final;
        PrefixCheckpointSave save;
        bool operator==(const Step &) const = default;
    };
    const PrefixWritePolicy policies[] = {PrefixWritePolicy::ReadOnly,
                                          PrefixWritePolicy::BoundaryOnly,
                                          PrefixWritePolicy::RepeatAndBoundary};
    uint64_t cases_checked = 0;
    for (uint32_t n : {1u, 2u, 3u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 95u, 96u, 97u,
                       255u, 256u, 257u, 300u, 511u, 512u, 513u, 2048u, 2079u, 2080u, 2081u, 2336u}) {
        for (uint32_t block : {1u, 16u, 64u, 128u, 256u, 512u}) {
            const uint32_t last = n - 1, ab = last - last % block;
            for (uint32_t chunk : {1u, 7u, 32u, 64u, 512u, 1024u}) {
                for (uint32_t start : {0u, 1u, ab > 0 ? ab - 1 : 0u, ab, std::min(n, ab + 1),
                                       last > 0 ? last - 1 : 0u, last, n - 1, n}) {
                    if (start > n) continue;
                    for (bool full : {false, true}) {
                        for (auto policy : policies) {
                            struct Phase { uint32_t end, earliest; PrefixCheckpointSave save; };
                            std::vector<Phase> phases;
                            uint32_t pos = start;
                            if (policy != PrefixWritePolicy::ReadOnly) {
                                if (ab > pos) {
                                    phases.push_back({ab, ab, PrefixCheckpointSave::Boundary});
                                    pos = ab;
                                }
                                if (policy == PrefixWritePolicy::RepeatAndBoundary && full && last > pos) {
                                    phases.push_back({last, last, PrefixCheckpointSave::Last});
                                    pos = last;
                                }
                            }
                            phases.push_back({n, n, policy == PrefixWritePolicy::RepeatAndBoundary
                                                         ? PrefixCheckpointSave::FullEndpoint
                                                         : PrefixCheckpointSave::None});
                            std::vector<Step> expected, actual;
                            pos = start;
                            for (const auto &ph : phases)
                                while (pos < ph.end) {
                                    const uint32_t len = std::min(chunk, ph.end - pos);
                                    const uint32_t end = pos + len;
                                    expected.push_back({end, ph.earliest,
                                                        ref_draft_skip(pos, len, ph.earliest), end == n,
                                                        end == ph.end ? ph.save
                                                                      : PrefixCheckpointSave::None});
                                    pos = end;
                                }
                            uint32_t cur = start;
                            while (cur < n) {
                                const auto plan = serve::plan_prefix_chunk(cur, n, block, chunk, policy, full);
                                const uint32_t len = plan.end - cur;
                                CHECK(plan.end > cur && plan.end <= n);
                                actual.push_back({plan.end, plan.draft_earliest,
                                                  ref_draft_skip(cur, len, plan.draft_earliest),
                                                  plan.end == n, plan.save});
                                cur = plan.end;
                            }
                            CHECK(actual == expected);
                            for (const auto &s : actual)
                                CHECK((s.save == PrefixCheckpointSave::FullEndpoint) ==
                                      (policy == PrefixWritePolicy::RepeatAndBoundary && s.final));
                            ++cases_checked;
                        }
                    }
                }
            }
        }
    }
    CHECK(cases_checked > 50000);

    // 3) Legacy bool cache_stops overload and engine_adapter behavior unchanged.
    for (uint32_t n = 1; n <= 600; n += 13) {
        for (uint32_t block : {64u, 256u}) {
            for (bool cache_stops : {false, true}) {
                for (bool needs : {false, true}) {
                    for (uint32_t pos = 0; pos < n; pos += 37) {
                        const auto a = serve::plan_prefix_chunk(pos, n, block, 128, cache_stops, needs);
                        const auto b = serve::plan_prefix_chunk(
                            pos, n, block, 128,
                            cache_stops ? PrefixWritePolicy::RepeatAndBoundary
                                        : PrefixWritePolicy::ReadOnly,
                            needs);
                        CHECK(a.end == b.end && a.draft_earliest == b.draft_earliest);
                        CHECK((!cache_stops && a.end == n) || a.save == b.save);
                        const bool legacy_inter_save = cache_stops && a.save != PrefixCheckpointSave::None &&
                                                       b.end != n;
                        const bool new_inter_save = b.save != PrefixCheckpointSave::None && b.end != n;
                        CHECK(legacy_inter_save == new_inter_save);
                        const bool legacy_final_save = cache_stops && b.end == n;
                        const bool new_final_save =
                            b.save == PrefixCheckpointSave::FullEndpoint && b.end == n;
                        CHECK(legacy_final_save == new_final_save);
                    }
                }
            }
        }
    }
    for (uint32_t n = 1; n <= 600; n += 7) {
        for (bool full : {false, true}) {
            const uint32_t probe = serve::prefix_probe_length(n, full);
            CHECK(probe == (full ? n - 1 : n) && (probe > 0 || (full && n == 1)));
            CHECK(!serve::prefix_retry_previous(n, true, n - 1, false));
            CHECK(serve::prefix_retry_previous(n, false, n, false));
            CHECK(!serve::prefix_retry_previous(n, false, n, true));
            CHECK(!serve::prefix_retry_previous(n, false, n - 1, false));
        }
    }
}
} // namespace

int main() try {
    hashes();
    std::cout << "PASS 37 BLAKE3-256 vectors, 296 streaming splits, LE integers and reset\n";
    matching();
    isolation();
    lru();
    spill();
    disk_budget();
    corruption();
    spill_failure();
    shared_lease();
    endpoint_and_unaligned();
    cross_fingerprint_subblock();
    prediction_validation();
    secondary_eviction_ghosts();
    victim_spill_rename_rollback();
    boundary_preserves_prediction();
    concurrent_budget_invariant();
    concurrent_spill_clear();
    concurrent_spill();
    concurrent();
    unified_prefix_planning_and_views();
    std::cout << "PASS unified prefix policy planner + zero-copy snapshot views\n";
    std::cout << "PASS cache suites: fingerprint isolation, top-64 validation (13 insert + 7 CEPC controls), "
                 "concurrency budget/clear/spill invariants, leases and lifecycle reconcile\n";
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
