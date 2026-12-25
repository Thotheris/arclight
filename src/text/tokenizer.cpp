#include "text/tokenizer.hpp"
#include "text/unicode_tables.hpp"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <list>
#include <mutex>
#include <stdexcept>
#include <tuple>

namespace ce::text {
namespace {
using View = std::string_view;

void require(bool condition, const char *message) {
    if (!condition) throw std::invalid_argument(message);
}

struct Scalar {
    char32_t cp;
    size_t width;
    bool incomplete = false;
};

// Consume the maximal valid prefix of an ill-formed sequence, as in from_utf8_lossy.
Scalar scalar(View s) {
    unsigned char b = s.front();
    if (b < 128) return {b, 1};
    if (b < 0xc2 || b > 0xf4) return {0x110000, 1};
    size_t n = b < 0xe0 ? 2 : b < 0xf0 ? 3 : 4;
    char32_t cp = b & (127 >> n);
    for (size_t j = 1; j < n; ++j) {
        if (j == s.size()) return {0x110000, j, true};
        unsigned char c = s[j];
        if (c < 128 || c > 191 ||
            (j == 1 && ((b == 0xe0 && c < 0xa0) || (b == 0xed && c >= 0xa0) || (b == 0xf0 && c < 0x90) ||
                        (b == 0xf4 && c >= 0x90))))
            return {0x110000, j};
        cp = (cp << 6) | (c & 63);
    }
    return {cp, n};
}

std::string consume_utf8(std::string &pending, bool final) {
    std::string out;
    View rest = pending;
    while (!rest.empty()) {
        auto x = scalar(rest);
        if (x.incomplete && !final) break;
        if (x.cp > 0x10ffff)
            out += "\xef\xbf\xbd";
        else
            out.append(rest.substr(0, x.width));
        rest.remove_prefix(x.width);
    }
    pending.erase(0, pending.size() - rest.size());
    return out;
}

void append_utf8(std::string &out, char32_t cp) {
    if (cp < 128) {
        out += char(cp);
        return;
    }
    if (cp < 2048)
        out += char(0xc0 | (cp >> 6));
    else {
        if (cp < 65536)
            out += char(0xe0 | (cp >> 12));
        else {
            out += char(0xf0 | (cp >> 18));
            out += char(0x80 | ((cp >> 12) & 63));
        }
        out += char(0x80 | ((cp >> 6) & 63));
    }
    out += char(0x80 | (cp & 63));
}

// Small cursor for the tokenizer.json subset. Keep large arrays as slices,
// so object key order is immaterial and no JSON DOM survives loading.
class Json {
    View s_;
    void space() { s_.remove_prefix(std::min(s_.size(), s_.find_first_not_of(" \r\n\t"))); }
    char32_t hex() {
        uint32_t n = 0;
        require(s_.size() >= 4, "short Unicode escape");
        auto r = std::from_chars(s_.data(), s_.data() + 4, n, 16);
        require(r.ec == std::errc{} && r.ptr == s_.data() + 4, "bad Unicode escape");
        s_.remove_prefix(4);
        return n;
    }
    void skip(unsigned depth) {
        require(depth < 64, "JSON nesting limit");
        if (s_.starts_with('"')) {
            string();
            return;
        }
        if (s_.starts_with('{')) {
            object([&](auto) { skip(depth + 1); });
            return;
        }
        if (s_.starts_with('[')) {
            array([&] { skip(depth + 1); });
            return;
        }
        for (View literal : {"true", "false", "null"}) {
            if (s_.starts_with(literal)) {
                s_.remove_prefix(literal.size());
                return;
            }
        }
        id();
    }

  public:
    explicit Json(View s) : s_(s) { space(); }
    bool take(char c) {
        space();
        if (!s_.starts_with(c)) return false;
        s_.remove_prefix(1);
        space();
        return true;
    }
    void expect(char c) { require(take(c), "unexpected JSON delimiter"); }
    std::string string() {
        space();
        require(s_.starts_with('"'), "expected JSON string");
        s_.remove_prefix(1);
        std::string out;
        while (!s_.empty()) {
            unsigned char c = s_.front();
            s_.remove_prefix(1);
            if (c == '"') return out;
            require(c >= 32, "unescaped control character");
            if (c != '\\') {
                out += char(c);
                continue;
            }
            require(!s_.empty(), "short escape");
            char esc = s_.front();
            s_.remove_prefix(1);
            if (esc == 'u') {
                auto cp = hex();
                if (cp >= 0xd800 && cp <= 0xdbff) {
                    require(s_.starts_with("\\u"), "missing surrogate");
                    s_.remove_prefix(2);
                    auto low = hex();
                    require(low >= 0xdc00 && low <= 0xdfff, "invalid surrogate");
                    cp = 0x10000 + (cp - 0xd800) * 1024 + low - 0xdc00;
                }
                require(cp < 0xd800 || cp > 0xdfff, "isolated surrogate");
                append_utf8(out, cp);
            } else {
                auto index = View("\"\\/bfnrt").find(esc);
                require(index != View::npos, "bad escape");
                out += "\"\\/\b\f\n\r\t"[index];
            }
        }
        throw std::invalid_argument("unterminated string");
    }
    TokenId id() {
        TokenId n{};
        auto [p, ec] = std::from_chars(s_.data(), s_.data() + s_.size(), n);
        require(ec == std::errc{} && (s_[0] != '0' || p == s_.data() + 1), "expected token ID");
        s_.remove_prefix(p - s_.data());
        return n;
    }
    void array(auto fn) {
        expect('[');
        if (take(']')) return;
        do {
            fn();
        } while (take(','));
        expect(']');
    }
    void object(auto fn) {
        expect('{');
        if (take('}')) return;
        do {
            auto key = string();
            expect(':');
            fn(std::move(key));
        } while (take(','));
        expect('}');
    }
    View value() {
        View before = s_;
        skip(0);
        return before.substr(0, before.size() - s_.size());
    }
    std::unordered_map<std::string, View> fields() {
        std::unordered_map<std::string, View> result;
        object([&](auto key) { require(result.emplace(std::move(key), value()).second, "duplicate key"); });
        space();
        require(s_.empty(), "trailing JSON");
        return result;
    }
};

// This is a model-specific implementation, not a generic regex interpreter.
// Reject a changed pipeline instead of silently splitting it as Glimmer.
void validate_pipeline(const std::unordered_map<std::string, View> &root, TokenId bos) {
    if (root.contains("version")) require(root.at("version") == "\"1.0\"", "unsupported tokenizer version");
    for (auto key : {"truncation", "padding"})
        require(!root.contains(key) || root.at(key) == "null", "padding/truncation unsupported");
    if (root.contains("decoder"))
        require(Json(root.at("decoder")).fields().at("type") == "\"ByteLevel\"",
                "expected ByteLevel decoder");
    if (root.contains("pre_tokenizer")) {
        constexpr View pattern =
            R"regex([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)regex";
        auto pre = Json(root.at("pre_tokenizer")).fields();
        require(pre.at("type") == "\"Sequence\"", "expected pre-tokenizer sequence");
        Json seq(pre.at("pretokenizers"));
        seq.expect('[');
        auto split = Json(seq.value()).fields();
        seq.expect(',');
        auto bytes = Json(seq.value()).fields();
        seq.expect(']');
        auto regex = Json(split.at("pattern")).fields().at("Regex");
        require(split.at("type") == "\"Split\"" && split.at("behavior") == "\"Isolated\"" &&
                    split.at("invert") == "false" && Json(regex).string() == pattern,
                "expected Glimmer isolated split");
        require(bytes.at("type") == "\"ByteLevel\"" && bytes.at("add_prefix_space") == "false" &&
                    bytes.at("use_regex") == "false" && bytes.at("trim_offsets") == "true",
                "unsupported ByteLevel options");
    }
    if (root.contains("post_processor")) {
        auto post = Json(root.at("post_processor")).fields();
        require(post.at("type") == "\"TemplateProcessing\"", "expected BOS template");
        Json single(post.at("single"));
        single.expect('[');
        auto first = Json(single.value()).fields().at("SpecialToken");
        single.expect(',');
        auto second = Json(single.value()).fields().at("Sequence");
        single.expect(']');
        constexpr auto name = "<|begin_of_text|>";
        require(Json(first).fields().at("id") == "\"<|begin_of_text|>\"" &&
                    Json(second).fields().at("id") == "\"A\"",
                "expected BOS followed by input");
        auto token = Json(post.at("special_tokens")).fields().at(name);
        Json ids(Json(token).fields().at("ids"));
        ids.expect('[');
        require(ids.id() == bos, "BOS ID mismatch");
        ids.expect(']');
    }
}

// Invert GPT-2 bytes_to_unicode once at load time. All subsequent matching
// and concatenation uses the original bytes (including embedded zeroes).
constexpr auto byte_map() {
    std::array<int, 324> map{};
    map.fill(-1);
    int extra = 256;
    for (int b = 0; b < 256; ++b) {
        bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        map[direct ? b : extra++] = b;
    }
    return map;
}

std::string raw(View encoded) {
    static constexpr auto bytes = byte_map();
    std::string out;
    while (!encoded.empty()) {
        auto x = scalar(encoded);
        require(x.cp < bytes.size() && bytes[x.cp] >= 0, "bad ByteLevel character");
        out += char(bytes[x.cp]);
        encoded.remove_prefix(x.width);
    }
    return out;
}

uint64_t pair_key(TokenId left, TokenId right) {
    return (uint64_t(left) << 32) | right;
}

} // namespace

Result<Tokenizer> Tokenizer::load(const std::filesystem::path &path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    auto size = file.tellg();
    if (size < 0) return Error::make(ErrorCode::IoError, path.string(), "cannot open tokenizer");
    std::string data(static_cast<size_t>(size), '\0');
    file.seekg(0);
    if (!file.read(data.data(), size)) return Error::make(ErrorCode::IoError, path.string(), "short read");
    return from_json(data);
}

Result<Tokenizer> Tokenizer::from_json(View data) {
    try {
        auto root = Json(data).fields();
        auto model = Json(root.at("model")).fields();
        require(model["type"] == "\"BPE\"" && (!root.contains("normalizer") || root["normalizer"] == "null"),
                "expected unnormalized BPE");
        for (auto key : {"dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix"})
            require(!model.contains(key) || model[key] == "null", "unsupported BPE option");
        require(model["byte_fallback"] != "true", "unsupported byte fallback");
        Tokenizer t;
        t.ignore_merges_ = model["ignore_merges"] == "true";
        t.bytes_.fill(UINT32_MAX);
        Json vocab(model.at("vocab"));
        vocab.object([&](const auto &name) {
            auto id = vocab.id();
            auto bytes = raw(name);
            require(!bytes.empty() && id < model.at("vocab").size() / 4, "invalid vocab entry");
            if (id >= t.pieces_.size()) t.pieces_.resize(size_t(id) + 1);
            require(t.pieces_[id].empty() && t.vocab_.emplace(bytes, id).second, "duplicate token");
            if (bytes.size() == 1) t.bytes_[static_cast<unsigned char>(bytes[0])] = id;
            t.pieces_[id] = std::move(bytes);
        });
        t.base_size_ = t.vocab_.size();
        require(t.pieces_.size() == t.base_size_ &&
                    std::find(t.bytes_.begin(), t.bytes_.end(), UINT32_MAX) == t.bytes_.end(),
                "expected contiguous vocab with all 256 bytes");
        Json merges(model.at("merges"));
        merges.array([&] {
            merges.expect('[');
            auto a = raw(merges.string());
            merges.expect(',');
            auto b = raw(merges.string());
            merges.expect(']');
            auto key = pair_key(t.vocab_.at(a), t.vocab_.at(b));
            Merge merge{static_cast<uint32_t>(t.merges_.size()), t.vocab_.at(a + b)};
            require(t.merges_.emplace(key, merge).second, "duplicate merge");
        });
        Json added(root.at("added_tokens"));
        added.array([&] {
            TokenId id = UINT32_MAX;
            std::string name;
            added.object([&](View key) {
                if (key == "id")
                    id = added.id();
                else if (key == "content")
                    name = added.string();
                else {
                    View expected = key == "special" ? "true" : "false";
                    require(added.value() == expected, "unsupported added token flags");
                }
            });
            require(!name.empty() && id == t.pieces_.size(), "invalid added token ID or content");
            if (name == "<|begin_of_text|>") t.bos_ = id;
            size_t node = 0;
            for (unsigned char c : name) {
                auto [it, inserted] = t.specials_[node].children.emplace(c, t.specials_.size());
                if (node == 0) t.special_root_[c] = it->second;
                node = it->second;
                if (inserted) t.specials_.emplace_back();
            }
            require(t.specials_[node].id == UINT32_MAX, "duplicate special token");
            t.specials_[node].id = id;
            t.pieces_.push_back(std::move(name));
        });
        require(t.bos_ != UINT32_MAX, "missing BOS");
        validate_pipeline(root, t.bos_);
        return t;
    } catch (const std::out_of_range &) {
        return Error::make(ErrorCode::InvalidConfig, "tokenizer.json",
                           "missing field or unknown merge token");
    } catch (const std::invalid_argument &e) {
        return Error::make(ErrorCode::InvalidConfig, "tokenizer.json", e.what());
    }
}

namespace {
using namespace unicode;

struct Rune {
    size_t offset;
    char32_t cp;
    Category cat;
    bool upper() const { return cat == Lu || cat == Lt || cat == Lm || cat == Lo || cat == Mark; }
    bool lower() const { return cat == Ll || cat == Lm || cat == Lo || cat == Mark; }
    bool non_alnum() const { return cat == Other || cat == Space || cat == Mark; }
    bool newline() const { return cp == '\r' || cp == '\n'; }
};

size_t contraction(std::span<const Rune> r, size_t i) {
    if (i == r.size() || r[i].cp != '\'') return i;
    auto fold = [&](size_t j) -> char32_t {
        if (j >= r.size()) return 0;
        auto c = r[j].cp;
        if (c == 0x17f) return 's'; // long s in Oniguruma's (?i:'s)
        return c >= 'A' && c <= 'Z' ? c + 32 : c;
    };
    auto a = fold(i + 1), b = fold(i + 2);
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
    if (((a == 'r' || a == 'v') && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
    return i;
}

// Ordered alternatives of Glimmer's isolated Split regex. Lm, Lo and M
// belong to BOTH sets. Greedy upper* must backtrack to the last lower
// candidate when followed by e.g. digits or a run of uppercase letters.
size_t split(std::span<const Rune> r, size_t i) {
    size_t n = r.size();
    bool prefix = r[i].non_alnum() && !r[i].newline();
    auto word = [&](size_t start, bool need_lower) -> size_t {
        size_t j = start, last = start;
        while (j < n && r[j].upper()) {
            if (r[j].lower()) last = j + 1;
            ++j;
        }
        if (!need_lower && j == start) return 0;
        if (need_lower && (j == n || !r[j].lower())) return last == start ? 0 : last;
        while (j < n && r[j].lower())
            ++j;
        return j;
    };
    for (bool need_lower : {true, false}) {
        if (prefix) {
            if (auto j = word(i + 1, need_lower)) return contraction(r, j);
        }
        if (auto j = word(i, need_lower)) return contraction(r, j);
    }
    if (r[i].cat == Number) {
        size_t j = i + 1;
        while (j < n && j - i < 3 && r[j].cat == Number)
            ++j;
        return j;
    }
    size_t start = i + (r[i].cp == ' ');
    size_t j = start;
    while (j < n && r[j].non_alnum() && r[j].cat != Space)
        ++j;
    if (j > start) {
        while (j < n && (r[j].newline() || r[j].cp == '/'))
            ++j;
        return j;
    }
    size_t newline = i;
    j = i;
    while (j < n && r[j].cat == Space) {
        if (r[j].newline()) newline = j + 1;
        ++j;
    }
    if (newline != i) return newline;
    // \s+(?!\S) leaves one whitespace for a following non-space token.
    return j < n && j > i + 1 ? j - 1 : j;
}
} // namespace

struct Tokenizer::MergeScratch {
    struct Symbol {
        TokenId id;
        size_t prev, next;
    };
    using Candidate = std::tuple<uint32_t, size_t, uint64_t, TokenId>;
    std::vector<Symbol> symbols;
    std::vector<Candidate> heap;
};

void Tokenizer::merge(View piece, std::vector<TokenId> &out, MergeScratch &scratch) const {
    if (piece.size() == 1) {
        out.push_back(bytes_[static_cast<unsigned char>(piece[0])]);
        return;
    }
    if (ignore_merges_) {
        auto it = vocab_.find(piece);
        if (it != vocab_.end()) {
            out.push_back(it->second);
            return;
        }
    }
    // Stable original indices give the leftmost pair priority at equal rank.
    auto &symbols = scratch.symbols;
    auto &heap = scratch.heap;
    symbols.clear();
    heap.clear();
    const size_t n = piece.size();
    symbols.reserve(n);
    for (size_t i = 0; i < n; ++i)
        symbols.push_back({bytes_[static_cast<unsigned char>(piece[i])], i ? i - 1 : n, i + 1});
    const auto cmp = std::greater<>{};
    auto schedule = [&](size_t i) {
        if (i == n || symbols[i].next == n) return;
        auto key = pair_key(symbols[i].id, symbols[symbols[i].next].id);
        auto it = merges_.find(key);
        if (it != merges_.end()) {
            heap.emplace_back(it->second.rank, i, key, it->second.result);
            std::push_heap(heap.begin(), heap.end(), cmp);
        }
    };
    for (size_t i = 0; i < n; ++i)
        schedule(i);
    while (!heap.empty()) {
        std::pop_heap(heap.begin(), heap.end(), cmp);
        auto [rank, i, key, result] = heap.back();
        heap.pop_back();
        auto &left = symbols[i];
        if (left.next == n) continue;
        auto &right = symbols[left.next];
        if (key != pair_key(left.id, right.id)) continue; // stale neighbor
        left.id = result;
        left.next = right.next;
        right.next = n;
        if (left.next != n) symbols[left.next].prev = i;
        schedule(left.prev);
        schedule(i);
    }
    for (size_t i = 0; i < n; i = symbols[i].next)
        out.push_back(symbols[i].id);
}

struct Tokenizer::SegmentCache {
    static constexpr size_t max_entries = 512;
    // Budget on accounted payload bytes only (see Entry::bytes), not on
    // std::string/vector capacity slack, list nodes or hash-map buckets.
    static constexpr size_t max_bytes = 8u << 20;
    static constexpr size_t max_segment = 64u << 10;
    struct Entry {
        std::string key;
        std::vector<TokenId> ids;
        // Accounted payload bytes: owned key length + stored token bytes.
        size_t bytes() const { return key.size() + ids.size() * sizeof(TokenId); }
    };
    struct Hash {
        using is_transparent = void;
        size_t operator()(View s) const noexcept { return std::hash<std::string_view>{}(s); }
        size_t operator()(const std::string &s) const noexcept { return std::hash<View>{}(s); }
    };
    std::mutex mu;
    std::list<Entry> lru; // Most recently used first.
    std::unordered_map<std::string, std::list<Entry>::iterator, Hash, std::equal_to<>> index;
    size_t bytes = 0;
};

Tokenizer::Tokenizer() : segment_cache_(std::make_shared<SegmentCache>()) {}

std::vector<TokenId> Tokenizer::encode(View text, bool add_bos) const {
    std::vector<TokenId> ids;
    ids.reserve(text.size() / 3 + (add_bos ? 2 : 1));
    if (add_bos) ids.push_back(bos_);
    MergeScratch scratch;
    std::vector<Rune> runes;
    auto ordinary_uncached = [&](View s, std::vector<TokenId> &out) {
        runes.clear();
        runes.reserve(s.size());
        for (size_t i = 0; i < s.size();) {
            auto x = scalar(s.substr(i));
            runes.push_back({i, x.cp, unicode::category(x.cp)});
            i += x.width;
        }
        for (size_t i = 0; i < runes.size();) {
            auto end = split(runes, i);
            size_t cut = end == runes.size() ? s.size() : runes[end].offset;
            merge(s.substr(runes[i].offset, cut - runes[i].offset), out, scratch);
            i = end;
        }
    };
    auto ordinary = [&](View s) {
        if (!segment_cache_ || s.empty() || s.size() > SegmentCache::max_segment) {
            ordinary_uncached(s, ids);
            return;
        }
        auto &sc = *segment_cache_;
        {
            std::lock_guard lock(sc.mu);
            if (auto it = sc.index.find(s); it != sc.index.end()) {
                sc.lru.splice(sc.lru.begin(), sc.lru, it->second);
                const auto &hit = it->second->ids;
                ids.insert(ids.end(), hit.begin(), hit.end());
                return;
            }
        }
        // BPE runs outside the mutex so concurrent encodes never serialize.
        std::vector<TokenId> produced;
        produced.reserve(s.size() / 2 + 4);
        ordinary_uncached(s, produced);
        const size_t cost = s.size() + produced.size() * sizeof(TokenId);
        if (cost <= SegmentCache::max_bytes) {
            std::lock_guard lock(sc.mu);
            if (sc.index.find(s) == sc.index.end()) {
                while (sc.lru.size() >= SegmentCache::max_entries ||
                       (sc.bytes + cost > SegmentCache::max_bytes && !sc.lru.empty())) {
                    auto &back = sc.lru.back();
                    sc.bytes -= back.bytes();
                    sc.index.erase(back.key);
                    sc.lru.pop_back();
                }
                sc.lru.push_front(SegmentCache::Entry{std::string(s), std::move(produced)});
                sc.bytes += cost;
                sc.index.emplace(sc.lru.front().key, sc.lru.begin());
                // `produced` moved into cache; copy span from the cached entry.
                ids.insert(ids.end(), sc.lru.front().ids.begin(), sc.lru.front().ids.end());
                return;
            }
        }
        ids.insert(ids.end(), produced.begin(), produced.end());
    };
    size_t start = 0;
    for (size_t i = 0; i < text.size();) {
        size_t node = special_root_[static_cast<unsigned char>(text[i])];
        if (!node) {
            ++i;
            continue;
        }
        size_t end = i;
        TokenId match = UINT32_MAX;
        if (specials_[node].id != UINT32_MAX) {
            match = specials_[node].id;
            end = i + 1;
        }
        for (size_t j = i + 1; j < text.size(); ++j) {
            const auto &children = specials_[node].children;
            auto it = children.find(static_cast<unsigned char>(text[j]));
            if (it == children.end()) break;
            node = it->second;
            if (specials_[node].id != UINT32_MAX) {
                match = specials_[node].id;
                end = j + 1;
            }
        }
        if (end == i) {
            ++i;
            continue;
        }
        ordinary(text.substr(start, i - start));
        ids.push_back(match);
        start = i = end;
    }
    ordinary(text.substr(start));
    return ids;
}

std::string Tokenizer::decode(std::span<const TokenId> ids, bool skip_special) const {
    std::string bytes;
    for (auto id : ids) {
        if (id < pieces_.size() && (!skip_special || id < base_size_)) bytes += pieces_[id];
    }
    return consume_utf8(bytes, true);
}

std::string Tokenizer::Decoder::push(TokenId id) {
    if (id >= tokenizer_.pieces_.size() || (skip_ && id >= tokenizer_.base_size_)) return {};
    pending_ += tokenizer_.pieces_[id];
    return consume_utf8(pending_, false);
}

std::string Tokenizer::Decoder::finish() {
    return consume_utf8(pending_, true);
}

} // namespace ce::text
