#pragma once

#include "ce/status.hpp"

#include <charconv>
#include <filesystem>
#include <fstream>
#include <map>
#include <vector>

// Internal parser and typed accessors throw ce::Error. Loader entry points
// translate these to Result, retaining the failing key or byte position.
namespace ce::json {
struct Value {
    using Object = std::map<std::string, Value, std::less<>>;
    using Array = std::vector<Value>;
    std::variant<std::nullptr_t, bool, int64_t, uint64_t, double, std::string, Array, Object> data;
    template <class T> const T& as() const {
        if (auto p = std::get_if<T>(&data)) return *p;
        throw Error::make(ErrorCode::InvalidConfig, "JSON", "incorrect value type");
    }
    const Object& object() const { return as<Object>(); }
    const Array& array() const { return as<Array>(); }
    const std::string& str() const { return as<std::string>(); }
    uint64_t u64() const { return as<uint64_t>(); }
    double number() const {
        if (auto p = std::get_if<uint64_t>(&data)) return *p;
        if (auto p = std::get_if<int64_t>(&data)) return *p;
        return as<double>();
    }
    const Value* find(std::string_view key) const {
        auto it = object().find(key);
        return it == object().end() ? nullptr : &it->second;
    }
    const Value& at(std::string_view key) const {
        if (auto p = find(key)) return *p;
        throw Error::make(ErrorCode::InvalidConfig, key, "missing key");
    }
};

class Parser {
    std::string_view s;
    size_t i = 0;
    [[noreturn]] void fail() const {
        throw Error::make(ErrorCode::IntegrityError, "JSON byte " + std::to_string(i), "invalid JSON");
    }
    char peek() const { return i < s.size() ? s[i] : '\0'; }
    char next() {
        if (i == s.size()) fail();
        return s[i++];
    }
    bool take(char c) {
        if (peek() != c) return false;
        ++i;
        return true;
    }
    void space() {
        while (take(' ') || take('\r') || take('\t') || take('\n')) {
        }
    }
    uint32_t hex() {
        uint32_t v = 0;
        if (s.size() - i < 4) fail();
        auto r = std::from_chars(s.data() + i, s.data() + i + 4, v, 16);
        if (r.ptr != s.data() + i + 4) fail();
        i += 4;
        return v;
    }
    void unicode(std::string& out) {
        uint32_t cp = hex();
        if (cp >= 0xd800 && cp <= 0xdbff) {
            if (!take('\\') || !take('u')) fail();
            auto lo = hex();
            if (lo < 0xdc00 || lo > 0xdfff) fail();
            cp = 0x10000 + (cp - 0xd800) * 1024 + (lo - 0xdc00);
        } else if (cp >= 0xdc00 && cp <= 0xdfff)
            fail();
        if (cp < 128) {
            out += char(cp);
            return;
        }
        int count = cp < 2048 ? 1 : cp < 65536 ? 2 : 3;
        out += char((count == 1 ? 0xc0 : count == 2 ? 0xe0 : 0xf0) | (cp >> (6 * count)));
        while (count--)
            out += char(128 | ((cp >> (6 * count)) & 63));
    }
    std::string string() {
        if (!take('"')) fail();
        std::string out;
        while (!take('"')) {
            unsigned char c = next();
            if (c < 32) fail();
            if (c == '\\') {
                char e = next();
                if (e == 'u') {
                    unicode(out);
                    continue;
                }
                auto pos = std::string_view("\"\\/bfnrt").find(e);
                if (pos == std::string_view::npos) fail();
                out += "\"\\/\b\f\n\r\t"[pos];
            } else {
                out += char(c);
                if (c < 128) continue;
                if (c < 194 || c > 244) fail();
                unsigned char second = peek();
                if ((c == 224 && second < 160) || (c == 237 && second >= 160) || (c == 240 && second < 144) ||
                    (c == 244 && second >= 144))
                    fail();
                for (int n = c < 224 ? 1 : c < 240 ? 2 : 3; n; --n) {
                    unsigned char b = next();
                    if ((b & 192) != 128) fail();
                    out += char(b);
                }
            }
        }
        return out;
    }
    void digits() {
        auto start = i;
        while (peek() >= '0' && peek() <= '9')
            ++i;
        if (i == start) fail();
    }
    template <class T> Value convert(size_t start) {
        T v{};
        auto r = std::from_chars(s.data() + start, s.data() + i, v);
        if (r.ec != std::errc{} || r.ptr != s.data() + i) fail();
        return Value{v};
    }
    Value number() {
        size_t start = i;
        bool negative = take('-');
        if (!take('0')) digits();
        bool real = take('.');
        if (real) digits();
        if (take('e') || take('E')) {
            real = true;
            if (!take('+')) take('-');
            digits();
        }
        if (real) return convert<double>(start);
        if (negative) return convert<int64_t>(start);
        return convert<uint64_t>(start);
    }
    Value value(unsigned depth) {
        if (depth > 128) fail();
        space();
        if (take('{')) {
            Value::Object o;
            space();
            if (!take('}')) {
                do {
                    space();
                    auto key = string();
                    space();
                    if (!take(':') || !o.emplace(std::move(key), value(depth + 1)).second) fail();
                    space();
                } while (take(','));
                if (!take('}')) fail();
            }
            return Value{std::move(o)};
        }
        if (take('[')) {
            Value::Array a;
            space();
            if (!take(']')) {
                do {
                    a.push_back(value(depth + 1));
                    space();
                } while (take(','));
                if (!take(']')) fail();
            }
            return Value{std::move(a)};
        }
        if (peek() == '"') return Value{string()};
        if (s.substr(i, 4) == "true") {
            i += 4;
            return Value{true};
        }
        if (s.substr(i, 5) == "false") {
            i += 5;
            return Value{false};
        }
        if (s.substr(i, 4) == "null") {
            i += 4;
            return Value{nullptr};
        }
        return number();
    }

  public:
    explicit Parser(std::string_view input) : s(input) {}
    Value parse() {
        auto v = value(0);
        space();
        if (i != s.size()) fail();
        return v;
    }
};
inline Value parse(std::string_view input) {
    return Parser(input).parse();
}
inline constexpr size_t max_bytes = 100'000'000;
inline Value read(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const auto size = in.tellg();
    if (size <= 0 || size > std::streamoff(max_bytes))
        throw Error::make(ErrorCode::IoError, path.string(), "missing, empty or oversized JSON file");
    std::string data(size, '\0');
    if (!in.seekg(0).read(data.data(), size))
        throw Error::make(ErrorCode::IoError, path.string(), "short read");
    return parse(data);
}
} // namespace ce::json
