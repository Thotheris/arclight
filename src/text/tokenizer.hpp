#pragma once

#include "ce/status.hpp"

#include <array>
#include <filesystem>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

namespace ce::text {

using TokenId = uint32_t;

class Tokenizer {
  public:
    [[nodiscard]] static Result<Tokenizer> load(const std::filesystem::path &path);
    [[nodiscard]] static Result<Tokenizer> from_json(std::string_view json);

    [[nodiscard]] size_t vocab_size() const { return pieces_.size(); }
    [[nodiscard]] size_t base_size() const { return base_size_; }
    [[nodiscard]] size_t merge_count() const { return merges_.size(); }
    [[nodiscard]] TokenId bos_id() const { return bos_; }

    // Rendered chat already contains BOS. Pass add_bos=false for that input.
    [[nodiscard]] std::vector<TokenId> encode(std::string_view text, bool add_bos = true) const;
    [[nodiscard]] std::string decode(std::span<const TokenId> ids, bool skip_special = false) const;

    // Borrows this tokenizer. push() holds incomplete UTF-8 until the next ID.
    class Decoder {
      public:
        explicit Decoder(const Tokenizer &tokenizer, bool skip_special = false)
            : tokenizer_(tokenizer), skip_(skip_special) {}
        [[nodiscard]] std::string push(TokenId id);
        [[nodiscard]] std::string finish();

      private:
        const Tokenizer &tokenizer_;
        bool skip_;
        std::string pending_;
    };

  private:
    Tokenizer();
    struct SegmentCache;
    struct Merge {
        uint32_t rank;
        TokenId result;
    };
    struct SpecialNode {
        std::unordered_map<unsigned char, size_t> children;
        TokenId id = UINT32_MAX;
    };
    struct StringHash {
        using is_transparent = void;
        size_t operator()(std::string_view s) const noexcept { return std::hash<std::string_view>{}(s); }
        size_t operator()(const std::string &s) const noexcept { return std::hash<std::string_view>{}(s); }
    };
    struct MergeScratch;

    std::array<TokenId, 256> bytes_{};
    std::array<size_t, 256> special_root_{};
    std::vector<std::string> pieces_;
    std::unordered_map<std::string, TokenId, StringHash, std::equal_to<>> vocab_;
    std::unordered_map<uint64_t, Merge> merges_;
    std::vector<SpecialNode> specials_{1};
    size_t base_size_ = 0;
    TokenId bos_ = UINT32_MAX;
    bool ignore_merges_ = false;
    std::shared_ptr<SegmentCache> segment_cache_;

    void merge(std::string_view piece, std::vector<TokenId> &out, MergeScratch &scratch) const;
};

} // namespace ce::text
