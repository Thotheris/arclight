#pragma once

#include "ce/status.hpp"

#include <optional>
#include <span>
#include <vector>

namespace ce::text {

enum class ReasoningStrength { Low = 8, Medium = 32, High = 256, XHigh = 512 };

// Ordered mappings preserve the caller's parameter and schema order.
struct ChatValue {
    using Array = std::vector<ChatValue>;
    using Object = std::vector<std::pair<std::string, ChatValue>>;
    std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object> value;

    ChatValue(std::nullptr_t = nullptr) : value(nullptr) {}
    ChatValue(bool x) : value(x) {}
    ChatValue(int x) : value(int64_t(x)) {}
    ChatValue(int64_t x) : value(x) {}
    ChatValue(double x) : value(x) {}
    ChatValue(const char *x) : value(std::string(x)) {}
    ChatValue(std::string x) : value(std::move(x)) {}
    ChatValue(Array x) : value(std::move(x)) {}
    ChatValue(Object x) : value(std::move(x)) {}
};

[[nodiscard]] std::string to_json(const ChatValue &value);

struct ToolCall {
    std::string name;
    ChatValue::Object arguments{};
    std::optional<std::string> id{};
};

struct FunctionDefinition {
    std::string name;
    std::string description{};
    ChatValue::Object parameters{};
    std::optional<bool> defer_loading{};
};

struct ToolNamespace {
    std::string name;
    std::string description{};
    std::vector<FunctionDefinition> tools{};
    bool defer_loading = false;
};

struct ContentPart {
    std::string type;
    std::string text{};
};

struct ChatMessage {
    std::string role;
    std::string content{};
    std::vector<ContentPart> parts{}; // When supplied, replaces plain content.
    std::string reasoning{};
    std::string reasoning_content{};
    std::string recipient{}; // "commentary" for a standalone progress message
    bool end_turn = false;
    std::vector<ToolCall> tool_calls{};
    std::string name{};
    std::optional<std::string> tool_call_id{};
    std::string timestamp{};
    bool render_timestamp = false;
};

struct ChatOptions {
    ReasoningStrength reasoning_strength = ReasoningStrength::XHigh;
    bool add_generation_prompt = false;
    std::string cutoff_date = "2026-02-28";
    // nullopt uses the local date, as in HF strftime_now. Empty omits it.
    std::optional<std::string> current_date{};
    std::vector<std::variant<FunctionDefinition, ToolNamespace>> tools{};
    bool deferred_name_only = false;
    std::optional<ChatValue::Object> response_schema{};
};

[[nodiscard]] std::string escape_chat_text(std::string_view text);
[[nodiscard]] Result<std::string> render_chat(std::span<const ChatMessage> messages,
                                              const ChatOptions &options = {});

struct AssistantOutput {
    std::string reasoning;
    std::string commentary;
    std::string content;
    // Parameter values retain their original wire text, including whitespace
    // and JSON literals. ATEM does not distinguish strings from JSON scalars.
    std::vector<ToolCall> tool_calls;
};

// Feed decoded UTF-8 chunks, with or without the generation prompt. Only
// complete frames are published by push(). finish() also accepts an unframed
// final answer or an unterminated text frame at the end of generation.
class AssistantParser {
  public:
    [[nodiscard]] Result<void> push(std::string_view chunk);
    [[nodiscard]] const AssistantOutput &output() const { return output_; }
    [[nodiscard]] Result<AssistantOutput> finish();

  private:
    [[nodiscard]] Result<void> frame(std::string_view text);
    std::string pending_;
    size_t scan_ = 0;
    AssistantOutput output_;
};

[[nodiscard]] Result<AssistantOutput> parse_assistant(std::string_view text);

} // namespace ce::text
