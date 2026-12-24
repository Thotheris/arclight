#include "serve/anthropic_api.hpp"
#include "serve/openai_api.hpp"

namespace ce::serve {
namespace {
using namespace api;

std::string plain(const Json &content) {
    if (auto s = std::get_if<std::string>(&content.data)) return *s;
    std::string text;
    for (auto &part : content.array()) {
        require(part.at("type").str() == "text", "content.type");
        text += part.at("text").str();
    }
    return text;
}

std::vector<text::ChatMessage> messages(const Body &body) {
    std::vector<text::ChatMessage> out;
    if (auto system = optional_field(body.root, "system")) out.push_back({"system", plain(*system)});
    auto &items = body.root.at("messages").array();
    require(!items.empty(), "messages");
    for (const auto &item : items) {
        const auto &role = item.at("role").str();
        require(role == "user" || role == "assistant", "messages.role");
        auto &content = item.at("content");
        if (role == "assistant" && std::holds_alternative<std::nullptr_t>(content.data)) {
            out.push_back({role, ""});
            continue;
        }
        if (auto s = std::get_if<std::string>(&content.data)) {
            out.push_back({role, *s});
            continue;
        }
        require(!content.array().empty(), "messages.content");
        text::ChatMessage msg{role};
        auto flush = [&] {
            if (!msg.parts.empty() || !msg.tool_calls.empty() || !msg.reasoning.empty())
                out.push_back(std::exchange(msg, text::ChatMessage{role}));
        };
        for (auto &block : content.array()) {
            auto &type = block.at("type").str();
            if (type == "text")
                msg.parts.push_back({"text", block.at("text").str()});
            else if (type == "thinking" && role == "assistant")
                msg.reasoning += block.at("thinking").str();
            else if (type == "tool_use" && role == "assistant") {
                msg.tool_calls.push_back(
                    {block.at("name").str(), body.mapping(block.at("input")), block.at("id").str()});
            } else if (type == "tool_result" && role == "user") {
                flush();
                text::ChatMessage tool{"tool", plain(block.at("content"))};
                tool.tool_call_id = block.at("tool_use_id").str();
                out.push_back(std::move(tool));
            } else
                require(false, "messages.content.type");
        }
        flush();
    }
    return out;
}

void thinking(const Json &b, text::ChatOptions &options) {
    auto t = optional_field(b, "thinking");
    if (!t || optional_field(b, "reasoning_strength")) return;
    using S = text::ReasoningStrength;
    auto type = optional_string(*t, "type", "enabled");
    if (type == "disabled")
        options.reasoning_strength = S::Low;
    else if (type == "enabled") {
        // Round the token budget up to the next supported Glimmer strength.
        auto n = u32(t->at("budget_tokens"));
        require(n != 0, "thinking.budget_tokens");
        options.reasoning_strength = n <= 8 ? S::Low : n <= 32 ? S::Medium : n <= 256 ? S::High : S::XHigh;
    } else
        require(type == "adaptive", "thinking.type");
}

class Message {
    SseWriter &writer;
    const Input &in;
    std::string id = next_id("msg_");
    int64_t index = 0;
    View active;
    bool tools_used = false;
    Array blocks;
    std::string buffered;

    bool event(const char *type, Object data = {}) {
        data.emplace_back("type", type);
        return writer.send_event(type, dump(data));
    }

    bool close_block() {
        if (active.empty()) return true;
        auto kind = std::exchange(active, {});
        if (in.stream) return event("content_block_stop", {{"index", index++}});
        blocks.emplace_back(
            Object{{"type", std::string(kind)}, {std::string(kind), std::exchange(buffered, {})}});
        return true;
    }

    Object message(int64_t prompt, int64_t completion, Value reason) {
        return {{"id", id},
                {"type", "message"},
                {"role", "assistant"},
                {"model", in.model},
                {"content", std::move(blocks)},
                {"stop_reason", std::move(reason)},
                {"stop_sequence", nullptr},
                {"usage", Object{{"input_tokens", prompt}, {"output_tokens", completion}}}};
    }

  public:
    Message(SseWriter &w, const Input &input) : writer(w), in(input) {}

    bool start() {
        return !in.stream ||
               (writer.begin_sse() &&
                event("message_start", {{"message", message(in.request.prompt_tokens.size(), 0, nullptr)}}));
    }

    bool emit(View kind, View piece, const text::ToolCall *tool) {
        if (kind != active && !close_block()) return false;
        if (tool) {
            tools_used = true;
            auto args = arguments(*tool, in.chat);
            Object block{{"type", "tool_use"},
                         {"id", next_id("toolu_")},
                         {"name", tool->name},
                         {"input", in.stream ? Object{} : args}};
            if (!in.stream) {
                blocks.emplace_back(std::move(block));
                return true;
            }
            return event("content_block_start", {{"index", index}, {"content_block", std::move(block)}}) &&
                   event("content_block_delta",
                         {{"index", index},
                          {"delta", Object{{"type", "input_json_delta"}, {"partial_json", dump(args)}}}}) &&
                   event("content_block_stop", {{"index", index++}});
        }
        std::string field(kind);
        if (active.empty()) {
            active = kind;
            if (in.stream &&
                !event("content_block_start",
                       {{"index", index}, {"content_block", Object{{"type", field}, {field, ""}}}}))
                return false;
        }
        if (!in.stream) {
            buffered += piece;
            return true;
        }
        return event(
            "content_block_delta",
            {{"index", index}, {"delta", Object{{"type", field + "_delta"}, {field, std::string(piece)}}}});
    }

    HttpResponse finish(const ServeGenerateResult &r) {
        if (!close_block()) return {};
        std::string reason = tools_used                                                       ? "tool_use"
                             : r.finish_reason == "length" || r.finish_reason == "max_tokens" ? "max_tokens"
                             : r.finish_reason == "stop_sequence" ? "stop_sequence"
                                                                  : "end_turn";
        if (!in.stream) return ok(message(r.prompt_tokens, r.completion_tokens, reason));
        if (event("message_delta", {{"delta", Object{{"stop_reason", reason}, {"stop_sequence", nullptr}}},
                                    {"usage", Object{{"output_tokens", int64_t(r.completion_tokens)}}}}))
            event("message_stop");
        return {};
    }
};

HttpResponse handle(const Body &body, SseWriter &writer, IServeEngine &engine, bool count) {
    Input input(body, engine, true);
    thinking(body.root, input.chat);
    input.render(engine, messages(body));
    if (count) return ok(Object{{"input_tokens", int64_t(input.request.prompt_tokens.size())}});
    Message message(writer, input);
    if (!message.start()) return {};
    auto result =
        generate(engine, input, writer, false, [&](View kind, View piece, const text::ToolCall *tool) {
            return message.emit(kind, piece, tool);
        });
    return message.finish(result);
}
} // namespace

void register_anthropic_api(HttpServer &server, IServeEngine &engine) {
    for (bool count : {false, true})
        server.route("POST", count ? "/v1/messages/count_tokens" : "/v1/messages",
                     api::endpoint(engine, true, [&, count](const api::Body &body, SseWriter &writer) {
                         return handle(body, writer, engine, count);
                     }));
}

} // namespace ce::serve
