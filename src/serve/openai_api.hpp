#pragma once

#include "core/json_min.hpp"
#include "serve/http_server.hpp"
#include "text/chat_template.hpp"

namespace ce::serve {

// Includes health, models and standby controls. Load/unload take exclusive
// access across both APIs. The engine must outlive the server and support
// concurrent generation/readers (or serialize those calls internally).
void register_openai_api(HttpServer &server, IServeEngine &engine);

namespace api {
using View = std::string_view;
using Json = json::Value;
using Value = text::ChatValue;
using Object = Value::Object;
using Array = Value::Array;

inline std::string dump(const Value &value) { return text::to_json(value); }
inline HttpResponse ok(const Value &body) { return {200, "application/json", dump(body)}; }
void require(bool valid, View field);
const Json *optional_field(const Json &obj, View key);
std::string optional_string(const Json &obj, View key, std::string fallback = {});
uint32_t u32(const Json &v);
// json_min validates the complete document but uses sorted maps. Retain
// member order for schemas and ATEM parameters passed to render_chat.
struct Body {
    explicit Body(View wire);
    Body(const Body &) = delete;
    const Json root;
    Object mapping(const Json &v) const;
    Value convert(const Json &v) const;

  private:
    std::map<const Json *, std::vector<const Json::Object::value_type *>> order;
    void index(const Json &v, View &wire);
};
text::ReasoningStrength strength(const Json &v);
std::string next_id(View prefix);
ServeGenerateRequest options(const Json &body, bool anthropic);
Object arguments(const text::ToolCall &call, const text::ChatOptions &opts);

template <class T> T checked(Result<T> result) {
    if (!result) throw result.error();
    return std::move(*result);
}

// Both protocols consume the same validated, rendered input and assistant
// frames. Raw completions bypass all recipient and tool handling.
struct Input {
    std::string model;
    bool stream = false;
    text::ChatOptions chat;
    ServeGenerateRequest request;
    Input(const Body &body, IServeEngine &engine, bool anthropic);
    void render(IServeEngine &engine, const std::vector<text::ChatMessage> &messages);
};
using Endpoint = std::function<HttpResponse(const Body &, SseWriter &)>;
HttpServer::Handler endpoint(IServeEngine &engine, bool anthropic, Endpoint fn, bool standby = false);
using Emit = std::function<bool(View kind, View piece, const text::ToolCall *tool)>;
ServeGenerateResult generate(IServeEngine &engine, Input &input, const SseWriter &writer, bool raw,
                             const Emit &emit);
} // namespace api
} // namespace ce::serve
