#include "serve/openai_api.hpp"

#include <algorithm>
#include <atomic>
#include <ctime>
#include <limits>

namespace ce::serve {
namespace api {

void require(bool valid, View field) {
    if (!valid) throw Error::make(ErrorCode::InvalidArgument, field, "invalid value");
}

// SDKs often serialize omitted options as null. Preserve explicit nulls
// inside tool arguments and schemas, where they can carry meaning.
const Json *optional_field(const Json &obj, View key) {
    auto p = obj.find(key);
    return p && !std::holds_alternative<std::nullptr_t>(p->data) ? p : nullptr;
}

std::string optional_string(const Json &obj, View key, std::string fallback) {
    if (auto p = optional_field(obj, key)) return p->str();
    return fallback;
}

uint32_t u32(const Json &v) {
    require(v.u64() <= UINT32_MAX, "integer");
    return static_cast<uint32_t>(v.u64());
}

Body::Body(View wire) : root(json::parse(wire)) { index(root, wire); }

// Walk just the quoted tokens of already validated JSON alongside its DOM.
// Keys can contain escaped quotes, backslashes and Unicode escapes.
void Body::index(const Json &v, View &wire) {
    auto next_string = [&]() {
        wire.remove_prefix(wire.find('"'));
        size_t end = 1;
        while (wire[end] != '"')
            end += wire[end] == '\\' ? 2 : 1;
        View quoted = wire.substr(0, end + 1);
        wire.remove_prefix(quoted.size());
        return quoted;
    };
    if (auto obj = std::get_if<Json::Object>(&v.data)) {
        if (obj->empty()) return;
        auto &entries = order[&v];
        entries.reserve(obj->size());
        for (size_t i = 0; i < obj->size(); ++i) {
            auto key = json::parse(next_string());
            auto it = obj->find(key.str());
            require(it != obj->end(), "JSON key");
            entries.push_back(&*it);
            index(it->second, wire);
        }
    } else if (auto array = std::get_if<Json::Array>(&v.data)) {
        for (auto &item : *array)
            index(item, wire);
    } else if (std::holds_alternative<std::string>(v.data)) {
        next_string();
    }
}

Value Body::convert(const Json &v) const {
    return std::visit(
        [&](const auto &x) -> Value {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_same_v<T, Json::Object>) {
                return mapping(v);
            } else if constexpr (std::is_same_v<T, Json::Array>) {
                Array a;
                for (auto &entry : x)
                    a.push_back(convert(entry));
                return a;
            } else if constexpr (std::is_same_v<T, uint64_t>) {
                require(x <= INT64_MAX, "tool integer");
                return int64_t(x);
            } else
                return x;
        },
        v.data);
}

Object Body::mapping(const Json &v) const {
    Object o;
    if (v.object().empty()) return o;
    for (auto entry : order.at(&v))
        o.emplace_back(entry->first, convert(entry->second));
    return o;
}

text::ReasoningStrength strength(const Json &v) {
    using S = text::ReasoningStrength;
    if (auto p = std::get_if<std::string>(&v.data)) {
        if (*p == "none" || *p == "minimal" || *p == "low") return S::Low;
        if (*p == "medium") return S::Medium;
        if (*p == "high") return S::High;
        if (*p == "xhigh" || *p == "max") return S::XHigh;
    } else {
        auto n = u32(v);
        if (n == 8 || n == 32 || n == 256 || n == 512) return S(n);
    }
    throw Error::make(ErrorCode::InvalidArgument, "reasoning_strength",
                      "expected none, minimal, low, medium, high, xhigh, max or 8, 32, 256, 512");
}

std::string next_id(View prefix) {
    static std::atomic<uint64_t> serial{};
    return std::string(prefix) + std::to_string(++serial);
}

ServeGenerateRequest options(const Json &body, bool anthropic) {
    ServeGenerateRequest r;
    auto maximum = anthropic ? nullptr : optional_field(body, "max_completion_tokens");
    if (!maximum) maximum = optional_field(body, "max_tokens");
    if (maximum) r.max_tokens = u32(*maximum);
    if (auto p = optional_field(body, "temperature")) {
        double t = p->number();
        require(t >= 0 && t <= std::numeric_limits<float>::max(), "temperature");
        r.temperature = static_cast<float>(t);
    }
    if (auto p = optional_field(body, "top_k")) r.top_k = u32(*p);
    if (auto p = optional_field(body, "top_p")) r.top_p = p->number();
    require(r.top_p > 0 && r.top_p <= 1, "top_p");
    if (auto p = optional_field(body, "seed")) r.seed = p->u64();
    if (auto p = optional_field(body, "use_speculative")) r.use_speculative = p->as<bool>();
    if (auto p = optional_field(body, anthropic ? "stop_sequences" : "stop")) {
        if (!anthropic && std::holds_alternative<std::string>(p->data))
            r.stop_sequences.push_back(p->str());
        else
            for (auto &s : p->array())
                r.stop_sequences.push_back(s.str());
        for (auto &s : r.stop_sequences)
            require(!s.empty(), "stop");
    }
    if (auto p = optional_field(body, "dynamic_temperature")) {
        auto &d = r.dyn_temp;
        if (optional_field(body, "temperature")) d.base_temp = r.temperature;
        if (auto flag = std::get_if<bool>(&p->data))
            d.enabled = *flag;
        else {
            d.enabled = !p->find("enabled") || p->at("enabled").as<bool>();
            if (auto x = p->find("base_temp")) d.base_temp = x->number();
            if (auto x = p->find("min_temp")) d.min_temp = x->number();
            if (auto x = p->find("max_temp")) d.max_temp = x->number();
            if (auto x = p->find("low_entropy")) d.low_entropy = x->number();
            if (auto x = p->find("high_entropy")) d.high_entropy = x->number();
            if (auto x = p->find("high_varentropy")) d.high_varentropy = x->number();
        }
        require(d.min_temp >= 0 && d.max_temp >= d.min_temp && d.base_temp >= 0 && d.low_entropy >= 0 &&
                    d.high_entropy > d.low_entropy && d.high_varentropy >= 0 &&
                    d.max_temp <= std::numeric_limits<float>::max() &&
                    d.base_temp <= std::numeric_limits<float>::max(),
                "dynamic_temperature");
        if (d.enabled) r.temperature = static_cast<float>(d.base_temp);
    }
    return r;
}

static void tools(const Body &body, text::ChatOptions &opts, bool anthropic) {
    auto items = optional_field(body.root, "tools");
    if (!items) return;
    for (auto &tool : items->array()) {
        if (!anthropic) require(optional_string(tool, "type", "function") == "function", "tools.type");
        auto &fn = anthropic ? tool : tool.at("function");
        text::FunctionDefinition f;
        f.name = fn.at("name").str();
        require(!f.name.empty(), "tools.name");
        f.description = optional_string(fn, "description");
        if (auto schema = fn.find(anthropic ? "input_schema" : "parameters"))
            f.parameters = body.mapping(*schema);
        opts.tools.emplace_back(std::move(f));
    }
}

static const Value *property(const Object &obj, View name) {
    for (auto &[k, v] : obj)
        if (k == name) return &v;
    return nullptr;
}

Object arguments(const text::ToolCall &call, const text::ChatOptions &opts) {
    auto args = call.arguments;
    // ATEM carries unquoted scalars. Only use a schema to disambiguate
    // numbers/booleans from strings such as postal codes.
    for (auto &tool : opts.tools) {
        auto fn = std::get_if<text::FunctionDefinition>(&tool);
        if (!fn || fn->name != call.name) continue;
        auto props = property(fn->parameters, "properties");
        if (!props || !std::holds_alternative<Object>(props->value)) break;
        for (auto &[name, arg] : args) {
            auto schema = property(std::get<Object>(props->value), name);
            if (!schema || !std::holds_alternative<Object>(schema->value)) continue;
            auto type = property(std::get<Object>(schema->value), "type");
            if (!type || !std::holds_alternative<std::string>(type->value)) continue;
            auto &t = std::get<std::string>(type->value);
            if (t == "string") continue;
            try {
                Body parsed(std::get<std::string>(arg.value));
                auto &value = parsed.root;
                if ((t == "object" && std::holds_alternative<Json::Object>(value.data)) ||
                    (t == "array" && std::holds_alternative<Json::Array>(value.data)) ||
                    (t == "boolean" && std::holds_alternative<bool>(value.data)) ||
                    (t == "null" && std::holds_alternative<std::nullptr_t>(value.data)) ||
                    ((t == "integer" || t == "number") && (std::holds_alternative<uint64_t>(value.data) ||
                                                           std::holds_alternative<int64_t>(value.data))) ||
                    (t == "number" && std::holds_alternative<double>(value.data)))
                    arg = parsed.convert(value);
            } catch (const Error &) {
                // Keep malformed model output verbatim.
            }
        }
        break;
    }
    return args;
}

Input::Input(const Body &doc, IServeEngine &engine, bool anthropic)
    : model(engine.model_id()), request(options(doc.root, anthropic)) {
    auto &body = doc.root;
    // Validate client aliases but report the actual served model in every response.
    if (auto requested = optional_field(body, "model"))
        require(std::holds_alternative<std::string>(requested->data), "model");
    if (auto p = optional_field(body, "stream")) stream = p->as<bool>();
    if (auto p = optional_field(body, "reasoning_strength"))
        chat.reasoning_strength = strength(*p);
    else if (auto effort = optional_field(body, "reasoning_effort"))
        chat.reasoning_strength = strength(*effort);
    tools(doc, chat, anthropic);
    chat.add_generation_prompt = true;
}

void Input::render(IServeEngine &engine, const std::vector<text::ChatMessage> &messages) {
    request.prompt_tokens = checked(engine.encode(checked(text::render_chat(messages, chat))));
}

HttpServer::Handler endpoint(IServeEngine &engine, bool anthropic, Endpoint fn, bool standby) {
    return [&engine, anthropic, fn = std::move(fn), standby](const HttpRequest &req, SseWriter &writer) {
        auto fail = [&](int code, const std::string &msg) {
            auto type = code == 400 ? "invalid_request_error" : anthropic ? "api_error" : "server_error";
            Object payload{{"error", Object{{"type", type}, {"message", msg}}}};
            if (anthropic) payload.emplace_back("type", "error");
            auto data = dump(payload);
            if (writer.started()) writer.send_event(anthropic ? "error" : "", data);
            return HttpResponse{code, "application/json", data};
        };
        try {
            if (!standby && !engine.is_loaded()) return fail(503, "No model loaded");
            Body body(standby && req.body.empty() ? View("{}") : View(req.body));
            body.root.object();
            return fn(body, writer);
        } catch (const Error &e) {
            bool invalid = e.code == ErrorCode::InvalidConfig || e.code == ErrorCode::InvalidArgument ||
                           e.code == ErrorCode::IntegrityError;
            return fail(invalid ? 400 : 500, e.format());
        } catch (const std::exception &) {
            return fail(500, "Internal server error");
        }
    };
}

// Stream known text recipients immediately. Hold split delimiters, headers
// and ATEM frames until the shared parser can resolve them unambiguously.
class Frames {
    const Emit &emit;
    std::string pending;
    View channel;
    size_t scan = 0;
    static constexpr View eom = "<|eom|>", eot = "<|eot|>";

    bool publish(View frame, bool truncated = false) {
        if (!channel.empty()) return frame.empty() || emit(channel, frame, nullptr);
        auto result = text::parse_assistant(frame);
        if (!result) {
            // Length truncation can cut off an ATEM tool call or header mid-frame;
            // finish cleanly with finish_reason="length" instead of returning HTTP 500.
            if (truncated) return true;
            throw Error::make(ErrorCode::InternalError, "assistant", result.error().message);
        }
        if (!result->reasoning.empty() && !emit("thinking", result->reasoning, nullptr)) return false;
        if (!result->commentary.empty() && !emit("text", result->commentary, nullptr)) return false;
        if (!result->content.empty() && !emit("text", result->content, nullptr)) return false;
        for (auto &call : result->tool_calls)
            if (!emit("tool", {}, &call)) return false;
        return true;
    }

    void identify() {
        View s = pending;
        auto trim = [&] { s.remove_prefix(std::min(s.size(), s.find_first_not_of(" \r\t\n"))); };
        trim();
        constexpr View header = "<|start|>assistant", atem = "<atem:function_calls>";
        if (header.starts_with(s) || atem.starts_with(s) || s.starts_with(atem)) return;
        if (s.starts_with(header)) {
            s.remove_prefix(header.size());
            trim();
        } else if (!s.starts_with("to=")) {
            if (!View("to=").starts_with(s)) channel = "text";
            return;
        }
        for (View name : {"to=self<|message|>", "to=user<|message|>", "to=commentary<|message|>"}) {
            if (!s.starts_with(name)) continue;
            channel = name.starts_with("to=self") ? "thinking" : "text";
            pending.erase(0, pending.size() - s.size() + name.size());
            break;
        }
    }

  public:
    explicit Frames(const Emit &callback) : emit(callback) {}
    bool push(View piece, bool final, bool truncated = false) {
        pending += piece;
        size_t start = 0;
        for (; scan + eom.size() <= pending.size(); ++scan) {
            auto tail = View(pending).substr(scan);
            if (!tail.starts_with(eot) && !tail.starts_with(eom)) continue;
            if (!publish(View(pending).substr(start, scan - start))) return false;
            channel = {};
            start = scan + eom.size();
            scan = start - 1;
        }
        pending.erase(0, start);
        scan -= start;
        if (final) return publish(pending, truncated);
        if (channel.empty()) identify();
        if (channel.empty()) return true;
        size_t n = pending.size();
        auto pos = pending.rfind('<');
        if (pos != View::npos &&
            (eom.starts_with(View(pending).substr(pos)) || eot.starts_with(View(pending).substr(pos))))
            n = pos;
        if (n && !emit(channel, View(pending).substr(0, n), nullptr)) return false;
        pending.erase(0, n);
        scan = 0;
        return true;
    }
};

ServeGenerateResult generate(IServeEngine &engine, Input &input, const SseWriter &writer, bool raw,
                             const Emit &emit) {
    Frames frames(emit);
    input.request.cancelled = [&writer] { return writer.cancelled(); };
    bool received = false, connected = true;
    auto result = checked(engine.generate(input.request, [&](const ServeTokenEvent &event) {
        if (writer.cancelled()) connected = false;
        if (!connected || event.is_eos || event.text_piece.empty()) return connected;
        received = true;
        if (input.stream)
            connected = raw ? emit("text", event.text_piece, nullptr) : frames.push(event.text_piece, false);
        return connected;
    }));
    if (!connected) return result;
    const bool truncated = result.finish_reason == "length";
    if (!input.stream || !received) {
        // A stop sequence can suppress all decoded text while consuming IDs.
        if (raw)
            emit("text", result.full_text, nullptr);
        else
            frames.push(result.full_text, true, truncated);
    } else if (!raw)
        frames.push({}, true, truncated);
    return result;
}

} // namespace api

namespace {
using namespace api;

std::vector<text::ChatMessage> messages(const Body &body) {
    std::vector<text::ChatMessage> result;
    for (const auto &item : body.root.at("messages").array()) {
        text::ChatMessage m;
        m.role = item.at("role").str();
        require(m.role == "system" || m.role == "developer" || m.role == "assistant" || m.role == "user" ||
                    m.role == "tool",
                "messages.role");
        m.name = optional_string(item, "name");
        if (auto id = optional_field(item, "tool_call_id")) m.tool_call_id = id->str();
        m.reasoning = optional_string(item, "reasoning");
        m.reasoning_content = optional_string(item, "reasoning_content");
        if (auto calls = optional_field(item, "tool_calls")) {
            require(m.role == "assistant" || calls->array().empty(), "messages.tool_calls");
            for (auto &call : calls->array()) {
                require(optional_string(call, "type", "function") == "function", "tool_calls.type");
                auto &fn = call.at("function");
                auto &args = fn.at("arguments");
                text::ToolCall tool{fn.at("name").str()};
                if (auto id = call.find("id")) tool.id = id->str();
                if (auto wire = std::get_if<std::string>(&args.data)) {
                    Body parsed(*wire);
                    tool.arguments = parsed.mapping(parsed.root);
                } else
                    tool.arguments = body.mapping(args);
                m.tool_calls.push_back(std::move(tool));
            }
        }
        auto c = item.find("content");
        if (!c)
            require(!m.tool_calls.empty(), "messages.content");
        else if (std::holds_alternative<std::nullptr_t>(c->data))
            require(m.role == "assistant", "messages.content");
        else if (auto s = std::get_if<std::string>(&c->data))
            m.content = *s;
        else {
            for (const auto &part : c->array()) {
                auto &type = part.at("type").str();
                require(type == "text" || type == "input_text" || type == "output_text",
                        "messages.content.type");
                m.parts.push_back({type, part.at("text").str()});
            }
        }
        result.push_back(std::move(m));
    }
    require(!result.empty(), "messages");
    return result;
}

HttpResponse completion(const Body &body, SseWriter &writer, IServeEngine &engine, bool raw) {
    Input in(body, engine, false);
    if (raw)
        in.request.prompt_tokens = checked(engine.encode(body.root.at("prompt").str()));
    else
        in.render(engine, messages(body));

    auto id = next_id(raw ? "cmpl-" : "chatcmpl-");
    bool metrics = false;
    if (in.stream)
        if (auto opts = optional_field(body.root, "stream_options"))
            if (auto flag = optional_field(*opts, "include_metrics")) metrics = flag->as<bool>();
    auto created = int64_t(std::time(nullptr));
    auto response = [&](Object choice, const ServeGenerateResult *result = nullptr) {
        Object obj{{"id", id},
                   {"created", created},
                   {"model", in.model},
                   {"object", raw         ? "text_completion"
                              : in.stream ? "chat.completion.chunk"
                                          : "chat.completion"},
                   {"choices", Array{std::move(choice)}}};
        if (result) {
            // Per-stream identity remains unambiguous when several clients
            // finish in the same scheduler iteration.
            if (metrics)
                obj.emplace_back("metrics", Object{{"token_sha256", result->token_sha256},
                                                    {"accept_tau", result->accept_tau},
                                                    {"decode_tok_s", result->decode_tok_s}});
            int64_t prompt = result->prompt_tokens, count = result->completion_tokens;
            obj.emplace_back("usage",
                             Object{{"prompt_tokens", prompt},
                                    {"completion_tokens", count},
                                    {"total_tokens", prompt + count},
                                    {"prompt_tokens_details",
                                     Object{{"cached_tokens", int64_t(result->prefix_cached_tokens)}}}});
        }
        return obj;
    };
    auto delta = [&](Value piece) {
        return writer.send_data(dump(response(
            {{"index", 0}, {raw ? "text" : "delta", std::move(piece)}, {"finish_reason", nullptr}})));
    };
    if (in.stream && (!writer.begin_sse() || (!raw && !delta(Object{{"role", "assistant"}})))) return {};
    std::string content, reasoning;
    Array calls;
    int64_t count = 0;
    auto result = generate(engine, in, writer, raw, [&](View kind, View piece, const text::ToolCall *tool) {
        if (tool) {
            Object fn{{"name", tool->name}, {"arguments", dump(arguments(*tool, in.chat))}};
            Object call{{"id", next_id("call_")}, {"type", "function"}, {"function", std::move(fn)}};
            if (in.stream) call.emplace_back("index", count);
            ++count;
            if (in.stream) return delta(Object{{"tool_calls", Array{std::move(call)}}});
            calls.emplace_back(std::move(call));
        } else if (in.stream) {
            if (raw) return delta(std::string(piece));
            return delta(Object{{kind == "thinking" ? "reasoning_content" : "content", std::string(piece)}});
        } else
            (kind == "thinking" ? reasoning : content) += piece;
        return true;
    });
    Object choice{{"index", 0}, {"finish_reason", count ? "tool_calls" : result.finish_reason}};
    if (in.stream) {
        if (raw)
            choice.emplace_back("text", "");
        else
            choice.emplace_back("delta", Object{});
        if (writer.send_data(dump(response(std::move(choice), &result)))) writer.send_data("[DONE]");
        return {};
    }
    if (raw)
        choice.emplace_back("text", content);
    else {
        Object msg{{"role", "assistant"},
                   {"content", count && content.empty() ? Value(nullptr) : Value(content)}};
        if (!reasoning.empty()) msg.emplace_back("reasoning_content", reasoning);
        if (count) msg.emplace_back("tool_calls", std::move(calls));
        choice.emplace_back("message", std::move(msg));
    }
    return ok(response(std::move(choice), &result));
}

// Snapshot counters use their full uint64_t range (ChatValue is signed).
HttpResponse snapshot(const ServeDecisionsSnapshot &s) {
    auto data = dump(Object{{"loaded", s.loaded},
                            {"model_id", s.model_id},
                            {"quant_format", s.quant_format},
                            {"kv_format", s.kv_format},
                            {"drafter_id", s.drafter_id},
                            {"tree_width", int64_t(s.tree_width)},
                            {"last_ttft_ms", s.last_ttft_ms},
                            {"last_decode_tok_s", s.last_decode_tok_s},
                            {"aggregate_tok_s", s.aggregate_tok_s},
                            {"last_token_sha256", s.last_token_sha256},
                            {"last_accept_tau", s.last_accept_tau},
                            {"mean_accept_tau", s.mean_accept_tau}});
    data.pop_back();
    auto add = [&](const char *key, uint64_t n) { data += ", " + dump(key) + ": " + std::to_string(n); };
    add("active_requests", s.active_requests);
    add("queued_requests", s.queued_requests);
    add("vram_used_bytes", s.vram_used_bytes);
    add("device_vram_used_bytes", s.device_vram_used_bytes);
    add("last_completion_tokens", s.last_completion_tokens);
    add("last_decode_steps", s.last_decode_steps);
    add("vram_total_bytes", s.vram_total_bytes);
    add("requests_served", s.requests_served);
    add("prefix_ram_hits", s.prefix_ram_hits);
    add("prefix_spill_hits", s.prefix_spill_hits);
    add("prefix_misses", s.prefix_misses);
    return {200, "application/json", data + "}"};
}
} // namespace

void register_openai_api(HttpServer &s, IServeEngine &engine) {
    using namespace api;
    s.route("GET", "/health", [&](const HttpRequest &, SseWriter &) {
        bool loaded = engine.is_loaded();
        return ok(Object{{"status", "ok"}, {"loaded", loaded}, {"model", loaded ? engine.model_id() : ""}});
    });
    s.route("GET", "/v1/models", [&](const HttpRequest &, SseWriter &) {
        Array models;
        if (engine.is_loaded())
            models.emplace_back(Object{
                {"id", engine.model_id()}, {"object", "model"}, {"created", 0}, {"owned_by", "local"}});
        return ok(Object{{"object", "list"}, {"data", std::move(models)}});
    });
    s.route("GET", "/v1/decisions",
            [&](const HttpRequest &, SseWriter &) { return snapshot(engine.decisions()); });
    s.route("POST", "/v1/load",
            endpoint(
                engine, false,
                [&](const Body &doc, SseWriter &) {
                    auto &b = doc.root;
                    ServeLoadRequest req;
                    req.checkpoint_path = optional_string(b, "checkpoint");
                    req.drafter_path = optional_string(b, "drafter");
                    req.kv_format = optional_string(b, "kv_format");
                    if (auto n = b.find("tree_width")) req.tree_width = u32(*n);
                    if (auto status = engine.load(req); !status) throw status.error();
                    return ok(Object{{"status", "loaded"}, {"model", engine.model_id()}});
                },
                true),
            true);
    s.route("POST", "/v1/unload",
            endpoint(
                engine, false,
                [&](const Body &, SseWriter &) {
                    if (auto status = engine.unload(); !status) throw status.error();
                    return HttpResponse{200, "application/json",
                                        R"({"status":"unloaded","vram_used_bytes":)" +
                                            std::to_string(engine.decisions().vram_used_bytes) + "}"};
                },
                true),
            true);
    for (bool raw : {true, false})
        s.route("POST", raw ? "/v1/completions" : "/v1/chat/completions",
                endpoint(engine, false,
                         [&, raw](const Body &b, SseWriter &w) { return completion(b, w, engine, raw); }));
}

} // namespace ce::serve
