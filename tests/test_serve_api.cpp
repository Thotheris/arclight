#include "serve/anthropic_api.hpp"
#include "serve/engine_adapter.hpp"
#include "serve/openai_api.hpp"
#include "serve/stop_buffer.hpp"
#include "serve/prefix_policy.hpp"
#include "serve/scheduler.hpp"
#include "model/prefix_cache.hpp"
#include "model/spec_runner.hpp"
#include <filesystem>
#include <numeric>
#include "text/tokenizer.hpp"

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <semaphore>
#include <thread>

namespace {
using namespace ce;
using namespace ce::serve;
using View = std::string_view;
using Json = json::Value;
using namespace std::string_literals;

#define CHECK(expr)                                                                                          \
    do {                                                                                                     \
        if (!(expr)) {                                                                                       \
            std::cerr << __FILE__ << ":" << __LINE__ << " failed: " #expr "\n";                              \
            std::abort();                                                                                    \
        }                                                                                                    \
    } while (false)

constexpr View chat = "/v1/chat/completions";
constexpr View raw = "/v1/completions";
constexpr View messages = "/v1/messages";
constexpr View count = "/v1/messages/count_tokens";

text::Tokenizer tokenizer() {
    std::string data = R"({"model":{"type":"BPE","vocab":{)";
    unsigned extra = 256;
    for (unsigned b = 0; b < 256; ++b) {
        bool mapped = b <= 32 || (b >= 127 && b <= 160) || b == 173;
        char entry[32];
        std::snprintf(entry, sizeof entry, "\"\\u%04x\":%u,", mapped ? extra++ : b, b);
        data += entry;
    }
    data += R"("ab":256},"merges":[["a","b"]]},"added_tokens":[{"id":257,"content":"<|begin_of_text|>"}]})";
    auto t = text::Tokenizer::from_json(data);
    CHECK(t);
    return std::move(*t);
}

struct Mock : IServeEngine {
    text::Tokenizer tok = tokenizer();
    ServeConfig config;
    bool loaded = true;
    std::binary_semaphore generating{0};
    bool cancelled = false;
    std::mutex mutex;
    ServeLoadRequest last_load;
    ServeGenerateRequest last_request;
    bool is_loaded() const override { return loaded; }
    std::string model_id() const override { return loaded ? config.model_id() : ""; }
    Result<void> load(const ServeLoadRequest &r) override {
        std::lock_guard lock(mutex);
        if (r.checkpoint_path == "bad") return Error::make(ErrorCode::IoError, "checkpoint", "not found");
        loaded = true;
        last_load = r;
        return {};
    }
    Result<void> unload() override {
        loaded = false;
        return {};
    }
    Result<std::vector<uint32_t>> encode(View text) const override {
        return tok.encode(text, !text.starts_with("<|begin_of_text|>"));
    }
    Result<std::string> decode(std::span<const int32_t> ids) const override {
        return tok.decode(std::vector<uint32_t>(ids.begin(), ids.end()));
    }
    ServeDecisionsSnapshot decisions() const override {
        return {
            loaded, model_id(), "FRAC_Q4_256", "bf16", "draft", 23, loaded ? 500u : 0u, 1000, UINT64_MAX, 7,
            8,      9,          1.25,          12.5,   2.75};
    }
    Result<ServeGenerateResult> generate(const ServeGenerateRequest &r,
                                         const std::function<bool(const ServeTokenEvent &)> &emit) override {
        {
            std::lock_guard lock(mutex);
            last_request = r;
        }
        auto prompt = tok.decode(r.prompt_tokens);
        ServeGenerateResult result;
        result.prompt_tokens = r.prompt_tokens.size();
        result.prefix_cached_tokens = 2;
        if (prompt.ends_with("wait-cancel")) {
            generating.release();
            while (emit({1, "x", false}))
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            cancelled = true;
            return result;
        }
        if (prompt.find("build_id=amber-73") != std::string::npos) {
            result.full_text = " to=user<|message|>amber-73<|eot|>";
        } else if (prompt.find("truncate-tool") != std::string::npos) {
            result.full_text =
                " to=read_file<|message|>"
                R"(<atem:function_calls><atem:invoke name="read_file"><atem:parameter name="path">config)";
            result.finish_reason = "length";
        } else if (prompt.find("bad-tool") != std::string::npos) {
            result.full_text =
                " to=read_file<|message|>"
                R"(<atem:function_calls><atem:invoke name="read_file"><atem:parameter name="path">config)";
            result.finish_reason = "stop";
        } else if (prompt.find("read config.json") != std::string::npos) {
            result.full_text =
                " to=read_file<|message|>"
                R"(<atem:function_calls><atem:invoke name="read_file"><atem:parameter name="path">config.json)"
                "</atem:parameter></atem:invoke></atem:function_calls><|eot|>";
        } else if (prompt.find("call-now") != std::string::npos) {
            result.full_text =
                " to=self<|message|>plan<|eom|><|start|>assistant to=calc<|message|>"
                R"(<atem:function_calls><atem:invoke name="calc"><atem:parameter name="n">42</atem:parameter>)"
                "</atem:invoke></atem:function_calls><|eot|>";
        } else if (prompt.ends_with("raw prompt")) {
            result.full_text = "raw \"text\"\n";
            result.finish_reason = "length";
        } else if (prompt.find("plain") != std::string::npos) {
            result.full_text = "unframed";
        } else {
            result.full_text = " to=user<|message|>Hello <x>!<|eot|>";
        }
        for (unsigned char c : result.full_text) {
            result.token_ids.push_back(c);
            if (!emit({c, std::string(1, char(c)), false})) break;
        }
        emit({-1, "<|eot|>", true});
        result.completion_tokens = result.token_ids.size();
        return result;
    }
    ServeGenerateRequest request() {
        std::lock_guard lock(mutex);
        return last_request;
    }
    std::string prompt() { return tok.decode(request().prompt_tokens); }
};

struct Response {
    std::string headers, body;
    Json parse() const { return json::parse(body); }
    std::vector<Json> events(bool anthropic) const {
        CHECK(headers.find("Content-Type: text/event-stream") != std::string::npos);
        std::vector<Json> out;
        View data = body;
        bool done = false;
        while (!data.empty()) {
            size_t end = data.find("\n\n");
            CHECK(end != View::npos && !done);
            View line = data.substr(0, end);
            data.remove_prefix(end + 2);
            View name;
            if (anthropic) {
                CHECK(line.starts_with("event: "));
                auto pos = line.find('\n');
                CHECK(pos != View::npos);
                name = line.substr(7, pos - 7);
                line.remove_prefix(pos + 1);
            }
            CHECK(line.starts_with("data: "));
            line.remove_prefix(6);
            if (line == "[DONE]")
                done = true;
            else {
                out.push_back(json::parse(line));
                if (anthropic) CHECK(out.back().at("type").str() == name);
            }
        }
        CHECK(done != anthropic && !out.empty());
        return out;
    }
};

struct Client {
    uint16_t port;
    int connect_local() const {
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        CHECK(fd >= 0);
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_port = htons(port);
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        timeval timeout{5, 0};
        CHECK(setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout) == 0);
        CHECK(connect(fd, reinterpret_cast<sockaddr *>(&address), sizeof address) == 0);
        return fd;
    }

    Response wire(View request, int status) const {
        int fd = connect_local();
        while (!request.empty()) {
            auto n = send(fd, request.data(), request.size(), MSG_NOSIGNAL);
            CHECK(n > 0);
            request.remove_prefix(n);
        }
        shutdown(fd, SHUT_WR);
        std::string data;
        for (;;) {
            char buf[4096];
            auto n = recv(fd, buf, sizeof buf, 0);
            if (n < 0 && errno == ECONNRESET && status >= 400) break;
            CHECK(n >= 0);
            if (!n) break;
            data.append(buf, n);
        }
        close(fd);
        CHECK(data.starts_with("HTTP/1.1 " + std::to_string(status) + " "));
        auto end = data.find("\r\n\r\n");
        CHECK(end != std::string::npos);
        Response result{data.substr(0, end), {}};
        View rest = View(data).substr(end + 4);
        if (result.headers.find("Transfer-Encoding: chunked") == std::string::npos) {
            CHECK(result.headers.find("Content-Length: " + std::to_string(rest.size())) != std::string::npos);
            result.body = rest;
        } else {
            while (rest != "0\r\n\r\n") {
                auto pos = rest.find("\r\n");
                CHECK(pos != View::npos);
                size_t n = std::stoul(std::string(rest.substr(0, pos)), nullptr, 16);
                rest.remove_prefix(pos + 2);
                CHECK(n && rest.size() >= n + 2 && rest.substr(n, 2) == "\r\n");
                result.body += rest.substr(0, n);
                rest.remove_prefix(n + 2);
            }
        }
        return result;
    }
    Json get(View path, int status = 200) const {
        auto result = wire("GET " + std::string(path) + " HTTP/1.1\r\nHost: localhost\r\n\r\n", status);
        return status == 200 ? result.parse() : Json{};
    }
    Response post(View path, View body, int status = 200) const {
        return wire("POST " + std::string(path) + " HTTP/1.1\r\nhOST: localhost\r\ncOnTent-leNGth: " +
                        std::to_string(body.size()) + "\r\n\r\n" + std::string(body),
                    status);
    }
};

std::string streaming(std::string body) {
    body.pop_back();
    return body + R"(,"stream":true})";
}

const Json &choice(const Json &obj) { return obj.at("choices").array().at(0); }

void openai(Client c, Mock &m) {
    auto health = c.get("/health");
    CHECK(health.at("status").str() == "ok" && health.at("loaded").as<bool>() &&
          health.at("model").str() == "mock");
    CHECK(c.get("/v1/models").at("data").array().at(0).at("id").str() == "mock");
    auto snapshot = c.get("/v1/decisions");
    CHECK(snapshot.at("model_id").str() == "mock");
    CHECK(snapshot.object().size() == 23 && snapshot.at("device_vram_used_bytes").u64() == 0 &&
          snapshot.at("requests_served").u64() == UINT64_MAX);
    CHECK(snapshot.at("active_requests").u64() == 0 && snapshot.at("queued_requests").u64() == 0 &&
          snapshot.at("aggregate_tok_s").number() == 0);
    CHECK(snapshot.at("prefix_ram_hits").u64() == 7 && snapshot.at("mean_accept_tau").number() == 2.75);
    std::string body = R"({"model":"mock","messages":[{"role":"system","content":"system prompt"},
        {"role":"user","content":"Hi"}],"max_completion_tokens":9,"temperature":0.5,"top_p":0.8,
        "top_k":13,"seed":18446744073709551615,"stop":["a","b"],"reasoning_effort":"medium",
        "dynamic_temperature":{"min_temp":0.1,"max_temp":1.1,"high_varentropy":2.5}})";
    auto result = c.post(chat, body).parse();
    CHECK(choice(result).at("message").at("content").str() == "Hello <x>!");
    CHECK(result.at("object").str() == "chat.completion");
    CHECK(result.at("usage").at("prompt_tokens_details").at("cached_tokens").u64() == 2);
    auto r = m.request();
    CHECK(r.max_tokens == 9 && r.seed == UINT64_MAX && r.top_p == 0.8 && r.top_k == 13 &&
          r.temperature == 0.5f);
    CHECK(r.dyn_temp.enabled && r.dyn_temp.min_temp == 0.1 && r.dyn_temp.max_temp == 1.1 &&
          r.dyn_temp.base_temp == 0.5 && r.dyn_temp.high_varentropy == 2.5 && r.stop_sequences.size() == 2);
    text::ChatOptions opts;
    opts.add_generation_prompt = true;
    opts.reasoning_strength = text::ReasoningStrength::Medium;
    std::array<text::ChatMessage, 2> history{{{"system", "system prompt"}, {"user", "Hi"}}};
    CHECK(m.prompt() == *text::render_chat(history, opts));
    auto events = c.post(chat, streaming(body)).events(false);
    CHECK(choice(events.front()).at("delta").at("role").str() == "assistant");
    CHECK(choice(events.back()).at("finish_reason").str() == "stop" && events.back().find("usage"));
    std::string text;
    for (auto &event : events)
        if (auto v = choice(event).at("delta").find("content")) text += v->str();
    CHECK(text == "Hello <x>!" && events.size() > 4);

    body = R"({"messages":[{"role":"user","content":"call-now"},
        {"role":"assistant","content":null,"tool_calls":[{"id":"a","type":"function",
        "function":{"name":"calc","arguments":"{\"n\":3,\"a\":false}"}}]},
        {"role":"tool","tool_call_id":"a","content":"answer"}],"reasoning_effort":"high",
        "tools":[{"type":"function","function":{"name":"calc","description":"calculate",
        "parameters":{"type":"object","properties":{"n":{"type":"integer"}}}}}]})";
    result = c.post(chat, body).parse();
    CHECK(m.prompt().find("Reasoning strength: 256.") != std::string::npos);
    CHECK(m.prompt().find("<|start|>tool calc<|message|>") != std::string::npos);
    CHECK(m.prompt().find("calculate") != std::string::npos);
    CHECK(m.prompt().find(R"("parameters": {"type": "object", "properties":)") != std::string::npos);
    CHECK(m.prompt().find(R"(<atem:parameter name="n">3)") <
          m.prompt().find(R"(<atem:parameter name="a">false)"));
    CHECK(choice(result).at("finish_reason").str() == "tool_calls");
    auto &msg = choice(result).at("message");
    CHECK(msg.at("reasoning_content").str() == "plan");
    auto &fn = msg.at("tool_calls").array().at(0).at("function");
    CHECK(fn.at("name").str() == "calc" && json::parse(fn.at("arguments").str()).at("n").u64() == 42);
    events = c.post(chat, streaming(body)).events(false);
    CHECK(choice(events.back()).at("finish_reason").str() == "tool_calls");
    auto &tool = choice(events.at(events.size() - 2)).at("delta").at("tool_calls").array().at(0);
    CHECK(tool.at("index").u64() == 0 && tool.at("function").at("name").str() == "calc");
    for (auto [effort, level] : {std::pair{"low", 8}, std::pair{"max", 512}, std::pair{"none", 8},
                                 std::pair{"minimal", 8}, std::pair{"xhigh", 512}}) {
        auto unframed =
            c.post(chat, R"({"messages":[{"role":"user","content":"plain"}],"reasoning_effort":")"s + effort +
                             R"("})")
                .parse();
        CHECK(choice(unframed).at("message").at("content").str() == "unframed");
        CHECK(m.prompt().find("Reasoning strength: " + std::to_string(level) + ".") != std::string::npos);
    }
    body = R"({"prompt":"raw prompt","max_tokens":7,"stop":"!"})";
    result = c.post(raw, body).parse();
    CHECK(choice(result).at("text").str() == "raw \"text\"\n" &&
          choice(result).at("finish_reason").str() == "length");
    CHECK(m.request().max_tokens == 7 && m.request().stop_sequences.at(0) == "!");
    events = c.post(raw, streaming(body)).events(false);
    text.clear();
    for (auto &e : events)
        text += choice(e).at("text").str();
    CHECK(text == "raw \"text\"\n" && choice(events.back()).at("finish_reason").str() == "length");
}

void hermes(Client c, Mock &m) {
    auto body =
        R"({"model":null,"tools":null,"temperature":null,"max_tokens":null,
        "max_completion_tokens":null,"top_p":null,"top_k":null,"seed":null,"stream":null,
        "use_speculative":null,"dynamic_temperature":null,"reasoning_strength":null,
        "reasoning_effort":null,"user":"agent","n":1,"stream_options":{"include_usage":true},
        "tool_choice":"auto","parallel_tool_calls":false,"extra_body":{},"presence_penalty":0,
        "frequency_penalty":0,"messages":[{"role":"assistant","content":null,"tool_calls":[]},
        {"role":"assistant","content":null},{"role":"assistant","content":"","tool_calls":null,
        "name":null,"tool_call_id":null,"reasoning":null,"reasoning_content":null},
        {"role":"user","content":"hello"}]})";
    auto result = c.post(chat, body).parse();
    CHECK(result.at("model").str() == "mock");
    CHECK(m.prompt().find("assistant to=user<|message|><|eot|>") != std::string::npos);
    auto r = m.request();
    ServeGenerateRequest defaults;
    CHECK(defaults.max_tokens == 4096);
    CHECK(r.max_tokens == defaults.max_tokens && r.temperature == defaults.temperature &&
          r.top_k == defaults.top_k && r.top_p == defaults.top_p && r.seed == defaults.seed &&
          r.use_speculative == defaults.use_speculative && !r.dyn_temp.enabled);
    // Truncated ATEM tool call (finish_reason=="length") must complete cleanly
    // with HTTP 200 and finish_reason=="length", while non-truncated malformed
    // ATEM still returns HTTP 500.
    {
        auto cut = c.post(chat, R"({"model":"client-alias","max_tokens":3,"tools":[{"type":"function",
            "function":{"name":"read_file","parameters":{"type":"object",
            "properties":{"path":{"type":"string"}}}}}],
            "messages":[{"role":"user","content":"truncate-tool"}]})")
                       .parse();
        CHECK(choice(cut).at("finish_reason").str() == "length");
        c.post(chat, R"({"model":"client-alias","tools":[{"type":"function",
            "function":{"name":"read_file","parameters":{"type":"object",
            "properties":{"path":{"type":"string"}}}}}],
            "messages":[{"role":"user","content":"bad-tool"}]})",
               500);
    }
    for (auto route : {messages, chat}) {
        auto reply = c.post(route, R"({"model":"client-alias","reasoning_strength":null,
            "reasoning_effort":"minimal","max_completion_tokens":null,"max_tokens":42,
            "stream":null,"tools":null,"messages":[{"role":"assistant","content":null},
            {"role":"user","content":"hi"}]})")
                         .parse();
        CHECK(reply.at("model").str() == "mock" && m.request().max_tokens == 42);
        CHECK(m.prompt().find("Reasoning strength: 8.") != std::string::npos);
        c.post(route, R"({"messages":[{"role":"user","content":null}]})", 400);
        c.post(route, R"({"temperature":"bad","messages":[{"role":"user","content":"hi"}]})", 400);
    }

    // Replay the streamed ID and arguments as SDK history.
    auto start =
        R"({"model":"client-alias","stream":true,"tools":[{"type":"function",
        "function":{"name":"read_file","parameters":{"type":"object",
        "properties":{"path":{"type":"string"}}}}}],
        "messages":[{"role":"user","content":"read config.json"})"s;
    auto first = c.post(chat, start + "]}").events(false);
    CHECK(choice(first.back()).at("finish_reason").str() == "tool_calls");
    auto &call = choice(first.at(first.size() - 2)).at("delta").at("tool_calls").array().at(0);
    auto &fn = call.at("function");
    CHECK(fn.at("name").str() == "read_file" && !call.at("id").str().empty());
    CHECK(json::parse(fn.at("arguments").str()).at("path").str() == "config.json");
    auto id = api::dump(call.at("id").str());
    auto second = c.post(chat, start + R"(,{"role":"assistant","content":null,"tool_calls":[{"id":)" + id +
                                   R"(,"type":"function","function":{"name":"read_file","arguments":)" +
                                   api::dump(fn.at("arguments").str()) +
                                   R"(}}]},{"role":"tool","name":null,"tool_call_id":)" + id +
                                   R"(,"content":"build_id=amber-73"}]})")
                      .events(false);
    CHECK(m.prompt().find("<|start|>tool read_file<|message|>") != std::string::npos);
    CHECK(choice(second.back()).at("finish_reason").str() == "stop");
    std::string answer;
    for (auto &event : second) {
        CHECK(event.at("model").str() == "mock");
        if (auto part = choice(event).at("delta").find("content")) answer += part->str();
    }
    CHECK(answer == "amber-73");
}

void anthropic(Client c, Mock &m) {
    std::string body = R"({"model":"mock","system":[{"type":"text","text":"system info"}],
        "messages":[{"role":"user","content":"call-now"},
        {"role":"assistant","content":[{"type":"tool_use","id":"abc","name":"calc","input":{"n":12}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"abc","content":[{"type":"text","text":"ok"}]},
                                  {"type":"text","text":"again"}]}],
        "tools":[{"name":"calc","description":"calculate","input_schema":{"type":"object","properties":{"n":{"type":"integer"}}}}],
        "max_tokens":512,"thinking":{"type":"enabled","budget_tokens":128},"temperature":0.25,
        "top_p":0.99,"top_k":3,"stop_sequences":["stop here"]})";
    auto result = c.post(messages, body).parse();
    CHECK(result.at("stop_reason").str() == "tool_use");
    auto &blocks = result.at("content").array();
    CHECK(blocks.size() == 2 && blocks[0].at("thinking").str() == "plan" &&
          blocks[0].at("type").str() == "thinking");
    CHECK(blocks[1].at("type").str() == "tool_use" && blocks[1].at("input").at("n").u64() == 42);
    CHECK(blocks[1].at("name").str() == "calc" && !blocks[1].at("id").str().empty());
    auto req = m.request();
    CHECK(req.max_tokens == 512 && req.top_p == 0.99 && req.top_k == 3 && req.temperature == 0.25f);
    CHECK(req.stop_sequences.at(0) == "stop here");
    auto prompt = m.prompt();
    for (auto part : {"Reasoning strength: 256.", "system info", "<|start|>tool calc<|message|>", "calculate",
                      "<|start|>user<|message|>again", "<atem:parameter name=\"n\">12"})
        CHECK(prompt.find(part) != std::string::npos);
    CHECK(c.post(count, body).parse().at("input_tokens").u64() == req.prompt_tokens.size());
    auto events = c.post(messages, streaming(body)).events(true);
    CHECK(events.front().at("message").at("usage").at("input_tokens").u64() == req.prompt_tokens.size());
    size_t i = 0;
    auto expect = [&](View name) -> const Json & {
        CHECK(events.at(i).at("type").str() == name);
        return events.at(i++);
    };
    expect("message_start");
    CHECK(expect("content_block_start").at("content_block").at("type").str() == "thinking");
    std::string thinking;
    while (events.at(i).at("type").str() == "content_block_delta")
        thinking += expect("content_block_delta").at("delta").at("thinking").str();
    CHECK(thinking == "plan");
    CHECK(expect("content_block_stop").at("index").u64() == 0);
    CHECK(expect("content_block_start").at("content_block").at("name").str() == "calc");
    auto &delta = expect("content_block_delta").at("delta");
    CHECK(delta.at("type").str() == "input_json_delta" &&
          json::parse(delta.at("partial_json").str()).at("n").u64() == 42);
    CHECK(expect("content_block_stop").at("index").u64() == 1);
    CHECK(expect("message_delta").at("delta").at("stop_reason").str() == "tool_use");
    expect("message_stop");
    CHECK(i == events.size());

    body = R"({"system":"abc","messages":[{"role":"user","content":"Hi"}],"reasoning_strength":8})";
    result = c.post(messages, body).parse();
    CHECK(result.at("content").array().at(0).at("text").str() == "Hello <x>!");
    CHECK(result.at("stop_reason").str() == "end_turn" &&
          m.prompt().find("Reasoning strength: 8.") != std::string::npos);
    events = c.post(messages, streaming(body)).events(true);
    std::string answer;
    for (auto &e : events)
        if (e.at("type").str() == "content_block_delta") answer += e.at("delta").at("text").str();
    CHECK(answer == "Hello <x>!");
}

void standby(Client c, Mock &m) {
    auto unloaded = c.post("/v1/unload", "").parse();
    CHECK(unloaded.at("status").str() == "unloaded" && unloaded.at("vram_used_bytes").u64() == 0);
    CHECK(!c.get("/health").at("loaded").as<bool>() && c.get("/v1/models").at("data").array().empty());
    for (auto path : {messages, count, chat, raw}) {
        auto error = c.post(path, "{}", 503).parse();
        CHECK(error.at("error").find("message"));
        CHECK((error.find("type") != nullptr) == (path == messages || path == count));
    }
    c.post("/v1/load", R"({"checkpoint":"bad"})", 500);
    c.post("/v1/load", R"({"tree_width":4294967296})", 400);
    auto load =
        c.post("/v1/load", R"({"checkpoint":"model","drafter":"draft","kv_format":"bf16","tree_width":17})")
            .parse();
    CHECK(load.at("status").str() == "loaded" && load.at("model").str() == "mock");
    {
        std::lock_guard lock(m.mutex);
        auto &r = m.last_load;
        CHECK(r.checkpoint_path == "model" && r.drafter_path == "draft" && r.tree_width == 17 &&
              r.kv_format == "bf16");
    }
    for (auto path : {chat, messages})
        c.post(path, R"({"messages":[{"role":"user","content":"Hi"}]})");
}

void protocol(Client c) {
    c.get("/missing", 404);
    c.post(chat, "{", 400);
    CHECK(c.post(messages, "[]", 400).parse().at("type").str() == "error");
    c.post(chat, R"({"messages":[]})", 400);
    c.post(chat, R"({"reasoning_strength":9,"messages":[{"role":"user","content":"hi"}]})", 400);
    c.post(raw, R"({"prompt":"hello","dynamic_temperature":{"max_temp":0}})", 400);
    auto head = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"s;
    auto chunks = head + "Transfer-Encoding: CHUNKED\r\n";
    auto result = c.wire(
        chunks + "\r\nA;ext=ok\r\n{\"prompt\":\r\nd\r\n\"raw prompt\"}\r\n0\r\nX-Test: done\r\n\r\n", 200);
    CHECK(choice(result.parse()).at("text").str() == "raw \"text\"\n");
    auto chunked_ok = [&](View first_chunk) {
        auto response = c.wire(chunks + "\r\n" + std::string(first_chunk) +
                                   "\r\n{\"prompt\":\r\nd\r\n\"raw prompt\"}\r\n0\r\n\r\n",
                               200);
        CHECK(choice(response.parse()).at("text").str() == "raw \"text\"\n");
    };
    chunked_ok("A ; ext = ok");
    chunked_ok("A\t;\text\t=\tok");
    chunked_ok("A ; ext = \"ok ; value\"");
    chunked_ok("A ; a = b ; c = \"d\" ; flag");
    c.wire(chunks + "\r\nA \r\n{\"prompt\":\r\nd\r\n\"raw prompt\"}\r\n0\r\n\r\n", 400);
    c.wire(chunks + "\r\nA\t\r\n{\"prompt\":\r\nd\r\n\"raw prompt\"}\r\n0\r\n\r\n", 400);
    c.wire(chunks + "\r\nA ;\r\n{\"prompt\":\r\nd\r\n\"raw prompt\"}\r\n0\r\n\r\n", 400);
    c.wire(chunks + "\r\nA ;ext=\"unterminated\r\n{\"prompt\":\r\nd\r\n\"raw prompt\"}\r\n0\r\n\r\n", 400);
    c.wire(chunks + "\r\nZ\r\n", 400);
    c.wire(chunks + "\r\n1\r\nxZZ", 400);
    c.wire(chunks + "Content-Length: 0\r\n\r\n", 400);
    c.wire(chunks + "\r\n800001\r\n", 413);
    c.wire(head + "Content-Length: 99999999\r\n\r\n", 413);
    c.wire(head + "Content-Length: 1a\r\n\r\n", 400);
    c.wire(head + "Content-Length: 1\r\nContent-Length: 1\r\n\r\n", 400);
    c.wire(head + "X: " + std::string(HttpServer::max_header_bytes, 'x') + "\r\n\r\n", 413);
    c.wire("GET /health HTTP/1.1\r\nInvalid header\r\n\r\n", 400);
    c.wire("GET /health HTTP/1.0\r\n\r\n", 400);
    int pair[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    SseWriter writer(pair[0]);
    CHECK(writer.begin_sse());
    close(pair[1]);
    CHECK(!writer.send_data("{}"));
    close(pair[0]);
}

using namespace std::chrono_literals;
void eventually(auto predicate) {
    auto deadline = std::chrono::steady_clock::now() + 3s;
    while (!predicate()) {
        CHECK(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(1ms);
    }
}

struct MockBatchBackend final : ISchedulerBackend {
    struct State { uint32_t chunks, next; };
    std::map<uint64_t, State> slots;
    std::vector<uint64_t> released;
    std::vector<int> timeline; // positive prefill, negative decode
    std::binary_semaphore entered{0}, proceed{0};
    bool pause = true, reject = false, pause_batch = false, fail_decode = false;
    unsigned peak = 0, largest_batch = 0, singles = 0;
    unsigned max_resident = 8, attempts = 0;
    std::thread::id owner;
    uint64_t next = 0;
    std::atomic<unsigned> finished = 0;
    std::map<uint64_t, std::vector<uint32_t>> chunk_limits;
    std::chrono::milliseconds decode_delay{0};
    Result<SlotHandle> acquire_slot(const ServeGenerateRequest &req,
                                    std::optional<PrefixCache::LookupHit> &) override {
        ++attempts;
        if (reject || slots.size() >= max_resident)
            return Error::make(ErrorCode::OutOfMemory, "mock", "no capacity");
        if (!next) owner = std::this_thread::get_id();
        CHECK(owner == std::this_thread::get_id());
        slots[++next] = {uint32_t((req.prompt_tokens.size() + 511) / 512), req.prompt_tokens.front()};
        peak = std::max<unsigned>(peak, slots.size());
        return SlotHandle{next};
    }
    void release_slot(SlotHandle h) noexcept override {
        CHECK(owner == std::this_thread::get_id() && slots.erase(h.id) == 1);
        released.push_back(h.id);
    }
    Result<bool> step_prefill_chunk(SlotHandle h, uint32_t limit, int32_t &token, uint32_t &cached) override {
        CHECK(limit == 512 || limit == 256);
        chunk_limits[h.id].push_back(limit);
        if (pause) {
            pause = false;
            entered.release();
            CHECK(proceed.try_acquire_for(5s));
        }
        timeline.push_back(int(h.id));
        auto &s = slots.at(h.id);
        if (--s.chunks) return false;
        token = s.next++;
        cached = 0;
        return true;
    }
    SlotStepOutcome step_single(SlotHandle h, uint32_t) override {
        ++singles;
        if (decode_delay.count()) std::this_thread::sleep_for(decode_delay);
        return draw(h);
    }
    SlotStepOutcome draw(SlotHandle h) {
        timeline.push_back(-int(h.id));
        if (fail_decode) {
            SlotStepOutcome out;
            out.failed = true;
            return out;
        }
        return {{int32_t(slots.at(h.id).next++)}};
    }
    std::vector<SlotStepOutcome> step_batch(std::span<const SlotHandle> group,
                                            std::span<const uint32_t> remaining,
                                            std::span<const uint32_t> widths) override {
        CHECK(group.size() >= 2 && group.size() <= 4 && group.size() == remaining.size());
        if (pause_batch) {
            pause_batch = false;
            entered.release();
            CHECK(proceed.try_acquire_for(5s));
        }
        largest_batch = std::max<unsigned>(largest_batch, group.size());
        std::vector<SlotStepOutcome> out;
        for (auto w : widths) CHECK(w % 8 == 7);
        CHECK(std::accumulate(widths.begin(), widths.end(), 0u) <= 32u);
        for (auto h : group) out.push_back(draw(h));
        std::this_thread::sleep_for(1ms);
        return out;
    }
    bool format_and_emit(SlotHandle, int32_t token, bool &, bool &, std::string &piece,
                         std::string &) override {
        piece = std::to_string(token);
        return true;
    }
    void finalize_metrics(ServeGenerateResult &result, uint32_t steps) override {
        CHECK(result.completion_tokens == steps + 1 && result.accept_tau == 1);
        result.token_sha256 = "mock-hash";
        ++finished;
    }
};

void scheduler_concurrency() {
    SchedulerConfig cfg{4, 512, 1, 23, true};
    auto widths = [&](std::initializer_list<uint8_t> spec) {
        auto w = assign_batch_widths(spec, cfg);
        CHECK(std::accumulate(w.begin(), w.end(), w.size()) <= 32);
        return w;
    };
    CHECK(widths({1}) == std::vector<uint32_t>{23});
    CHECK(widths({1, 1}) == std::vector<uint32_t>({15, 15}));
    CHECK(widths({1, 1, 1}) == std::vector<uint32_t>({7, 7, 7}));
    // Tail-aware B=3: the lowest-tau slot takes W15, the rest stay W7.
    {
        std::array<uint8_t, 3> all_spec{1, 1, 1};
        std::array<double, 3> tau{2.0, 1.0, 3.0};
        CHECK(assign_batch_widths(all_spec, cfg, tau) == std::vector<uint32_t>({7, 15, 7}));
        std::array<double, 3> ties{1.0, 1.0, 2.0};
        CHECK(assign_batch_widths(all_spec, cfg, ties) == std::vector<uint32_t>({15, 7, 7}));
        std::array<double, 3> last{3.0, 2.0, 0.5};
        CHECK(assign_batch_widths(all_spec, cfg, last) == std::vector<uint32_t>({7, 7, 15}));
        auto narrow = cfg;
        narrow.tree_width = 7;
        CHECK(assign_batch_widths(all_spec, narrow, tau) == std::vector<uint32_t>({7, 7, 7}));
        std::array<uint8_t, 3> mixed{1, 1, 0};
        CHECK(assign_batch_widths(mixed, cfg, tau) == std::vector<uint32_t>({7, 7, 0}));
    }
    CHECK(widths({1, 0, 1, 1}) == std::vector<uint32_t>({7, 0, 7, 7}));
    CHECK(widths({0, 1, 0, 0}) == std::vector<uint32_t>({0, 23, 0, 0}));
    CHECK(widths({1, 1, 1, 1}) == std::vector<uint32_t>({7, 7, 7, 7}));
    cfg.has_drafter = false;
    CHECK(widths({1, 1, 0}) == std::vector<uint32_t>({0, 0, 0}));
    cfg.has_drafter = true;

    for (unsigned capacity : {1, 2, 4, 8}) {
        MockBatchBackend mock;
        cfg.max_concurrent = capacity;
        mock.pause_batch = capacity > 1;
        Scheduler scheduler(mock, cfg);
        std::vector<std::jthread> workers;
        unsigned count = capacity == 1 ? 1 : std::max(4u, capacity);
        for (unsigned i = 0; i < count; ++i) {
            workers.emplace_back([&, i] {
                auto caller = std::this_thread::get_id();
                ServeGenerateRequest req;
                req.prompt_tokens.assign(i == 1 ? 2048 : 1, 100 * (i + 1));
                req.max_tokens = 24;
                std::vector<int32_t> seen;
                auto result = scheduler.run(req, {}, [&](const ServeTokenEvent &ev) {
                    CHECK(caller == std::this_thread::get_id());
                    CHECK(ev.token_id == int(req.prompt_tokens.front() + seen.size()));
                    seen.push_back(ev.token_id);
                    if (capacity == 4 && i == 0 && seen.size() == 1)
                        eventually([&] { return mock.finished.load() >= 2; }); // stalled writer
                    return !(capacity == 4 && i == 3 && seen.size() == 2);
                });
                if (capacity == 4 && i == 3)
                    CHECK(!result && result.error().code == ErrorCode::Cancelled && seen.size() == 2);
                else
                    CHECK(result && result->token_ids == seen && seen.size() == req.max_tokens);
            });
            if (!i) CHECK(mock.entered.try_acquire_for(3s));
            else eventually([&] { return scheduler.stats().queued_requests == i; });
        }
        mock.proceed.release();
        if (capacity > 1) {
            CHECK(mock.entered.try_acquire_for(3s));
            auto s = scheduler.stats();
            CHECK(s.active_requests == capacity && s.queued_requests == count - capacity &&
                  s.aggregate_tok_s > 0);
            mock.proceed.release();
        }
        workers.clear();
        scheduler.shutdown();
        auto s = scheduler.stats();
        CHECK(!s.active_requests && !s.queued_requests && !s.aggregate_tok_s);
        CHECK(mock.slots.empty() && mock.peak == capacity && mock.released.size() == count);
        if (capacity == 1) {
            CHECK(mock.singles == 23 && !mock.largest_batch);
            continue;
        }
        CHECK(mock.largest_batch == std::min(capacity, 4u));
        if (capacity == 4) CHECK(mock.released.front() == 4 && mock.finished == 3);
        std::vector<int> interleaved{2, -1, 2, -1, 2, -1, 2};
        CHECK(std::search(mock.timeline.begin(), mock.timeline.end(), interleaved.begin(),
                          interleaved.end()) != mock.timeline.end());
    }

    MockBatchBackend mock;
    cfg.max_concurrent = 1;
    Scheduler scheduler(mock, cfg);
    ServeGenerateRequest req;
    req.prompt_tokens = {42};
    auto run = [&] {
        auto r = scheduler.run(req, {}, {});
        CHECK(!r && r.error().code == ErrorCode::Cancelled);
    };
    std::jthread active(run);
    CHECK(mock.entered.try_acquire_for(3s));
    std::jthread queued(run);
    eventually([&] { return scheduler.stats().queued_requests == 1; });
    std::jthread drain([&] { scheduler.shutdown(); });
    // Wait for the shutdown flag via rejection of a zero-token request.
    auto probe = req;
    probe.max_tokens = 0;
    eventually([&] { return !scheduler.run(probe, {}, {}); });
    mock.proceed.release();
    drain.join();
    CHECK(mock.released.size() == 1 && !scheduler.stats().active_requests &&
          !scheduler.stats().queued_requests);
    // One OOM on admission must park the FIFO head until the active job
    // releases its cache. Repeated probing on every decode would add stalls.
    MockBatchBackend limited;
    limited.max_resident = 1;
    cfg.max_concurrent = 2;
    Scheduler retry(limited, cfg);
    auto serve = [&] { CHECK(retry.run(req, {}, {})); };
    std::jthread first(serve);
    CHECK(limited.entered.try_acquire_for(3s));
    std::jthread second(serve);
    eventually([&] { return retry.stats().queued_requests == 1; });
    limited.proceed.release();
    first.join();
    second.join();
    retry.shutdown();
    CHECK(limited.attempts == 3 && limited.peak == 1 && limited.finished == 2);
    MockBatchBackend denied;
    denied.reject = true;
    Scheduler oom(denied, cfg);
    auto result = oom.run(req, {}, {});
    CHECK(!result && result.error().code == ErrorCode::OutOfMemory);
    // A failed slot step without an error must fail closed and release the slot.
    MockBatchBackend failing;
    failing.pause = false;
    failing.fail_decode = true;
    Scheduler broken(failing, SchedulerConfig{1, 512, 1, 23, true});
    auto failure = broken.run(req, {}, {});
    CHECK(!failure && failure.error().code == ErrorCode::InternalError);
    CHECK(failing.slots.empty() && failing.released.size() == 1);
    broken.shutdown();
    CHECK(!broken.stats().active_requests && !broken.stats().queued_requests);
}

void dynamic_prefill_chunk() {
    MockBatchBackend mock;
    mock.pause = false;
    mock.decode_delay = std::chrono::milliseconds(2);
    Scheduler scheduler(mock, SchedulerConfig{2, 512, 1, 23, true});
    std::atomic<unsigned> seen{0};
    ServeGenerateRequest warm;
    warm.prompt_tokens = {100};
    warm.max_tokens = 100000;
    std::jthread decoding([&] {
        auto r = scheduler.run(warm, {}, [&](const ServeTokenEvent &) { return ++seen < 20; });
        CHECK(!r && r.error().code == ErrorCode::Cancelled);
    });
    eventually([&] { return seen.load() >= 3; });
    ServeGenerateRequest cold;
    cold.prompt_tokens.assign(2048, 7);
    cold.max_tokens = 2;
    auto result = scheduler.run(cold, {}, [](const ServeTokenEvent &) { return true; });
    CHECK(result && result->completion_tokens == 2);
    decoding.join();
    scheduler.shutdown();
    // Solo prefill keeps the full chunk; prefill beside active decode drops to 256.
    CHECK(mock.chunk_limits[1] == std::vector<uint32_t>{512});
    CHECK(mock.chunk_limits[2].size() == 4);
    for (uint32_t limit : mock.chunk_limits[2])
        CHECK(limit == 256);
}

void unload_during_generation() {
    struct ScheduledMock : Mock {
        MockBatchBackend backend;
        std::atomic<bool> disconnected{false};
        Scheduler scheduler{backend, {2, 512, 1, 23, true}};
        Result<ServeGenerateResult> generate(const ServeGenerateRequest &r,
                                             const std::function<bool(const ServeTokenEvent &)> &cb) override {
            auto req = r;
            req.cancelled = [&] {
                if (!r.cancelled()) return false;
                disconnected = true;
                return true;
            };
            return scheduler.run(req, {}, cb);
        }
        ServeDecisionsSnapshot decisions() const override {
            auto s = Mock::decisions();
            auto live = scheduler.stats();
            s.active_requests = live.active_requests;
            s.queued_requests = live.queued_requests;
            return s;
        }
        Result<void> unload() override {
            CHECK(backend.finished == 4);
            scheduler.shutdown();
            return Mock::unload();
        }
    } engine;
    engine.config.served_model_name = "mock";
    HttpServer server;
    register_openai_api(server, engine);
    CHECK(server.start("127.0.0.1", 0));
    Client c{server.bound_port()};
    // Reset a socket while its first prefill is still blocked. Cancellation
    // must reach the owner even though the client has received no tokens.
    int fd = c.connect_local();
    auto body = R"({"prompt":"abort","stream":true})"s;
    auto wire = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                std::to_string(body.size()) + "\r\n\r\n" + body;
    CHECK(send(fd, wire.data(), wire.size(), MSG_NOSIGNAL) == ssize_t(wire.size()));
    CHECK(engine.backend.entered.try_acquire_for(3s));
    linger reset{1, 0};
    CHECK(setsockopt(fd, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)) == 0);
    close(fd);
    eventually([&] { return engine.disconnected.load(); });
    std::vector<std::jthread> clients;
    for (unsigned i = 0; i < 4; ++i)
        clients.emplace_back([&] {
            auto body = R"({"prompt":"x","stream":true,"max_tokens":8,"stream_options":{"include_metrics":true}})";
            auto frames = c.post(raw, body).events(false);
            CHECK(frames.back().at("metrics").at("token_sha256").str() == "mock-hash");
        });
    eventually([&] {
        auto state = c.get("/v1/decisions");
        return state.at("active_requests").u64() == 1 && state.at("queued_requests").u64() == 4;
    });
    std::jthread unload([&] { CHECK(c.post("/v1/unload", "{}").parse().at("status").str() == "unloaded"); });
    engine.backend.proceed.release();
    unload.join();
    CHECK(engine.backend.released.size() == 5 && engine.backend.released.front() == 1);
    CHECK(!engine.scheduler.stats().active_requests && !engine.scheduler.stats().queued_requests);
}

void sampler() {
    DynTempConfig cfg{.enabled = true};
    auto point = dynamic_temperature(std::array{1000.f, -1000.f}, cfg);
    CHECK(point.entropy == 0 && point.varentropy == 0 && point.effective_temp == cfg.min_temp);
    auto uniform = dynamic_temperature(std::array{1e20f, 1e20f, 1e20f, 1e20f}, cfg);
    CHECK(std::abs(uniform.entropy - std::log(4.0)) < 1e-14 && uniform.varentropy == 0 &&
          uniform.effective_temp == 1);
    std::vector<float> dense(21, 997);
    dense.front() = 1000;
    std::vector<LogitId> top;
    for (int i = 0; i < 21; ++i)
        top.emplace_back(dense[i], i);
    auto a = dynamic_temperature(dense, cfg);
    auto b = dynamic_temperature(top, cfg);
    double p = 1 / (1 + 20 * std::exp(-3.0)), q = (1 - p) / 20;
    CHECK(std::abs(a.entropy + p * std::log(p) + 20 * q * std::log(q)) < 1e-14);
    CHECK(std::abs(a.varentropy - 9 * p * (1 - p)) < 1e-14 && a.varentropy > cfg.high_varentropy);
    CHECK(a.entropy == b.entropy && a.varentropy == b.varentropy && a.effective_temp == b.effective_temp);
    CHECK(a.effective_temp > cfg.base_temp && a.effective_temp <= 1.125);
    cfg.base_temp = 10;
    CHECK(dynamic_temperature(top, cfg).effective_temp == cfg.max_temp);
    cfg.base_temp = 0.01;
    CHECK(dynamic_temperature(std::array{0.f, 0.f}, cfg).effective_temp == cfg.min_temp);
    CHECK(dynamic_temperature(std::span<const float>{}, cfg).effective_temp == cfg.base_temp);
    for (float x : {NAN, INFINITY, -INFINITY}) {
        top.back().first = x;
        CHECK(dynamic_temperature(top, cfg).effective_temp == cfg.base_temp);
        CHECK(dynamic_temperature(std::array{x, 0.f}, cfg).effective_temp == cfg.base_temp);
    }
    cfg.enabled = false;
    CHECK(dynamic_temperature(dense, cfg).effective_temp == cfg.base_temp);
    cfg.enabled = true;
    cfg.base_temp = 0;
    CHECK(dynamic_temperature(dense, cfg).effective_temp == 0);
}
} // namespace

std::optional<PrefixCache::LookupHit> policy_lookup(PrefixCache &cache, const PrefixFingerprint &fp,
                                                     std::span<const uint32_t> prompt, bool needs) {
    const uint32_t n = uint32_t(prompt.size());
    if (n < 2) return std::nullopt;
    auto r = cache.lookup_longest(fp, prompt.first(prefix_probe_length(n, needs)));
    CHECK(r);
    auto hit = std::move(*r);
    if (hit && prefix_retry_previous(n, needs, hit->matched_tokens, hit->snapshot->has_prediction)) {
        auto r2 = cache.lookup_longest(fp, prompt.first(n - 1));
        CHECK(r2);
        hit = std::move(*r2);
    }
    return hit;
}

uint64_t token_stream_hash(std::span<const uint32_t> ids) {
    uint64_t h = 1469598103934665603ULL;
    for (uint32_t id : ids) {
        for (int b = 0; b < 4; ++b) {
            h ^= uint8_t(id >> (8 * b));
            h *= 1099511628211ULL;
        }
    }
    return h;
}

PrefixSnapshot policy_snapshot(const PrefixFingerprint &fp, std::span<const uint32_t> toks, bool pred) {
    PrefixSnapshot s;
    s.fingerprint = fp;
    s.tokens.assign(toks.begin(), toks.end());
    s.seq_len = uint32_t(toks.size());
    s.has_prediction = pred;
    if (pred) {
        // Deterministic valid top-64 derived from prefix hash so identical
        // prefixes yield bit-identical predictions and top[0] anchor IDs.
        const uint64_t h = token_stream_hash(toks);
        for (size_t i = 0; i < 64; ++i)
            s.prediction_top[i] = {10.0f - float(i) * 0.125f,
                                   int32_t(h % 180000ULL + i * 2)}; // unique IDs < 180128 < 202048
        s.last_predicted_token = s.prediction_top[0].token_id;
    } else {
        s.last_predicted_token = int32_t(token_stream_hash(toks) % 180000ULL);
    }
    return s;
}

void prefix_http_policy() {
    namespace fs = std::filesystem;
    const auto tmp = fs::temp_directory_path() / ("ce-http-prefix-policy-" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp);
    struct Cleanup {
        fs::path p;
        ~Cleanup() { std::error_code e; fs::remove_all(p, e); }
    } cleanup{tmp};

    struct Case { uint32_t temp_x100; unsigned k; bool dyn; };
    const Case cases[] = {{0, 0, false}, {0, 1, false}, {100, 0, false}, {100, 1, false},
                          {100, 64, false}, {100, 65, false}, {0, 0, true}, {100, 64, true},
                          {100, 65, true}};
    unsigned verified = 0;
    for (uint32_t n : {1u, 156u, 256u, 257u, 1351u}) {
        std::vector<uint32_t> prompt(n);
        std::iota(prompt.begin(), prompt.end(), 17u);
        for (const auto &c : cases) {
            SpecOptions opt;
            opt.sampling.temperature = c.temp_x100 / 100.0f;
            opt.sampling.top_k = c.k;
            if (c.dyn)
                opt.sampling.temperature_for_row = [](const Prediction &) { return 0.8f; };
            const bool needs = opt.needs_logits();
            for (bool spill : {false, true}) {
                for (uint32_t limit : {512u, 37u}) {
                    const fs::path dir = tmp / ("s" + std::to_string(verified));
                    PrefixCacheConfig cfg{spill ? uint64_t(0) : (64ULL << 20), spill ? dir : fs::path()};
                    PrefixFingerprint fp{"m/test", QuantFormat::FRAC_Q4_256, KvFormat::Q4_g64,
                                         false, "", 256};
                    uint64_t computed_cold = 0;
                    {
                        PrefixCache cache(cfg);
                        uint32_t pos = 0;
                        uint32_t last_plan_earliest = n;
                        while (pos < n) {
                            auto plan = plan_prefix_chunk(pos, n, fp.block_tokens, limit, true, needs);
                            CHECK(plan.end > pos && plan.end <= n);
                            // draft_earliest must be boundary / last / prompt.size().
                            const uint32_t last = n - 1, boundary = last - last % fp.block_tokens;
                            uint32_t expected_earliest = n;
                            if (pos < boundary) expected_earliest = boundary;
                            else if (needs && pos < last) expected_earliest = last;
                            CHECK(plan.draft_earliest == expected_earliest);
                            if (plan.save == PrefixCheckpointSave::Boundary) CHECK(plan.end == boundary);
                            if (plan.save == PrefixCheckpointSave::Last) CHECK(plan.end == last && needs);
                            if (plan.save == PrefixCheckpointSave::FullEndpoint) CHECK(plan.end == n);
                            computed_cold += plan.end - pos;
                            const bool save_pred = plan.save == PrefixCheckpointSave::FullEndpoint;
                            auto snap = policy_snapshot(fp, std::span(prompt).first(plan.end), save_pred);
                            CHECK(cache.insert(std::move(snap)));
                            last_plan_earliest = plan.draft_earliest;
                            pos = plan.end;
                        }
                        CHECK(last_plan_earliest == n);
                        CHECK(computed_cold == n);

                        // Cold reference anchor from full prompt.
                        auto cold_anchor = policy_snapshot(fp, prompt, true).last_predicted_token;

                        // Repeat exact request using production probe policy.
                        auto hit = policy_lookup(cache, fp, prompt, needs);
                        uint32_t matched = hit ? hit->matched_tokens : 0;
                        uint64_t remaining_rows = 0;
                        int32_t repeat_anchor = -1;
                        if (hit && matched == n && hit->snapshot->has_prediction && !needs) {
                            // Zero GPU target forward passes; draw top[0] on host.
                            repeat_anchor = hit->snapshot->prediction_top[0].token_id;
                        } else {
                            // Restore `matched` tokens, run prefill policy on the suffix.
                            uint32_t p = matched;
                            while (p < n) {
                                auto plan = plan_prefix_chunk(p, n, fp.block_tokens, limit, true, needs);
                                remaining_rows += plan.end - p;
                                if (plan.save == PrefixCheckpointSave::FullEndpoint) {
                                    auto snap = policy_snapshot(fp, std::span(prompt).first(plan.end), true);
                                    repeat_anchor = snap.last_predicted_token;
                                }
                                p = plan.end;
                            }
                            if (remaining_rows == 0) remaining_rows = 0;
                            // Match runner: for needs_logits we computed N-1, final row produces anchor.
                            if (needs && n >= 1) repeat_anchor = policy_snapshot(fp, prompt, true).last_predicted_token;
                        }
                        if (needs) {
                            CHECK(matched == n - 1);
                            CHECK(remaining_rows == 1); // only 1 full-logit row recomputed on repeat!
                        } else if (n >= 2) {
                            CHECK(matched == n);
                            CHECK(remaining_rows == 0);
                            CHECK(hit && hit->snapshot->has_prediction);
                        } else {
                            CHECK(matched == 0);
                            CHECK(remaining_rows == 1);
                        }
                        CHECK(repeat_anchor == cold_anchor);
                    }

                    // Predictionless boundary at exact aligned N + shorter unaligned entry:
                    // !needs_logits must retry at N-1 and find the shorter entry (not fail).
                    if (n >= 2) {
                        PrefixCache pc({64ULL << 20, {}});
                        const uint32_t aligned_n = (n % 256 == 0) ? n : (n / 256) * 256;
                        if (aligned_n >= 256) {
                            auto b = policy_snapshot(fp, std::span(prompt).first(aligned_n), false);
                            CHECK(pc.insert(b));
                            const uint32_t shorter_len = aligned_n - 1;
                            auto shorter = policy_snapshot(fp, std::span(prompt).first(shorter_len), true);
                            CHECK(pc.insert(shorter));
                            auto h = policy_lookup(pc, fp, std::span(prompt).first(aligned_n), false);
                            CHECK(h && h->matched_tokens == shorter_len);
                            // Without any shorter entry it cleanly misses (nullopt, no exception).
                            pc.clear(true);
                            CHECK(pc.insert(b));
                            auto h2 = policy_lookup(pc, fp, std::span(prompt).first(aligned_n), false);
                            CHECK(!h2);
                        }
                    }
                    ++verified;
                }
            }
        }
    }
    CHECK(verified == 5 * 9 * 2 * 2);

    // P2.3: a 256-token request stores a complete prediction (FullEndpoint); a
    // later/concurrent 300-token request saving its 256-token Boundary checkpoint
    // (predictionless capture_prefix, as in engine_adapter.cpp) must never
    // overwrite that prediction in RAM or disk-spill tiers. Production lookup
    // policy must still return a full-N hit with the exact prediction.
    {
        const PrefixFingerprint fp{"m/p23", QuantFormat::FRAC_Q4_256, KvFormat::Q4_g64,
                                   false, "", 256};
        std::vector<uint32_t> prompt(300);
        std::iota(prompt.begin(), prompt.end(), 31u);
        for (int mode = 0; mode < 3; ++mode) {
            const fs::path dir = tmp / ("p23-" + std::to_string(mode));
            const uint64_t ram_budget = mode == 1 ? uint64_t(0) : (64ULL << 20);
            PrefixCacheConfig cfg{ram_budget, mode == 0 ? fs::path{} : dir};
            PrefixCache cache(cfg);

            auto plan256 = plan_prefix_chunk(0, 256, fp.block_tokens, 512, true, false);
            CHECK(plan256.end == 256 && plan256.save == PrefixCheckpointSave::FullEndpoint);
            auto full256 = policy_snapshot(fp, std::span(prompt).first(256), true);
            CHECK(cache.insert(full256));
            if (mode == 2) { // demote to spill tier before the boundary arrives
                CHECK(cache.spill_all());
                CHECK(cache.stats().ram_entries == 0 && cache.stats().spill_entries == 1);
            }

            bool saved_boundary = false;
            for (uint32_t pos = 0; pos < 300;) {
                auto plan = plan_prefix_chunk(pos, 300, fp.block_tokens, 256, true, false);
                if (plan.save == PrefixCheckpointSave::Boundary) {
                    CHECK(plan.end == 256);
                    auto b = policy_snapshot(fp, std::span(prompt).first(plan.end), false);
                    CHECK(!b.has_prediction);
                    CHECK(cache.insert(std::move(b)));
                    saved_boundary = true;
                    break;
                }
                CHECK(plan.end > pos);
                pos = plan.end;
            }
            CHECK(saved_boundary);

            auto h = policy_lookup(cache, fp, std::span(prompt).first(256), false);
            CHECK(h && h->matched_tokens == 256 && h->snapshot->has_prediction);
            CHECK(h->snapshot->last_predicted_token == full256.last_predicted_token);
            for (size_t i = 0; i < 64; ++i) {
                CHECK(h->snapshot->prediction_top[i].value == full256.prediction_top[i].value);
                CHECK(h->snapshot->prediction_top[i].token_id == full256.prediction_top[i].token_id);
            }
        }
    }
}

int main() {
    sampler();
    scheduler_concurrency();
    dynamic_prefill_chunk();
    unload_during_generation();
    const std::array<std::string, 3> stops{"世界", "STOP", "TOP"};
    StopBuffer split(stops);
    CHECK(split.push("hello 世", false) == "hello ");
    CHECK(split.push("界!", false).empty() && split.stopped);
    StopBuffer partial(stops);
    CHECK(partial.push("text S", false) == "text ");
    CHECK(partial.push("T", false).empty());
    CHECK(partial.push("O", true) == "STO" && !partial.stopped);
    StopBuffer first(stops);
    CHECK(first.push("STOP hidden", true).empty() && first.stopped);
    const std::array<std::string, 1> stop_ab{"ab"};
    StopBuffer shrunk(stop_ab);
    CHECK(shrunk.push("ba", false) == "b" && shrunk.push("ab", false) == "a" && shrunk.stopped);
    CHECK(shrunk.push("", false).empty() && shrunk.push("xyz", true).empty());
    Mock mock;
    mock.config.model.checkpoint_path = "/models/checkpoint/";
    CHECK(mock.config.model_id() == "checkpoint");
    mock.config.served_model_name = "mock"; // --served-model-name overrides the basename.
    CHECK(mock.config.model_id() == "mock");
    HttpServer server;
    register_openai_api(server, mock);
    register_anthropic_api(server, mock);
    CHECK(server.start("127.0.0.1", 0));
    Client c{server.bound_port()};
    CHECK(c.port != 0);
    openai(c, mock);
    hermes(c, mock);
    anthropic(c, mock);
    standby(c, mock);
    protocol(c);
    int idle = c.connect_local();
    CHECK(send(idle, "GET ", 4, MSG_NOSIGNAL) == 4);
    {
        std::vector<std::jthread> clients;
        for (int i = 0; i < 8; ++i)
            clients.emplace_back([c] { CHECK(c.get("/health").at("loaded").as<bool>()); });
    }
    int busy = c.connect_local();
    auto body = R"({"prompt":"wait-cancel"})"s;
    auto request =
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(body.size()) +
        "\r\n\r\n" + body;
    CHECK(send(busy, request.data(), request.size(), MSG_NOSIGNAL) == ssize_t(request.size()));
    CHECK(mock.generating.try_acquire_for(std::chrono::seconds(2)));
    auto start = std::chrono::steady_clock::now();
    server.stop();
    server.wait();
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(2));
    CHECK(mock.cancelled);
    close(busy);
    close(idle);
    prefix_http_policy();
    std::cout << "Serve API, dynamic temperature and HTTP prefix policy tests passed\n";
}
