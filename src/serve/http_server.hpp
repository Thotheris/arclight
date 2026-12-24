#pragma once

#include "ce/status.hpp"
#include "serve/sampler_dyn.hpp"

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <vector>

namespace ce::serve {

struct ServeGenerateRequest {
    std::vector<uint32_t> prompt_tokens;
    uint32_t max_tokens = 4096;
    float temperature = 0.0f;
    uint32_t top_k = 64;
    double top_p = 0.95;
    uint64_t seed = 0;
    DynTempConfig dyn_temp{};
    std::vector<std::string> stop_sequences;
    bool use_speculative = true;
    std::function<bool()> cancelled{}; // polled only by the calling HTTP worker
};
struct ServeTokenEvent {
    int32_t token_id = -1;
    std::string text_piece;
    bool is_eos = false;
};
struct ServeGenerateResult {
    std::vector<int32_t> token_ids;
    std::string full_text;
    uint32_t prompt_tokens = 0;
    uint32_t completion_tokens = 0;
    uint32_t prefix_cached_tokens = 0;
    std::string finish_reason = "stop";
    double ttft_ms = 0.0;
    double decode_tok_s = 0.0;
    double accept_tau = 1.0;
    std::string token_sha256{};
};
struct ServeLoadRequest {
    std::string checkpoint_path;
    std::string drafter_path;
    std::string kv_format;
    uint32_t tree_width = 0; // zero inherits the configured width
};
struct ServeDecisionsSnapshot {
    bool loaded = false;
    std::string model_id;
    std::string quant_format;
    std::string kv_format;
    std::string drafter_id;
    uint32_t tree_width = 0;
    uint64_t vram_used_bytes = 0;
    uint64_t vram_total_bytes = 0;
    uint64_t requests_served = 0;
    uint64_t prefix_ram_hits = 0;
    uint64_t prefix_spill_hits = 0;
    uint64_t prefix_misses = 0;
    double last_ttft_ms = 0.0;
    double last_decode_tok_s = 0.0;
    double mean_accept_tau = 1.0;
    double last_accept_tau = 1.0;
    std::string last_token_sha256{};
    uint64_t device_vram_used_bytes = 0;
    uint32_t last_completion_tokens = 0, last_decode_steps = 0;
    uint32_t active_requests = 0, queued_requests = 0;
    double aggregate_tok_s = 0;
};

class IServeEngine {
  public:
    virtual ~IServeEngine() = default;
    virtual bool is_loaded() const = 0;
    virtual std::string model_id() const = 0;
    virtual Result<void> load(const ServeLoadRequest &req) = 0;
    virtual Result<void> unload() = 0;
    // Chat prompts include BOS. Preserve special tokens and avoid a second BOS.
    virtual Result<std::vector<uint32_t>> encode(std::string_view text) const = 0;
    virtual Result<std::string> decode(std::span<const int32_t> ids) const = 0;
    // Emit decoded UTF-8 (including assistant framing) synchronously. Honor
    // stop sequences before emitting text and cancel promptly on false.
    virtual Result<ServeGenerateResult>
    generate(const ServeGenerateRequest &req,
             const std::function<bool(const ServeTokenEvent &)> &on_token) = 0;
    virtual ServeDecisionsSnapshot decisions() const = 0;
};

struct HttpRequest {
    std::string method, path, body;
    std::map<std::string, std::string, std::less<>> headers; // lowercase keys
};
struct HttpResponse {
    int status = 200;
    std::string content_type = "application/json";
    std::string body;
};

class SseWriter {
  public:
    explicit SseWriter(int fd, const std::atomic<bool> *stop = nullptr) : fd_(fd), stop_(stop) {}
    bool cancelled() const;
    bool begin_sse();
    bool send_event(std::string_view event_name, std::string_view data_json);
    bool send_data(std::string_view data_json) { return send_event({}, data_json); }
    bool started() const { return started_; }

  private:
    int fd_;
    const std::atomic<bool> *stop_;
    bool started_ = false;
};

class HttpServer {
  public:
    static constexpr size_t max_header_bytes = 32 * 1024;
    static constexpr size_t max_body_bytes = 8 * 1024 * 1024;
    using Handler = std::function<HttpResponse(const HttpRequest &, SseWriter &)>;

    explicit HttpServer(size_t workers = 16);
    ~HttpServer();
    // Register before start. One request per connection. Exclusive routes
    // (load and unload) wait for all concurrent handlers on this server.
    void route(std::string method, std::string path, Handler handler, bool exclusive = false);
    [[nodiscard]] Result<void> start(std::string host, uint16_t port);
    uint16_t bound_port() const;
    void stop(); // Nonblocking. wait() or destruction joins active handlers.
    void wait();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ce::serve
