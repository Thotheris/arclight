#include "serve/anthropic_api.hpp"
#include "serve/engine_adapter.hpp"
#include "serve/openai_api.hpp"
#include <charconv>
#include <cmath>
#include <csignal>
#include <iostream>

int main(int argc, char **argv) try {
    using namespace ce::serve;
    ServeConfig config;
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    bool standby = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto value = [&]() -> std::string_view {
            if (++i >= argc) throw std::invalid_argument("missing value for " + arg);
            return argv[i];
        };
        auto number = [&](auto &n) {
            auto v = value();
            auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), n);
            if (ec != std::errc{} || end != v.data() + v.size())
                throw std::invalid_argument("bad value for " + arg);
        };
        if (arg == "--checkpoint")
            config.model.checkpoint_path = value();
        else if (arg == "--served-model-name") {
            config.served_model_name = value();
            if (config.served_model_name.empty()) throw std::invalid_argument("empty served model name");
        } else if (arg == "--drafter")
            config.model.drafter_path = value();
        else if (arg == "--kv")
            config.model.kv_format = value();
        else if (arg == "--max-concurrent")
            number(config.max_concurrent);
        else if (arg == "--max-slot-context")
            number(config.max_slot_context);
        else if (arg == "--prefill-chunk")
            number(config.prefill_chunk);
        else if (arg == "--tree-width")
            number(config.model.tree_width);
        else if (arg == "--tree-temp")
            number(config.tree_temp);
        else if (arg == "--ze")
            config.ze = true;
        else if (arg == "--suffix-copy")
            config.suffix_copy = true;
        else if (arg == "--prefix-spill-dir")
            config.prefix.spill_dir = value();
        else if (arg == "--prefix-ram-gb") {
            uint32_t gb;
            number(gb);
            config.prefix.ram_budget_bytes = uint64_t(gb) << 30;
        } else if (arg == "--host")
            host = value();
        else if (arg == "--port")
            number(port);
        else if (arg == "--start-unloaded")
            standby = true;
#if CE_ENABLE_TELEMETRY
        else if (arg == "--tap-socket")
            config.tap_socket = value();
#endif
        else
            throw std::invalid_argument("unknown option " + arg);
    }
    if (!config.max_concurrent || config.max_concurrent > 8)
        throw std::invalid_argument("--max-concurrent must be 1..8");
    if (config.max_slot_context < 4096 || config.max_slot_context > 1048576)
        throw std::invalid_argument("--max-slot-context must be 4096..1048576");
    if (!config.prefill_chunk || config.prefill_chunk > 1024 || config.prefill_chunk % 256)
        throw std::invalid_argument("--prefill-chunk must be a multiple of 256 in 256..1024");
    if (!std::isfinite(config.tree_temp) || config.tree_temp <= 0)
        throw std::invalid_argument("tree temperature must be positive");
    // All worker threads inherit the mask. Shutdown runs in normal thread context.
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGINT);
    sigaddset(&signals, SIGTERM);
    if (pthread_sigmask(SIG_BLOCK, &signals, nullptr)) throw std::runtime_error("signal mask");
    ServeEngine engine(std::move(config));
    if (!standby)
        if (auto r = engine.load({}); !r) throw r.error();
    HttpServer server;
    register_openai_api(server, engine);
    register_anthropic_api(server, engine);
    if (auto r = server.start(host, port); !r) throw r.error();
    std::cerr << "Listening on " << host << ':' << server.bound_port() << '\n';
    int signal;
    if (sigwait(&signals, &signal)) throw std::runtime_error("sigwait");
    server.stop();
    server.wait();
    if (auto r = engine.unload(); !r) throw r.error();
    return 0;
} catch (const ce::Error &e) {
    std::cerr << e.format() << '\n';
    return 1;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
