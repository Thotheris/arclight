#pragma once

#include "serve/http_server.hpp"

namespace ce::serve {
void register_anthropic_api(HttpServer &server, IServeEngine &engine);
} // namespace ce::serve
