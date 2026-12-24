#include "serve/http_server.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <thread>

namespace ce::serve {
namespace {
using View = std::string_view;

bool write_all(int fd, View s) {
    while (!s.empty()) {
        auto n = send(fd, s.data(), s.size(), MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        s.remove_prefix(n);
    }
    return true;
}

View reason(int code) {
    switch (code) {
    case 200:
        return "OK";
    case 400:
        return "Bad Request";
    case 404:
        return "Not Found";
    case 413:
        return "Payload Too Large";
    case 503:
        return "Service Unavailable";
    default:
        return "Internal Server Error";
    }
}

void respond(int fd, const HttpResponse &r) {
    auto header = "HTTP/1.1 " + std::to_string(r.status) + " " + std::string(reason(r.status)) +
                  "\r\nConnection: close\r\nContent-Type: " + r.content_type +
                  "\r\nContent-Length: " + std::to_string(r.body.size()) + "\r\n\r\n";
    if (write_all(fd, header)) write_all(fd, r.body);
}

struct BadRequest {
    int status = 400;
};

bool token(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           View("!#$%&'*+-.^_`|~").find(c) != View::npos;
}

std::string lower(std::string s) {
    for (auto &c : s)
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    return s;
}

size_t size_field(View s, int base, size_t cap) {
    size_t n{};
    auto end = s.data() + s.size();
    auto r = std::from_chars(s.data(), end, n, base);
    if (s.empty() || r.ptr != end) throw BadRequest{};
    if (r.ec != std::errc{} || n > cap) throw BadRequest{413};
    return n;
}

std::pair<std::string, std::string> field(View s) {
    auto colon = s.find(':');
    if (!colon || colon == View::npos || !std::ranges::all_of(s.substr(0, colon), token)) throw BadRequest{};
    auto name = lower(std::string(s.substr(0, colon)));
    s.remove_prefix(colon + 1);
    for (unsigned char c : s)
        if ((c < 32 && c != '\t') || c == 127) throw BadRequest{};
    auto first = s.find_first_not_of(" \t");
    return {name,
            first == View::npos ? "" : std::string(s.substr(first, s.find_last_not_of(" \t") - first + 1))};
}

// Fixed receive buffer. Each byte is scanned once, including fragmented
// CRLF boundaries and requests composed of many small chunks.
struct Reader {
    int fd;
    char buffer[8192]{};
    View remaining{};
    size_t budget = HttpServer::max_header_bytes;

    void refill() {
        if (!remaining.empty()) return;
        ssize_t n;
        do {
            n = recv(fd, buffer, sizeof buffer, 0);
        } while (n < 0 && errno == EINTR);
        if (n <= 0) throw BadRequest{};
        remaining = View(buffer, n);
    }
    char byte() {
        refill();
        char c = remaining.front();
        remaining.remove_prefix(1);
        return c;
    }
    std::string line() {
        std::string s;
        for (;;) {
            if (budget < 2) throw BadRequest{413};
            char c = byte();
            --budget;
            if (c == '\r') {
                if (byte() != '\n') throw BadRequest{};
                --budget;
                return s;
            }
            if (c == '\n' || c == 0) throw BadRequest{};
            s += c;
        }
    }
    void append(std::string &out, size_t n) {
        while (n) {
            refill();
            size_t count = std::min(n, remaining.size());
            out += remaining.substr(0, count);
            remaining.remove_prefix(count);
            n -= count;
        }
    }

    void chunked(std::string &out) {
        size_t trailer_budget = budget;
        for (;;) {
            budget = HttpServer::max_header_bytes;
            auto chunk = line();
            View chunk_view = chunk;
            auto size_end = chunk_view.find_first_not_of("0123456789abcdefABCDEF");
            View size = size_end == View::npos ? chunk_view : chunk_view.substr(0, size_end);
            // Ignore well-formed chunk extensions, counting their leading BWS too.
            View ext = chunk_view.substr(size.size());
            if (ext.size() > trailer_budget) throw BadRequest{413};
            trailer_budget -= ext.size();
            auto skip_bws = [](View &v) {
                while (!v.empty() && (v.front() == ' ' || v.front() == '\t'))
                    v.remove_prefix(1);
            };
            auto take_token = [](View &v) {
                if (v.empty() || !token(v.front())) throw BadRequest{};
                while (!v.empty() && token(v.front()))
                    v.remove_prefix(1);
            };
            while (!ext.empty()) {
                skip_bws(ext);
                if (ext.empty() || ext.front() != ';') throw BadRequest{};
                ext.remove_prefix(1);
                skip_bws(ext);
                take_token(ext);
                View after = ext;
                skip_bws(after);
                if (after.starts_with('=')) {
                    after.remove_prefix(1);
                    skip_bws(after);
                    if (after.starts_with('"')) {
                        after.remove_prefix(1);
                        for (;;) {
                            if (after.empty()) throw BadRequest{};
                            if (after.front() == '"') {
                                after.remove_prefix(1);
                                break;
                            }
                            if (after.front() == '\\') {
                                after.remove_prefix(1);
                                if (after.empty()) throw BadRequest{};
                            }
                            unsigned char c = static_cast<unsigned char>(after.front());
                            if ((c < 32 && c != '\t') || c == 127) throw BadRequest{};
                            after.remove_prefix(1);
                        }
                    } else {
                        take_token(after);
                    }
                    ext = after;
                }
            }
            size_t n = size_field(size, 16, HttpServer::max_body_bytes - out.size());
            if (!n) break;
            append(out, n);
            if (byte() != '\r' || byte() != '\n') throw BadRequest{};
        }
        budget = trailer_budget;
        for (;;) {
            auto s = line();
            if (s.empty()) break;
            auto name = field(s).first;
            if (name == "content-length" || name == "transfer-encoding" || name == "host") throw BadRequest{};
        }
    }

    HttpRequest read() {
        HttpRequest req;
        auto first = line();
        auto space = first.find(' ');
        if (!space || space == std::string::npos || !first.ends_with(" HTTP/1.1") ||
            first.size() <= space + 10)
            throw BadRequest{};
        req.method = first.substr(0, space);
        req.path = first.substr(space + 1, first.size() - space - 10);
        if (!std::ranges::all_of(req.method, token) || !req.path.starts_with('/') ||
            std::ranges::any_of(req.path, [](unsigned char c) { return c <= 32 || c == 127 || c == '#'; }))
            throw BadRequest{};
        req.path.resize(std::min(req.path.size(), req.path.find('?')));
        for (;;) {
            auto s = line();
            if (s.empty()) break;
            auto [name, value] = field(s);
            auto [it, inserted] = req.headers.emplace(name, value);
            if (!inserted) {
                if (name == "host" || name == "content-length" || name == "transfer-encoding")
                    throw BadRequest{};
                it->second += ", " + value;
            }
        }
        if (req.headers["host"].empty() || req.headers["host"].find_first_of(" \t,") != std::string::npos)
            throw BadRequest{};
        auto len = req.headers.find("content-length");
        auto te = req.headers.find("transfer-encoding");
        if (te != req.headers.end() && (len != req.headers.end() || lower(te->second) != "chunked"))
            throw BadRequest{};
        size_t n = len == req.headers.end() ? 0 : size_field(len->second, 10, HttpServer::max_body_bytes);
        if (auto it = req.headers.find("expect"); it != req.headers.end()) {
            if (lower(it->second) != "100-continue" || !write_all(fd, "HTTP/1.1 100 Continue\r\n\r\n"))
                throw BadRequest{};
        }
        if (te != req.headers.end())
            chunked(req.body);
        else
            append(req.body, n);
        return req;
    }
};
} // namespace

bool SseWriter::cancelled() const {
    if (stop_ && stop_->load()) return true;
    // A request may half-close its write side while still reading the response.
    pollfd socket{fd_, 0, 0};
    return poll(&socket, 1, 0) > 0 && (socket.revents & (POLLERR | POLLHUP | POLLNVAL));
}

bool SseWriter::begin_sse() {
    if (started_) return false;
    started_ = true;
    return write_all(fd_, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                          "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n");
}

bool SseWriter::send_event(View event, View data) {
    if (!started_ || event.find_first_of("\r\n") != View::npos || data.find_first_of("\r\n") != View::npos)
        return false;
    std::string chunk;
    if (!event.empty()) chunk = "event: " + std::string(event) + "\n";
    chunk += "data: ";
    chunk += data;
    chunk += "\n\n";
    char hex[2 * sizeof(size_t)];
    auto end = std::to_chars(hex, hex + sizeof hex, chunk.size(), 16).ptr;
    return write_all(fd_, std::string(hex, end) + "\r\n" + chunk + "\r\n");
}

struct HttpServer::Impl {
    std::shared_mutex lifecycle;
    std::map<std::pair<std::string, std::string>, Handler> routes;
    int listener = -1, wake[2] = {-1, -1};
    uint16_t port = 0;
    std::atomic<bool> stopping{false};
    std::mutex clients;
    std::vector<int> active;
    std::vector<std::thread> workers;

    void serve(int fd) const {
        SseWriter writer(fd, &stopping);
        try {
            auto req = Reader{fd}.read();
            auto route = routes.find({req.method, req.path});
            if (route == routes.end()) throw BadRequest{404};
            auto response = route->second(req, writer);
            if (writer.started())
                write_all(fd, "0\r\n\r\n");
            else
                respond(fd, response);
        } catch (BadRequest e) {
            respond(fd, {e.status, "text/plain", std::string(reason(e.status))});
        } catch (...) {
            if (!writer.started()) respond(fd, {500, "text/plain", "Internal Server Error"});
        }
    }

    void run(size_t index) {
        pollfd fds[]{{listener, POLLIN, 0}, {wake[0], POLLIN, 0}};
        while (!stopping) {
            if (poll(fds, 2, -1) < 0) {
                if (errno == EINTR) continue;
                return;
            }
            if (fds[1].revents || stopping) return;
            int fd = accept4(listener, nullptr, nullptr, SOCK_CLOEXEC);
            if (fd < 0) {
                if (errno == EAGAIN || errno == EINTR || errno == ECONNABORTED) continue;
                return;
            }
            {
                std::lock_guard lock(clients);
                if (stopping) {
                    close(fd);
                    return;
                }
                active[index] = fd;
            }
            timeval timeout{30, 0};
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout);
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof timeout);
            int one = 1;
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
            serve(fd);
            std::lock_guard lock(clients);
            active[index] = -1;
            close(fd);
        }
    }

    void cleanup() {
        for (auto &worker : workers)
            worker.join();
        workers.clear();
        std::lock_guard lock(clients);
        for (auto fd : {&listener, &wake[0], &wake[1]})
            if (*fd >= 0) close(std::exchange(*fd, -1));
        port = 0;
    }
};

HttpServer::HttpServer(size_t workers) : impl_(std::make_unique<Impl>()) {
    if (!workers) throw std::invalid_argument("expected HTTP workers");
    impl_->active.assign(workers, -1);
}
HttpServer::~HttpServer() {
    stop();
    wait();
}

void HttpServer::route(std::string method, std::string path, Handler handler, bool exclusive) {
    if (impl_->listener >= 0) throw std::logic_error("register routes before start");
    impl_->routes[{std::move(method), std::move(path)}] =
        [this, exclusive, handler = std::move(handler)](const HttpRequest &r, SseWriter &writer) {
            if (exclusive) {
                std::unique_lock lock(impl_->lifecycle);
                return writer.cancelled() ? HttpResponse{} : handler(r, writer);
            }
            std::shared_lock lock(impl_->lifecycle);
            return writer.cancelled() ? HttpResponse{} : handler(r, writer);
        };
}

Result<void> HttpServer::start(std::string host, uint16_t port) {
    auto &s = *impl_;
    if (s.listener >= 0) return Error::make(ErrorCode::InvalidArgument, "server", "already started");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1)
        return Error::make(ErrorCode::InvalidArgument, "host", "expected IPv4 address");
    s.stopping = false;
    int yes = 1;
    socklen_t length = sizeof addr;
    s.listener = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (s.listener < 0 || pipe2(s.wake, O_CLOEXEC | O_NONBLOCK) ||
        setsockopt(s.listener, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes) ||
        bind(s.listener, reinterpret_cast<sockaddr *>(&addr), length) || listen(s.listener, 64) ||
        getsockname(s.listener, reinterpret_cast<sockaddr *>(&addr), &length)) {
        auto error = Error::make(ErrorCode::IoError, "listen", std::strerror(errno));
        s.cleanup();
        return error;
    }
    s.port = ntohs(addr.sin_port);
    try {
        for (size_t i = 0; i < s.active.size(); ++i)
            s.workers.emplace_back([&s, i] { s.run(i); });
    } catch (const std::exception &e) {
        stop();
        wait();
        return Error::make(ErrorCode::IoError, "workers", e.what());
    }
    return {};
}

uint16_t HttpServer::bound_port() const { return impl_->port; }

void HttpServer::stop() {
    auto &s = *impl_;
    std::lock_guard lock(s.clients);
    if (s.stopping.exchange(true) || s.listener < 0) return;
    // Leave the pipe readable for all pollers. Interrupt blocked recv/send too.
    while (write(s.wake[1], "x", 1) < 0 && errno == EINTR) {
    }
    shutdown(s.listener, SHUT_RDWR);
    for (int fd : s.active)
        if (fd >= 0) shutdown(fd, SHUT_RDWR);
}

void HttpServer::wait() { impl_->cleanup(); }

} // namespace ce::serve
