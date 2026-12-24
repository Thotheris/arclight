#pragma once
#include <algorithm>
#include <span>
#include <string>

namespace ce::serve {
// The tokenizer hands us whole UTF-8 characters. Retain only a suffix
// that could still turn into a stop string on the next callback.
class StopBuffer {
    std::span<const std::string> stops;
    std::string pending;

  public:
    explicit StopBuffer(std::span<const std::string> sequences) : stops(sequences) {}
    bool stopped = false;
    std::string push(std::string piece, bool final) {
        if (stopped) return {};
        if (stops.empty()) return piece;
        pending += piece;
        auto end = std::string::npos;
        for (const auto &stop : stops) {
            if (stop.empty()) continue;
            end = std::min(end, pending.find(stop));
        }
        if (end != std::string::npos) {
            stopped = true;
            auto out = pending.substr(0, end);
            pending.clear();
            return out;
        }
        size_t cut = pending.size();
        if (!final)
            for (const auto &stop : stops) {
                if (stop.empty()) continue;
                size_t pos = pending.size() - std::min(pending.size(), stop.size() - 1);
                while ((pos = pending.find(stop.front(), pos)) < cut) {
                    if (stop.starts_with(std::string_view(pending).substr(pos))) {
                        cut = pos;
                        break;
                    }
                    ++pos;
                }
            }
        auto out = pending.substr(0, cut);
        pending.erase(0, cut);
        return out;
    }
};
} // namespace ce::serve
