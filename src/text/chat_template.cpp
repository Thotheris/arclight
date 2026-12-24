#include "text/chat_template.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <ctime>
#include <set>
#include <unordered_map>
#include <stdexcept>

namespace ce::text {
namespace {
using View = std::string_view;
constexpr View header = "<|start|>assistant";
constexpr View message = "<|message|>";
constexpr View eom = "<|eom|>";
constexpr View eot = "<|eot|>";

// Literal portions of Muse Glimmer 1.5 chat_template.jinja.
constexpr View tool_intro =
    R"glimmer(In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
)glimmer";

constexpr View tool_examples = R"glimmer(

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.)glimmer";

constexpr View recipient_intro = R"glimmer(Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
)glimmer";

constexpr View recipient_tail =
    R"glimmer(- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", )glimmer";

void replace(std::string &s, View from, View to) {
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != View::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}
} // namespace

std::string escape_chat_text(View text) {
    std::string out(text);
    replace(out, "<|", "< |");
    replace(out, "<image>", "< image>");
    replace(out, "<video>", "< video>");
    return out;
}

namespace {
std::string escape_header(View text) {
    auto s = escape_chat_text(text);
    replace(s, "\r", " ");
    replace(s, "\n", " ");
    return s;
}

std::string attribute(View text) {
    auto s = escape_header(text);
    replace(s, "&", "&amp;");
    replace(s, "\"", "&quot;");
    replace(s, "'", "&#39;");
    replace(s, "<", "&lt;");
    replace(s, ">", "&gt;");
    return s;
}

std::string content(const ChatMessage &m) {
    if (m.parts.empty()) return escape_chat_text(m.content);
    std::string s;
    for (const auto &part : m.parts) {
        auto &type = part.type;
        if (type == "image" || type == "input_image" || type == "image_url")
            s += "<|patch|>";
        else if (type == "video" || type == "input_video" || type == "video_url")
            s += "<|video|>";
        else if (type == "text" || type == "input_text" || type == "output_text")
            s += escape_chat_text(part.text);
    }
    return s;
}

// HF's tojson uses json.dumps(ensure_ascii=False), including the spaces.
std::string quote(View text) {
    constexpr char hex[] = "0123456789abcdef";
    std::string s = "\"";
    for (unsigned char c : text) {
        auto pos = View("\"\\\b\f\n\r\t").find(c);
        if (pos != View::npos) {
            s += '\\';
            s += "\"\\bfnrt"[pos];
        } else if (c < 32) {
            s += "\\u00";
            s += hex[c >> 4];
            s += hex[c & 15];
        } else
            s += char(c);
    }
    return s + '"';
}

} // namespace

std::string to_json(const ChatValue &v) {
    return std::visit(
        [](const auto &x) -> std::string {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_same_v<T, std::nullptr_t>)
                return "null";
            else if constexpr (std::is_same_v<T, bool>)
                return x ? "true" : "false";
            else if constexpr (std::is_same_v<T, int64_t>)
                return std::to_string(x);
            else if constexpr (std::is_same_v<T, double>) {
                if (!std::isfinite(x)) throw std::invalid_argument("non-finite JSON value");
                char buf[64];
                auto format = (std::abs(x) >= 1e16 || (x != 0 && std::abs(x) < 1e-4))
                                  ? std::chars_format::scientific
                                  : std::chars_format::fixed;
                auto result = std::to_chars(buf, buf + sizeof buf, x, format);
                std::string number(buf, result.ptr);
                if (number.find_first_of(".e") == std::string::npos) number += ".0";
                return number;
            } else if constexpr (std::is_same_v<T, std::string>)
                return quote(x);
            else {
                constexpr bool object = std::is_same_v<T, ChatValue::Object>;
                std::string s = object ? "{" : "[";
                for (const auto &item : x) {
                    if (s.size() > 1) s += ", ";
                    if constexpr (object)
                        s += quote(item.first) + ": " + to_json(item.second);
                    else
                        s += to_json(item);
                }
                return s + (object ? "}" : "]");
            }
        },
        v.value);
}

namespace {
std::string atem(const ToolCall &call) {
    auto s = "<atem:function_calls>\n<atem:invoke name=\"" + attribute(call.name) + "\">\n";
    for (const auto &[key, value] : call.arguments) {
        s += "<atem:parameter name=\"" + attribute(key) + "\">";
        auto text = std::get_if<std::string>(&value.value);
        s += escape_chat_text(text ? *text : to_json(value));
        s += "</atem:parameter>\n";
    }
    return s + "</atem:invoke>\n</atem:function_calls>";
}

std::string function_line(const FunctionDefinition &fn, const std::string &name, bool deferred,
                          bool names_only) {
    ChatValue::Object line{{"name", name}};
    if (deferred) {
        auto desc = names_only ? "" : fn.description + " ";
        line.emplace_back("description", desc + "[deferred: use tool_search to load full schema]");
        line.emplace_back("defer_loading", true);
    } else {
        auto p = fn.parameters;
        if (p.empty()) p = {{"type", "object"}, {"properties", ChatValue::Object{}}};
        if (std::none_of(p.begin(), p.end(), [](auto &kv) { return kv.first == "additionalProperties"; }))
            p.emplace_back("additionalProperties", false);
        line.emplace_back("description", fn.description);
        line.emplace_back("parameters", std::move(p));
    }
    return "\n" + escape_chat_text(to_json(std::move(line)));
}

std::string definitions(const ChatOptions &o, std::set<std::string> &recipients) {
    bool loose = false;
    std::string meta, fns;
    for (const auto &tool : o.tools) {
        if (auto fn = std::get_if<FunctionDefinition>(&tool)) {
            if (!loose) {
                recipients.insert("[func_name] (e.g., " + fn->name + ")");
                meta += "\n{\"name\": \"\", \"description\": \"\"}";
                loose = true;
            }
            fns += function_line(*fn, fn->name, fn->defer_loading.value_or(false), o.deferred_name_only);
            continue;
        }
        auto &ns = std::get<ToolNamespace>(tool);
        recipients.insert(ns.name + ".*");
        auto desc = ns.description;
        if (ns.defer_loading) {
            if (o.deferred_name_only)
                desc = "[deferred: use tool_search to load descriptions and schemas]";
            else
                desc += (desc.empty() ? "" : std::string(" ")) +
                        "[deferred: use tool_search to discover functions]";
        }
        ChatValue::Object entry{{"name", ns.name}, {"description", desc}};
        if (ns.defer_loading) entry.emplace_back("has_deferred_functions", true);
        meta += "\n" + escape_chat_text(to_json(std::move(entry)));
        // Explicit false is eager in a deferred namespace only for mixed flags.
        bool mixed =
            std::any_of(ns.tools.begin(), ns.tools.end(), [](auto &fn) { return fn.defer_loading != false; });
        for (const auto &fn : ns.tools) {
            bool eager = mixed && fn.defer_loading == false;
            if (!ns.defer_loading || eager || o.deferred_name_only) {
                bool defer = ns.defer_loading ? !eager : fn.defer_loading.value_or(false);
                fns += function_line(fn, ns.name + "." + fn.name, defer, o.deferred_name_only);
            }
        }
    }
    std::string s(tool_intro);
    s += "// Tool metadata" + meta + "\n// Function schemas" + fns;
    s += tool_examples;
    return s;
}

std::string today() {
    auto now = std::time(nullptr);
    std::tm local{};
    char date[16];
    if (!localtime_r(&now, &local) || !std::strftime(date, sizeof date, "%Y-%m-%d", &local))
        throw std::invalid_argument("cannot determine local date");
    return date;
}

std::string system_prompt(std::string instructions, const ChatOptions &o) {
    replace(instructions, "Reasoning effort", "Reasoning strength");
    replace(instructions, "Reasoning Effort", "Reasoning Strength");
    replace(instructions, "reasoning effort", "reasoning strength");
    replace(instructions, "REASONING EFFORT", "REASONING STRENGTH");
    std::string s = "<|begin_of_text|><|start|>system<|message|>"
                    "You are an open source large language model trained by Meta Superintelligence Labs";
    s += "\n\nKnowledge cutoff: " + o.cutoff_date + ".";
    auto date = o.current_date ? *o.current_date : today();
    if (!date.empty()) s += "\n\nCurrent date: " + date + ".";
    if (!instructions.empty()) s += "\n\n" + instructions;
    std::set<std::string> recipients;
    if (!o.tools.empty()) s += "\n\n" + definitions(o, recipients);
    if (o.response_schema)
        s += "\n\nIn your final response to the user's latest message the output must adhere to the "
             "following json schema: " +
             escape_chat_text(to_json(*o.response_schema));
    for (auto &c : instructions)
        if (c >= 'A' && c <= 'Z') c += 32;
    int strength = static_cast<int>(o.reasoning_strength);
    if (strength != 8 && strength != 32 && strength != 256 && strength != 512)
        throw std::invalid_argument("unsupported reasoning strength");
    if (instructions.find("reasoning strength:") == std::string::npos)
        s += "\n\nReasoning strength: " + std::to_string(strength) + ".";
    s += "\n\n";
    s += recipient_intro;
    if (!o.tools.empty()) s += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    s += recipient_tail;
    for (auto &name : recipients)
        s += "\"" + escape_header(name) + "\", ";
    return s + "\"user\".<|eot|>";
}

void assistant(std::string &out, const ChatMessage &m, bool continues) {
    auto emit = [&](View to, View body, bool end) {
        out += header;
        out += " to=" + escape_header(to);
        out += message;
        out += body;
        out += end ? eot : eom;
    };
    auto &reasoning = m.reasoning_content.empty() ? m.reasoning : m.reasoning_content;
    if (!reasoning.empty()) emit("self", escape_chat_text(reasoning), false);
    auto body = content(m);
    if (!m.tool_calls.empty()) {
        if (!body.empty()) emit("commentary", body, false);
        for (const auto &call : m.tool_calls)
            emit(call.name, atem(call), !continues && &call == &m.tool_calls.back());
    } else if (!body.empty() || reasoning.empty()) {
        auto to = m.recipient.empty() ? "user" : m.recipient;
        emit(to, body, to == "user" || (to != "self" && to != "commentary" && m.end_turn));
    }
}

} // namespace

Result<std::string> render_chat(std::span<const ChatMessage> messages, const ChatOptions &o) {
    try {
        size_t first = 0;
        std::string instructions;
        if (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer"))
            instructions = content(messages[first++]);
        std::string s = system_prompt(instructions, o);
        // Single-pass last-occurrence-wins lookup built once for all tool calls
        // (matches scanning every message's tool_calls in order per tool message).
        std::unordered_map<View, View> tool_names;
        for (const auto &msg : messages)
            for (const auto &call : msg.tool_calls)
                if (call.id) tool_names[*call.id] = call.name;
        for (size_t i = first; i < messages.size(); ++i) {
            const auto &m = messages[i];
            if (m.role == "assistant") {
                assistant(s, m, i + 1 < messages.size() && messages[i + 1].role == "assistant");
            } else if (m.role == "tool") {
                auto name = m.name;
                if (name.empty() && m.tool_call_id) {
                    name = *m.tool_call_id;
                    if (auto it = tool_names.find(*m.tool_call_id); it != tool_names.end())
                        name = it->second;
                }
                if (name.empty()) throw std::invalid_argument("tool has no name or matching tool_call_id");
                s += "<|start|>tool " + escape_header(name) + "<|message|><tool_output name=\"" +
                     attribute(name) + "\">\n" + content(m) + "\n</tool_output><|eot|>";
            } else if (m.role == "user" || m.role == "system" || m.role == "developer") {
                s += "<|start|>" + m.role + "<|message|>";
                if (m.role == "user" && m.render_timestamp && !m.timestamp.empty())
                    s += "[" + escape_header(m.timestamp) + "] ";
                s += content(m);
                s += eot;
            }
        }
        if (o.add_generation_prompt) s += header;
        return s;
    } catch (const std::invalid_argument &e) {
        return Error::make(ErrorCode::InvalidArgument, "chat", e.what());
    }
}

namespace {
View left_trim(View s) {
    auto i = s.find_first_not_of(" \r\n\t");
    return i == View::npos ? View{} : s.substr(i);
}

bool consume(View &s, View prefix) {
    if (!s.starts_with(prefix)) return false;
    s.remove_prefix(prefix.size());
    return true;
}

bool named_tag(View &s, View prefix, std::string &name) {
    if (!consume(s, prefix)) return false;
    auto end = s.find("\">");
    if (!end || end == View::npos || s.find('"') != end) return false;
    name = s.substr(0, end);
    s.remove_prefix(end + 2);
    replace(name, "&quot;", "\"");
    replace(name, "&#39;", "'");
    replace(name, "&lt;", "<");
    replace(name, "&gt;", ">");
    replace(name, "&amp;", "&");
    return true;
}

// Parameter bodies are verbatim text, not XML. Do not strip or entity-decode.
bool parse_atem(View s, View recipient, AssistantOutput &output) {
    constexpr View close = "</atem:parameter>";
    if (!consume(s, "<atem:function_calls>")) return false;
    const View base = s;
    const size_t n = base.size() + 1;
    std::vector<char> failed_calls(n, 0), failed_params(n, 0);
    std::vector<ToolCall> calls;
    auto offset = [&](View v) { return base.size() - v.size(); };
    auto parse = [&](auto &self, View t, bool in_invoke, ToolCall *call) -> bool {
        View u = left_trim(t);
        size_t pos = offset(u);
        auto &failed = in_invoke ? failed_params[pos] : failed_calls[pos];
        if (failed) return false;
        bool ok = false;
        if (!in_invoke) {
            if (consume(u, "</atem:function_calls>")) {
                ok = !calls.empty() && left_trim(u).empty();
            } else {
                ToolCall next;
                ok = named_tag(u, "<atem:invoke name=\"", next.name) &&
                     (recipient.empty() || recipient == "tool" || next.name == recipient) &&
                     self(self, u, true, &next);
            }
        } else if (consume(u, "</atem:invoke>")) {
            calls.push_back(*call);
            ok = self(self, u, false, nullptr);
            if (!ok) calls.pop_back();
        } else {
            std::string key;
            if (named_tag(u, "<atem:parameter name=\"", key)) {
                View body = u;
                for (auto at = body.find(close); at != View::npos;
                     at = body.find(close, at + close.size())) {
                    call->arguments.emplace_back(key, std::string(body.substr(0, at)));
                    if (self(self, body.substr(at + close.size()), true, call)) {
                        ok = true;
                        break;
                    }
                    call->arguments.pop_back();
                }
            }
        }
        if (!ok) failed = 1;
        return ok;
    };
    if (!parse(parse, base, false, nullptr)) return false;
    for (auto &call : calls)
        output.tool_calls.push_back(std::move(call));
    return true;
}
} // namespace

Result<void> AssistantParser::frame(View text) {
    auto s = left_trim(text);
    bool anchored = consume(s, header);
    s = left_trim(s);
    View to;
    if (consume(s, "to=")) {
        auto end = s.find(message);
        if (end == View::npos || end == 0)
            return Error::make(ErrorCode::InvalidArgument, "assistant", "incomplete recipient");
        to = s.substr(0, end);
        s.remove_prefix(end + message.size());
    } else if (anchored) {
        return Error::make(ErrorCode::InvalidArgument, "assistant", "missing recipient");
    } else if (!s.starts_with("<atem:function_calls>")) {
        output_.content += text;
        return {};
    }
    if (to == "self")
        output_.reasoning += s;
    else if (to == "commentary")
        output_.commentary += s;
    else if (to == "user")
        output_.content += s;
    else if (!parse_atem(left_trim(s), to, output_))
        return Error::make(ErrorCode::InvalidArgument, "assistant", "malformed or misrouted tool call");
    return {};
}

Result<void> AssistantParser::push(View chunk) {
    pending_ += chunk;
    // Both delimiters are seven bytes. Revisit only the possible split suffix.
    size_t start = 0;
    for (; scan_ + eom.size() <= pending_.size(); ++scan_) {
        auto tail = View(pending_).substr(scan_);
        if (!(tail.starts_with(eom) || tail.starts_with(eot))) continue;
        auto status = frame(View(pending_).substr(start, scan_ - start));
        if (!status) return status;
        start = scan_ + eom.size();
        scan_ = start - 1;
    }
    pending_.erase(0, start);
    scan_ -= start;
    return {};
}

Result<AssistantOutput> AssistantParser::finish() {
    if (!pending_.empty()) {
        auto status = frame(pending_);
        if (!status) return status.error();
    }
    pending_.clear();
    scan_ = 0;
    return std::exchange(output_, {});
}

Result<AssistantOutput> parse_assistant(View text) {
    AssistantParser parser;
    auto status = parser.push(text);
    if (!status) return status.error();
    return parser.finish();
}

} // namespace ce::text
