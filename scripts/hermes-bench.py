#!/usr/bin/env python3
"""Verify Arclight on an idle server. All tool results are simulated locally."""
import argparse
import datetime
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def check(condition, error):
    if not condition:
        raise ValueError(error)


def tool(name, description, **fields):
    return dict(type="function", function=dict(
        name=name, description=description,
        parameters=dict(type="object", required=list(fields), additionalProperties=False,
                        properties={k: {"type": v} for k, v in fields.items()})))


TOOLS = [
    tool("read_file", "Read a UTF-8 file in the current repository by relative path.", path="string"),
    tool("search_files", "Search tracked files for a literal string.", query="string"),
    tool("terminal", "Run a shell command in the repository.", command="string"),
    tool("patch_file", "Replace one exact span of text in a file.",
         path="string", old_text="string", new_text="string"),
]
SYSTEM = ("You are Hermes Agent, a coding assistant in a repository. Use the most specific "
          "tool available. Never guess file contents. For a read-only question, read only "
          "the requested file, wait for the result and answer from it. Do not run commands "
          "or modify files. When asked for one value, return only that value.")
READ = "Use read_file once on config.json. What is the exact value of deployment_key?"
VALUE = "juniper-47b9-cedar"
CLOCK = time.perf_counter


def measure_stream(request):
    """Optionally sample the synced B70 checkout outside the server process."""
    host = os.environ.get("CE_BENCH_SENSOR_HOST")
    if not host:
        return request(), {}
    # Synchronize on stdin/stdout so SSH startup is outside the TTFT window
    # and no clock synchronization between LAN hosts is required.
    probe = """
import json, runpy
sensors = runpy.run_path('scripts/p6-http.py')['Sensors']()
def wait_for_request():
    print('ready', flush=True)
    input()
_, readings = sensors.measure(wait_for_request)
print(json.dumps(readings))
"""
    command = "cd ~/work/custom-engine && python3 -c " + shlex.quote(probe)
    with subprocess.Popen(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "--", host, command],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        check(proc.stdout.readline().strip() == "ready", "B70 sampler did not start")
        result = request()
        output, _ = proc.communicate("\n", timeout=10)
        check(proc.returncode == 0, "B70 sampler failed")
        return result, json.loads(output)


def user(text):
    return {"role": "user", "content": text}


def read_sse(response, model):
    """Handle fragmented tool arguments and a separate final usage chunk."""
    check(response.headers.get_content_type() == "text/event-stream", "expected SSE")
    content, reasoning, call = [], [], {}
    first = done = finish = usage = None
    for line in response:
        now = CLOCK()
        line = line.decode().rstrip("\r\n")
        if not line or line.startswith(":"):
            continue
        check(not done and line.startswith("data:"), "unexpected SSE field or data after [DONE]")
        data = line[5:].strip()
        if data == "[DONE]":
            done = now
            continue
        event = json.loads(data)
        check("error" not in event, str(event.get("error")))
        check(event["model"] == model, "wrong model in SSE")
        usage = event.get("usage") or usage
        if not event["choices"]:
            check(usage and finish, "unexpected empty choices")
            continue
        choice, = event["choices"]
        check(not finish and choice["index"] == 0, "unexpected choice")
        finish = choice.get("finish_reason")
        delta = choice["delta"]
        text = delta.get("content") or ""
        thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
        fragments = delta.get("tool_calls") or []
        if text or thought or fragments:
            first = first or now
        content.append(text)
        reasoning.append(thought)
        for part in fragments:
            check(part["index"] == 0, "expected one tool call")
            if not call:
                call = dict(id="", type="", function=dict(name="", arguments=""))
            for field in ("id", "type"):
                if part.get(field):
                    check(call[field] in ("", part[field]), "inconsistent tool call")
                    call[field] = part[field]
            for field in ("name", "arguments"):
                call["function"][field] += (part.get("function") or {}).get(field) or ""
    check(done and first and usage, "incomplete stream, missing output, usage or [DONE]")
    check(finish == ("tool_calls" if call else "stop"), f"unexpected finish_reason {finish}")
    message = dict(role="assistant", content="".join(content) or None)
    if any(reasoning):
        message["reasoning_content"] = "".join(reasoning)
    if call:
        check(call["id"] and call["type"] == "function", "invalid function delta")
        message["tool_calls"] = [call]
    return message, usage, first, done, finish


def arguments(message, name):
    call, = message["tool_calls"]
    fn = call["function"]
    check(fn["name"] == name, f"expected {name}, got {fn['name']}")
    args = json.loads(fn["arguments"])
    check(isinstance(args, dict), "function arguments must be a JSON object")
    return args


class Bench:
    def __init__(self, args):
        self.url = args.base_url.rstrip("/")
        self.model = args.model
        self.report = dict(project="Arclight", base_url=self.url, model=self.model,
                           utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                           checks={}, streams={})

    def request(self, path, body=None, stream=False):
        url = (self.url[:-3] if path == "/health" and self.url.endswith("/v1") else self.url) + path
        req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None,
                                     headers={"Content-Type": "application/json",
                                              "anthropic-version": "2023-06-01"})
        try:
            with urllib.request.urlopen(req, timeout=180) as response:
                check(response.status == 200, f"{path} HTTP {response.status}")
                return read_sse(response, self.model) if stream else json.load(response)
        except urllib.error.HTTPError as e:
            raise ValueError(f"{path} HTTP {e.code}: {e.read(300).decode(errors='replace')}") from e

    def catalog(self):
        health = self.report["health"] = self.request("/health")
        models = self.report["models"] = self.request("/models")["data"]
        state = self.report["decisions"] = self.request("/decisions")
        check(health["status"] == "ok" and health["loaded"] and state["loaded"], "no loaded model")
        ids = [item["id"] for item in models]
        check(ids and ids[0], "empty model listing")
        self.model = self.report["model"] = self.model or ids[0]
        check(self.model in ids and health["model"] == self.model == state["model_id"],
              "configured model, health, models and decisions disagree")
        for key in ("quant_format", "kv_format", "drafter_id", "tree_width",
                    "vram_used_bytes", "vram_total_bytes"):
            check(key in state, f"decisions missing {key}")

    def chat(self, label, messages, **options):
        body = dict(model=self.model, messages=messages, stream=True, temperature=0,
                    max_tokens=512, reasoning_effort="low", stream_options={"include_usage": True})
        body.update(options)
        def stream():
            return CLOCK(), self.request("/chat/completions", body, stream=True)

        (start, response), sensors = measure_stream(stream)
        message, usage, first, done, finish = response
        state = self.request("/decisions")
        n = usage["completion_tokens"]
        check(n > 0, "empty completion")
        # Arclight buffers ATEM until a complete call is available. A wire rate
        # measured from that single delta would severely overstate decode speed.
        check(state["model_id"] == self.model and state["last_completion_tokens"] == n,
              "another request changed decisions")
        check(n == 1 or state["last_decode_tok_s"] > 0, "missing decode throughput")
        check(re.fullmatch(r"[0-9a-f]{64}", state["last_token_sha256"]), "invalid token hash")
        self.report["streams"][label] = dict(
            finish_reason=finish, prompt_tokens=usage["prompt_tokens"],
            cached_tokens=usage["prompt_tokens_details"]["cached_tokens"], completion_tokens=n,
            ttft_ms=(first - start) * 1000, elapsed_ms=(done - start) * 1000,
            server_ttft_ms=state["last_ttft_ms"], decode_tok_s=state["last_decode_tok_s"],
            accept_tau=state["last_accept_tau"], decode_steps=state["last_decode_steps"],
            token_sha256=state["last_token_sha256"],
            gpu_mhz=state.get("gpu_mhz"), power_w=state.get("power_w"), temp_c=state.get("temp_c"))
        self.report["streams"][label].update(sensors)
        return message

    def agent(self):
        history = [dict(role="system", content=SYSTEM), user(READ)]
        first = self.chat("tool call", history, tools=TOOLS, tool_choice="auto", parallel_tool_calls=False)
        check(arguments(first, "read_file") == {"path": "config.json"}, "wrong read_file arguments")
        history.extend([first, dict(role="tool", tool_call_id=first["tool_calls"][0]["id"],
                                    content=json.dumps({"deployment_key": VALUE}))])
        answer = self.chat("tool result", history, tools=TOOLS)
        check(VALUE in (answer["content"] or "") and "tool_calls" not in answer, "wrong deployment key")
        check(self.report["streams"]["tool result"]["cached_tokens"] > 0, "no agent prefix hit")
        return {"deployment_key": VALUE}

    def sdk(self):
        msg = dict(role="assistant", name=None, content=None, reasoning=None,
                   reasoning_content=None, tool_calls=[], tool_call_id=None)
        answer = self.chat("SDK nulls", [user("Get ready."), msg, user("What is 23 + 19? Reply with digits only.")],
                           max_tokens=None, max_completion_tokens=128, top_p=None, top_k=None,
                           tools=None, reasoning_strength=None, seed=None, dynamic_temperature=None,
                           use_speculative=None, n=1, tool_choice=None, user="hermes", extra_body={},
                           frequency_penalty=0, presence_penalty=0)
        check((answer["content"] or "").strip() == "42", "expected 42")

    def cpp(self):
        prompt = ("Write just a concise C++20 function bool is_prime(int n) using trial division "
                  "and the remainder operator. Handle n < 2 and avoid overflow.")
        code = self.chat("C++20", [user(prompt)])["content"] or ""
        check(re.search(r"\bbool\s+is_prime\s*\(\s*int\s+\w+\s*\)\s*(?:noexcept\s*)?\{", code)
              and "%" in code and "return" in code and "}" in code, "missing C++ primality function")
        return {"code": code}

    def edit(self):
        source = dict(service="indexer", workers=4, retry_seconds=15, enabled=True,
                      paths=["src/serve", "tests", "docs/benchmarks"], excluded=["build", ".cache"])
        submit = tool("submit_config", "Submit the entire edited JSON configuration.", config="object")
        prompt = ("Call submit_config once with this complete config, changing only workers to 8. "
                  "Keep all other fields in order and unchanged.\n" + json.dumps(source))
        msg = self.chat("JSON edit", [user(prompt)], tools=[submit], use_speculative=True)
        args = arguments(msg, "submit_config")
        expected = {"config": dict(source, workers=8)}
        check(json.dumps(args, sort_keys=True) == json.dumps(expected, sort_keys=True), "incorrect JSON edit")
        return args

    def prefix(self):
        # Use a fresh identifier at the start to avoid hits from previous runs.
        # Count the rendered template with the server's own tokenizer.
        run = secrets.token_hex(6)
        tag = "spruce-" + secrets.token_hex(4)
        header = f"Repository snapshot {run}. Answer from the release notes with only the requested value.\n"
        rows = []
        for i in range(128):
            module = ("router", "cache", "scheduler", "tokenizer", "server")[i % 5]
            rows.append(f"// tests/{module}/case_{i}.cpp\n"
                        f"// Regression {i}: preserve request ordering across a reconnect.\n"
                        f"TEST({module}, retry_{i}) {{\n"
                        f"  auto session = client.open({i+1});\n"
                        "  session.enqueue(request);\n  session.reconnect();\n"
                        "  EXPECT_EQ(session.next().id(), request.id());\n}\n")
        notes = f"\n## Release notes\nDeployment tag: {tag}\nTarget region: north-17\n\n"

        def history(size, question):
            mid = size // 2
            system = header + "".join(rows[:mid]) + notes + "".join(rows[mid:size])
            return [dict(role="system", content=system), user(question)]

        q1 = "What is the deployment tag?"
        size = 48
        for _ in range(5):
            system, question = history(size, q1)
            count = self.request("/messages/count_tokens", dict(
                model=self.model, messages=[question], system=system["content"],
                reasoning_effort="low"))["input_tokens"]
            # The runner snapshots the last full 256-token block. Keep both
            # questions after that boundary so changing the tail cannot spoil it.
            if 3800 <= count <= 4300 and count % 256 >= 32:
                break
            check(count > 0, "empty context")
            size = max(2, min(len(rows), round(size * 3980 / count)))
        else:
            raise ValueError(f"unable to size context ({count} tokens)")
        cold = self.chat("cold prefix", history(size, q1))
        warm = self.chat("warm prefix", history(size, "What is the target region?"))
        a, b = (self.report["streams"][k] for k in ("cold prefix", "warm prefix"))
        check(a["prompt_tokens"] == count, "count and chat tokenization disagree")
        check(a["cached_tokens"] == 0, "cold prompt already cached")
        check(b["cached_tokens"] >= 3500, "fewer than 3500 cached tokens")
        check(tag in (cold["content"] or "") and "north-17" in (warm["content"] or ""),
              "long-context recall failed")
        return dict(needle=tag, ttft_speedup=a["ttft_ms"] / b["ttft_ms"])

    def anthropic(self):
        fn = TOOLS[0]["function"]
        body = dict(model=self.model, system=SYSTEM, messages=[user(READ)],
                    tools=[dict(name=fn["name"], description=fn["description"],
                                input_schema=fn["parameters"])], thinking={"type": "disabled"})
        count = self.request("/messages/count_tokens", body)["input_tokens"]
        reply = self.request("/messages", dict(body, max_tokens=512))
        check(count > 0 and reply["usage"]["input_tokens"] == count, "input token counts disagree")
        check(reply["model"] == self.model and reply["stop_reason"] == "tool_use", "expected tool_use")
        call, = [b for b in reply["content"] if b["type"] == "tool_use"]
        check(call["id"] and call["name"] == "read_file" and call["input"] == {"path": "config.json"},
              "invalid Anthropic tool_use")
        return dict(input_tokens=count, tool=call["name"])

    def cli(self):
        exe = shutil.which("hermes")
        if not exe:
            return {"status": "skip", "reason": "hermes not on PATH"}
        with tempfile.TemporaryDirectory(prefix="arclight-") as home:
            root = Path(home) / ".hermes"
            root.mkdir()
            # Managed Hermes launchers resolve their Python environment under
            # HERMES_HOME/installs. Share only that directory, never config or .env.
            installs = Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes") / "installs"
            if installs.is_dir():
                (root / "installs").symlink_to(installs.resolve(), target_is_directory=True)
            env = dict(HOME=home, HERMES_HOME=str(root), PATH=os.environ["PATH"],
                       HERMES_DISABLE_LAZY_INSTALLS="1", NO_COLOR="1", LANG="C.UTF-8")
            cmd = [exe, "chat", "--provider", "custom", "--base-url", self.url, "--model", self.model,
                   "--api-key", "local", "--ignore-user-config", "--safe-mode", "--toolsets", "todo",
                   "--max-turns", "1", "--oneshot", "--quiet", "--reasoning", "low", "--query",
                   "Without using tools, return only the build tag from this record: build_tag=iris-925."]
            proc = subprocess.run(cmd, cwd=home, env=env, stdin=subprocess.DEVNULL, capture_output=True,
                                  text=True, timeout=180)
            check(proc.returncode == 0, f"hermes exited {proc.returncode}: {proc.stderr[-400:]}")
            check(re.search(r"(?m)^\s*iris-925\s*$", proc.stdout), "Hermes omitted the build tag")
            return dict(exit_code=proc.returncode, build_tag="iris-925")

    def run(self, with_cli):
        suites = [("catalog", self.catalog), ("agent", self.agent), ("SDK", self.sdk),
                  ("C++20", self.cpp), ("JSON", self.edit), ("prefix", self.prefix),
                  ("Anthropic", self.anthropic)]
        if with_cli:
            suites.append(("Hermes CLI", self.cli))
        for name, test in suites:
            try:
                result = {"status": "pass", **(test() or {})}
            except Exception as exc:
                result = dict(status="fail", error=f"{type(exc).__name__}: {exc}")
            self.report["checks"][name] = result
            if name == "catalog" and result["status"] == "fail":
                break
        rows = [r for r in self.report["streams"].values() if r["completion_tokens"] > 1
                and r["decode_tok_s"] > 0]
        if rows:
            tokens = sum(r["completion_tokens"] - 1 for r in rows)
            seconds = sum((r["completion_tokens"] - 1) / r["decode_tok_s"] for r in rows)
            self.report.update(pooled_tok_s=tokens / seconds,
                               median_tok_s=statistics.median(r["decode_tok_s"] for r in rows))
        self.report["ok"] = all(c["status"] != "fail" for c in self.report["checks"].values())
        return self.report


def markdown(report):
    lines = ["# Arclight · Hermes Agent compatibility", "",
             f"Model `{report['model']}` at `{report['base_url']}` · {report['utc']}", ""]
    s = report.get("decisions", {})
    if s:
        lines.append(" · ".join(f"{key} `{s.get(key) if s.get(key) != '' else 'none'}`" for key in
                                ("quant_format", "kv_format", "drafter_id", "tree_width",
                                 "vram_used_bytes", "vram_total_bytes")))
        lines.append("")
    for label, result in report["checks"].items():
        detail = result.get("error") or result.get("reason") or ""
        if "ttft_speedup" in result:
            detail = f"warm TTFT speedup {result['ttft_speedup']:.2f}×"
        if "input_tokens" in result:
            detail = f"{result['input_tokens']} input tokens, {result['tool']}"
        lines.append(f"- **{result['status'].upper()}** {label} {detail}".rstrip())
    if report["streams"]:
        lines += ["", "| Request | Prompt | Cached | Output | TTFT ms | Decode tok/s | τ |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for name, r in report["streams"].items():
            lines.append(f"| {name} | {r['prompt_tokens']} | {r['cached_tokens']} | "
                         f"{r['completion_tokens']} | {r['ttft_ms']:.2f} | {r['decode_tok_s']:.2f} | "
                         f"{r['accept_tau']:.2f} |")
        if "pooled_tok_s" in report:
            lines += ["", f"Decode throughput was {report['pooled_tok_s']:.2f} tok/s pooled "
                      f"and {report['median_tok_s']:.2f} tok/s median."]
        lines += ["", "TTFT starts before HTTP and ends at the first text, reasoning or tool delta. "
                  "Decode rates and τ (decoded tokens per round) come from server decisions. "
                  "Missing sensor readings are null in JSON."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.environ.get("CE_BENCH_BASE_URL", "http://127.0.0.1:8000/v1"),
                        help="OpenAI endpoint including /v1 (default %(default)s)")
    parser.add_argument("--model", help="served model name (default: discover from /models)")
    parser.add_argument("--out-json", type=Path, help="write the catalog and measurements")
    parser.add_argument("--out-md", type=Path, help="write the Markdown summary")
    parser.add_argument("--with-hermes-cli", action="store_true", help="run isolated Hermes if installed")
    args = parser.parse_args()
    report = Bench(args).run(args.with_hermes_cli)
    summary = markdown(report)
    print(summary, end="")
    if args.out_json:
        args.out_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.out_md:
        args.out_md.write_text(summary, encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
