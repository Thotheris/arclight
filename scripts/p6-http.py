#!/usr/bin/env python3
"""Run on the idle B70 from the repo root. Write the HTTP receipt to stdout."""
import argparse
import ctypes as ct
import hashlib
import http.client
import json
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

HOST = "127.0.0.1"
CHAT = "/v1/chat/completions"
RAW = "/v1/completions"
MESSAGES = "/v1/messages"
DECISIONS = "/v1/decisions"
clock = time.monotonic


def check(condition, context):
    if not condition:
        raise RuntimeError(context)


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def idle(port):
    status = subprocess.run(["pgrep", "-x", "xe-serve"], stdout=subprocess.DEVNULL)
    check(status.returncode == 1, "xe-serve active or pgrep failed")
    listeners = subprocess.check_output(["ss", "-Hln", "-t"], text=True)
    check(not re.search(rf":(8000|{port})\s", listeners), "port already in use")


# Independent device-wide sampling without creating a compute context. This
# machine has a single Intel GPU. Refuse to combine readings on multi-GPU hosts.
class MemoryState(ct.Structure):
    _fields_ = [("stype", ct.c_uint32), ("next", ct.c_void_p), ("health", ct.c_uint32),
                ("free", ct.c_uint64), ("size", ct.c_uint64)]


class Sensors:
    def __init__(self):
        self.lib = ct.CDLL("libze_loader.so.1")
        check(self.lib.zesInit(0) == 0, "zesInit failed")

        def handles(fn, *args):
            n = ct.c_uint32()
            check(fn(*args, ct.byref(n), None) == 0 and n.value, fn.__name__)
            buf = (ct.c_void_p * n.value)()
            check(fn(*args, ct.byref(n), buf) == 0, fn.__name__)
            return [ct.c_void_p(h) for h in buf[:n.value]]

        driver, = handles(self.lib.zesDriverGet)
        device, = handles(self.lib.zesDeviceGet, driver)
        self.modules = handles(self.lib.zesDeviceEnumMemoryModules, device)
        card = Path("/sys/class/drm/card0/device")
        self.freq = card / "tile0/gt0/freq0/act_freq"
        if not self.freq.exists():
            self.freq = self.freq.with_name("cur_freq")
        fields = {}
        for p in (card / "hwmon").glob("hwmon*/*_label"):
            label = p.read_text().strip()
            if p.name.startswith("temp") or (p.name.startswith("energy") and label == "card"):
                fields[label] = p.with_name(p.name.replace("_label", "_input"))
        self.paths = self.freq, fields["pkg"], fields["vram"], fields["card"]

    def vram(self):
        used = 0
        for module in self.modules:
            state = MemoryState(stype=0x1e)
            check(self.lib.zesMemoryGetState(module, ct.byref(state)) == 0 and
                  0 <= state.free <= state.size and state.size > 0, "zesMemoryGetState failed")
            used += state.size - state.free
        return used

    def sample(self):
        mhz, pkg, vram, energy = (int(p.read_text()) for p in self.paths)
        return clock(), mhz, pkg / 1000, vram / 1000, energy, self.vram()

    def measure(self, fn):
        stop = threading.Event()
        samples = [self.sample()]
        errors = []

        def poll():
            try:
                while not stop.wait(.025):
                    samples.append(self.sample())
            except Exception as e:
                errors.append(e)

        worker = threading.Thread(target=poll)
        worker.start()
        try:
            result = fn()
        finally:
            stop.set()
            worker.join()
        if errors:
            raise errors[0]
        samples.append(self.sample())
        times, freq, pkg, mem, energy, used = zip(*samples)
        check(energy[-1] >= energy[0], "energy counter wrapped")
        return result, dict(samples=len(times), gpu_mhz=statistics.mean(freq),
                            power_w=(energy[-1] - energy[0]) / 1e6 / (times[-1] - times[0]),
                            temp_c=max(pkg), vram_c=max(mem), peak_vram_bytes=max(used))


def read_stream(response, start, path):
    check(response.headers.get_content_type() == "text/event-stream", response.headers)
    frames, event = [], ""
    # HTTPResponse.readline() consumes across HTTP chunks. Timestamp each data
    # line before parsing JSON and ignore initial role-only deltas for TTFT.
    for line in response:
        t = clock()
        line = line.decode("utf-8").rstrip("\r\n")
        if line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: "):
            if line == "data: [DONE]":
                frames.append((t, event, None))
            else:
                obj = json.loads(line[6:])
                check("error" not in obj, obj.get("error"))
                frames.append((t, event, obj))
            event = ""
        else:
            check(not line, "malformed SSE field")
    if path == MESSAGES:
        return anthropic_stream(frames)
    check(len(frames) >= 3 and frames[-1][2] is None, "missing SSE [DONE]")
    last = frames[-2][2]
    check(last["choices"][0]["finish_reason"], "missing finish reason")
    pieces = []
    for when, event, data in frames[:-2]:
        check(not event and data and data["object"] ==
              ("text_completion" if path == RAW else "chat.completion.chunk"), "bad OpenAI SSE")
        choice = data["choices"][0]
        if path == RAW:
            piece = choice["text"]
        else:
            delta = choice["delta"]
            piece = delta.get("content") or delta.get("reasoning_content")
        if piece:
            pieces.append((when, piece))
    check(pieces, "no SSE text")
    return dict(ttft_ms=1000 * (pieces[0][0] - start), decode_s=frames[-1][0] - pieces[0][0],
                chunks=len(pieces), usage=last["usage"], done=True,
                finish_reason=last["choices"][0]["finish_reason"])


def anthropic_stream(frames):
    names = [name for _, name, body in frames]
    check(names[0] == "message_start" and names[-2:] == ["message_delta", "message_stop"], names)
    check(all(body["type"] == name for _, name, body in frames), "Anthropic SSE event mismatch")
    i, blocks = 1, []
    while i < len(frames) - 2:
        index = len(blocks)
        check(names[i] == "content_block_start" and frames[i][2]["index"] == index, names)
        kind = frames[i][2]["content_block"]["type"]
        i += 1
        count = 0
        while names[i] == "content_block_delta":
            delta = frames[i][2]["delta"]
            check(frames[i][2]["index"] == index and delta["type"] == kind + "_delta" and
                  delta[kind], "bad Anthropic text or thinking delta")
            i += 1
            count += 1
        check(count and names[i] == "content_block_stop" and frames[i][2]["index"] == index, names)
        i += 1
        blocks.append(dict(type=kind, deltas=count))
    check(blocks and frames[-2][2]["usage"]["output_tokens"] > 0, "empty Anthropic response")
    return dict(blocks=blocks, events=len(frames), stop_reason=frames[-2][2]["delta"]["stop_reason"])


class Client:
    def __init__(self, port):
        self.port = port
        self.statuses = {}

    def __call__(self, path, body=None, expected=200):
        conn = http.client.HTTPConnection(HOST, self.port, timeout=240)
        method = "GET" if body is None else "POST"
        wire = None if body is None else json.dumps(body).encode()
        try:
            start = clock()
            conn.request(method, path, body=wire, headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            key = f"{method} {path}"
            self.statuses.setdefault(key, set()).add(response.status)
            if response.status != expected:
                raise RuntimeError(f"{key} HTTP {response.status} {response.read()[:1024]!r}")
            if body and body.get("stream") and expected == 200:
                return read_stream(response, start, path)
            return json.loads(response.read())
        finally:
            conn.close()


def phase4_prompt(prompt):
    # Freeze the exact undated low-strength rendering used by --bench-spec.
    return """<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs

Knowledge cutoff: 2026-02-28.

Reasoning strength: 8.

Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", "user".<|eot|><|start|>user<|message|>""" + prompt + "<|eot|><|start|>assistant"


def user(prompt):
    return [{"role": "user", "content": prompt}]


def conformance(call):
    result = dict(health=call("/health"), models=call("/v1/models"))
    check(result["health"]["loaded"] and result["models"]["data"][0]["id"] ==
          result["health"]["model"], "inconsistent health or model list")
    simple = dict(messages=user("Reply with just the capital city of France."), max_tokens=192,
                  reasoning_effort="low", temperature=0)
    chat = call(CHAT, simple)["choices"][0]["message"]
    check("paris" in (chat["content"] or "").lower(), "unexpected capital city")
    result["chat_text"] = chat["content"]
    result["chat_sse"] = call(CHAT, dict(simple, stream=True))
    dynamic = call(CHAT, dict(simple, temperature=1, seed=42, dynamic_temperature=True))
    check(dynamic["usage"]["completion_tokens"] > 0, "empty dynamic temperature completion")
    result["dynamic_temperature"] = dynamic["usage"]
    raw = dict(prompt=phase4_prompt("What is the capital of Italy?"), max_tokens=16,
               seed=42, temperature=1, top_k=64, top_p=.95)
    full = call(RAW, raw)
    ids = call(DECISIONS)["last_token_sha256"]
    serial = call(RAW, dict(raw, dynamic_temperature=False, use_speculative=False))
    check(serial["usage"]["completion_tokens"] == 16 and ids == call(DECISIONS)["last_token_sha256"],
          "seeded serial/speculative or disabled dynamic temperature mismatch")
    call(RAW, dict(raw, temperature=0))
    greedy = call(DECISIONS)["last_token_sha256"]
    call(RAW, dict(raw, dynamic_temperature=dict(min_temp=0, max_temp=0)))
    check(call(DECISIONS)["last_token_sha256"] == greedy != ids, "dynamic temperature override ignored")
    result["dynamic_zero_matches_greedy_sha256"] = greedy
    text = full["choices"][0]["text"]
    # Start the delimiter mid-piece, spanning multiple token boundaries.
    check(len(text) >= 16, "raw completion too short for cross-token stop test")
    truncated = call(RAW, dict(raw, stop=text[2:16]))
    check(truncated["choices"][0]["text"] == text[:2], "stop sequence leaked or removed prior text")
    suppressed = call(RAW, dict(raw, stop=text[:8]))
    check(not suppressed["choices"][0]["text"], "initial stop exposed output")
    result["seeded_serial_spec_parity"] = dict(token_sha256=ids, tokens=16, cross_token_stop=True)
    msg = call(MESSAGES, simple)
    check(any(b["type"] == "text" and "paris" in b["text"].lower() for b in msg["content"]),
          "no Anthropic capital city answer")
    count = call(MESSAGES + "/count_tokens", simple)["input_tokens"]
    check(count == msg["usage"]["input_tokens"] > 0, "input count mismatch")
    result["anthropic"] = dict(usage=msg["usage"], count_tokens=count)
    thought = dict(messages=user("Explain briefly how to multiply 37 by 18 mentally."),
                   thinking=dict(type="enabled", budget_tokens=8), stream=True, max_tokens=384)
    result["anthropic_sse"] = call(MESSAGES, thought)
    check({"thinking", "text"} <= {b["type"] for b in result["anthropic_sse"]["blocks"]},
          result["anthropic_sse"])
    weather = dict(messages=user("Use get_weather now to check the current weather in Paris. "
                                 "Pass exactly Paris as the city."), max_tokens=256, reasoning_effort="low")
    tool = dict(name="get_weather", description="Get current weather for a city.")
    schema = dict(type="object", properties=dict(city=dict(type="string")), required=["city"])
    fn = dict(type="function", function=dict(tool, parameters=schema))
    choice = call(CHAT, dict(weather, tools=[fn]))["choices"][0]
    check(choice["finish_reason"] == "tool_calls", "OpenAI weather tool call missing")
    fn = choice["message"]["tool_calls"][0]["function"]
    check(fn["name"] == "get_weather" and json.loads(fn["arguments"])["city"] == "Paris", fn)
    result["openai_tool_call"] = fn
    msg = call(MESSAGES, dict(weather, tools=[dict(tool, input_schema=schema)]))
    check(msg["stop_reason"] == "tool_use", "Anthropic weather tool call missing")
    block = next(b for b in msg["content"] if b["type"] == "tool_use")
    check(block["name"] == fn["name"] and block["input"] == json.loads(fn["arguments"]), block)
    result["anthropic_tool_use"] = block
    return result


def bench(call, sensors, reverse):
    prior = json.loads(Path("docs/benchmarks/p4-speculative.json").read_text())
    lengths = {trial["domain"]: trial["prefill_tokens"] for trial in prior["trials"]}
    options = dict(stream=True, seed=42, max_tokens=256, top_k=64, top_p=.95)
    rows, summary = [], []

    def trial(domain, prompt, temp, limit):
        body = dict(options, prompt=phase4_prompt(prompt), temperature=temp, max_tokens=limit)
        data, stats = sensors.measure(lambda: call(RAW, body))
        state = call(DECISIONS)
        n, steps = state["last_completion_tokens"], state["last_decode_steps"]
        check(n == data["usage"]["completion_tokens"] and 1 < n <= limit and steps > 0, (n, steps, data))
        check(re.fullmatch("[a-f0-9]{64}", state["last_token_sha256"]), "missing output ID hash")
        row = dict(domain=domain, temperature=temp, decoded_tokens=n-1, steps=steps,
                   tau=state["last_accept_tau"], token_sha256=state["last_token_sha256"],
                   prompt_sha256=hashlib.sha256(body["prompt"].encode()).hexdigest(),
                   tok_s=(n-1) / data["decode_s"], **data, **stats)
        log(domain, "T", temp, "TTFT ms", round(row["ttft_ms"], 2), "tok/s", round(row["tok_s"], 2))
        return row

    for temp in ((1, 0) if reverse else (0, 1)):
        batch = []
        for domain, prompt in prior["prompts"].items():
            row = trial(domain, prompt, temp, 256)
            check(row["usage"]["prompt_tokens"] == lengths[domain], (domain, row["usage"], lengths[domain]))
            batch.append(row)
        n = sum(r["decoded_tokens"] for r in batch)
        rows.extend(batch)
        summary.append(dict(temperature=temp, pooled_tok_s=n / sum(r["decode_s"] for r in batch),
                            median_tok_s=statistics.median(r["tok_s"] for r in batch),
                            median_ttft_ms=statistics.median(r["ttft_ms"] for r in batch),
                            tau=n / sum(r["steps"] for r in batch),
                            peak_vram_bytes=max(r["peak_vram_bytes"] for r in batch)))
    if reverse:
        # A fresh process runs the other cache order. Verify every stream
        # against the serial target at the same KV precision and RNG key.
        for row in rows:
            prompt = phase4_prompt(prior["prompts"][row["domain"]])
            call(RAW, dict(options, stream=False, prompt=prompt, temperature=row["temperature"],
                           use_speculative=False))
            serial = call(DECISIONS)
            check(row["token_sha256"] == serial["last_token_sha256"], (row["domain"], serial))
            row["serial_token_sha256"] = serial["last_token_sha256"]
        return dict(rows=rows, summary=summary, options=options)
    long_prompt = prior["prompts"]["coding"] + " fact" * (16384 - lengths["coding"])
    cold = trial("cold", long_prompt, 0, 16)
    warm = trial("warm", long_prompt, 0, 16)
    check(cold["usage"]["prompt_tokens"] == warm["usage"]["prompt_tokens"] == 16384, cold["usage"])
    check(cold["usage"]["prompt_tokens_details"]["cached_tokens"] == 0 and
          warm["usage"]["prompt_tokens_details"]["cached_tokens"] >= 16128, warm["usage"])
    check(cold["token_sha256"] == warm["token_sha256"], "prefix generation diverged")
    return dict(rows=rows, summary=summary, options=options, prefix=dict(
        cold=cold, warm=warm, speedup=cold["ttft_ms"] / warm["ttft_ms"]))


def run(call, sensors):
    baseline = sensors.vram()
    receipt = dict(idle_device_bytes=baseline, initial=call(DECISIONS))
    check(not receipt["initial"]["loaded"] and receipt["initial"]["device_vram_used_bytes"] == baseline,
          "start-unloaded Sysman mismatch")
    log("Idle Sysman bytes", baseline, "loading target and draft")
    call("/v1/load", {})
    receipt["loaded"] = call(DECISIONS)
    check(receipt["loaded"]["loaded"] and sensors.vram() > baseline, "model load failed")
    log("Validating API")
    api = conformance(call)
    receipt["before_unload"] = call(DECISIONS)
    receipt["loaded_device_bytes"] = sensors.vram()
    log("Unloading, loaded Sysman bytes", receipt["loaded_device_bytes"])
    receipt["unload"] = call("/v1/unload", {})
    for _ in range(50):
        if sensors.vram() <= baseline:
            break
        time.sleep(.1)
    receipt["unloaded"] = call(DECISIONS)
    receipt["standby_device_bytes"] = sensors.vram()
    receipt["standby_delta_bytes"] = receipt["standby_device_bytes"] - baseline
    log("Standby Sysman bytes", receipt["standby_device_bytes"], "delta", receipt["standby_delta_bytes"])
    check(not receipt["unloaded"]["loaded"] and receipt["unloaded"]["vram_used_bytes"] == 0 and
          receipt["unload"]["vram_used_bytes"] == 0 and
          receipt["unloaded"]["device_vram_used_bytes"] == receipt["standby_device_bytes"], "nonzero engine-owned standby VRAM")
    body = dict(messages=user("Reply with just the capital city of France."), max_tokens=192,
                reasoning_effort="low", temperature=0)
    receipt["standby_error"] = call(CHAT, body, 503)
    receipt["reload"] = call("/v1/load", {})
    receipt["reloaded"] = call(DECISIONS)
    receipt["reloaded_device_bytes"] = sensors.vram()
    text = call(CHAT, body)["choices"][0]["message"]["content"]
    check(text == api["chat_text"], "generation changed on reload")
    receipt["reloaded_text"] = text
    log("Benchmarking")
    results = bench(call, sensors)
    final = call(DECISIONS)
    check(final["prefix_ram_hits"] > 0 and final["prefix_misses"] > 0, "missing prefix counters")
    check(len(call.statuses) == 9, "missing HTTP route")
    return dict(standby=receipt, api=api, sse=results, final=final,
                statuses={k: sorted(v) for k, v in call.statuses.items()})


def diagnostic_smoke(args, sensors, call):
    # A diagnostic live tap forces serial execution and bypasses both prefix tiers.
    import socket
    import struct
    import tempfile
    from concurrent.futures import ThreadPoolExecutor

    with tempfile.TemporaryDirectory(prefix="arclight-serve-") as tmp:
        endpoint = str(Path(tmp) / "live.sock")
        command = ["build/diagnostic/arclight-serve", "--start-unloaded", "--host", HOST,
                   "--port", str(args.port), "--tap-socket", endpoint,
                   "--checkpoint", str(args.models / "Muse-Glimmer-1.5-30B-exl3-5.0bpw"),
                   "--kv", "q4_gs32", "--prefix-ram-gb", "0", "--prefix-spill-dir", tmp]
        baseline = sensors.vram()
        server = subprocess.Popen(command, stdout=sys.stderr)
        try:
            for _ in range(100):
                check(server.poll() is None, "diagnostic server exited")
                try:
                    call("/health")
                    break
                except ConnectionRefusedError:
                    time.sleep(.1)
            call("/v1/load", {})
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as viewer:
                viewer.connect(endpoint)
                viewer.settimeout(30)

                def frames():
                    ids = []
                    for i in range(2 * 8):
                        for block in (65535, 14, 15, 19, 51):
                            h = viewer.recv(64, socket.MSG_WAITALL)
                            magic, version, size, _, _, _, pos, token, actual = struct.unpack_from(
                                "<4sHHQQIIiH", h)
                            check((version, size, actual) == (1, 64, block), "invalid tap header")
                            if block == 65535:
                                check(magic == b"ITOK", "expected ITOK")
                                ids.append(token)
                            else:
                                check(magic == b"ITAP" and token == ids[-1], "expected ITAP")
                                check(len(viewer.recv(13312, socket.MSG_WAITALL)) == 13312, "short ITAP")
                    return ids

                with ThreadPoolExecutor(max_workers=1) as pool:
                    reader = pool.submit(frames)
                    for _ in range(2):
                        call(RAW, dict(prompt=phase4_prompt("Explain photosynthesis."), max_tokens=8))
                    ids = reader.result()
                snapshot = call(DECISIONS)
                token_hash = hashlib.sha256(struct.pack("<8i", *ids[:8])).hexdigest()
                check(snapshot["prefix_spill_hits"] == snapshot["prefix_misses"] == 0 and ids[:8] == ids[8:] and
                      snapshot["last_token_sha256"] == token_hash, snapshot)
            call("/v1/unload", {})
            check(not Path(endpoint).exists(), "socket remains after unload")
        finally:
            server.send_signal(signal.SIGINT)
            server.wait(timeout=120)
        check(server.returncode == 0 and sensors.vram() == baseline, "diagnostic shutdown")
        return dict(decisions=snapshot, itok=16, itap=64, token_sha256=token_hash,
                    server_exit=server.returncode, idle_bytes=baseline, after_exit_bytes=sensors.vram())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path.home() / "llm/models/muse-glimmer")
    parser.add_argument("--port", type=int, default=18080)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--diagnostic-smoke", action="store_true")
    mode.add_argument("--reverse-order", action="store_true", help="T=1 cold, T=0 warm, then serial parity")
    args = parser.parse_args()
    check(1024 <= args.port <= 65535 and args.port != 8000, "choose a temporary test port")
    command = ["build/release/arclight-serve", "--start-unloaded", "--host", HOST, "--port", str(args.port),
               "--checkpoint", str(args.models / "Muse-Glimmer-1.5-30B-INT4"),
               "--drafter", str(args.models / "DBlaze-P8"), "--tree-width", "23", "--tree-temp", "1.4",
               "--kv", "q4_g64", "--prefix-ram-gb", "6", "--suffix-copy"]
    idle(args.port)
    sensors = Sensors()
    baseline = sensors.vram()
    check(baseline < 1 << 30, f"GPU busy before startup ({baseline} bytes)")
    call = Client(args.port)

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, stop)
    if args.diagnostic_smoke:
        print(json.dumps(diagnostic_smoke(args, sensors, call), indent=2))
        return
    server = subprocess.Popen(command, stdout=sys.stderr)
    try:
        for _ in range(200):
            check(server.poll() is None, "arclight-serve exited during startup")
            try:
                call("/health")
                break
            except ConnectionRefusedError:
                time.sleep(.1)
        else:
            raise RuntimeError("server did not become ready")
        if args.reverse_order:
            call("/v1/load", {})
            result = dict(sse=bench(call, sensors, True))
        else:
            result = run(call, sensors)
    finally:
        server.terminate()
        try:
            server.wait(timeout=120)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
            raise
        log("arclight-serve exit", server.returncode, "Sysman bytes after exit", sensors.vram())
    idle(args.port)
    result.update(command=command, server_exit=server.returncode,
                  before_start_bytes=baseline, after_exit_bytes=sensors.vram())
    print(json.dumps(result, indent=2, allow_nan=False))
    check(server.returncode == 0, "arclight-serve did not exit cleanly")
    if not args.reverse_order:
        check(result["standby"]["standby_delta_bytes"] <= 0, "Sysman did not return to idle")


if __name__ == "__main__":
    main()
