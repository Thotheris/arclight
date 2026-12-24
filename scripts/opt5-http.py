#!/usr/bin/env python3
"""Run the Opt-5 SSE matrix sequentially on an idle B70 from the repo root."""
import argparse
import http.client
import json
import math
import re
import runpy
import socket
import statistics
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

p6 = runpy.run_path(str(Path(__file__).with_name("p6-http.py")))
clock, check = time.monotonic, p6["check"]
prior = json.loads(Path("docs/benchmarks/p4-speculative.json").read_text())
prompts = prior["prompts"].copy()
length = next(t["prefill_tokens"] for t in prior["trials"] if t["domain"] == "coding")
domains = list(prompts)
prompts["long"] = prompts["coding"] + " fact" * (16384 - length)


def stream(port, domain, spec, temp, barrier, delay, cancel, streaming=None):
    body = dict(stream=True, stream_options=dict(include_metrics=True), use_speculative=spec,
                seed=42, max_tokens=32 if domain == "long" else 256, top_k=64, top_p=.95,
                temperature=temp, prompt=p6["phase4_prompt"](prompts[domain]))
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=240)
    barrier.wait(timeout=5)
    if delay:
        time.sleep(delay)
    start = clock()
    try:
        connection.request("POST", p6["RAW"], json.dumps(body), {"Content-Type": "application/json"})
        if cancel:
            connection.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        with connection.getresponse() as response:
            check(response.status == 200, response.status)
            times, final, done = [], None, False
            for line in response:
                now = clock()
                if line == b"data: [DONE]\n":
                    done = True
                    break
                if not line.startswith(b"data: "):
                    continue
                frame = json.loads(line[6:])
                check("error" not in frame, frame)
                if "usage" in frame:
                    final = frame
                elif frame["choices"][0]["text"]:
                    times.append(now)
                    if streaming is not None and len(times) == 10:
                        streaming.set()
                    if cancel and len(times) == 10:
                        return dict(domain=domain, cancelled_at=clock())
            check(done and final and times and not cancel, (domain, final))
    finally:
        connection.close()
    usage = final["usage"]
    gaps = sorted(1000 * (b - a) for a, b in zip(times, times[1:]))
    check(gaps and re.fullmatch("[a-f0-9]{64}", final["metrics"]["token_sha256"]), final)
    return dict(domain=domain, first=times[0], end=now, ttft_ms=(times[0] - start) * 1000,
                usage=usage, decoded=usage["completion_tokens"] - 1,
                itl_ms=dict(p50=statistics.median(gaps), p99=gaps[math.ceil(.99 * len(gaps)) - 1],
                            maximum=gaps[-1]), **final["metrics"])


def matrix(args, call, sensors):
    cases, summaries, hashes = [], [], {}

    def group(names, spec, temp, mode):
        size = len(names)
        barrier = threading.Barrier(size)
        live = []

        def run():
            with ThreadPoolExecutor(max_workers=size) as pool:
                futures = [pool.submit(stream, args.port, name, spec, temp, barrier,
                                       .2 if mode == "chunked" and i else 0, mode == "cancel" and i == 1)
                           for i, name in enumerate(names)]
                while not all(f.done() for f in futures):
                    state = call(p6["DECISIONS"])
                    live.append((clock(), state["active_requests"], state["aggregate_tok_s"]))
                    time.sleep(.025)
                return [f.result() for f in futures]

        results, telemetry = sensors.measure(run)
        state = call(p6["DECISIONS"])
        check(not any(state[k] for k in ("active_requests", "queued_requests", "aggregate_tok_s")), state)
        complete = [r for r in results if "cancelled_at" not in r]
        for row in complete:
            key = row["domain"], temp
            sha = row["token_sha256"]
            check(sha == hashes.setdefault(key, sha), (key, sha, hashes[key]))
            row["reference_sha256"] = hashes[key]
            row["client_tok_s"] = row["decoded"] / (row["end"] - row["first"])
        if mode == "chunked":
            check(results[0]["first"] < results[1]["first"] - results[1]["ttft_ms"] / 1000
                  < results[0]["end"], "long request did not start during decode")
        if mode == "cancel":
            closed = results[1].pop("cancelled_at")
            check(any(t < closed and n == size for t, n, _ in live), "cancel before full batch")
            released = next(t for t, n, _ in live if t >= closed and n < size)
            check(released < min(r["end"] for r in complete), "sibling finished before release")
        seconds = max(r.pop("end") for r in complete) - min(r.pop("first") for r in complete)
        tokens = sum(r["decoded"] for r in complete)
        case = dict(mode=mode, clients=size, speculative=spec, temperature=temp, outputs=results,
                    decoded=tokens, decode_s=seconds, aggregate_tok_s=tokens / seconds,
                    peak_active=max(n for _, n, _ in live), peak_live_tok_s=max(s for _, _, s in live),
                    **telemetry)
        if mode == "cancel":
            case["release_ms_upper_bound"] = (released - closed) * 1000
            case["active_after"] = state["active_requests"]
            case["queued_after"] = state["queued_requests"]
        if mode in ("chunked", "reference"):
            usage = results[-1]["usage"]
            check(usage["prompt_tokens"] == 16384 and not usage["prompt_tokens_details"]["cached_tokens"],
                  usage)
        if mode == "scaling":
            check(case["peak_active"] == size and case["peak_live_tok_s"] > 0, case)
        cases.append(case)
        print(mode, names, spec, temp, round(tokens / seconds, 2), file=sys.stderr)
        return case

    for spec, temp in [(False, 0), (True, 0), (True, 1)]:
        if temp == 1:
            # Measure both temperatures with an empty speculative prefix tier.
            call("/v1/unload", {})
            call("/v1/load", {})
        for size in ([1, 2, 4] if args.max_concurrent == 4 else [1]):
            trials = [group(domains[i:i + size], spec, temp, "scaling")
                      for _ in range(args.repeats) for i in range(0, len(domains), size)]
            summaries.append(dict(clients=size, speculative=spec, temperature=temp,
                                  pooled_tok_s=sum(t["decoded"] for t in trials) /
                                  sum(t["decode_s"] for t in trials),
                                  median_tok_s=statistics.median(t["aggregate_tok_s"] for t in trials),
                                  mean_tau=statistics.mean(r["accept_tau"] for t in trials
                                                           for r in t["outputs"])))
    if args.max_concurrent == 4:
        group(["long"], False, 0, "reference")
        group(["coding", "long"], True, 0, "chunked")
        group(domains, True, 0, "cancel")
    return dict(cases=cases, summary=summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path.home() / "llm/models/muse-glimmer")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--max-concurrent", type=int, choices=(1, 4), default=4)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    check(1024 <= args.port <= 65535 and args.port != 8000 and args.repeats > 0, args)
    p6["idle"](args.port)
    sensors = p6["Sensors"]()
    idle = sensors.vram()
    check(idle < 1 << 30, f"GPU busy ({idle} bytes)")
    command = ["build/release/arclight-serve", "--start-unloaded", "--host", "127.0.0.1",
               "--port", str(args.port), "--checkpoint", str(args.models / "Muse-Glimmer-1.5-30B-INT4"),
               "--drafter", str(args.models / "DBlaze-P8"), "--kv", "q4_g64", "--tree-width", "23",
               "--tree-temp", "1.4", "--suffix-copy", "--prefix-ram-gb", "6",
               "--max-concurrent", str(args.max_concurrent), "--max-slot-context", "262144",
               "--prefill-chunk", "512"]
    call = p6["Client"](args.port)
    server = subprocess.Popen(command, stdout=sys.stderr)
    try:
        for _ in range(200):
            check(server.poll() is None, "server exited")
            try:
                call("/health")
                break
            except ConnectionRefusedError:
                time.sleep(.1)
        else:
            raise RuntimeError("server startup timed out")
        call("/v1/load", {})
        result = matrix(args, call, sensors)
        # Start unloading while a response is still streaming. The exclusive
        # route must drain its handler before it tears down the GPU context.
        streaming = threading.Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(stream, args.port, domains[0], True, 0,
                                  threading.Barrier(1), 0, False, streaming)
            check(streaming.wait(30), "drain stream did not start")
            active = call(p6["DECISIONS"])["active_requests"]
            check(active == 1, "drain requires an active request")
            start = clock()
            call("/v1/unload", {})
            unloaded = clock()
            drained = pending.result()
            check(start < drained["end"] <= unloaded, "unload did not overlap and drain SSE")
            check(drained["token_sha256"] == result["cases"][0]["outputs"][0]["token_sha256"],
                  drained)
            result["drain"] = dict(active=active, unload_ms=(unloaded - start) * 1000,
                                   done_ms=(drained["end"] - start) * 1000,
                                   token_sha256=drained["token_sha256"])
        for _ in range(50):
            if sensors.vram() <= idle:
                break
            time.sleep(.1)
        result.update(command=command, idle_bytes=idle, standby_bytes=sensors.vram())
        call("/v1/load", {})
        smoke = stream(args.port, domains[0], True, 0, threading.Barrier(1), 0, False)
        result["reload_sha256"] = smoke["token_sha256"]
        check(smoke["token_sha256"] == result["cases"][0]["outputs"][0]["token_sha256"], smoke)
    finally:
        server.terminate()
        server.wait(timeout=120)
    result.update(server_exit=server.returncode, after_exit_bytes=sensors.vram())
    print(json.dumps(result, indent=2, allow_nan=False))
    check(server.returncode == 0 and result["standby_bytes"] == idle, "shutdown or standby failed")


if __name__ == "__main__":
    main()
