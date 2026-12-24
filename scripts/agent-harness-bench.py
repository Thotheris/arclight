#!/usr/bin/env python3
"""Run real Hermes and extension-free Pi on isolated coding tasks (Linux + bwrap).

The default B70 uses the same SSH sensor helper as hermes-bench.py. Set
CE_BENCH_SENSOR_HOST for another synced checkout. Run against an idle server.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import json
import os
from pathlib import Path
import runpy
import signal
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request


DEFAULT = os.environ.get("CE_BENCH_BASE_URL", "http://127.0.0.1:8000/v1")
HERMES = Path(os.environ.get("CE_BENCH_HERMES", str(Path.home() / ".local/bin/hermes")))
INSTALL = Path(os.environ.get("CE_BENCH_HERMES_HOME", str(Path.home() / ".hermes")))
PI_FLAGS = ["--no-extensions", "--no-mcp", "--no-skills", "--no-prompt-templates",
            "--no-themes", "--no-context-files", "--no-session", "--offline"]
T1, T2, T3, T4, T5, T6 = TASKS = (
    "T1_read_extract", "T2_bugfix_test", "T3_json_patch", "T4_cpp_codegen_run",
    "T5_multi_file_search", "T6_concurrent_hermes_and_pi")
CONFIG = dict(service="indexer", workers=4, enabled=True, timeout_ms=750,
              retries=3, tags=["blue", "edge"], region="west", logging={"level": "info"})
COMPILE = "g++ -std=c++20 -O2 fib.cpp -o fib"
TEST = "python3 test_calc.py"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def fixture(task, harness):
    if task == T1:
        return ({"config.ini": "[build]\ntoken = arclight-742\n",
                 "metrics.json": '{"counts": [137, 29, 416, 53]}\n'},
                "Use tools to read both config.ini and metrics.json. Sum the counts. "
                "Reply only with the build token and the sum separated by a space. Do not edit files.")
    if task in (T2, T6):
        name, bug, values = ("multiply", "a + b", (12, -10, 0))
        if task == T6:
            if harness == "hermes":
                name, bug, values = "delta_a", "a + b", (1, -7, -8)
            else:
                name, bug, values = "sum_b", "a - b", (7, 3, 8)
        tests = f"from calc import {name}\n" + "".join(
            f"assert {name}({a}, {b}) == {want}\n"
            for (a, b), want in zip([(4, 3), (-2, 5), (0, 8)], values))
        return ({"calc.py": f"def {name}(a, b):\n    return {bug}\n",
                 "test_calc.py": tests + f"print('PASS {name}')\n"},
                f"Read calc.py and test_calc.py. Fix the arithmetic bug in {name} by editing "
                f"only calc.py. Run `{TEST}` via the shell and report the result.")
    if task == T3:
        return ({"service.json": json.dumps(CONFIG, indent=2) + "\n"},
                "Read service.json and edit it in place. Set workers to 8 and timeout_ms to 1200. "
                "Preserve all other keys, types and values. Report the two changes.")
    if task == T4:
        return ({}, "Write fib.cpp, a C++20 CLI taking one integer n (0 to 40) in argv[1]. "
                "Print only Fibonacci F(n) and a newline, F(0)=0 and F(1)=1. "
                f"Run `{COMPILE}` then run `./fib 10` and `./fib 20` in the shell. Report both outputs.")
    return ({"src/api/route.py": "def route(): return 'rain-811'\n",
             "lib/io/keys.py": "def release_marker(): return 'cedar-7391'\n",
             "lib/legacy.py": "def old_release_marker(): return 'pine-1391'\n",
             "tests/sample.py": "def marker(): return 'elm-812'\n",
             "tools/labels.py": "def release_label(): return 'spruce-729'\n"},
            "Search the directory tree for the Python function named exactly release_marker. "
            "Reply only with its relative file path and its returned token separated by a space. "
            "Do not edit files.")


def sandbox(home, hermes=False):
    # Hide other workspaces and the entire personal home, including from generated code.
    cmd = ["bwrap", "--die-with-parent", "--unshare-pid", "--ro-bind", "/", "/",
           "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/home", "--tmpfs", "/tmp",
           "--tmpfs", "/run", "--bind", str(home), str(home), "--chdir", str(home / "work")]
    if hermes:
        for path in (HERMES, INSTALL / "tools", INSTALL / "hermes-agent", INSTALL / "installs"):
            cmd.extend(["--ro-bind", str(path), str(path)])
        # The managed launcher needs writable locks and leases even in safe mode.
        for path in (INSTALL / "installs").glob("*"):
            for name in ("locks", "leases"):
                if (path / name).is_dir():
                    cmd.extend(["--tmpfs", str(path / name)])
    return cmd


def environment(home):
    return dict(HOME=str(home), PATH="/usr/bin:/bin", LANG="C.UTF-8", NO_COLOR="1",
                HERMES_HOME=str(home / ".hermes"), HERMES_DISABLE_LAZY_INSTALLS="1",
                PYTHONDONTWRITEBYTECODE="1")


def command(home, harness, args, prompt):
    if harness == "hermes":
        root = home / ".hermes"
        root.mkdir()
        (root / "installs").symlink_to(INSTALL / "installs", target_is_directory=True)
        return sandbox(home, True) + [
            str(HERMES), "chat", "--provider", "custom", "--base-url", args.base_url,
            "--model", args.model, "--api-key", "local", "--ignore-user-config", "--safe-mode",
            "--toolsets", "file,terminal", "--max-turns", "12", "--oneshot",
            "--format", "stream-json", "--reasoning", "low", "--query", prompt]
    agent = home / "agent"
    agent.mkdir()
    provider = dict(baseUrl=args.base_url, api="openai-completions", apiKey="local",
                    models=[dict(id=args.model, contextWindow=32768, maxTokens=2048)])
    (agent / "models.json").write_text(json.dumps({"providers": {"arclight": provider}}))
    return sandbox(home) + ["/usr/bin/pi", *PI_FLAGS, "--agent-dir", str(agent),
                            "--provider", "arclight", "--model", args.model, "--mode", "rpc"]


def verify(home, task, files, answer, calls, outputs):
    work = home / "work"

    def read(path):
        file = work / path
        check(file.resolve().is_relative_to(work) and file.is_file(), f"missing or unsafe {path}")
        return file.read_text()

    def run(argv):
        result = subprocess.run(sandbox(home) + argv, env=environment(home), timeout=10,
                                capture_output=True, text=True, stdin=subprocess.DEVNULL)
        check(result.returncode == 0, f"{' '.join(argv)} failed: {result.stderr[-120:]}")
        return result.stdout.strip()

    check(calls, "no tool calls")
    shell = "\n".join(data.get("command", "") for name, data in calls if name in ("bash", "terminal"))
    if task in (T1, T5):
        check(all(read(p) == text for p, text in files.items()), "read-only fixture changed")
        if task == T1:
            total = sum(json.loads(read("metrics.json"))["counts"])
            expected = f"arclight-742 {total}"
            check("arclight-742" in outputs and "416" in outputs, "missing evidence of both reads")
        else:
            expected = "lib/io/keys.py cedar-7391"
            check("cedar-7391" in outputs, "target absent from tool results")
        check(answer.strip() == expected, f"unexpected answer {answer[:100]!r}")
        return expected
    if task in (T2, T6):
        check(read("test_calc.py") == files["test_calc.py"], "test file changed")
        check(read("calc.py") != files["calc.py"], "calc.py unchanged")
        name = files["calc.py"].split("(")[0].split()[1]
        expected = f"PASS {name}"
        result = run(TEST.split())
        check(result == expected, f"unexpected test output {result[:100]!r}")
        check(TEST in shell and expected in outputs, "missing successful agent test run")
        return f"{expected} from agent and independent test"
    if task == T3:
        actual = json.loads(read("service.json"))
        expected = dict(CONFIG, workers=8, timeout_ms=1200)
        check(json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True),
              "service.json differs from expected 8-key object")
        return "workers=8, timeout_ms=1200, six other keys unchanged"
    check(read("fib.cpp").strip(), "empty fib.cpp")
    check(COMPILE in shell and all(f"./fib {n}" in shell for n in (10, 20)),
          "missing agent compile or execution commands")
    for n, want in [(10, "55"), (20, "6765")]:
        check(run(["./fib", str(n)]) == want, f"wrong ./fib {n} output")
    return "agent compiled and tested, independent F(10)=55 and F(20)=6765"


def events(proc, home, prompt, row, ready):
    """Read the two native event streams. Pi reports input excluding cache hits."""
    calls, outputs, answer = [], [], ""
    pi = row["harness"] == "pi"
    finished = False
    session_id = None

    def send(kind, **kwargs):
        proc.stdin.write(json.dumps(dict(type=kind, **kwargs)) + "\n")
        proc.stdin.flush()

    if pi:
        send("get_commands")
    for line in proc.stdout:
        event = json.loads(line)
        kind = event["type"]
        if kind == "response":
            check(event["success"], event.get("error", "Pi RPC failure"))
            if event["command"] == "get_commands":
                check(event["data"]["commands"] == [], "unexpected Pi extension commands")
                row["pi_commands"] = []
                # Both processes start together. Hold Pi's prompt during Hermes gateway startup.
                ready.wait(45)
                send("prompt", message=prompt)
        elif kind == "message_end" and event["message"]["role"] == "system":
            names = sorted(tool["name"] for tool in event["message"]["toolsAdded"])
            check(names == ["bash", "edit", "read", "write"], "unexpected Pi tools")
            row.update(pi_tools=names, pi_extensions_loaded=0)
        elif kind == "turn_end":
            msg = event["message"]
            check(msg.get("stopReason") not in ("error", "aborted"), msg.get("errorMessage", "Pi error"))
            usage = msg["usage"]
            row["turns"] += 1
            row["prompt_tokens"] += usage["input"] + usage["cacheRead"] + usage["cacheWrite"]
            row["cached_tokens"] += usage["cacheRead"]
            row["completion_tokens"] += usage["output"]
            answer = "".join(b["text"] for b in msg["content"] if b["type"] == "text")
            outputs.extend(json.dumps(r["content"]) for r in event["toolResults"] if not r["isError"])
        elif kind == "agent_settled":
            check(not event["aborted"] and "pi_tools" in row and "pi_commands" in row,
                  "Pi aborted or missing extension audit")
            finished = True
            proc.stdin.close()
        elif kind == "tool_execution_start":
            calls.append((event["toolName"], event["args"]))
        elif kind == "tool_use":
            calls.append((event["name"], event["input"]))
        elif kind == "tool_result" and not event["is_error"]:
            outputs.append(event["output"])
        elif kind == "result":
            check(not event.get("error"), event.get("error"))
            session_id = event["session_id"]
            usage = event["tokens"]
            row.update(prompt_tokens=usage["input"], cached_tokens=usage["cache_read"],
                       completion_tokens=usage["output"])
            answer = event["text"]
            finished = True
        row["tool_calls"] = len(calls)
    check(finished, "incomplete agent event stream")
    if not pi:
        db = sqlite3.connect(f"file:{home}/.hermes/state.db?mode=ro", uri=True)
        try:
            row["turns"], = db.execute("SELECT api_call_count FROM sessions WHERE id=?",
                                       (session_id,)).fetchone()
        finally:
            db.close()
    check(row["turns"] > 0 and row["completion_tokens"] > 0, "missing agent usage")
    return answer, calls, "\n".join(outputs)


def get(args, path):
    with urllib.request.urlopen(args.base_url + path, timeout=10) as response:
        return json.load(response)


def agent(args, task, harness, ready):
    row = dict(task=task, harness=harness, status="FAIL", exit_code=None, wall_s=0,
               turns=0, tool_calls=0, prompt_tokens=0, cached_tokens=0, completion_tokens=0)
    with tempfile.TemporaryDirectory(prefix="arclight-", dir="/tmp") as directory:
        home = Path(directory)
        work = home / "work"
        work.mkdir()
        files, prompt = fixture(task, harness)
        for path, text in files.items():
            (work / path).parent.mkdir(parents=True, exist_ok=True)
            (work / path).write_text(text)
        cmd = command(home, harness, args, prompt)
        start = time.monotonic()
        with tempfile.TemporaryFile(mode="w+") as err, subprocess.Popen(
                cmd, cwd=work, env=environment(home), text=True, stdout=subprocess.PIPE,
                stderr=err, stdin=subprocess.PIPE if harness == "pi" else subprocess.DEVNULL,
                start_new_session=True) as proc:
            def stop():
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

            deadline = threading.Timer(240, stop)
            deadline.start()
            try:
                try:
                    result = events(proc, home, prompt, row, ready)
                    proc.wait(timeout=10)
                finally:
                    deadline.cancel()
                    stop()
                    row["exit_code"] = proc.wait()
                    row["wall_s"] = round(time.monotonic() - start, 3)
                    state = get(args, "/decisions")
                    row.update(last_decode_tok_s=state["last_decode_tok_s"],
                               last_accept_tau=state["last_accept_tau"],
                               token_sha256=state["last_token_sha256"])
                check(row["exit_code"] == 0, f"agent exited {row['exit_code']}")
                row["evidence"] = verify(home, task, files, *result)
                row["status"] = "PASS"
            except Exception as exc:
                row["evidence"] = " ".join(str(exc).split())[:240]
                err.seek(0)
                print(f"{task} {harness}: {row['evidence']} {err.read()[-350:]}", file=sys.stderr)
    return row


def group(args, task, harnesses):
    before = get(args, "/decisions")
    check(before["active_requests"] == before["queued_requests"] == 0, "server is busy")
    ready = threading.Event()
    if task != T6:
        ready.set()
    samples = []
    peak_active = peak_pending = 0
    seen = before["requests_served"]
    with ThreadPoolExecutor(max_workers=len(harnesses)) as pool:
        jobs = [pool.submit(agent, args, task, name, ready) for name in harnesses]
        while True:
            done = all(job.done() for job in jobs)
            state = get(args, "/decisions")
            peak_active = max(peak_active, state["active_requests"])
            peak_pending = max(peak_pending, state["active_requests"] + state["queued_requests"])
            if peak_active or state["requests_served"] > seen or jobs[0].done():
                ready.set()
            if state["requests_served"] > seen:
                seen = state["requests_served"]
                samples.append(dict(requests_served=seen, completion_tokens=state["last_completion_tokens"],
                                    decode_tok_s=state["last_decode_tok_s"],
                                    token_sha256=state["last_token_sha256"]))
            if done:
                break
            time.sleep(.1)
        rows = [job.result() for job in jobs]
    return dict(task=task, results=rows, before=before, after=state, completions=samples,
                peak_active_requests=peak_active, peak_active_plus_queued=peak_pending)


def markdown(report):
    lines = ["# Arclight dual-harness agent benchmark", "",
             f"`{report['model']}` at `{report['base_url']}` · {report['utc']}", "",
             "| Task | Harness | Result | Exit | Wall s | Tools | Turns | Prompt | Cached | Output | Last tok/s | Last τ | Evidence |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for group_data in report["runs"]:
        for r in group_data["results"]:
            evidence = r["evidence"].replace("|", "\\|")
            lines.append(f"| {r['task']} | {r['harness']} | {r['status']} | {r['exit_code']} | "
                         f"{r['wall_s']:.2f} | {r['tool_calls']} | {r['turns']} | {r['prompt_tokens']} | "
                         f"{r['cached_tokens']} | {r['completion_tokens']} | {r['last_decode_tok_s']:.2f} | "
                         f"{r['last_accept_tau']:.2f} | {evidence} |")
    lines += ["", "Prompt totals include cache hits. Turns count model calls. Wall time includes CLI startup. "
              "Last decode rates, acceptance and token hashes are server snapshots at process exit. "
              "Concurrent snapshots can reflect either client.", ""]
    if "pi_flags" in report:
        lines += [f"Pi ran with `{' '.join(PI_FLAGS)} --agent-dir <temporary>`. "
                  "The RPC audit requires zero registered commands and only bash, edit, read and write.", ""]
    if "pooled_tok_s" in report:
        lines += [f"Sampled decode throughput was {report['pooled_tok_s']:.2f} tok/s pooled and "
                  f"{report['median_tok_s']:.2f} tok/s median across {report['sample_count']} "
                  f"of {report['requests']} requests.", ""]
    for run in report["runs"]:
        if run["task"] == T6:
            b, a = run["before"], run["after"]
            lines += ["## Concurrent bug fixes", "",
                      f"Peak active requests reached {run['peak_active_requests']} "
                      f"({run['peak_active_plus_queued']} including queued). "
                      f"Requests served rose from {b['requests_served']} to {a['requests_served']} "
                      f"and RAM prefix hits from {b['prefix_ram_hits']} to {a['prefix_ram_hits']}. "
                      f"The final server mean τ was {a['mean_accept_tau']:.2f}. "
                      f"Device VRAM usage was {a['device_vram_used_bytes'] / 2**30:.2f} "
                      f"of {a['vram_total_bytes'] / 2**30:.2f} GiB.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=DEFAULT)
    parser.add_argument("--model")
    parser.add_argument("--harnesses", default="hermes,pi", choices=["hermes", "pi", "hermes,pi"])
    parser.add_argument("--skip-concurrent", action="store_true")
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--out-md", type=Path)
    args = parser.parse_args()
    args.base_url = args.base_url.rstrip("/")
    models = [m["id"] for m in get(args, "/models")["data"]]
    args.model = args.model or models[0]
    initial = get(args, "/decisions")
    check(initial["loaded"] and args.model in models and initial["model_id"] == args.model,
          "requested model is not loaded")
    sensor_host = os.environ.get("CE_BENCH_SENSOR_HOST")
    if sensor_host:
        subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", sensor_host,
                        "sh -c 'pgrep -x xe-serve >/dev/null; test $? -eq 1'"], check=True)
    measure = runpy.run_path(str(Path(__file__).with_name("hermes-bench.py")))["measure_stream"]
    report = dict(base_url=args.base_url, model=args.model, runs=[],
                  utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    harnesses = args.harnesses.split(",")
    if "pi" in harnesses:
        report["pi_flags"] = PI_FLAGS
    batches = [(task, [name]) for task in TASKS[:-1] for name in harnesses]
    if len(harnesses) == 2 and not args.skip_concurrent:
        batches.append((T6, harnesses))
    for task, names in batches:
        print(task, *names, file=sys.stderr, flush=True)
        run, sensors = measure(lambda: group(args, task, names))
        run.update(sensors)
        report["runs"].append(run)
        for row in run["results"]:
            print(row["status"], row["wall_s"], row["evidence"], file=sys.stderr, flush=True)
    report["requests"] = sum(r["after"]["requests_served"] - r["before"]["requests_served"]
                             for r in report["runs"])
    samples = [s for r in report["runs"] for s in r["completions"]
               if s["completion_tokens"] > 1 and s["decode_tok_s"] > 0]
    if samples:
        tokens = sum(s["completion_tokens"] - 1 for s in samples)
        seconds = sum((s["completion_tokens"] - 1) / s["decode_tok_s"] for s in samples)
        report.update(sample_count=len(samples), pooled_tok_s=tokens / seconds,
                      median_tok_s=statistics.median(s["decode_tok_s"] for s in samples))
    report["ok"] = all(row["status"] == "PASS" for r in report["runs"] for row in r["results"])
    if any(r["task"] == T6 and r["peak_active_plus_queued"] < 2 for r in report["runs"]):
        print("No overlapping server requests observed during T6", file=sys.stderr)
        report["ok"] = False
    summary = markdown(report)
    print(summary)
    if args.out_json:
        args.out_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.out_md:
        args.out_md.write_text(summary)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
