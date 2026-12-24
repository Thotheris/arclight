"""Validate arclight-verify run files and emit one deterministic P3.4 JSON receipt."""
import hashlib
import json
import re
import socket
import statistics
import struct
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
presets = ("release", "diagnostic")
domains = ("coding", "math", "prose", "tool")
lengths = (4096, 16384)


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def token_hash(tokens):
    return sha(struct.pack(f"<{len(tokens)}I", *tokens))


def modules(preset):
    build = Path("build") / preset
    cache = (build / "CMakeCache.txt").read_text()
    enabled = int(preset == "diagnostic")
    require(f"CE_ENABLE_TELEMETRY:BOOL={enabled}" in cache, "unexpected telemetry flag")
    symbols = subprocess.check_output(["nm", "-C", build / "arclight-verify"], text=True)
    for name in ("ce::shootout(", "ce::replay_abc(", "ce::GlimmerRunner::captures()"):
        require((name in symbols) == enabled, f"{preset}: {name}")
    result = {}
    for header in sorted(build.glob("*.hpp")):
        s = header.read_text()
        if "OclocBinary" not in s:
            continue
        name = header.stem
        binary = bytes.fromhex("".join(re.findall(r"0x([0-9a-fA-F]{2}),", s)))
        info = re.search(r'sizeof\(\w+_bytes\), (\d+), (\d+), (\d+), "([0-9a-f]{64})"', s)
        require(info and binary.startswith(b"\x7fELF") and sha(binary) == info[4], name)
        grf, spill, slm = map(int, info.groups()[:3])
        require(grf in (128, 256) and slm <= 131072 and
                (spill > 0) == (name == "contract_spill"), name)
        result[name] = dict(sha256=sha(binary), size=len(binary), grf=grf,
                            spill_bytes=spill, slm_bytes=slm)
    require("contract_spill" in result and "glimmer_attn" in result, preset)
    return result


def audit(expected):
    hashes = modules("release")
    require(hashes == modules("diagnostic"), "embedded modules differ")
    trace = (root / "release.trace").read_bytes()
    require(trace == (root / "diagnostic.trace").read_bytes(), "dispatch or allocation mismatch")
    require((root / "diagnostic.capture").read_text() == "capture_capacity 0\n", "capture allocation")
    decode = trace.split(b"prefill\n")[1]
    tokens = [int(t) for t in re.findall(rb"^token (\d+)$", decode, re.M)]
    require(token_hash(tokens) == expected and b"alloc " not in decode and b"launch " in decode,
            "missing launches, unexpected allocation or token mismatch")
    passes = []
    for i in range(1, 4):
        for preset in presets:
            data = json.loads((root / f"{preset}-{i}.txt").read_text().splitlines()[-1])
            require(data["generated_tokens"] == 32 and data["token_sha256"] == expected, "warm hash")
            passes.append(dict(preset=preset, **data))
    rates = {}
    tests = {}
    for preset in presets:
        runs = [p for p in passes if p["preset"] == preset]
        speeds = [p["tokens_per_s_pooled"] for p in runs]
        rates[preset] = dict(pooled=statistics.harmonic_mean(speeds),
                             median=statistics.median(speeds), stdev=statistics.stdev(speeds))
        result = (root / (preset + ".ctest")).read_text()
        match = re.search(r"100% tests passed(?:, 0 tests failed)? out of (\d+)", result)
        require(match, "CTest failure")
        tests[preset] = int(match[1])
    return dict(remote_ctest_passed=tests, modules_both_presets=hashes,
                telemetry_compiled={"release": False, "diagnostic": True},
                symbols_only_in_diagnostic=["shootout", "replay_abc", "GlimmerRunner::captures"],
                planted_spill_control="contract_spill",
                production_trace=dict(sha256_both=sha(trace), prompt="coding",
                    launch_count=trace.count(b"launch "), inference_launch_count=decode.count(b"launch "),
                    allocations_including_load=trace.count(b"alloc "), inference_allocations=0,
                    diagnostic_capture_capacity=0, token_sha256=expected),
                warmup="same prefill and eight decode steps, reset before measurement",
                warm_passes=passes, rates=rates,
                diagnostic_pooled_delta_pct=100*(rates["diagnostic"]["pooled"]/rates["release"]["pooled"]-1))


def read(name):
    data = json.loads((root / name / "run.json").read_text())
    panels = data.pop("results")
    labels = list(domains)
    if name in ("exl5", "int8", "q4_g64", "q4_gs32"):
        labels += [f"niah_{n}" for n in lengths]
    require([p["domain"] for p in panels] == labels, name)
    for p in panels:
        if p["domain"].startswith("niah_"):
            require(p["domain"] == f"niah_{p['prompt_tokens']}", "haystack length")
        require(len(p["tokens"]) == 32 and token_hash(p.pop("tokens")) == p["token_sha256"], name)
    data["rows"] = {p.pop("domain"): p for p in panels}
    return data


def summarize(rows):
    stats = {}
    for k in ("kl", "delta_nll", "top1", "top5", "parity", "tokens_per_s_pooled",
              "tokens_per_s_median", "gpu_mhz", "power_w", "temp_c", "peak_vram_bytes"):
        values = [row[k] for row in rows]
        stats[k] = dict(mean=statistics.mean(values), median=statistics.median(values))
    stats["pooled_tok_s"] = 31*len(rows)/sum(row["decode_s"] for row in rows)
    stats["peak_bytes"] = max(row["peak_vram_bytes"] for row in rows)
    return stats


def compare(run, reference, domain):
    row = run["rows"][domain].copy()
    ref = reference["rows"][domain]
    for key in ("chat", "prompt", "prompt_sha256", "prompt_tokens"):
        require(row.pop(key, None) == ref.get(key), f"{domain}: unmatched {key}")
    comparison = row.pop("comparison", None)
    if run is reference:
        comparison = dict(kl=0, delta_nll=0, top1=1, top5=1, parity=True, first_diff=None,
                          positions=1 if domain.startswith("niah") else 32)
    require(comparison and comparison["kl"] >= -1e-12, "missing or invalid comparison")
    if domain.startswith("niah"):
        require(row["retrieval"]["needle_index"] < ref["prompt_tokens"]/3 and
                row["retrieval"]["needle_index"] < ref["prompt_tokens"]-2048, "needle position")
        row["median_decode_ms"] = 1000/row["tokens_per_s_median"]
        row["mean_decode_ms"] = row["decode_s"]*1000/31
    else:
        require(comparison["parity"] == (ref["token_sha256"] == row["token_sha256"]), "greedy parity")
    return dict(**row, **comparison)


def panel(runs, ref):
    output = {}
    for name, data in runs.items():
        rows = {k: compare(data, ref, k) for k in domains}
        output[name] = dict(checkpoint=data["checkpoint"], kv=data["kv"], prompts=rows,
                            aggregate=summarize(list(rows.values())))
    return output


def main():
    golden = read("gold")
    weights = {"bf16": golden, **{f"exl{i}": read(f"exl{i}") for i in (4, 5, 6)}}
    if (root / "qat").exists():
        weights["qat"] = read("qat")
    base = weights["exl5"]
    kv = {"bf16": base, **{key: read(key) for key in ("int8", "q4_g64", "q4_gs32")}}
    require(all(x["kv"] == "BF16" for x in weights.values()), "weight KV mismatch")
    require([x["kv"] for x in kv.values()] == ["BF16", "Q8_0", "Q4_g64", "Q4_gs32"], "KV labels")
    require(all(x["checkpoint"] == base["checkpoint"] for x in kv.values()), "KV weights mismatch")
    tokenizer = {sha((Path(x["checkpoint"]) / "tokenizer.json").read_bytes()) for x in weights.values()}
    require(len(tokenizer) == 1, "different tokenizers")
    prompts = {k: {f: row[f] for f in ("prompt", "chat", "prompt_tokens", "prompt_sha256")}
               for k, row in golden["rows"].items()}
    niah = {}
    for n in lengths:
        k = f"niah_{n}"
        niah[n] = dict(prompt_sha256=base["rows"][k]["prompt_sha256"],
                       formats={fmt: compare(data, base, k) for fmt, data in kv.items()})
    qat = Path(golden["checkpoint"]).with_name("Muse-Glimmer-1.5-30B-INT4")
    receipt = dict(schema="ce.p3.4.v1", host=socket.gethostname(), gpu="Arc Pro B70 / BMG-G31",
        tokenizer_sha256=tokenizer.pop(), official_int4=dict(path=str(qat), present=qat.is_dir(),
            status="measured" if "qat" in weights else "not on disk" if not qat.is_dir() else "not run",
            option="arclight-verify --shootout --qat <dir> --reference <gold> --output <new_dir>"),
        method=dict(template="Low, current date omitted, generation prompt, no second BOS",
            quality="KL(reference || candidate) and candidate minus reference NLL in nats over 202048 softcapped logits. Reference greedy prefixes. Top-5 is intersection / 5.",
            parity="Independent 32-ID greedy continuations. SHA-256 of uint32 LE. Zero-based first_diff, null if identical. NIAH comparisons cover only the first ID.",
            timing="31 decode steps after first prediction, includes full logits except warm audit. Prompt aggregates weight domains equally.",
            sensors="Decode medians, peak sampled device-wide Sysman used VRAM in bytes",
            bf16_matrix_cache_budget_bytes=29<<30, local_kv="39 BF16 rings with 2080 slots",
            niah="One greedy completion token after assistant prefix. Cache allocation excludes scratch. First decode grows global capacity."),
        prompts=prompts, weights=panel(weights, golden), global_kv=panel(kv, base),
        niah=niah, audit=audit(weights["exl4"]["rows"]["coding"]["token_sha256"]))
    print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
