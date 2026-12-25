#!/usr/bin/env python3
"""Verify embedded ELF bytes, release symbol isolation and B70 dispatch parity."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def binaries(build):
    out = {}
    for header in sorted(build.glob("*.hpp")):
        source = header.read_text()
        meta = re.search(r'sizeof\(\w+_bytes\), (\d+), (\d+), (\d+), "(\w{64})"', source)
        if not meta:
            continue
        grf, spill, slm = map(int, meta.groups()[:3])
        data = bytes.fromhex("".join(re.findall(r"0x([0-9a-f]{2}),", source)))
        require(data.startswith(b"\x7fELF") and digest(data) == meta[4], header)
        require(grf in (128, 256) and slm <= 131072, header)
        require((spill > 0) == (header.stem == "contract_spill"), header)
        out[header.stem] = dict(sha256=digest(data), bytes=len(data), grf=grf,
                                spill_bytes=spill, slm_bytes=slm)
    require("spec_round" in out and out["spec_round"]["grf"] == 128 and
            out["dflash2_kernels"]["grf"] == 256, "speculative kernel mode")
    require(out["glimmer_seams"]["grf"] == 128 and out["glimmer_seams"]["slm_bytes"] <= 256
            and out["qat_gemm"]["grf"] == 256, "QAT kernel resources")
    require(len(out) == 22, f"{build} has {len(out)} embedded binaries")
    return out


def qat_forward(trace, speculative):
    # Ignore weight upload, prefill, and the draft head's separate prequant.
    launches = [line.split()[1] for line in trace.decode().split("\ntoken ", 1)[1].splitlines()
                if line.startswith("launch ")]
    if speculative:
        launches = launches[launches.index("dflash_tree_to_step_state") + 1:
                            launches.index("dflash_verify_tree")]
    else:
        launches = launches[:launches.index("logit_topk64_merge") + 1]
    if "embed_gather_qat_g256" not in launches:
        return None
    fused = {"rmsnorm_weighted_qat": 1, "attn_gate_qat_prequant": 52,
             "post_norm_res_pre_norm_qat": 104, "swiglu_qat_prequant": 52}
    require(len(launches) == 577 and "qat_quant_g256" not in launches and
            all(launches.count(name) == count for name, count in fused.items()),
            "QAT target forward lost seam fusion")
    return dict(launches=len(launches), fused_prequants=sum(fused.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--drafter", type=Path, help="trace single-graph speculative production")
    args = parser.parse_args()
    release, diagnostic = Path("build/release"), Path("build/diagnostic")
    blobs = binaries(release)
    require(blobs == binaries(diagnostic), "zebin mismatch")
    symbols, binaries_sha = {}, {}
    for build in [release, diagnostic]:
        for name in ["arclight-serve", "arclight-verify"]:
            path = build / name
            binaries_sha[str(path)] = digest(path.read_bytes())
            output = subprocess.check_output(["nm", "-C", path], text=True)
            symbols[str(path)] = {key: output.count(key) for key in ("TapRecorder", "LiveTap", "Autobrane")}
            require(bool(sum(symbols[str(path)].values())) == (build == diagnostic), path)
    for proc in ("arclight-serve", "xe-serve"):
        require(subprocess.run(["pgrep", "-x", proc]).returncode == 1, f"{proc} active")
    require(not re.search(r":(8000|18080)\s", subprocess.check_output(["ss", "-Hlnt"], text=True)),
            "server port in use")
    traces = {}
    previous = None
    for build in [release, diagnostic]:
        command = [build / "trace_production", args.checkpoint]
        if args.drafter:
            command.append(args.drafter)
        run = subprocess.run(command, capture_output=True, check=True)
        if build == diagnostic:
            require(b"capture_capacity 0" in run.stderr.splitlines(), "diagnostic capture allocation")
        if args.drafter:
            require(b"launch dflash_verify_tree 1 1 1 " in run.stdout and
                    b"launch kv_compact_all 52 1 1 " in run.stdout, "missing speculative graph")
        trace = run.stdout
        if previous is not None:
            require(previous == trace, "dispatch trace mismatch")
        previous = trace
        counts = {kind: sum(line.startswith(kind + " ") for line in trace.decode().splitlines())
                  for kind in ["alloc", "group", "launch", "token"]}
        require(counts["token"] == 32 and min(counts.values()) > 0, counts)
        traces[build.name] = dict(sha256=digest(trace), bytes=len(trace), counts=counts,
                                  qat_forward=qat_forward(trace, bool(args.drafter)),
                                  stderr=run.stderr.decode().strip())
    print(json.dumps(dict(zebins=blobs, executable_sha256=binaries_sha, nm_counts=symbols,
                          trace_production=traces, checkpoint=str(args.checkpoint)), indent=2))


if __name__ == "__main__":
    main()
