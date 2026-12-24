#!/usr/bin/env python3
"""Offline arithmetic and index checks for the December 2026 inference survey.

Reads archived receipts only. No engine imports, device access or timing.
"""
import json
from math import ceil, isclose
from pathlib import Path


RECEIPTS = Path(__file__).resolve().parents[1] / "docs" / "benchmarks"
H, VOCAB, RING, BLOCK = 6656, 202048, 2080, 256
LOCAL = 39 * 1024
DRAFT = 5 * 2 * 8 * 128 * 2
GLOBAL = 13 * 4 * 72  # Q4_g64
MIB = 1 << 20


def read(name):
    return json.loads((RECEIPTS / (name + ".json")).read_text())


def check_receipts():
    data = read("combined-opt1245")
    bw = next(r["GB_s"]["median"] for r in read("p0-roofline")["results"]
              if r["name"] == "block8" and r["lsc"] == "default")
    head = VOCAB * H * 132 // 256
    weight = 52 * H * (8704 + 4096 + 3 * 19968) * 132 // 256 + head
    print(f"QAT weights incl. head {weight:,} B, head {head:,} B, "
          f"one-read reference {bw * 1e9 / weight:.2f} tok/s at {bw:.2f} GB/s")
    for temp in (0, 1):
        runs = [r for r in data["trials"] if r["temperature"] == temp and
                r["width"] == 23 and not r["suffix_copy"] and not r["ze"]]
        seconds = sum(r["decode_s"] for r in runs)
        ids = sum(r["generated_tokens"] - 1 for r in runs)
        steps = sum(r["steps"] for r in runs)
        print(f"W23 T={temp}, no copy: {ids} IDs / {steps} rounds, {ids / seconds:.2f} tok/s")
        for r in runs:
            print(f"  {r['domain']:6} {r['generated_tokens'] - 1} IDs / {r['steps']} rounds, "
                  f"{r['decode_s'] * 1e3 / r['steps']:.2f} ms/round, "
                  f"{r['decode_s'] / seconds:.1%} of time")
        if temp == 0:
            prose, = [r for r in runs if r["domain"] == "prose"]
            saved = 6 * prose["decode_s"] / prose["steps"]
            print(f"  Sensitivity with six fewer prose rounds: {ids / (seconds - saved):.2f} tok/s")
    case, = [r for r in data["http"]["cases"] if r["mode"] == "scaling" and
             r["clients"] == 4 and r["speculative"] and not r["temperature"]]
    rounds = [r["decoded"] / r["accept_tau"] for r in case["outputs"]]
    assert all(isclose(n, round(n)) for n in rounds)
    # One step per live slot per group. Even perfect overlap needs max(rounds) groups.
    avoided = round(sum(rounds) - max(rounds))
    print(f"HTTP greedy B4: rounds {list(map(round, rounds))}, "
          f"{1e3 * (case['decode_s'] - case['decoded'] / 200):.2f} ms to save for 200 tok/s")
    print(f"At most {avoided} redundant draft head passes at fixed rounds, "
          f"{head * avoided / (bw * 1e6):.2f} ms of ideal stream traffic")
    # One FC over five taps and five pairs of K/V projections at S8 + FP32 scales.
    kv_weights = 5 * 2 * H * 1024 * 260 // 256
    group_bytes = 5 * H * H * 260 // 256 + kv_weights
    skipped = (16128 - RING) // 16
    print(f"{skipped} dead groups at 16K: {skipped * group_bytes / 1e9:.2f} GB nominal, "
          f"{skipped * group_bytes / (bw * 1e6):.2f} ms at stream rate")
    print(f"Replay of all draft K/V projections: {RING // 16 * kv_weights / 1e9:.2f} GB nominal")
    rows = [r for group in read("agent-harness-bench")["runs"] for r in group["results"]]
    prompt, cached, output = (sum(r[k] for r in rows) for k in
                              ("prompt_tokens", "cached_tokens", "completion_tokens"))
    print(f"Agents: {cached}/{prompt} cached ({cached / prompt:.2%}), "
          f"{prompt - cached} uncached, {output} output")


def physical_ring(n):
    # Label each slot by its last absolute writer. Empty slots are absent on export.
    slots = [None] * min(n, RING)
    for j in range(max(0, n - RING), n):
        slots[j % RING] = j
    return slots


def check_rewind():
    checked = 0
    for boundary in (0, 1792, 2048, 2304, 4096, 16128, (1 << 20) - BLOCK):
        expected = physical_ring(boundary)
        for delta in range(BLOCK):
            n = boundary + delta + 1
            # A cold final chunk begins no later than the first saved boundary.
            before = physical_ring((n - 1) // 512 * 512)
            old = {j % RING: before[j % RING] for j in range(boundary, n) if j >= RING}
            end = physical_ring(n)
            for cut in {boundary, n - 1}:
                restored = end[:min(RING, cut)]
                for j in range(max(cut, RING), n):
                    if j % RING < len(restored):
                        restored[j % RING] = old[j % RING]
                assert restored == (expected if cut == boundary else physical_ring(cut))
                checked += 1
    print(f"Rewind: {checked} physical token-index comparisons passed")
    n = 16384
    a, last = (n - 1) // BLOCK * BLOCK, n - 1

    def payload(length):
        return length * (GLOBAL + 4) + min(length, RING) * (LOCAL + DRAFT)

    pair = payload(a) + payload(last)
    shared = payload(last) + (last - a) * (LOCAL + DRAFT)
    print(f"16K cold two-view payload {pair / MIB:.2f} -> {shared / MIB:.2f} MiB "
          f"({1 - shared / pair:.1%} saving)")
    print(f"Draft ring {RING * DRAFT / MIB:.2f} MiB, packed input "
          f"{RING * (H + H // 256 * 4) / MIB:.2f} MiB")
    # Existing writes cut the last chunk at a and last, then run one final row.
    tails = ceil((last - a) / 16) + 1
    print(f"16K cold, 512-token chunks with both writes: {a // 16 + tails} commit groups, "
          f"{RING // 16 + tails} if skipping dead groups, "
          f"{ceil((n - a + RING) / 16)} if also removing the cuts")


def check_splits():
    # Global NoPE path only. Compare the original split intervals before the tree.
    def prefix(pos, depth):
        end = pos + depth + 1
        span = max(16, (end + 127) // 128)
        return [(min(pos, p * span), min(pos, (p + 1) * span)) for p in range(128)]
    for base in (2048, 16384, 262144, (1 << 20) - 256):
        safe = 0
        for residue in range(128):
            pos = base + residue
            first = prefix(pos, 0)
            equal = all(first == prefix(pos, d) for d in range(1, 16))
            assert equal == (residue <= 112)
            safe += equal
        print(f"Global tree splits at {base}..{base + 127}: {safe}/128 common prefix grids")


if __name__ == "__main__":
    check_receipts()
    check_rewind()
    check_splits()
