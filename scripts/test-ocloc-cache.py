#!/usr/bin/env python3
"""Host-side unit tests for cmake/ocloc_embed.cmake content-addressed caching."""
import hashlib
import os
from pathlib import Path
import stat
import struct
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent.parent
EMBED = ROOT / "cmake" / "ocloc_embed.cmake"

FAKE_OCLOC = '''#!/usr/bin/env python3
import hashlib, os, struct, sys

if "--version" in sys.argv:
    print(os.environ.get("FAKE_OCLOC_VERSION", "ocloc-stub-1.0"))
    sys.exit(0)

args = sys.argv[1:]
src = args[args.index("-file") + 1]
out = args[args.index("-o") + 1]
opts = args[args.index("-options") + 1]
counter = os.environ["FAKE_OCLOC_COUNTER"]
with open(counter, "a") as f:
    f.write("1\\n")

grf = 256 if "256-GRF" in opts else 128
spill = 64 if "-DSPILL_CONTROL" in opts else 0
src_hash = hashlib.sha256(open(src, "rb").read()).hexdigest()[:16]
zeinfo = (
    f"version: 1.38\\n"
    f"kernels:\\n"
    f"  - name: stub_{src_hash}\\n"
    f"    execution_env:\\n"
    f"      grf_count: {grf}\\n"
    f"      slm_size: 256\\n"
    + (f"      spill_size: {spill}\\n" if spill else "")
    + "...\\n"
).encode()

# Minimal ELF64 little-endian with 1 section of type SHT_ZEBIN_ZEINFO (0xff000011).
ehdr_size = 64
shdr_size = 64
sh_offset = ehdr_size + len(zeinfo)
e_ident = b"\\x7fELF\\x02\\x01\\x01" + b"\\x00" * 9
ehdr = struct.pack(
    "<16sHHIQQQIHHHHHH",
    e_ident, 1, 0, 1, 0, 0, sh_offset, 0, ehdr_size, 0, 0, shdr_size, 1, 0
)
shdr = struct.pack(
    "<IIQQQQIIQQ",
    0, 0xFF000011, 0, 0, ehdr_size, len(zeinfo), 0, 0, 1, 0
)
with open(out, "wb") as f:
    f.write(ehdr + zeinfo + shdr)
'''


def run_embed(ocloc, src, out, cache_dir, *, symbol="demo", grf=128,
              extra_opts="", allow_spill=False, extra_deps="", env=None):
    cmd = [
        "cmake",
        f"-DOCLOC={ocloc}",
        f"-DSOURCE={src}",
        f"-DHEADER_OUT={out}",
        f"-DSYMBOL={symbol}",
        f"-DGRF_MODE={grf}",
        f"-DEXTRA_OPTIONS={extra_opts}",
        f"-DALLOW_SPILL={'TRUE' if allow_spill else 'FALSE'}",
        f"-DEXTRA_DEPS={extra_deps}",
        f"-DCACHE_DIR={cache_dir}",
        "-P", str(EMBED),
    ]
    return subprocess.run(cmd, env=env, capture_output=True, text=True)


def invocations(counter: Path) -> int:
    return len(counter.read_text().splitlines()) if counter.exists() else 0


def main():
    with tempfile.TemporaryDirectory(prefix="arclight-ocloc-test-") as td:
        tmp = Path(td)
        ocloc = tmp / "fake_ocloc"
        ocloc.write_text(FAKE_OCLOC)
        ocloc.chmod(ocloc.stat().st_mode | stat.S_IXUSR)

        counter = tmp / "count.txt"
        env = dict(os.environ, FAKE_OCLOC_COUNTER=str(counter), FAKE_OCLOC_VERSION="v1")

        kdir = tmp / "kernels"
        kdir.mkdir()
        common = kdir / "common.h"
        common.write_text("#define SCALE 1.0f\n")
        src = kdir / "demo.cl"
        src.write_text('#include "common.h"\nkernel void k() {}\n')

        cache = tmp / "cache"
        rel_out = tmp / "release" / "demo.hpp"
        diag_out = tmp / "diagnostic" / "demo.hpp"

        # 1. Cold build (release): cache miss -> 1 ocloc invocation.
        r = run_embed(ocloc, src, rel_out, cache, extra_deps=str(common), env=env)
        assert r.returncode == 0, r.stderr
        assert invocations(counter) == 1
        assert rel_out.is_file()

        # 2. Second build in separate build dir (diagnostic): cache hit -> still 1 invocation, byte-identical!
        r = run_embed(ocloc, src, diag_out, cache, extra_deps=str(common), env=env)
        assert r.returncode == 0, r.stderr
        assert invocations(counter) == 1, f"expected cache hit, got {invocations(counter)} runs"
        assert rel_out.read_bytes() == diag_out.read_bytes()

        # 3. Editing included local header common.h invalidates cache -> 2 invocations.
        common.write_text("#define SCALE 2.0f\n")
        r = run_embed(ocloc, src, diag_out, cache, env=env)  # discovered via #include scan too
        assert r.returncode == 0, r.stderr
        assert invocations(counter) == 2

        # 4. Changing GRF mode invalidates cache -> 3 invocations.
        r = run_embed(ocloc, src, diag_out, cache, grf=256, env=env)
        assert r.returncode == 0, r.stderr
        assert invocations(counter) == 3

        # 5. Upgrading ocloc version invalidates cache -> 4 invocations.
        env_v2 = dict(env, FAKE_OCLOC_VERSION="v2")
        r = run_embed(ocloc, src, diag_out, cache, grf=256, env=env_v2)
        assert r.returncode == 0, r.stderr
        assert invocations(counter) == 4

        # 6. Corrupt cache entry fails closed and recompiles cleanly -> 5 invocations.
        for entry in cache.glob("demo-*.hpp"):
            entry.write_text("// corrupted\n")
        r = run_embed(ocloc, src, diag_out, cache, grf=256, env=env_v2)
        assert r.returncode == 0, r.stderr
        assert invocations(counter) == 5
        assert "inline constexpr OclocBinary demo{" in diag_out.read_text()

        # 7. Gate 5 planted spill control still fails red when ALLOW_SPILL=FALSE.
        r = run_embed(ocloc, src, tmp / "spill.hpp", cache,
                      extra_opts="-DSPILL_CONTROL", allow_spill=False, env=env_v2)
        assert r.returncode != 0 and "exceeds hardware budget" in (r.stdout + r.stderr)

        # 8. Planted spill control succeeds when ALLOW_SPILL=TRUE and hits cache on repeat.
        before = invocations(counter)
        r = run_embed(ocloc, src, tmp / "spill.hpp", cache,
                      extra_opts="-DSPILL_CONTROL", allow_spill=True, env=env_v2)
        assert r.returncode == 0, r.stderr
        assert invocations(counter) == before + 1
        r = run_embed(ocloc, src, tmp / "spill2.hpp", cache,
                      extra_opts="-DSPILL_CONTROL", allow_spill=True, env=env_v2)
        assert r.returncode == 0, r.stderr
        assert invocations(counter) == before + 1
        assert (tmp / "spill.hpp").read_bytes() == (tmp / "spill2.hpp").read_bytes()

    print("PASS: all 8 ocloc cache contract checks passed (hits, invalidations, corruption recovery, Gate 5 spill)")


if __name__ == "__main__":
    main()
