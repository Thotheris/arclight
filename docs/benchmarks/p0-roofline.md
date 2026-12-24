# Arclight · B70 microbenchmark protocol

Run `ce-bench --micro --json docs/benchmarks/p0-roofline.json` from the project root after checking GPU availability. The default is nine measured repetitions after load conditioning and one untimed repetition. Sysman must report at least 24 GiB free unless `--allow-contended` is explicit. The receipt contains no token metrics because no language model runs.

## Timing and telemetry

* Kernel durations use the Level Zero global kernel timestamps and the device's 52 ns tick. Rates count two operations per multiply-add. Median rates divide by median time and pooled rates divide total work by total time.
* Before timing, each case runs repeatedly in order. After settling, the harness averages GT0 `act_freq` and divides the change in card `energy1_input` by elapsed steady-clock time. Package and VRAM temperatures are read at the end of this window. Register throughput uses a 500 ms settling period and at least 1.5 s of sampling. Other cases use 30 ms and at least 160 ms. The configured power cap and measured window averages are separate readings.
* Launch latency uses steady-clock time for 200 sequential increments and one host wait, divided by 200. Regular lists are pre-recorded. Immediate submission includes all 200 appends. Graph replay excludes capture and instantiation. The final counter must include all warmup and measured launches.

## Binary audit and interpretation

Run `scripts/audit-micro.sh` on the B70 after building both presets. It extracts the embedded binaries, checks their hashes and byte equality, and inspects the disassembly. IGC emitted UGM d32x4 and d32x8 loads for the vector paths and d32x64t for the block paths (two messages for block8). The two stream-only modules produced `.uc.uc` and `.st.uc` via IGC load overrides 1 and 5. Every streaming case reads 512 MiB and returns a checked modulo-2³² sum.

The integer dot loop uses SIMD16 saturating `dp4a` with bounded inputs. XMX uses SIMD16 `dpas.8x8` with four independent accumulator chains. The linear sweep uses a single 8×16 tile per subgroup over K=6656 and N=19968. Each extra eight rows adds another set of subgroups. Effective bandwidth counts unique packed weight bytes once. Useful TOPS counts actual M rows. Both exclude padding and cache rereads.

The synthetic weights occupy 66,453,504 bytes for signed INT4 and 132,907,008 bytes for signed INT8. These represent the native DPAS operands after the Meta sign-bit conversion or EXL3 decoding. The sweep omits scales, offset correction and trellis decoding. It characterizes this tile and memory layout only.
