# strix-virtual-kv

Standalone, SDK-free C++20 library implementing **lossless (`EXACT`-first) virtualized sparse KV tiering** for LLM inference engines.

Designed for models with native sparse block selection (`QSA` / `DSA`), keeping the selection index resident while demand-paging sealed historical KV payload across **Device L1 → Host DDR5 L2 (discrete GPUs only) → NVMe L3**.

## Components

- **`include/strix/tier/extent_io.hpp` & `src/core/extent_io.cpp`**: aligned-extent async I/O (`4,096 B`, `8,192 B`, and `36,864 B = 9 × 4 KiB` super-extents packing eight `4,608 B` groups with zero padding), LBA deduplication & coalescing capped by `max_read_amplification`, dedicated OS-page double-buffered slabs (`VirtualAlloc`/`mmap` with graceful `pin_fallback`), Linux `io_uring` / Windows `OVERLAPPED | NO_BUFFERING` backends, and generation-tagged cancellation.
- **`include/strix/tier/io_arbiter.hpp` & `src/core/io_arbiter.cpp`**: unified `P0..P3` priority/credit arbiter across expert streaming, lookup tables, and KV demand/archive traffic (with automatic `P3 → P1` promotion under arena backpressure).
- **`include/strix/session/kv_virtual_pool.hpp` & `src/serve/kv_virtual_pool.cpp`**: generation-tagged 16-byte `KvDirEntry`, 64-byte `BailoutMailbox`, committed-only sealing, `O(1)` speculative rollback, topology-aware tiering (`uma` disables Host L2), CRC-32C checksums, and explicit `KvVirtualAccounting` (zero hidden buffers).
- **`include/strix/attn/kv_resident_view.hpp`**: inverse-permutation logical gather producing sorted ascending unique misses for coalesced I/O while preserving exact native winner order for bitwise-identical attention reduction.
- **`include/strix/session/kv_slot_allocator.hpp`** distributes a fixed L1 budget across layers using rolling miss curves, migration hysteresis and an optional topic-shift signal. Only placement changes under `EXACT`.
- **`tools/bench/kv_tier_trace_bench.cpp`**: standalone block-ID trace replay microbenchmark.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full technical design, memory math, and kill criteria.

## Build & Test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Trace bench

```sh
build/kv_tier_trace_bench --synthetic 256
build/kv_tier_trace_bench TRACE PAYLOAD RECORD_BYTES [MAX_READ_AMPLIFICATION]
```

Synthetic mode defaults to 1024 steps per case. It compares fixed and adaptive L1 quotas from 128K to 1M tokens with 8,192 B and 36,864 B extents. It reports L1 hit fraction, L2 hits, modeled P99 step time and bytes per link and in total. File replay takes one whitespace-separated block-ID selection per line and an aligned chronological payload.

## Reproducing baseline comparisons

```sh
cmake -B build-bench -DCMAKE_BUILD_TYPE=Release
cmake --build build-bench
ctest --test-dir build-bench --output-on-failure
./build-bench/kv_baselines_bench --seed 42 --steps 256 --json
./build-bench/kv_baselines_bench --markdown
```

[Recorded JSON](docs/kv_baselines.json) and the table below come from the same deterministic
algorithmic trace simulation (WSL GCC 13.3 Release). No model, perplexity measurement,
physical I/O or GPU timing is involved. These block-level variants isolate policy choices.

* Four layers share 256 MiB of allocated KV space (64 tokens per 64 KiB block,
  K = 1024 tokens in context labels). Generic metadata and model workspace are excluded.
  The fixed prompt never grows. Each step probes the first half, whole prompt, first
  256 blocks and the first probe from 32 steps ago (another first-half draw during warmup).
  Recall counts served layer/probe pairs including repeats. Delayed recall isolates
  the fourth probe after warmup. A served block covers all its tokens.
* Synthetic causal attention votes mix uniform, early and sink references (2:1:1).
  [H2O](https://arxiv.org/abs/2306.14048) pins four sinks and 512 recent blocks,
  evicting the lowest cumulative voter outside them. [SnapKV](https://arxiv.org/abs/2404.14469)
  keeps 32 observation blocks and ranks history by width-five max-pooled votes.
  [PyramidKV](https://arxiv.org/abs/2406.02069) varies that total quota across layers
  (1792/1280/768/256). [StreamingLLM](https://arxiv.org/abs/2309.17453) keeps four sinks
  and the latest 1020 blocks. These masks freeze after prefill.
* EXACT uses native winner IDs, checks gather after LRU demand paging and models
  host backing for the newest 5120 blocks per layer (including initial L1), disk for older blocks.
  [FlexGen](https://arxiv.org/abs/2303.06865) pins 1023 blocks per layer and streams
  the rest through one slot from host (4096 blocks) then disk, without filtering.
  [ShadowKV](https://arxiv.org/abs/2410.21465) uses synthetic rank-12 sign factors
  directly, with one landmark per block. Each probe uses the target's projected key
  to select eight nearest landmarks (newest wins ties). This favorable query proxy
  makes recall sensitive to signature collisions. L1 reserves FP16 factors, basis,
  landmarks and 32 scratch blocks per layer, then caches CPU values by LRU.
  Selection misses do not imply permanent eviction.
* Bytes are step means. Nearest-rank latency percentiles model serialized transfers
  at 24 GB/s H2D and 4 GB/s disk plus 5 µs per step and 50 µs per disk request
  (one per cold block or contiguous dense run per layer). Compute, overlap,
  prefill and reconstruction costs are excluded.

Algorithmic trace simulation, seed 42, 256 steps.

| Context | Policy | Recall % | Delayed % | L1 MiB | H2D B/step | Disk B/step | P50 us | P99 us |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 128K | strix-virtual-kv EXACT | 100.00 | 100.00 | 256 | 504832.00 | 0.00 | 26.84 | 48.69 |
| 128K | H2O | 62.35 | 47.43 | 256 | 0.00 | 0.00 | 5.00 | 5.00 |
| 128K | SnapKV | 64.72 | 54.46 | 256 | 0.00 | 0.00 | 5.00 | 5.00 |
| 128K | PyramidKV | 58.89 | 46.65 | 256 | 0.00 | 0.00 | 5.00 | 5.00 |
| 128K | StreamingLLM | 12.99 | 0.45 | 256 | 0.00 | 0.00 | 5.00 | 5.00 |
| 128K | FlexGen | 100.00 | 100.00 | 256 | 268697600.00 | 0.00 | 11200.73 | 11200.73 |
| 128K | ShadowKV | 100.00 | 100.00 | 256 | 208768.00 | 0.00 | 13.19 | 29.58 |
| 256K | strix-virtual-kv EXACT | 100.00 | 100.00 | 256 | 611328.00 | 0.00 | 26.84 | 48.69 |
| 256K | H2O | 44.78 | 26.67 | 256 | 0.00 | 0.00 | 5.00 | 5.00 |
| 256K | SnapKV | 43.68 | 25.45 | 256 | 0.00 | 0.00 | 5.00 | 5.00 |
| 256K | PyramidKV | 40.23 | 22.54 | 256 | 0.00 | 0.00 | 5.00 | 5.00 |
| 256K | StreamingLLM | 6.15 | 0.00 | 256 | 0.00 | 0.00 | 5.00 | 5.00 |
| 256K | FlexGen | 100.00 | 100.00 | 256 | 805568512.00 | 0.00 | 33570.35 | 33570.35 |
| 256K | ShadowKV | 100.00 | 100.00 | 256 | 1319040.00 | 0.00 | 60.98 | 91.02 |
| 512K | strix-virtual-kv EXACT | 100.00 | 100.00 | 256 | 662528.00 | 441344.00 | 557.92 | 1110.83 |
| 512K | H2O | 33.69 | 11.38 | 256 | 0.00 | 0.00 | 5.00 | 5.00 |
| 512K | SnapKV | 33.25 | 10.27 | 256 | 0.00 | 0.00 | 5.00 | 5.00 |
| 512K | PyramidKV | 31.81 | 9.04 | 256 | 0.00 | 0.00 | 5.00 | 5.00 |
| 512K | StreamingLLM | 3.22 | 0.00 | 256 | 0.00 | 0.00 | 5.00 | 5.00 |
| 512K | FlexGen | 100.00 | 100.00 | 256 | 1879310336.00 | 805568512.00 | 279901.72 | 279901.72 |
| 512K | ShadowKV | 99.98 | 100.00 | 256 | 1947008.00 | 0.00 | 89.65 | 112.86 |
| 1M | strix-virtual-kv EXACT | 100.00 | 100.00 | 256 | 697344.00 | 633856.00 | 568.84 | 1110.83 |
| 1M | H2O | 30.30 | 6.25 | 256 | 0.00 | 0.00 | 5.00 | 5.00 |
| 1M | SnapKV | 28.64 | 4.13 | 256 | 0.00 | 0.00 | 5.00 | 5.00 |
| 1M | PyramidKV | 27.47 | 3.68 | 256 | 0.00 | 0.00 | 5.00 | 5.00 |
| 1M | StreamingLLM | 2.34 | 0.00 | 256 | 0.00 | 0.00 | 5.00 | 5.00 |
| 1M | FlexGen | 100.00 | 100.00 | 256 | 4026793984.00 | 2953052160.00 | 906251.12 | 906251.12 |
| 1M | ShadowKV | 98.17 | 99.00 | 256 | 3259264.00 | 0.00 | 144.26 | 171.57 |

## License

MIT — see [LICENSE](LICENSE).
