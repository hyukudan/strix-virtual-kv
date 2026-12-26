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

## License

MIT — see [LICENSE](LICENSE).
