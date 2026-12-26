// One whitespace-separated block-ID selection per line. Supply a page-aligned
// chronological payload file. Build with extent_io.cpp; on Linux add
// -DSTRIX_HAVE_LIBURING and link -luring to use the kernel queue.
#include "strix/tier/extent_io.hpp"
#include "strix/session/kv_slot_allocator.hpp"
#include <random>
#include <string_view>
#include <vector>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
template <typename T> T number(std::string_view text) {
    T value{};
    auto end = text.data() + text.size();
    auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end) throw std::invalid_argument("invalid trace argument or ID");
    return value;
}
using namespace strix::session;
constexpr std::size_t layers = 12, limit = 96, fixed = 32, window = 16;

// MRU first. Return the pre-access stack distance (capacity on a miss).
struct Cache {
    std::vector<std::size_t> ids;
    std::size_t touch(std::size_t id, std::size_t capacity) {
        auto it = std::find(ids.begin(), ids.end(), id);
        auto distance = it == ids.end() ? capacity : static_cast<std::size_t>(it - ids.begin());
        if (it != ids.end()) ids.erase(it);
        ids.insert(ids.begin(), id);
        if (ids.size() > capacity) ids.pop_back();
        return distance;
    }
};

struct Replay {
    std::array<Cache, layers> l1, l2;
    std::size_t requests = 0, fills = 0, reads = 0;
    std::vector<double> times;
    double elapsed = 0;

    void access(std::size_t layer, std::size_t id, std::size_t quota, double bytes) {
        ++requests;
        if (l1[layer].touch(id, quota) < quota) return;
        ++fills;
        elapsed += 0.5 + bytes / 24000;
        if (l2[layer].touch(id, 256) == 256) {
            ++reads;
            elapsed += 70 + bytes / 6000;
        }
    }

    void report(const char *policy, std::size_t context, std::size_t bytes) {
        std::sort(times.begin(), times.end());
        auto p99 = times[times.size() - 1 - times.size() / 100];
        std::cout << "context=" << context << " extent_B=" << bytes << " policy=" << policy
                  << " l1_hit=" << 1 - static_cast<double>(fills) / static_cast<double>(requests)
                  << " l2_hits=" << fills - reads << " p99_step_us=" << p99
                  << " l2_to_l1_B=" << fills * bytes << " l3_to_l2_B=" << reads * bytes
                  << " total_B=" << (fills + reads) * bytes << '\n';
    }
};

void simulate(std::size_t context, std::size_t bytes, std::size_t steps) {
    std::mt19937 rng(42);
    const auto cost = static_cast<double>(bytes);
    std::array<KvSlotBounds, layers> bounds;
    bounds.fill({4, limit, cost});
    KvSlotAllocator allocator(bounds, layers * fixed, 0.75, cost / 128);
    std::array<std::size_t, layers> quotas;
    quotas.fill(fixed);
    std::array<Cache, layers> shadow;
    std::array<std::array<double, limit + 1>, layers> histogram{};
    std::array<std::span<const double>, layers> curves;
    Replay baseline, adaptive;
    const auto change = steps / 2 / window * window;
    for (std::size_t t = 0; t < steps; ++t) {
        const bool shifted = t >= change;
        const auto blocks = (context + t) / 128;
        for (std::size_t i = 0; i < layers; ++i) {
            const auto hot = ((i + (shifted ? 2 : 0)) % 4 + 1) * 16;
            const auto base = shifted ? blocks / 2 : blocks / 8;
            // Unique winners: recent, topic-local and sparse historical blocks.
            std::array<std::size_t, 8> selected{};
            for (auto it = selected.begin(); it != selected.end(); ++it) {
                std::size_t id;
                do {
                    auto roll = rng() % 100;
                    id = roll < 15 ? blocks - 1 - rng() % 8 :
                         roll < 90 ? base + rng() % hot : rng() % blocks;
                } while (std::find(selected.begin(), it, id) != it);
                *it = id;
                baseline.access(i, id, fixed, cost);
                adaptive.access(i, id, quotas[i], cost);
                ++histogram[i][shadow[i].touch(id, limit)];
            }
        }
        for (auto *run : {&baseline, &adaptive}) {
            run->times.push_back(run->elapsed);
            run->elapsed = 0;
        }
        if ((t + 1) % window != 0) continue;
        for (std::size_t i = 0; i < layers; ++i) {
            auto &h = histogram[i];
            for (auto c = limit; c > 0; --c) h[c - 1] += h[c];
            for (auto &m : h) m /= window;
            curves[i] = h;
        }
        auto plan = allocator.update(curves, t + 1 == change + window ? 1 : 0);
        for (std::size_t i = 0; i < layers; ++i) {
            histogram[i].fill(0);
            quotas[i] = plan[i];
            auto &ids = adaptive.l1[i].ids;
            if (ids.size() > quotas[i]) ids.resize(quotas[i]);
        }
    }
    baseline.report("fixed", context, bytes);
    adaptive.report("marginal", context, bytes);
}
} // namespace
int main(int argc, char **argv) try {
    using namespace strix::tier;
    if (argc >= 2 && std::string_view(argv[1]) == "--synthetic") {
        if (argc > 3) throw std::invalid_argument("usage: kv_tier_trace_bench --synthetic [STEPS]");
        auto steps = argc == 3 ? number<std::size_t>(argv[2]) : 1024;
        if (steps < 64 || steps > 1000000) throw std::invalid_argument("expected 64..1000000 steps");
        for (std::size_t context = 131072; context <= 1048576; context *= 2)
            for (std::size_t bytes : {8192u, 36864u}) simulate(context, bytes, steps);
        return 0;
    }
    if (argc != 4 && argc != 5)
        throw std::invalid_argument("usage: kv_tier_trace_bench TRACE PAYLOAD RECORD_BYTES [MAX_READ_AMPLIFICATION]");
    std::ifstream trace(argv[1]);
    if (!trace) throw std::runtime_error("cannot open trace");
    auto size = number<std::size_t>(argv[3]);
    auto cap = argc == 5 ? number<double>(argv[4]) : 1.0;
    constexpr std::size_t capacity = 9 * extent_page;
    ExtentIo io(argv[2], capacity, true, true);
    std::uint64_t logical = 0, batches = 0;
    std::chrono::duration<double, std::micro> latency{};
    std::string line;
    while (std::getline(trace, line)) {
        std::istringstream input(line);
        std::vector<std::uint64_t> ids;
        for (std::string word; input >> word;)
            ids.push_back(number<std::uint64_t>(word));
        if (ids.empty()) continue;
        auto plan = plan_extents(ids, size, cap);
        logical += plan.logical_bytes;
        std::array<ExtentTicket, 2> pending{};
        std::size_t count = 0;
        auto drain = [&] {
            for (std::size_t i = 0; i < count; ++i) {
                io.wait(pending[i]);
                io.begin_copy(pending[i]);
                io.finish_copy(pending[i]);
            }
            count = 0;
        };
        auto start = std::chrono::steady_clock::now();
        for (auto range : plan.reads) {
            while (range.length) {
                auto bytes = std::min<std::uint64_t>(capacity, range.length);
                pending[count++] = io.read({range.offset, bytes}, static_cast<std::uint32_t>(batches));
                range.offset += bytes;
                range.length -= bytes;
                if (count == pending.size()) drain();
            }
        }
        drain();
        latency += std::chrono::steady_clock::now() - start;
        ++batches;
    }
    if (!trace.eof() || !logical) throw std::runtime_error("empty or unreadable trace");
    auto stats = io.stats();
    std::cout << "batches=" << batches << " logical_bytes=" << logical << " physical_bytes=" << stats.read_bytes
              << " amplification=" << static_cast<double>(stats.read_bytes) / static_cast<double>(logical)
              << " mean_batch_latency_us=" << latency.count() / static_cast<double>(batches)
              << " direct=" << stats.direct << " direct_fallback=" << stats.direct_fallback.value()
              << " uring=" << stats.uring << " uring_fallback=" << stats.uring_fallback.value() << '\n';
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
