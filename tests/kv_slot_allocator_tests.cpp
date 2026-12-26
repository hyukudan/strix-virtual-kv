// SPDX-License-Identifier: MIT
#include "strix/session/kv_slot_allocator.hpp"
#include "strix/attn/kv_resident_view.hpp"
#include <array>
#include <chrono>
#include <iostream>

using namespace strix::session;

void check(bool value) {
    if (!value) throw std::runtime_error("unexpected allocation");
}

template<class F> void rejects(F f) {
    try { f(); }
    catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("invalid input accepted");
}

void gather_checks() {
    using namespace strix::attn;
    using Id = std::uint32_t;
    KvDirEntry entries[] = {{KvState::COLD}, {KvState::LOADING, 2},
                            {KvState::RESIDENT_BACKED, 1}, {KvState::COLD},
                            {KvState::RESIDENT_DIRTY, 0}};
    Id winners[] = {3, 1, 2, 0, 1, 3, 2}, scratch[7], slots[7];
    BailoutMailbox box{};
    std::uint64_t stamps[3]{};
    KvPassPins pins{stamps, 5};
    auto view = KvResidentView::gather(winners, entries, scratch, slots, box, 7, pins);
    check(!view.ready() && box.layer == 7 && box.miss_count == 2);
    check(std::ranges::equal(view.misses, std::array{0u, 3u}));
    check(std::ranges::equal(view.inflight_joins, std::array{1u}));
    check(std::ranges::equal(view.slots, std::array{kv_no_slot, kv_no_slot, 1u,
                                                   kv_no_slot, kv_no_slot, kv_no_slot, 1u}));
    check(!pins.pinned(0) && pins.pinned(1) && pins.pinned(2));
    ++pins.step;
    check(!pins.pinned(1) && !pins.pinned(2));
    Id join[] = {1};
    view = KvResidentView::gather(join, entries, scratch, slots, box, 7);
    check(!view.ready() && view.misses.empty() && !box.miss_count && view.inflight_joins.size() == 1);
    entries[1].state = KvState::RESIDENT_BACKED;
    view = KvResidentView::gather(join, entries, scratch, slots, box, 7);
    check(view.ready() && view.slots[0] == 2);
}

void allocation_checks() {
    KvSlotBounds tiers[] = {{0, 2, 128, 1}, {0, 2, 64, 100}};
    double fast[] = {4, 2, 0}, slow[] = {2, 1, 0};
    const std::span<const double> samples[] = {fast, slow};
    KvSlotAllocator weighted(tiers, 2);
    check(weighted.update(samples)[1] == 2);
    tiers[1].expected_miss_cost_us = -1;
    rejects([&] { KvSlotAllocator bad(tiers, 2); });

    // Strictly ordered linear savings fill the first 32 layers exactly.
    constexpr std::size_t budget = 16384, cap = 512;
    std::array<KvSlotBounds, 48> bounds{};
    std::array<std::span<const double>, 48> curves{};
    std::array<double, cap + 1> curve{};
    for (std::size_t j = 0; j <= cap; ++j) curve[j] = static_cast<double>(cap - j);
    for (std::size_t i = 0; i < bounds.size(); ++i) {
        bounds[i] = {0, cap, static_cast<double>(bounds.size() - i)};
        curves[i] = curve;
    }
    KvSlotAllocator large(bounds, budget, 0.9, 0, 64);
    using Clock = std::chrono::steady_clock;
    auto best = Clock::duration::max();
    for (int run = 0; run < 10; ++run) {
        auto start = Clock::now();
        auto result = large.update(curves);
        best = std::min(best, Clock::now() - start);
        for (std::size_t i = 0; i < result.size(); ++i)
            check(result[i] == (i < budget / cap ? cap : 0));
    }
    std::cout << "16384 slots G=64 best of 10: "
              << std::chrono::duration<double, std::micro>(best).count() << " us\n";
#ifdef NDEBUG
    check(best < std::chrono::milliseconds(1));
#endif
    // A one-slot knee distinguishes the grid optimum from per-slot DP.
    KvSlotBounds pair[] = {{0, 2, 1}, {0, 2, 1}};
    slow[1] = 0;
    fast[1] = 1;
    KvSlotAllocator grid(pair, 2, 0, 0, 2), exact(pair, 2, 0, 0, 1);
    check(grid.update(samples)[0] == 2 && exact.update(samples)[0] == 1);
    KvSlotAllocator partial(pair, 3, 0, 0, 2);
    check(partial.update(samples)[0] == 2);
}

int main() try {
    gather_checks();
    allocation_checks();
    const KvSlotBounds bounds[] = {{1, 3, 1}, {1, 3, 2}};
    double a[] = {10, 10, 6, 3}, b[] = {10, 10, 10, 6};
    const std::span<const double> curves[] = {a, b};
    // A greedy first slot would miss the weighted two-slot win.
    KvSlotAllocator policy(bounds, 4, 0.9, 1);
    auto expect = [&](std::size_t first, double shift = 0) {
        auto result = policy.update(curves, shift);
        check(result[0] == first && result[1] == 4 - first);
    };
    expect(1);
    b[3] = 7;
    for (int i = 0; i < 100; ++i) expect(1); // gain 1 < migration cost 2
    b[3] = 10;
    expect(1);
    expect(3, 1);
    b[2] = b[3] = 0;
    expect(2, 0.75);
    for (auto budget : {2u, 6u}) {
        KvSlotAllocator edge(bounds, budget);
        for (auto c : edge.update(curves)) check(c == budget / 2);
    }
    rejects([&] { KvSlotAllocator bad(bounds, 1); });
    rejects([&] { KvSlotAllocator bad(bounds, 7); });
    rejects([&] { policy.update(curves, -1); });
    rejects([&] { policy.update({}); });
    b[0] = b[1] = std::numeric_limits<double>::max();
    rejects([&] { policy.update(curves); });
    b[0] = b[1] = 10;
    b[3] = 1;
    rejects([&] { policy.update(curves); });
    b[3] = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { policy.update(curves); });
    std::cout << "slot allocator checks passed\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
