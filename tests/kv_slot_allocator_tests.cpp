// SPDX-License-Identifier: MIT
#include "strix/session/kv_slot_allocator.hpp"
#include <array>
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

int main() try {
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
