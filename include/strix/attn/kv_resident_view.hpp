#pragma once

#include "strix/session/kv_virtual_pool.hpp"

#include <algorithm>
#include <stdexcept>

namespace strix::attn {

// Use zero-initialized per-slot stamps and a fresh nonzero step per pass.
// Victim selection must skip pinned slots until the pass retires.
struct KvPassPins {
    std::span<std::uint64_t> last_touch_step;
    std::uint64_t step;

    bool pinned(std::uint32_t slot) const {
        return slot < last_touch_step.size() && last_touch_step[slot] == step;
    }
};

// Wait for joins and service cold misses before gathering again. Re-indexing
// by the original winners preserves duplicates and every reduction position.
struct KvResidentView {
    std::span<const std::uint32_t> misses, slots, inflight_joins{};

    bool ready() const { return misses.empty() && inflight_joins.empty(); }

    static KvResidentView gather(std::span<const std::uint32_t> selected,
                                 std::span<const session::KvDirEntry> entries,
                                 std::span<std::uint32_t> miss_ids,
                                 std::span<std::uint32_t> physical,
                                 session::BailoutMailbox& mailbox, std::uint32_t layer) {
        return gather(selected, entries, miss_ids, physical, mailbox, layer, {});
    }

    static KvResidentView gather(std::span<const std::uint32_t> selected,
                                 std::span<const session::KvDirEntry> entries,
                                 std::span<std::uint32_t> miss_ids,
                                 std::span<std::uint32_t> physical,
                                 session::BailoutMailbox& mailbox, std::uint32_t layer,
                                 KvPassPins pins) {
        if (!pins.last_touch_step.empty() && !pins.step)
            throw std::invalid_argument("zero KV pass step");
        if (selected.size() > miss_ids.size() || selected.size() > physical.size() ||
            selected.size() > UINT32_MAX)
            throw std::length_error("KV selection exceeds union reservation");
        // Each winner consumes at most one scratch word. Only the cold
        // prefix is submitted for I/O and counted in the mailbox.
        std::size_t count = 0, joins = miss_ids.size();
        for (std::size_t i = 0; i < selected.size(); ++i) {
            const auto id = selected[i];
            if (id >= entries.size() || entries[id].state == session::KvState::PROVISIONAL)
                throw std::out_of_range("unsealed KV winner");
            const auto& e = entries[id];
            if (e.state == session::KvState::LOADING) {
                miss_ids[--joins] = id;
                physical[i] = session::kv_no_slot;
            } else if (e.state == session::KvState::COLD) {
                miss_ids[count++] = id;
                physical[i] = session::kv_no_slot;
            } else {
                physical[i] = e.slot;
            }
        }
        // A selected prefetch also owns a destination when it completes.
        if (!pins.last_touch_step.empty()) {
            for (auto id : selected) {
                const auto& e = entries[id];
                if (e.state == session::KvState::COLD || e.slot == session::kv_no_slot) continue;
                if (e.slot >= pins.last_touch_step.size())
                    throw std::out_of_range("KV slot exceeds pin storage");
                pins.last_touch_step[e.slot] = pins.step;
            }
        }
        auto distinct = [](std::span<std::uint32_t> ids) {
            std::ranges::sort(ids);
            return ids.first(ids.size() - std::ranges::unique(ids).size());
        };
        auto cold = distinct(miss_ids.first(count));
        mailbox = {static_cast<std::uint32_t>(cold.size()), layer, {}};
        return {cold, physical.first(selected.size()), distinct(miss_ids.subspan(joins))};
    }
};

} // namespace strix::attn
