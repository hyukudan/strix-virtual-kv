#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <array>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::session {

struct KvRamBudget {
    std::uint32_t slots;
    std::uint64_t bytes;
};

constexpr KvRamBudget kv_ram_budget(std::uint64_t kv_ram_gib, bool uma,
                                    std::uint32_t block_bytes, std::uint32_t blocks) {
    if (!block_bytes) throw std::invalid_argument("zero KV block size");
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    const auto bytes = kv_ram_gib > (max >> 30) ? max : kv_ram_gib << 30;
    const auto slots = uma ? 0U : static_cast<std::uint32_t>(
        std::min<std::uint64_t>(blocks, bytes / block_bytes));
    return {slots, std::uint64_t(slots) * block_bytes};
}

struct KvRamStats {
    std::uint64_t l2_hits{}, l2_misses{}, l2_to_l3_spills{}, l3_to_l2_reloads{};
    std::uint64_t spill_bytes{}, reload_bytes{}, skipped_speculative{}, uma_bypassed{};
};

// Serialized by the directory. Only sealed archives and verified reads enter L2.
// A write must finish before the displaced slot can be reused.
class KvRamTierPolicy {
    using Id = std::uint32_t;
    static constexpr Id none = UINT32_MAX;
    struct Record {
        Id slot = none;
        Id next = none, prev = none;
        bool durable = false, referenced = false;
        Id heat = 0;
        std::uint64_t last = 0;
    };
    std::vector<Record> records_;
    // Separate circular CLOCK lists give clean pages priority without
    // searching through dirty pages. Each hit buys one second chance.
    std::array<Id, 2> hand_{none, none};
    Id capacity_;
    void unlink(Id id) {
        auto& r = records_[id];
        auto& hand = hand_[r.durable];
        if (hand == id) hand = r.next == id ? none : r.next;
        records_[r.prev].next = r.next;
        records_[r.next].prev = r.prev;
    }
    void link(Id id) {
        auto& r = records_[id];
        auto& hand = hand_[r.durable];
        if (hand == none) hand = id;
        r.next = hand;
        r.prev = hand == id ? id : records_[hand].prev;
        records_[r.prev].next = records_[hand].prev = id;
    }
    Id candidate(auto pinned) {
        auto& hand = hand_[hand_[1] != none];
        // Bound soft pin preference even when every prefix is shared.
        for (unsigned skips = 0;;) {
            const Id id = hand;
            auto& r = records_[id];
            hand = r.next;
            if (r.referenced) r.referenced = false;
            else if (skips++ >= 8 || !pinned(id) || hand == id) return id;
        }
    }
    std::vector<Id> free_;
    std::span<std::byte> host_;
    Id width_;
    bool uma_;
    std::uint64_t tick_ = 0;
    KvRamStats stats_{};

    std::span<std::byte> slot(Id index) const {
        return host_.subspan(std::size_t(index) * width_, width_);
    }

    // One half-life per cache sweep. Used only for reload admission.
    Id heat(const Record& r) const {
        const auto age = (tick_ - r.last) / capacity_;
        return age >= 32 ? 0 : r.heat >> age;
    }

public:
    KvRamTierPolicy(Id blocks, Id width, Id slots, bool uma, std::span<std::byte> host)
        : records_(slots ? blocks : 0), capacity_(slots), host_(host),
          width_(width), uma_(uma) {
        if (!width || slots > blocks || (uma && slots) || host.size() != std::uint64_t(width) * slots)
            throw std::invalid_argument("invalid KV RAM geometry");
        free_.reserve(slots);
        while (slots) free_.push_back(--slots);
    }

    const KvRamStats& stats() const { return stats_; }
    void skip_speculative() { ++stats_.skipped_speculative; }

    Id host_slot(Id id) const { return capacity_ ? records_.at(id).slot : none; }

    void discard(Id id) {
        if (!capacity_) return;
        auto& r = records_.at(id);
        if (r.slot != none) {
            unlink(id);
            free_.push_back(r.slot);
        }
        r = {};
    }

    bool lookup(Id id, std::span<std::byte> dst) {
        if (dst.size() != width_) throw std::invalid_argument("KV read size");
        if (uma_) {
            ++stats_.uma_bypassed;
            return false;
        }
        ++tick_;
        if (!capacity_ || records_.at(id).slot == none) {
            ++stats_.l2_misses;
            return false;
        }
        auto& r = records_[id];
        r.heat = std::min(heat(r), 255U) + 1;
        r.last = tick_;
        r.referenced = true;
        std::ranges::copy(slot(r.slot), dst.begin());
        ++stats_.l2_hits;
        return true;
    }

    // Reloads already have durable backing. A single miss cannot displace
    // a warmer resident, but repeated demand accumulates admission credit.
    Id admit(Id id, std::span<const std::byte> data, bool reload,
               auto pinned, auto write) {
        if (data.size() != width_) throw std::invalid_argument("KV archive size");
        if (!capacity_) {
            if (!reload) {
                write(id, data);
                if (uma_) ++stats_.uma_bypassed;
            }
            return none;
        }
        Id displaced = none;
        auto& incoming = records_.at(id);
        if (incoming.slot != none) throw std::logic_error("duplicate KV archive");
        if (!reload) ++tick_;
        incoming.heat = reload ? std::min(heat(incoming), 254U) + 2 : 1;
        incoming.last = tick_;
        if (!free_.empty()) {
            incoming.slot = free_.back();
            free_.pop_back();
        } else {
            displaced = candidate(pinned);
            auto& victim = records_[displaced];
            if (reload && incoming.heat <= heat(victim)) return none;
            if (!victim.durable) {
                write(displaced, slot(victim.slot));
                ++stats_.l2_to_l3_spills;
                stats_.spill_bytes += width_;
            }
            unlink(displaced);
            incoming.slot = victim.slot;
            victim = {};
        }
        incoming.durable = reload;
        link(id);
        std::ranges::copy(data, slot(incoming.slot).begin());
        if (reload) {
            ++stats_.l3_to_l2_reloads;
            stats_.reload_bytes += width_;
        }
        return displaced;
    }
};

} // namespace strix::session
