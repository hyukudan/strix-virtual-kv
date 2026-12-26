#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>
#include <tuple>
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
        Id heat = 0;
        std::uint64_t last = 0;
    };
    std::vector<Record> records_;
    std::vector<Id> owners_;
    std::vector<Id> free_;
    std::span<std::byte> host_;
    Id width_;
    bool uma_;
    std::uint64_t tick_ = 0;
    KvRamStats stats_{};

    std::span<std::byte> slot(Id index) const {
        return host_.subspan(std::size_t(index) * width_, width_);
    }

    // One half-life per cache sweep. Recency breaks ties after decay.
    Id heat(const Record& r) const {
        const auto age = (tick_ - r.last) / owners_.size();
        return age >= 32 ? 0 : r.heat >> age;
    }

public:
    KvRamTierPolicy(Id blocks, Id width, Id slots, bool uma, std::span<std::byte> host)
        : records_(slots ? blocks : 0), owners_(slots, none), host_(host),
          width_(width), uma_(uma) {
        if (!width || slots > blocks || (uma && slots) || host.size() != std::uint64_t(width) * slots)
            throw std::invalid_argument("invalid KV RAM geometry");
        free_.reserve(slots);
        while (slots) free_.push_back(--slots);
    }

    const KvRamStats& stats() const { return stats_; }
    void skip_speculative() { ++stats_.skipped_speculative; }

    void discard(Id id) {
        if (owners_.empty()) return;
        auto& r = records_.at(id);
        if (r.slot != none) {
            owners_[r.slot] = none;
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
        if (owners_.empty() || records_.at(id).slot == none) {
            ++stats_.l2_misses;
            return false;
        }
        auto& r = records_[id];
        r.heat = std::min(heat(r), 255U) + 1;
        r.last = tick_;
        std::ranges::copy(slot(r.slot), dst.begin());
        ++stats_.l2_hits;
        return true;
    }

    // Reloads already have durable backing. A single miss cannot displace
    // a warmer resident, but repeated demand accumulates admission credit.
    void admit(Id id, std::span<const std::byte> data, bool reload,
               auto pinned, auto write) {
        if (data.size() != width_) throw std::invalid_argument("KV archive size");
        if (owners_.empty()) {
            if (!reload) {
                write(id, data);
                if (uma_) ++stats_.uma_bypassed;
            }
            return;
        }
        auto& incoming = records_.at(id);
        if (incoming.slot != none) throw std::logic_error("duplicate KV archive");
        if (!reload) ++tick_;
        incoming.heat = reload ? std::min(heat(incoming), 254U) + 2 : 1;
        incoming.last = tick_;
        if (!free_.empty()) {
            incoming.slot = free_.back();
            free_.pop_back();
        } else {
            auto rank = [&](Id block) {
                const auto& r = records_[block];
                return std::tuple{pinned(block), heat(r), r.last};
            };
            const auto target = std::ranges::min_element(owners_, std::less<>{}, rank);
            auto& victim = records_[*target];
            if (reload && incoming.heat <= heat(victim)) return;
            write(*target, std::span<const std::byte>(slot(victim.slot)));
            incoming.slot = victim.slot;
            victim.slot = none;
            ++stats_.l2_to_l3_spills;
            stats_.spill_bytes += width_;
        }
        owners_[incoming.slot] = id;
        std::ranges::copy(data, slot(incoming.slot).begin());
        if (reload) {
            ++stats_.l3_to_l2_reloads;
            stats_.reload_bytes += width_;
        }
    }
};

} // namespace strix::session
