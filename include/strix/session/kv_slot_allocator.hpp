// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::session {

struct KvSlotBounds {
    std::size_t min, max;
    double bytes_per_miss;
    // Supply for every layer to optimize time instead of traffic.
    double expected_miss_cost_us = 0;

    double weight() const {
        return expected_miss_cost_us > 0 ? expected_miss_cost_us : bytes_per_miss;
    }
};

// One observation per layer, misses per step indexed by capacity 0..max.
// Only quotas change. The caller retains every selection and fetches every miss.
class KvSlotAllocator {
    struct Layer {
        KvSlotBounds bounds;
        std::size_t suffix_capacity;
        std::vector<double> mean;
        std::vector<std::size_t> choice;
    };
    std::vector<Layer> layers_;
    std::vector<std::size_t> slots_;
    std::vector<double> prev_, next_;
    double retention_, hysteresis_;
    std::size_t granule_;
    bool initialized_ = false;

public:
    // Charge hysteresis in objective units per reassigned slot. Zero selects
    // automatic granularity. G=1 requests the exact per-slot optimum.
    KvSlotAllocator(std::span<const KvSlotBounds> bounds, std::size_t budget,
                    double retention = 0.9, double hysteresis = 0, std::size_t granule = 0)
        : retention_(retention), hysteresis_(hysteresis) {
        if (bounds.empty() || !(retention >= 0 && retention < 1) ||
            !std::isfinite(hysteresis) || hysteresis < 0)
            throw std::invalid_argument("invalid slot policy");
        auto remaining = budget;
        auto unmet = budget;
        for (auto b : bounds) {
            if (b.min > b.max || b.min > remaining || !(b.bytes_per_miss > 0) ||
                !std::isfinite(b.bytes_per_miss) || !std::isfinite(b.expected_miss_cost_us) ||
                b.expected_miss_cost_us < 0 ||
                (b.expected_miss_cost_us > 0) != (bounds.front().expected_miss_cost_us > 0) ||
                b.max >= std::vector<double>().max_size())
                throw std::invalid_argument("invalid layer bounds or miss cost");
            remaining -= b.min;
            unmet -= std::min(unmet, b.max);
        }
        if (unmet || remaining >= prev_.max_size())
            throw std::invalid_argument("infeasible slot budget");
        if (hysteresis * static_cast<double>(remaining) > std::numeric_limits<double>::max() / 2)
            throw std::invalid_argument("migration cost out of range");
        granule_ = granule ? granule : (budget >= 16384 ? 64 : 32);
        // Anchor the grid at each minimum. Preserve exact spending if
        // rounding down the maxima leaves too few units or a partial unit.
        auto needed = remaining / granule_;
        for (auto b : bounds)
            needed -= std::min(needed, (b.max - b.min) / granule_);
        if (needed || remaining % granule_ || (!granule && remaining < 32))
            granule_ = 1;

        const auto units = remaining / granule_;
        prev_.resize(units + 1);
        next_.resize(units + 1);
        slots_.resize(bounds.size());
        for (auto b : bounds) {
            const auto cap = std::min(units, (b.max - b.min) / granule_);
            layers_.push_back({b, 0, std::vector<double>(cap + 1),
                               std::vector<std::size_t>(units + 1)});
        }
        std::size_t suffix = 0;
        for (auto i = layers_.size(); i-- > 0;) {
            layers_[i].suffix_capacity = suffix;
            suffix += std::min(units - suffix, layers_[i].mean.size() - 1);
        }
    }

    // shift in [0,1] accelerates forgetting. At 1, discard history and
    // waive migration penalties for this decision. Result valid until next update.
    std::span<const std::size_t> update(std::span<const std::span<const double>> curves,
                                        double shift = 0) {
        if (curves.size() != layers_.size() || !(shift >= 0 && shift <= 1))
            throw std::invalid_argument("invalid curve count or shift");
        // Validate the entire sample before changing any rolling state.
        for (std::size_t i = 0; i < curves.size(); ++i) {
            auto curve = curves[i];
            if (curve.size() != layers_[i].bounds.max + 1)
                throw std::invalid_argument("invalid curve length");
            const auto &b = layers_[i].bounds;
            if (curve[b.min] * b.weight() >
                std::numeric_limits<double>::max() / (2 * static_cast<double>(layers_.size())))
                throw std::invalid_argument("miss cost out of range");
            double last = std::numeric_limits<double>::max();
            for (double m : curve) {
                if (!(m >= 0 && m <= last))
                    throw std::invalid_argument("expected nonincreasing miss counts");
                last = m;
            }
        }

        const double history = initialized_ ? 1 - shift : 0;
        std::fill(prev_.begin(), prev_.end(), -std::numeric_limits<double>::infinity());
        prev_[0] = 0;
        const auto units = prev_.size() - 1;
        std::size_t low = 0, high = 0;
        for (std::size_t i = 0; i < layers_.size(); ++i) {
            auto &[b, suffix, mean, choice] = layers_[i];
            // Only visit totals reachable from the prefix and fillable
            // by the suffix. Sample the full curve at grid capacities.
            const auto first = units - suffix;
            const auto last = std::min(units, high + mean.size() - 1);
            std::fill(next_.begin(), next_.end(), -std::numeric_limits<double>::infinity());
            for (std::size_t k = 0; k < mean.size(); ++k) {
                const auto c = b.min + k * granule_;
                mean[k] = std::lerp(curves[i][c], mean[k], retention_ * history);
                const auto added = c - std::min(c, slots_[i]);
                const double gain = (mean[0] - mean[k]) * b.weight()
                                  - history * hysteresis_ * static_cast<double>(added);
                const auto end = std::min(last, high + k);
                for (auto s = std::max(first, low + k); s <= end; ++s) {
                    const double candidate = prev_[s - k] + gain;
                    if (candidate > next_[s]) {
                        next_[s] = candidate;
                        choice[s] = k;
                    }
                }
            }
            low = first;
            high = last;
            prev_.swap(next_);
        }
        auto s = prev_.size() - 1;
        for (auto i = layers_.size(); i-- > 0;) {
            const auto k = layers_[i].choice[s];
            slots_[i] = layers_[i].bounds.min + k * granule_;
            s -= k;
        }
        initialized_ = true;
        return slots_;
    }
};

} // namespace strix::session
