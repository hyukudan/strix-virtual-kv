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
};

// One observation per layer, misses per step indexed by capacity 0..max.
// Only quotas change. The caller retains every selection and fetches every miss.
class KvSlotAllocator {
    struct Layer {
        KvSlotBounds bounds;
        std::vector<double> mean;
        std::vector<std::size_t> choice;
    };
    std::vector<Layer> layers_;
    std::vector<std::size_t> slots_;
    std::vector<double> prev_, next_;
    double retention_, hysteresis_;
    bool initialized_ = false;

public:
    // Charge hysteresis bytes per reassigned slot. Spend exactly budget slots.
    KvSlotAllocator(std::span<const KvSlotBounds> bounds, std::size_t budget,
                    double retention = 0.9, double hysteresis = 0)
        : retention_(retention), hysteresis_(hysteresis) {
        if (bounds.empty() || !(retention >= 0 && retention < 1) ||
            !std::isfinite(hysteresis) || hysteresis < 0)
            throw std::invalid_argument("invalid slot policy");
        auto remaining = budget;
        auto unmet = budget;
        for (auto b : bounds) {
            if (b.min > b.max || b.min > remaining || !(b.bytes_per_miss > 0) ||
                !std::isfinite(b.bytes_per_miss) || b.max >= std::vector<double>().max_size())
                throw std::invalid_argument("invalid layer bounds or miss cost");
            remaining -= b.min;
            unmet -= std::min(unmet, b.max);
        }
        if (unmet || remaining >= prev_.max_size())
            throw std::invalid_argument("infeasible slot budget");
        if (hysteresis * static_cast<double>(remaining) > std::numeric_limits<double>::max() / 2)
            throw std::invalid_argument("migration cost out of range");
        prev_.resize(remaining + 1);
        next_.resize(remaining + 1);
        slots_.resize(bounds.size());
        for (auto b : bounds)
            layers_.push_back({b, std::vector<double>(b.max + 1),
                               std::vector<std::size_t>(remaining + 1)});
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
            if (curve.size() != layers_[i].mean.size())
                throw std::invalid_argument("invalid curve length");
            const auto &b = layers_[i].bounds;
            if (curve[b.min] * b.bytes_per_miss >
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
        for (std::size_t i = 0; i < layers_.size(); ++i) {
            auto &[b, mean, choice] = layers_[i];
            for (std::size_t c = b.min; c <= b.max; ++c)
                mean[c] = std::lerp(curves[i][c], mean[c], retention_ * history);

            // Prefix gain sums marginal savings even across plateaus.
            // prev_[s] is the best net gain using s slots above minima.
            std::fill(next_.begin(), next_.end(), -std::numeric_limits<double>::infinity());
            for (std::size_t k = 0; k <= b.max - b.min && k < prev_.size(); ++k) {
                const auto c = b.min + k;
                const auto added = c - std::min(c, slots_[i]);
                const double gain = (mean[b.min] - mean[c]) * b.bytes_per_miss
                                  - history * hysteresis_ * static_cast<double>(added);
                for (auto s = k; s < prev_.size(); ++s) {
                    const double candidate = prev_[s - k] + gain;
                    if (candidate > next_[s]) {
                        next_[s] = candidate;
                        choice[s] = k;
                    }
                }
            }
            prev_.swap(next_);
        }
        auto s = prev_.size() - 1;
        for (auto i = layers_.size(); i-- > 0;) {
            const auto k = layers_[i].choice[s];
            slots_[i] = layers_[i].bounds.min + k;
            s -= k;
        }
        initialized_ = true;
        return slots_;
    }
};

} // namespace strix::session
