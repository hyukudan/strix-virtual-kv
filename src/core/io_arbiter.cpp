#include "strix/tier/io_arbiter.hpp"
#include <algorithm>
#include <stdexcept>

namespace strix::tier {
IoArbiter::IoArbiter(std::size_t queue_depth, std::uint64_t byte_credit)
    : depth_(queue_depth), limit_(byte_credit), available_(byte_credit) {
    if (!depth_ || !available_) throw std::invalid_argument("empty I/O budget");
}

void IoArbiter::enqueue(IoRequest request) {
    if (!request.bytes || request.bytes > limit_) throw std::invalid_argument("invalid I/O credit request");
    const auto priority = static_cast<std::size_t>(request.priority);
    if (priority >= 4) throw std::invalid_argument("invalid I/O priority");
    const auto q = request.stream == IoStream::KV && request.priority == IoPriority::P3 ? 4 : priority;
    auto [entry, inserted] = index_.try_emplace(request.id);
    if (!inserted) throw std::invalid_argument("duplicate I/O id");
    try {
        auto &queue = pending_[q];
        entry->second = {q, queue.insert(queue.end(), {request, request.priority, sequence_++, issued_})};
    } catch (...) {
        index_.erase(entry);
        throw;
    }
}

bool IoArbiter::cancel(std::uint64_t id) {
    auto entry = index_.find(id);
    if (entry == index_.end() || entry->second.queue == pending_.size()) return false;
    pending_[entry->second.queue].erase(entry->second.job);
    index_.erase(entry);
    ++stats_.cancelled;
    return true;
}

bool IoArbiter::promote(std::uint64_t id, IoPriority priority) {
    auto entry = index_.find(id);
    if (entry == index_.end()) return false;
    auto &[q, job] = entry->second;
    if (q == pending_.size() || priority < IoPriority::P0 || priority >= job->request.priority) return false;
    auto target = static_cast<std::size_t>(priority);
    pending_[target].splice(pending_[target].end(), pending_[q], job);
    q = target;
    job->request.priority = priority;
    return true;
}

std::optional<IoRequest> IoArbiter::dispatch(bool arena_backpressure) {
    if (active_.size() == depth_) return {};
    const auto now = std::chrono::steady_clock::now();
    std::list<Job> *best = nullptr;
    std::list<Job>::iterator winner;
    int best_rank = 5;
    for (auto &queue : pending_) {
        auto it = queue.begin();
        while (it != queue.end()) {
            if (it->request.deadline <= now) {
                index_.erase(it->request.id);
                it = queue.erase(it);
                ++stats_.expired;
            } else if (it->request.priority == IoPriority::P0 && it->request.bytes > available_) {
                ++it; // A smaller demand miss may still fit.
            } else {
                break;
            }
        }
        if (it == queue.end()) {
            if (!queue.empty()) {
                ++stats_.credit_stalls;
                return {};
            }
            continue;
        }
        int rank = static_cast<int>(it->request.priority) + 1;
        if (rank == 1)
            rank = 0;
        else if (rank >= 3 && issued_ - it->enqueued_at >= aging_interval)
            rank = 1;
        else if (arena_backpressure && rank == 4 && it->request.stream == IoStream::KV)
            rank = 2;
        if (!best || rank < best_rank || (rank == best_rank && it->sequence < winner->sequence)) {
            best = &queue;
            winner = it;
            best_rank = rank;
        }
    }
    if (!best) return {};
    const auto request = winner->request;
    // Leave one slot and one slot's share of bytes for demand. An idle
    // device must still admit a full-budget job, even at depth one.
    const auto reserve = 1 + (limit_ - 1) / depth_;
    const bool background = request.priority >= IoPriority::P2 && !active_.empty();
    if (request.bytes > available_ ||
        (background && (active_.size() + 1 == depth_ || available_ - request.bytes < reserve))) {
        ++stats_.credit_stalls;
        return {};
    }
    index_.at(request.id).queue = pending_.size();
    active_.splice(active_.end(), *best, winner);
    available_ -= request.bytes;
    ++issued_;
    if (best_rank == 1) ++stats_.aged;
    const auto p = static_cast<std::size_t>(winner->original);
    stats_.issued_bytes[p] += request.bytes;
    stats_.in_flight_bytes[p] += request.bytes;
    stats_.peak_bytes = std::max(stats_.peak_bytes, limit_ - available_);
    return request;
}

void IoArbiter::complete(std::uint64_t id) {
    auto entry = index_.find(id);
    if (entry == index_.end() || entry->second.queue != pending_.size())
        throw std::invalid_argument("unknown active I/O id");
    auto job = entry->second.job;
    index_.erase(entry);
    const auto p = static_cast<std::size_t>(job->original);
    available_ += job->request.bytes;
    stats_.completed_bytes[p] += job->request.bytes;
    stats_.in_flight_bytes[p] -= job->request.bytes;
    active_.erase(job);
}
} // namespace strix::tier
