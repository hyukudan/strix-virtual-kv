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
    const auto same = [&](const Job &job) { return job.request.id == request.id; };
    if (std::ranges::any_of(active_, same)) throw std::invalid_argument("duplicate I/O id");
    for (const auto &queue : pending_)
        if (std::ranges::any_of(queue, same)) throw std::invalid_argument("duplicate I/O id");
    const bool archival = request.stream == IoStream::KV && request.priority == IoPriority::P3;
    pending_[archival ? 4 : priority].push_back({request, sequence_++, issued_});
}

bool IoArbiter::cancel(std::uint64_t id) {
    for (auto &queue : pending_) {
        auto job = std::ranges::find_if(queue, [id](const Job &j) { return j.request.id == id; });
        if (job != queue.end()) {
            queue.erase(job);
            ++stats_.cancelled;
            return true;
        }
    }
    return false;
}

std::optional<IoRequest> IoArbiter::dispatch(bool arena_backpressure) {
    const auto now = std::chrono::steady_clock::now();
    std::list<Job> *best = nullptr;
    int best_rank = 4;
    for (auto &queue : pending_) {
        while (!queue.empty() && queue.front().request.deadline <= now) {
            queue.pop_front();
            ++stats_.expired;
        }
        if (queue.empty()) continue;
        const auto &job = queue.front();
        int rank = static_cast<int>(job.request.priority);
        if (rank >= 2 && issued_ - job.enqueued_at >= aging_interval)
            rank = -1;
        else if (arena_backpressure && rank == 3 && job.request.stream == IoStream::KV)
            rank = 1;
        if (!best || rank < best_rank || (rank == best_rank && job.sequence < best->front().sequence)) {
            best = &queue;
            best_rank = rank;
        }
    }
    if (!best || active_.size() == depth_) return {};
    // Reserve credits for the winner, even if a smaller job would fit.
    const auto request = best->front().request;
    if (request.bytes > available_) {
        ++stats_.credit_stalls;
        return {};
    }
    active_.splice(active_.end(), *best, best->begin());
    available_ -= request.bytes;
    ++issued_;
    if (best_rank == -1) ++stats_.aged;
    const auto p = static_cast<std::size_t>(request.priority);
    stats_.issued_bytes[p] += request.bytes;
    stats_.in_flight_bytes[p] += request.bytes;
    stats_.peak_bytes = std::max(stats_.peak_bytes, limit_ - available_);
    return request;
}

void IoArbiter::complete(std::uint64_t id) {
    auto job = std::ranges::find_if(active_, [id](const Job &j) { return j.request.id == id; });
    if (job == active_.end()) throw std::invalid_argument("unknown active I/O id");
    const auto p = static_cast<std::size_t>(job->request.priority);
    available_ += job->request.bytes;
    stats_.completed_bytes[p] += job->request.bytes;
    stats_.in_flight_bytes[p] -= job->request.bytes;
    active_.erase(job);
}
} // namespace strix::tier
