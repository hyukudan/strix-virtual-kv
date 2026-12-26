#pragma once
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <list>
#include <unordered_map>
#include <optional>

namespace strix::tier {
enum class IoStream { TierStream, Engram, KV };
enum class IoPriority { P0, P1, P2, P3 }; // demand, verify/cohort, lookahead, archival
struct IoRequest {
    std::uint64_t id;
    IoStream stream;
    IoPriority priority;
    std::uint64_t bytes;
    std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::time_point::max();
};

struct IoArbiterStats {
    // Indexed by original priority, including promoted requests.
    std::array<std::uint64_t, 4> issued_bytes{}, completed_bytes{}, in_flight_bytes{};
    std::uint64_t peak_bytes = 0, credit_stalls = 0, aged = 0, expired = 0, cancelled = 0;
};

// One scheduler owns the shared in-flight credits. Return credits only
// after transport completion, including cancelled and failed transfers.
class IoArbiter {
  public:
    IoArbiter(std::size_t queue_depth, std::uint64_t byte_credit);
    IoArbiter(const IoArbiter &) = delete;
    IoArbiter &operator=(const IoArbiter &) = delete;
    IoArbiter(IoArbiter &&) = default;
    IoArbiter &operator=(IoArbiter &&) = default;
    bool promote(std::uint64_t id, IoPriority priority = IoPriority::P0);
    // Aged background requests precede P1 in FIFO order, always behind P0.
    static constexpr std::uint64_t aging_interval = 32;
    IoArbiterStats stats() const { return stats_; }
    bool cancel(std::uint64_t id); // pending only
    void enqueue(IoRequest);
    std::optional<IoRequest> dispatch(bool arena_backpressure = false);
    void complete(std::uint64_t id);

  private:
    std::size_t depth_;
    std::uint64_t limit_, available_;
    struct Job {
        IoRequest request;
        IoPriority original;
        std::uint64_t sequence, enqueued_at;
    };
    // Separate KV archival so backpressure promotion only examines queue heads.
    std::array<std::list<Job>, 5> pending_;
    std::list<Job> active_;
    struct Location {
        std::size_t queue; // pending_.size() denotes active
        std::list<Job>::iterator job;
    };
    std::unordered_map<std::uint64_t, Location> index_;
    std::uint64_t sequence_ = 0, issued_ = 0;
    IoArbiterStats stats_;
};
} // namespace strix::tier
