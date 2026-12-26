#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <span>
#include <system_error>
#include <vector>

namespace strix::tier {
inline constexpr std::size_t extent_page = 4096;
struct ExtentSlice {
    std::uint64_t extent_id, extent_offset;
    std::size_t offset, length; // relative to extent_offset
};
ExtentSlice map_block(std::uint64_t id, std::size_t record_bytes, std::uint64_t base_offset = 0);

struct ExtentRange {
    std::uint64_t offset, length;
};
struct ExtentPlan {
    std::vector<ExtentRange> reads;
    std::uint64_t logical_bytes = 0, physical_bytes = 0;
};
// Amplification is relative to the union of page-rounded reads.
// A nonzero cap partitions the file into whole super-extents from base_offset.
ExtentPlan plan_extents(std::span<const std::uint64_t> ids, std::size_t record_bytes,
                        double max_read_amplification = 1.0, std::uint64_t max_extent_bytes = 0,
                        std::uint64_t base_offset = 0);

struct ExtentTopology {
    bool uma_zero_copy_stage, enable_host_l2;
    static constexpr ExtentTopology for_device(bool uma) { return {uma, !uma}; }
};
enum class SlabState { FREE, IO_ACTIVE, READY, GPU_COPY_ACTIVE };
struct ExtentTicket {
    std::size_t slot;
    std::uint32_t generation;
    std::uint64_t serial;
    bool operator==(const ExtentTicket &) const = default;
};
std::uint32_t extent_crc32c(std::span<const std::byte>) noexcept;
struct ExtentRead {
    std::uint64_t offset;
    std::span<std::byte> output;
    std::optional<std::uint32_t> expected_crc = {};
};
struct ExtentWrite {
    std::uint64_t offset;
    std::span<const std::byte> input;
};

namespace detail {
// A retry must advance both buffer and file position by exactly the same amount.
template <class Transfer>
void transfer_all(std::size_t length, bool direct, Transfer transfer) {
    for (std::size_t total = 0; total < length;) {
        const auto remaining = length - total;
        const std::size_t done = transfer(total, remaining);
        if (!done || done > remaining || (direct && done % extent_page))
            throw std::runtime_error("short or invalid extent transfer");
        total += done;
    }
}
} // namespace detail

struct ExtentStats {
    // Successful checkouts, pool exhaustion, occupied slabs and peak occupancy.
    std::uint64_t hits = 0, misses = 0, active = 0, high_water = 0;
    bool direct_requested = false, direct = false, uring = false, pinned = false;
    std::error_code direct_fallback, uring_fallback, pin_fallback;
    std::uint64_t read_bytes = 0, written_bytes = 0, failed = 0, cancelled = 0;
};

// Single scheduling thread. Aligned slabs, pinned when possible. Drain every submission
// with wait(), even after cancel(). Finish GPU copies before destruction.
// Writes snapshot the input at submission. Cancellation discards publication,
// never rolls back a write. Serialize conflicting file accesses at the caller.
class ExtentIo {
  public:
    ExtentIo(const std::filesystem::path &, std::size_t slab_bytes, bool direct = true, bool read_only = false,
             std::size_t slab_count = 8);
    static constexpr std::size_t max_slabs = 64;
    std::size_t slab_count() const;
    // Select a completed ticket without consuming it. Call wait(ticket)
    // to reap it. wait_any throws if no I/O is outstanding.
    std::optional<ExtentTicket> poll() const;
    ExtentTicket wait_any() const;
    ~ExtentIo();
    ExtentIo(const ExtentIo &) = delete;
    ExtentIo &operator=(const ExtentIo &) = delete;
    ExtentTicket read(ExtentRange, std::uint32_t generation,
                      std::optional<std::uint32_t> expected_crc = {});
    // Blocking, idle pool only. Independent ranges, disjoint outputs. On failure
    // drain outstanding work and rethrow the first error. No rollback.
    void read_batch(std::span<const ExtentRead>);
    void write_batch(std::span<const ExtentWrite>);
    ExtentTicket write(std::uint64_t offset, std::span<const std::byte>, std::uint32_t generation);
    void cancel(std::uint32_t generation);
    bool wait(ExtentTicket); // false if cancelled, throws on I/O failure
    std::span<const std::byte> begin_copy(ExtentTicket);
    void finish_copy(ExtentTicket);
    SlabState state(std::size_t slot) const;
    ExtentStats stats() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace strix::tier
