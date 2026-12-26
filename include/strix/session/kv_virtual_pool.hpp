#pragma once

#include "kv_ram_tier_policy.hpp"
#include <optional>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <span>

namespace strix::session {

struct KvState {
    enum Value : std::uint32_t { PROVISIONAL, RESIDENT_DIRTY, RESIDENT_BACKED, COLD_L3, LOADING, COLD_L2 };
    // Legacy gather treats both tiers as misses. Untiered assignments default to disk.
    struct Cold {
        constexpr operator Value() const { return COLD_L3; }
        friend constexpr bool operator==(Value v, Cold) { return v == COLD_L2 || v == COLD_L3; }
    };
    static inline constexpr Cold COLD{};
};
inline constexpr std::uint32_t kv_no_slot = UINT32_MAX;

struct KvDirEntry {
    KvState::Value state = KvState::PROVISIONAL;
    // Physical host index for COLD_L2, hot index for resident/loading.
    std::uint32_t slot = kv_no_slot;
    std::uint32_t generation = 0;
    std::uint32_t crc = 0;
};
static_assert(sizeof(KvDirEntry) == 16);

// Single pass owner, consumed at the pass retirement edge. IDs live in union scratch.
struct alignas(64) BailoutMailbox {
    std::uint32_t miss_count, layer;
    std::uint32_t reserved[14];
};
static_assert(sizeof(BailoutMailbox) == 64);

struct KvVirtualConfig {
    std::uint32_t blocks, block_bytes, ring_blocks, hot_slots, max_selected;
    bool uma, enable_host_l2;
    std::uint32_t host_slots;
    std::array<std::byte, 32> model_digest, layout_digest;
    bool automatic_spill = false;
    // Skip verification only for synchronous hits in trusted host memory.
    bool trust_l2 = false;

    KvRamBudget set_kv_ram_gib(std::uint64_t gib) {
        const auto budget = kv_ram_budget(gib, uma, block_bytes, blocks);
        automatic_spill = true;
        host_slots = budget.slots;
        enable_host_l2 = host_slots != 0;
        return budget;
    }
};

struct KvVirtualAccounting {
    std::size_t ring_bytes, hot_bytes, directory_bytes, owner_bytes, mailbox_bytes, union_bytes;
    std::size_t total_device_bytes, dma_bytes, host_l2_bytes;
    std::uint64_t disk_bytes;
};

// Reserve total_device_bytes through KvCapacity before binding these disjoint,
// fixed-address spans. Index and recurrent state stay with their existing owners.
KvVirtualAccounting plan_virtual_kv(const KvVirtualConfig&);

// Optional, caller-reserved host metadata per hot slot. The original hot
// arena must outlive all forks and cannot be rebound while pins remain.
struct KvPrefixBlock {
    std::span<const std::byte> bytes;
    std::uint32_t crc;
};
struct KvPrefixSlot {
    std::shared_ptr<const KvPrefixBlock> ref;
    std::weak_ptr<const KvPrefixBlock> pin;
};

struct KvVirtualBuffers {
    std::span<std::byte> ring, hot;
    std::span<KvDirEntry> entries;
    std::span<std::uint32_t> owners;
    BailoutMailbox& mailbox;
    std::span<std::uint32_t> misses, slots;
    std::span<std::byte> dma, host;
    std::span<KvPrefixSlot> prefixes{};
};

// Borrowed session-private file. Transport owns aligned subrange I/O and
// throws on short transfer. The directory is the lifetime owner of block CRCs.
struct KvBackingFile {
    virtual ~KvBackingFile() = default;
    virtual void reserve(std::uint64_t bytes) = 0;
    virtual void write(std::uint64_t offset, std::span<const std::byte>) = 0;
    virtual void read(std::uint64_t offset, std::span<std::byte>) = 0;
};

// Synchronous host adapter for a fresh, borrowed binary update stream.
class KvStreamFile final : public KvBackingFile {
public:
    explicit KvStreamFile(std::FILE* stream);
    void reserve(std::uint64_t bytes) override;
    void write(std::uint64_t offset, std::span<const std::byte>) override;
    void read(std::uint64_t offset, std::span<std::byte>) override;
private:
    void seek(std::uint64_t offset);
    std::FILE* stream_;
};

struct KvLoad {
    std::uint32_t block, slot, generation;
};

// One layer, serialized mutations between graph passes. Host reference uses
// mapped storage. A transfer completes into staging before publication to L1.
class KvBlockDirectory {
public:
    KvBlockDirectory(KvVirtualConfig, KvVirtualBuffers, KvBackingFile*);
    ~KvBlockDirectory();
    KvBlockDirectory(const KvBlockDirectory&) = delete;
    KvBlockDirectory& operator=(const KvBlockDirectory&) = delete;
    const KvVirtualAccounting& accounting() const { return a_; }
    std::span<const KvDirEntry> entries() const { return b_.entries; }
    std::span<const std::byte> resident(std::uint32_t slot) const;
    void append_provisional(std::span<const std::byte> row);
    void commit(std::uint64_t end_token);
    void truncate(std::uint64_t new_end_token);
    // Serialize attachment with both directories. Afterwards sessions run
    // independently. Only resident sealed blocks can supply prefix bytes.
    void fork_prefix(KvBlockDirectory& source, std::uint64_t tokens);
    // Release an inherited suffix before committing any private extension.
    void trim_prefix(std::uint64_t tokens);
    long prefix_refs(std::uint32_t block) const;
    // Fixed placement requires archiving the host prefix before overflow.
    KvRamStats ram_stats() const { return policy_ ? policy_->stats() : KvRamStats{}; }
    void archive(std::uint32_t block);
    void evict(std::uint32_t block);
    KvLoad begin_load(std::uint32_t block, std::uint32_t slot);
    // Cancel retains the slot until complete or retire after a DMA fence.
    bool cancel(KvLoad);
    bool retire(KvLoad);
    bool complete(KvLoad, std::span<const std::byte> staged);
    void demand_fetch(std::uint32_t block, std::uint32_t slot);

private:
    KvDirEntry& sealed(std::uint32_t);
    bool current(KvLoad) const;
    bool available(std::uint32_t slot) const;
    void release(std::uint32_t slot);
    void invalidate(std::uint64_t first, std::uint64_t end);
    void cold(std::uint32_t);
    void publish(KvLoad, std::span<const std::byte>);
    void transfer(std::uint32_t, std::span<std::byte> dst, std::span<const std::byte> src);
    void admit(std::uint32_t, std::span<const std::byte>, bool reload);
    std::optional<KvRamTierPolicy> policy_;
    std::vector<std::weak_ptr<const KvPrefixBlock>> shared_;
    KvVirtualConfig c_;
    KvVirtualAccounting a_;
    std::vector<std::optional<KvLoad>> quarantine_;
    KvVirtualBuffers b_;
    KvBackingFile* file_;
    std::uint64_t committed_ = 0, end_ = 0;
    std::uint64_t inherited_ = 0;
    std::shared_ptr<const KvPrefixBlock> tail_;
    std::uint32_t free_, cursor_ = 0, host_used_ = 0;
};

} // namespace strix::session
