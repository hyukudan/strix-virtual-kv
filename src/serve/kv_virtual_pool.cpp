#include "strix/session/kv_virtual_pool.hpp"
#if __has_include("strix/crc32c.hpp")
#include "strix/crc32c.hpp"
#else
#define STRIX_KV_STANDALONE_CRC32C 1
#endif

#include <algorithm>
#include <climits>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace strix::session {
#ifdef STRIX_KV_STANDALONE_CRC32C
namespace crc32c {
constexpr std::array<std::uint32_t, 256> make_table() noexcept {
    std::array<std::uint32_t, 256> t{};
    for (std::uint32_t i = 0; i < 256U; ++i) {
        std::uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c & 1U) ? ((c >> 1U) ^ 0x82F63B78U) : (c >> 1U);
        t[i] = c;
    }
    return t;
}
inline std::uint32_t compute(std::span<const std::byte> data) noexcept {
    static constexpr auto table = make_table();
    std::uint32_t crc = 0xFFFFFFFFU;
    for (std::byte b : data) crc = table[(crc ^ static_cast<std::uint8_t>(b)) & 0xFFU] ^ (crc >> 8U);
    return ~crc;
}
} // namespace crc32c
#endif
namespace {
using Id = std::uint32_t;
using Size = std::uint64_t;
constexpr Size page = 4096;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

std::size_t add(std::size_t a, Size b) {
    require(b <= std::numeric_limits<std::size_t>::max() - a, "KV capacity overflow");
    return a + static_cast<std::size_t>(b);
}

// Native-endian, session-local v1. The remainder of page zero is reserved.
// Payloads are packed, including eight 4608-byte groups per nine pages.
struct Header {
    Size magic;
    Id version, block_bytes, blocks, host_slots;
    std::array<std::byte, 32> model, layout;
    std::byte reserved[36];
    Id crc;
};
static_assert(sizeof(Header) == 128 && offsetof(Header, crc) == 124);

Header header(const KvVirtualConfig& c) {
    Header h{0x31564b5849525453ULL, 1, c.block_bytes, c.blocks, c.host_slots,
             c.model_digest, c.layout_digest, {}, 0};
    h.crc = crc32c::compute(std::as_bytes(std::span{&h, 1}).first(124));
    return h;
}

auto slice(std::span<std::byte> bytes, Id index, Id width) {
    return bytes.subspan(std::size_t(index) * width, width);
}
} // namespace

KvStreamFile::KvStreamFile(std::FILE* stream) : stream_(stream) {
    require(stream && std::setvbuf(stream, nullptr, _IONBF, 0) == 0, "KV stream setup failed");
}

void KvStreamFile::seek(Size pos) {
    require(pos <= INT64_MAX, "KV file offset overflow");
#ifdef _WIN32
    require(_fseeki64(stream_, static_cast<std::int64_t>(pos), SEEK_SET) == 0, "KV seek failed");
#else
    require(pos <= LONG_MAX && std::fseek(stream_, static_cast<long>(pos), SEEK_SET) == 0,
            "KV seek failed");
#endif
}

void KvStreamFile::reserve(Size bytes) {
    require(bytes != 0, "empty KV quota");
    seek(bytes - 1);
    require(std::fputc(0, stream_) != EOF, "KV file sizing failed");
}

void KvStreamFile::write(Size pos, std::span<const std::byte> bytes) {
    seek(pos);
    require(std::fwrite(bytes.data(), 1, bytes.size(), stream_) == bytes.size(), "KV short write");
}

void KvStreamFile::read(Size pos, std::span<std::byte> bytes) {
    seek(pos);
    require(std::fread(bytes.data(), 1, bytes.size(), stream_) == bytes.size(), "KV short read");
}

KvVirtualAccounting plan_virtual_kv(const KvVirtualConfig& c) {
    require(c.blocks && c.block_bytes && c.block_bytes % 4 == 0 && c.ring_blocks &&
            c.hot_slots && c.max_selected && c.host_slots <= c.blocks, "invalid KV geometry");
    if (c.uma)
        require(!c.enable_host_l2 && !c.host_slots, "UMA KV requires zero host L2 bytes");
    else if (c.automatic_spill)
        require(c.enable_host_l2 == (c.host_slots != 0), "invalid KV host budget");
    else
        require(c.enable_host_l2 && c.host_slots, "discrete KV requires host L2 before L3");
    KvVirtualAccounting a{};
    const Size width = c.block_bytes;
    a.ring_bytes = add(0, width * c.ring_blocks);
    a.hot_bytes = add(0, width * c.hot_slots);
    a.directory_bytes = add(0, Size(c.blocks) * sizeof(KvDirEntry));
    a.owner_bytes = add(0, Size(c.hot_slots) * sizeof(Id));
    a.mailbox_bytes = sizeof(BailoutMailbox);
    a.union_bytes = add(0, Size(c.max_selected) * 2 * sizeof(Id));
    for (auto bytes : {a.ring_bytes, a.hot_bytes, a.directory_bytes, a.owner_bytes,
                       a.mailbox_bytes, a.union_bytes})
        a.total_device_bytes = add(a.total_device_bytes, bytes);
    a.dma_bytes = add(0, 2 * width);
    a.host_l2_bytes = add(0, width * c.host_slots);
    const Size payload = width * (c.automatic_spill && c.blocks > c.host_slots ? c.blocks : c.blocks - c.host_slots);
    if (payload) a.disk_bytes = page + (payload + page - 1) / page * page;
    return a;
}

KvBlockDirectory::KvBlockDirectory(KvVirtualConfig c, KvVirtualBuffers b, KvBackingFile* file)
    : c_(c), a_(plan_virtual_kv(c)), b_(b), file_(file), free_(c.hot_slots) {
    require(b.ring.size() == a_.ring_bytes && b.hot.size() == a_.hot_bytes &&
            b.entries.size() == c.blocks && b.owners.size() == c.hot_slots &&
            b.misses.size() == c.max_selected && b.slots.size() == c.max_selected &&
            b.dma.size() == a_.dma_bytes && b.host.size() == a_.host_l2_bytes,
            "KV reservation mismatch");
    require(b.prefixes.empty() || b.prefixes.size() == c.hot_slots, "KV prefix reservation");
    for (const auto& p : b.prefixes)
        require(!p.ref && p.pin.expired(), "KV arena still shared");
    if (c.automatic_spill) {
        policy_.emplace(c.blocks, c.block_bytes, c.host_slots, c.uma, b.host);
        if (!b.prefixes.empty() && c.host_slots) shared_.resize(c.blocks);
    }
    if (a_.disk_bytes) {
        require(file_, "missing KV backing file");
        file_->reserve(a_.disk_bytes);
        const auto h = header(c);
        file_->write(0, std::as_bytes(std::span{&h, 1}));
    }
    std::ranges::fill(b.entries, KvDirEntry{});
    std::ranges::fill(b.owners, kv_no_slot);
    b.mailbox = {};
}

KvBlockDirectory::~KvBlockDirectory() {
    for (auto& p : b_.prefixes) p.ref.reset();
}

bool KvBlockDirectory::available(Id slot) const {
    return b_.owners[slot] == kv_no_slot &&
           (b_.prefixes.empty() || b_.prefixes[slot].pin.expired());
}

void KvBlockDirectory::release(Id slot) {
    if (!b_.prefixes.empty()) b_.prefixes[slot].ref.reset();
    b_.owners[slot] = kv_no_slot;
    ++free_;
}

long KvBlockDirectory::prefix_refs(Id id) const {
    require(id < committed_ / 4, "unsealed KV prefix");
    const auto slot = b_.entries[id].slot;
    if (slot == kv_no_slot || b_.prefixes.empty()) return 0;
    return b_.prefixes[slot].ref.use_count();
}

void KvBlockDirectory::fork_prefix(KvBlockDirectory& src, Size tokens) {
    require(this != &src && !end_ && tokens <= Size(c_.blocks) * 4 &&
            tokens <= src.committed_ / 4 * 4 && tokens / 4 <= free_ &&
            !b_.prefixes.empty() && !src.b_.prefixes.empty() &&
            c_.block_bytes == src.c_.block_bytes && c_.model_digest == src.c_.model_digest &&
            c_.layout_digest == src.c_.layout_digest, "invalid KV prefix");
    // Prepare all descriptors before publishing any destination entries.
    for (Id id = 0; id < (tokens + 3) / 4; ++id) {
        const auto& e = src.sealed(id);
        const auto bytes = src.resident(e.slot);
        require((id == tokens / 4 || available(id)) && b_.entries[id].generation != UINT32_MAX,
                "KV prefix slot unavailable");
        auto& p = src.b_.prefixes[e.slot];
        if (!p.ref) {
            const auto crc = crc32c::compute(bytes);
            require(e.state == KvState::RESIDENT_DIRTY || crc == e.crc, "KV prefix CRC mismatch");
            p.ref = std::make_shared<const KvPrefixBlock>(bytes, crc);
            p.pin = p.ref;
        }
    }
    for (Id id = 0; id < (tokens + 3) / 4; ++id) {
        const auto& ref = src.b_.prefixes[src.b_.entries[id].slot].ref;
        if (id == tokens / 4) {
            tail_ = ref;
            break;
        }
        b_.prefixes[id].ref = ref;
        b_.owners[id] = id;
        auto& e = b_.entries[id];
        e = {KvState::RESIDENT_DIRTY, id, e.generation + 1, ref->crc};
        --free_;
    }
    inherited_ = committed_ = end_ = tokens;
}

void KvBlockDirectory::trim_prefix(Size tokens) {
    require(committed_ == inherited_ && tokens <= inherited_ && tokens % 4 == 0,
            "KV trim requires inherited block boundary");
    invalidate(tokens, end_);
    for (Id id = static_cast<Id>(tokens / 4); id < committed_ / 4; ++id) {
        auto& e = b_.entries[id];
        if (policy_) policy_->discard(id);
        if (!shared_.empty()) shared_[id].reset();
        if (!policy_ && id < c_.host_slots && e.state != KvState::RESIDENT_DIRTY) --host_used_;
        if (e.slot != kv_no_slot) release(e.slot);
        e = {KvState::PROVISIONAL, kv_no_slot, e.generation, 0};
    }
    tail_.reset();
    inherited_ = committed_ = end_ = tokens;
}

void KvBlockDirectory::append_provisional(std::span<const std::byte> row) {
    const Id width = c_.block_bytes / 4;
    require(row.size() == width && end_ < Size(c_.blocks) * 4 &&
            end_ - committed_ / 4 * 4 < Size(c_.ring_blocks) * 4, "KV provisional capacity");
    if (tail_) {
        auto dst = slice(b_.ring, static_cast<Id>(end_ / 4 % c_.ring_blocks), c_.block_bytes);
        std::ranges::copy(tail_->bytes.first((end_ % 4) * width), dst.begin());
        tail_.reset();
    }
    const auto index = static_cast<std::size_t>(end_ % (Size(c_.ring_blocks) * 4));
    std::ranges::copy(row, b_.ring.subspan(index * width, width).begin());
    ++end_;
}

void KvBlockDirectory::invalidate(Size first, Size end) {
    if (first == end) return;
    const auto touched = b_.entries.subspan(first / 4, (end + 3) / 4 - first / 4);
    for (const auto& e : touched)
        require(e.generation != UINT32_MAX, "KV generation exhausted");
    for (auto& e : touched) ++e.generation;
}

void KvBlockDirectory::truncate(Size end) {
    require(end >= committed_ && end <= end_, "KV rollback crosses commit frontier");
    invalidate(end, end_);
    end_ = end;
}

void KvBlockDirectory::commit(Size end) {
    require(end >= committed_ && end <= end_, "invalid KV commit");
    require(end / 4 - committed_ / 4 <= free_, "KV L1 backpressure");
    if (!b_.prefixes.empty() && end / 4 != committed_ / 4) {
        Id count = 0;
        // Check from the allocation cursor so sequential commits stay cheap.
        // Pins can only disappear while this directory owns the mutation pass.
        Id slot = cursor_;
        for (Id i = 0; i < c_.hot_slots && count < end / 4 - committed_ / 4; ++i) {
            if (available(slot)) ++count;
            slot = (slot + 1) % c_.hot_slots;
        }
        require(end / 4 - committed_ / 4 <= count, "KV L1 pinned");
    }
    for (Id id = static_cast<Id>(committed_ / 4); id < end / 4; ++id)
        require(b_.entries[id].generation != UINT32_MAX, "KV generation exhausted");
    for (Id id = static_cast<Id>(committed_ / 4); id < end / 4; ++id) {
        while (!available(cursor_))
            cursor_ = (cursor_ + 1) % c_.hot_slots;
        const Id slot = cursor_;
        const auto src = slice(b_.ring, id % c_.ring_blocks, c_.block_bytes);
        std::ranges::copy(src, slice(b_.hot, slot, c_.block_bytes).begin());
        b_.owners[slot] = id;
        auto& e = b_.entries[id];
        e = {KvState::RESIDENT_DIRTY, slot, e.generation + 1, 0};
        --free_;
    }
    committed_ = end;
}

KvDirEntry& KvBlockDirectory::sealed(Id id) {
    require(id < committed_ / 4, "unsealed KV block");
    return b_.entries[id];
}

std::span<const std::byte> KvBlockDirectory::resident(Id slot) const {
    require(slot < c_.hot_slots && b_.owners[slot] != kv_no_slot &&
            b_.entries[b_.owners[slot]].state != KvState::LOADING, "KV slot unavailable");
    if (!b_.prefixes.empty() && b_.prefixes[slot].ref)
        return b_.prefixes[slot].ref->bytes;
    return slice(b_.hot, slot, c_.block_bytes);
}

// Automatic placement uses stable per-block offsets across slot changes.
Size KvBlockDirectory::offset(Id id) const {
    return page + Size(policy_ ? id : id - c_.host_slots) * c_.block_bytes;
}

void KvBlockDirectory::admit(Id id, std::span<const std::byte> bytes, bool reload) {
    policy_->admit(id, bytes, reload, [&](Id victim) {
        return prefix_refs(victim) > 1 || (!shared_.empty() && !shared_[victim].expired());
    }, [&](Id victim, std::span<const std::byte> payload) {
        if (victim != id)
            require(crc32c::compute(payload) == b_.entries[victim].crc, "KV spill CRC mismatch");
        file_->write(offset(victim), payload);
    });
}

void KvBlockDirectory::archive(Id id) {
    if (policy_ && id < c_.blocks && id >= committed_ / 4) policy_->skip_speculative();
    auto& e = sealed(id);
    require(e.state == KvState::RESIDENT_DIRTY, "KV archive requires dirty block");
    require(policy_ || id < c_.host_slots || host_used_ == c_.host_slots, "KV archive host prefix first");
    auto slab = b_.dma.first(c_.block_bytes);
    std::ranges::copy(resident(e.slot), slab.begin());
    const auto crc = crc32c::compute(slab);
    if (!b_.prefixes.empty() && b_.prefixes[e.slot].ref)
        require(crc == b_.prefixes[e.slot].ref->crc, "KV shared payload changed");
    if (policy_) {
        admit(id, slab, false);
    } else if (id < c_.host_slots) {
        std::ranges::copy(slab, slice(b_.host, id, c_.block_bytes).begin());
        ++host_used_;
    } else {
        file_->write(offset(id), slab);
    }
    e.crc = crc;
    e.state = KvState::RESIDENT_BACKED;
}

void KvBlockDirectory::evict(Id id) {
    auto& e = sealed(id);
    require(e.state == KvState::RESIDENT_BACKED, "KV eviction requires backing");
    if (!shared_.empty() && prefix_refs(id) > 1)
        shared_[id] = b_.prefixes[e.slot].ref;
    release(e.slot);
    e.slot = kv_no_slot;
    e.state = KvState::COLD;
}

KvLoad KvBlockDirectory::begin_load(Id id, Id slot) {
    auto& e = sealed(id);
    require(e.state == KvState::COLD && slot < c_.hot_slots && available(slot),
            "KV load needs cold block and free slot");
    require(e.generation != UINT32_MAX, "KV generation exhausted");
    b_.owners[slot] = id;
    --free_;
    e.slot = slot;
    e.state = KvState::LOADING;
    return {id, slot, ++e.generation};
}

bool KvBlockDirectory::current(KvLoad t) const {
    if (t.block >= committed_ / 4) return false;
    const auto& e = b_.entries[t.block];
    return e.state == KvState::LOADING && e.generation == t.generation && e.slot == t.slot;
}

bool KvBlockDirectory::cancel(KvLoad t) {
    if (!current(t)) return false;
    auto& e = b_.entries[t.block];
    release(t.slot);
    e.slot = kv_no_slot;
    e.state = KvState::COLD;
    return true;
}

bool KvBlockDirectory::complete(KvLoad t, std::span<const std::byte> staged) {
    if (!current(t)) return false;
    auto& e = b_.entries[t.block];
    if (staged.size() != c_.block_bytes || crc32c::compute(staged) != e.crc) {
        cancel(t);
        throw std::runtime_error("KV block CRC32C mismatch");
    }
    std::ranges::copy(staged, slice(b_.hot, t.slot, c_.block_bytes).begin());
    e.state = KvState::RESIDENT_BACKED;
    return true;
}

void KvBlockDirectory::demand_fetch(Id id, Id slot) {
    const auto t = begin_load(id, slot);
    try {
        auto slab = b_.dma.last(c_.block_bytes);
        const bool hit = policy_ ? policy_->lookup(id, slab) : id < c_.host_slots;
        if (hit && !policy_)
            std::ranges::copy(slice(b_.host, id, c_.block_bytes), slab.begin());
        if (!hit) {
            Header actual{};
            file_->read(0, std::as_writable_bytes(std::span{&actual, 1}));
            const auto expected = header(c_);
            require(std::memcmp(&actual, &expected, sizeof(Header)) == 0, "KV header mismatch");
            file_->read(offset(id), slab);
            if (policy_ && c_.host_slots) {
                require(crc32c::compute(slab) == b_.entries[id].crc, "KV reload CRC mismatch");
                admit(id, slab, true);
            }
        }
        require(complete(t, slab), "stale KV demand");
    } catch (...) {
        cancel(t);
        throw;
    }
}

} // namespace strix::session
