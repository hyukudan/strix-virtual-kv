#include "strix/attn/kv_resident_view.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using namespace strix::session;
using Id = std::uint32_t;
using Bytes = std::vector<std::byte>;
static_assert(sizeof(KvDirEntry) == 16 && sizeof(BailoutMailbox) == 64);

void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

void refuses(auto action) {
    try {
        action();
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::logic_error("expected KV refusal");
}

struct FileCloser {
    void operator()(std::FILE* f) const noexcept {
        if (f) std::fclose(f);
    }
};

std::FILE* temporary() {
#ifdef _WIN32
    std::FILE* f = nullptr;
    if (tmpfile_s(&f)) throw std::runtime_error("temporary file");
    return f;
#else
    return std::tmpfile();
#endif
}

struct Session {
    explicit Session(bool automatic = false)
        : config{3, 16, 3, 3, 4, false, true, 2, {}, {}, automatic} {}
    KvVirtualConfig config;
    std::byte ring[48]{}, hot[48]{}, dma[32]{}, host[32]{};
    KvDirEntry entries[3]{};
    KvPrefixSlot prefixes[3]{};
    Id owners[3]{}, misses[4]{}, slots[4]{};
    BailoutMailbox mailbox{};
    std::unique_ptr<std::FILE, FileCloser> stream{temporary()};
    KvStreamFile file{stream.get()};
    KvBlockDirectory pool{config, {ring, hot, entries, owners, mailbox, misses, slots,
                                   dma, host, prefixes}, &file};
};

void crc_vector() {
    // Twelve bytes exercise both the word loop and the byte tail.
    KvVirtualConfig c{1, 12, 1, 1, 1, false, true, 1, {}, {}};
    std::byte ring[12]{}, hot[12]{}, dma[24]{}, host[12]{};
    KvDirEntry entries[1]{};
    Id owners[1]{}, misses[1]{}, slots[1]{};
    BailoutMailbox mailbox{};
    KvBlockDirectory pool(c, {ring, hot, entries, owners, mailbox, misses, slots, dma, host}, nullptr);
    const char data[] = "123456789abc";
    const auto bytes = std::as_bytes(std::span(data)).first(12);
    Id crc = UINT32_MAX;
    for (auto byte : bytes) {
        crc ^= static_cast<Id>(byte);
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ ((crc & 1) ? 0x82F63B78U : 0U);
    }
    for (Id i = 0; i < 12; i += 3) pool.append_provisional(bytes.subspan(i, 3));
    pool.commit(4);
    pool.archive(0);
    check(entries[0].crc == ~crc, "Castagnoli mismatch");
}

void spill_policy() {
    KvVirtualConfig config{3, 1U << 29, 1, 1, 1, true, true, 2, {}, {}};
    check(config.set_kv_ram_gib(1).bytes == 0 && !config.host_slots, "UMA budget");
    config.uma = false;
    check(config.set_kv_ram_gib(1).bytes == (1ULL << 30) && config.host_slots == 2,
          "discrete budget");
    check(kv_ram_budget(UINT64_MAX, false, 16, 3).slots == 3, "budget saturation");

    // Same two-slot geometry with small payloads for real file transfers.
    for (bool shared : {false, true}) {
        Session root(true), child;
        auto& pool = root.pool;
        Bytes data(48);
        for (Id i = 0; i < data.size(); ++i) data[i] = std::byte(i * 73U);
        for (Id i = 0; i < 12; ++i) pool.append_provisional(std::span(data).subspan(i * 4, 4));
        pool.commit(11);
        pool.archive(0);
        pool.archive(1);
        refuses([&] { pool.archive(2); });
        check(pool.ram_stats().skipped_speculative == 1 && !pool.ram_stats().l2_to_l3_spills,
              "speculative spill or early overflow");
        pool.commit(12);
        if (shared) child.pool.fork_prefix(pool, 4);
        pool.evict(0);
        pool.evict(1);
        auto fetch = [&](Id id) {
            pool.demand_fetch(id, 1);
            check(std::ranges::equal(pool.resident(1), std::span(data).subspan(id * 16, 16)),
                  "inexact RAM tier fetch");
            pool.evict(id);
        };
        // Block 1 is hotter even though block 0 was accessed more recently.
        if (!shared) {
            for (int i = 0; i < 5; ++i) fetch(1);
            fetch(0);
        }
        pool.archive(2);
        pool.evict(2);
        check(pool.ram_stats().l2_to_l3_spills == 1, "missing overflow");
        if (!shared) {
            // Warm both slots. A one-off read must leave both in RAM.
            for (int i = 0; i < 20; ++i) fetch(i < 16 ? 1 : 2);
            fetch(0);
            check(!pool.ram_stats().l3_to_l2_reloads, "warm cache thrashed");
        }
        fetch(shared ? 1 : 0);
        const auto stats = pool.ram_stats();
        check(stats.l2_hits == (shared ? 0U : 26U) && stats.l2_misses == (shared ? 1U : 2U) &&
              stats.l3_to_l2_reloads == 1 && stats.reload_bytes == 16 &&
              stats.spill_bytes == 32, "wrong spill victim or telemetry");
        const Id clean = shared ? 1 : 0;
        check(root.entries[clean].state == KvState::COLD_L2, "reload placement");
        Id disk = 0;
        while (disk < 3 && root.entries[disk].state != KvState::COLD_L3) ++disk;
        check(disk < 3, "missing disk victim");
        for (int i = 0; i < 10 && root.entries[disk].state == KvState::COLD_L3; ++i)
            fetch(disk);
        check(root.entries[clean].state == KvState::COLD_L3 &&
              pool.ram_stats().spill_bytes == 32, "clean victim rewritten");
        fetch(clean);
    }
}

void lifecycle() {
    Session source, left, right;
    auto& root = source.pool;
    auto& a = left.pool;
    auto& b = right.pool;
    auto uma = source.config;
    uma.uma = true;
    refuses([&] { plan_virtual_kv(uma); });
    uma.enable_host_l2 = false;
    refuses([&] { plan_virtual_kv(uma); });
    uma.host_slots = 0;
    check(plan_virtual_kv(uma).host_l2_bytes == 0, "UMA host duplication");
    uma.uma = false;
    refuses([&] { plan_virtual_kv(uma); });

    Bytes data(48);
    for (Id i = 0; i < data.size(); ++i) data[i] = std::byte(i * 73U);
    auto payload = std::span(data);
    for (Id i = 0; i < 12; ++i) root.append_provisional(payload.subspan(i * 4, 4));
    root.commit(7);
    refuses([&] { a.fork_prefix(root, 5); });
    refuses([&] { root.archive(1); });
    root.truncate(7);
    check(source.entries[0].generation == 1 && source.entries[1].generation == 1 &&
          source.entries[2].generation == 1, "rollback generation range");
    for (Id i = 7; i < 12; ++i) root.append_provisional(payload.subspan(i * 4, 4));
    root.commit(12);
    check(source.entries[1].generation == 2, "generation reset on reseal");
    root.archive(1);
    refuses([&] { root.archive(2); });
    root.archive(0);
    root.archive(2);
    a.fork_prefix(root, 12);
    b.fork_prefix(root, 6);
    check(root.prefix_refs(0) == 3 && root.prefix_refs(1) == 3, "missing prefix pins");
    check(a.resident(0).data() == b.resident(0).data() &&
          a.resident(0).data() == root.resident(0).data(), "duplicate prefix");
    check(std::ranges::all_of(left.hot, [](auto v){ return v == std::byte{}; }),
          "fork wrote private L1");
    root.evict(0);
    refuses([&] { root.begin_load(0, 0); });
    std::jthread reader([&] {
        const Id selected[]{2, 0, 1, 0};
        const auto view = strix::attn::KvResidentView::gather(
            selected, a.entries(), left.misses, left.slots, left.mailbox, 3);
        for (Id i = 0; i < 4; ++i)
            check(std::ranges::equal(a.resident(view.slots[i]), payload.subspan(selected[i]*16, 16)),
                  "shared gather changed bits");
        a.archive(0);
        a.evict(0);
    });
    std::jthread writer([&] {
        const Bytes row(4, std::byte{255});
        b.append_provisional(row);
        b.truncate(6);
        b.append_provisional(row);
        b.append_provisional(row);
        b.commit(8);
        auto expected = Bytes(data.begin()+16, data.begin()+24);
        expected.resize(16, std::byte{255});
        check(std::ranges::equal(b.resident(right.entries[1].slot), expected), "partial CoW");
        b.archive(0);
        b.evict(0);
    });
    reader.join();
    writer.join();
    check(source.prefixes[0].pin.expired() && root.prefix_refs(1) == 2, "pin cleanup");
    root.demand_fetch(0, 0);
    check(std::ranges::equal(root.resident(0), payload.first(16)), "source restore");
    auto stale = a.begin_load(0, 0);
    a.trim_prefix(0);
    refuses([&] { a.fork_prefix(root, 12); });
    check(!a.complete(stale, {}), "trim published stale DMA");
    check(root.prefix_refs(1) == 1 && root.prefix_refs(2) == 1, "trim leak");
    a.fork_prefix(root, 12);
    refuses([&] { a.archive(2); });
    a.archive(0);
    refuses([&] { a.archive(2); });
    a.archive(1);
    a.archive(2);
    a.evict(2);
    a.demand_fetch(2, 2);
    check(std::ranges::equal(a.resident(2), payload.last(16)), "fork L3 restore");
    a.evict(0);
    auto fresh = a.begin_load(0, 0);
    check(fresh.generation > stale.generation && !a.cancel(stale) &&
          !a.complete(stale, payload.first(16)) && a.complete(fresh, payload.first(16)),
          "stale completion after reattachment");
    a.trim_prefix(0);
    {
        Session child;
        child.pool.fork_prefix(root, 5);
        check(root.prefix_refs(1) == 2, "partial fork");
    }
    check(root.prefix_refs(1) == 1, "session destruction leaked tail");
}

void pressure(bool trusted) {
    KvVirtualConfig c{3, 16, 2, 2, 4, false, true, 1, {}, {}};
    c.trust_l2 = trusted;
    std::byte ring[32]{}, hot[32]{}, dma[32]{}, host[16]{};
    KvDirEntry entries[3]{};
    Id owners[2]{}, misses[4]{}, slots[4]{};
    BailoutMailbox mailbox{};
    std::unique_ptr<std::FILE, FileCloser> stream(temporary());
    KvStreamFile file(stream.get());
    KvBlockDirectory pool(c, {ring, hot, entries, owners, mailbox, misses, slots, dma, host}, &file);
    for (Id i = 0; i < 12; ++i) {
        std::byte row[4]{static_cast<std::byte>(i)};
        pool.append_provisional(row);
        if (i == 3) pool.commit(4);
    }
    refuses([&] { pool.commit(12); });
    check(entries[1].state == KvState::PROVISIONAL, "entries[1].state == KvState::PROVISIONAL");
    pool.commit(8);
    refuses([&] { pool.archive(1); });
    pool.archive(0);
    pool.evict(0);
    pool.commit(12);
    const Id selected[]{2, 0, 1, 0};
    const auto view = strix::attn::KvResidentView::gather(selected, entries, misses, slots, mailbox, 1);
    check(view.misses.size() == 1 && misses[0] == 0, "view.misses.size() == 1 && misses[0] == 0");
    check(slots[1] == kv_no_slot && slots[3] == kv_no_slot, "slots[1] == kv_no_slot && slots[3] == kv_no_slot");
    check(pool.resident(slots[0])[0] == std::byte{8}, "pool.resident(slots[0])[0] == std::byte{8}");
    check(pool.resident(slots[2])[0] == std::byte{4}, "pool.resident(slots[2])[0] == std::byte{4}");
    pool.archive(1);
    pool.evict(1);
    host[0] ^= std::byte{1};
    if (trusted) {
        pool.demand_fetch(0, 1);
        check(pool.resident(1)[0] == host[0], "trusted hit");
        return;
    }
    refuses([&] { pool.demand_fetch(0, 1); });
    check(entries[0].state == KvState::COLD, "entries[0].state == KvState::COLD");
}

struct CheckedFile : KvBackingFile {
    KvStreamFile stream;
    Id corrupt = 0, headers = 0;
    explicit CheckedFile(std::FILE* f) : stream(f) {}
    void reserve(std::uint64_t n) override { stream.reserve(n); }
    void read(std::uint64_t pos, std::span<std::byte> bytes) override {
        check(pos % 4096 == 0 && bytes.size() % 4096 == 0, "unaligned read");
        stream.read(pos, bytes);
        if (!pos) {
            ++headers;
            if (corrupt) bytes[corrupt] ^= std::byte{1};
        }
    }
    void write(std::uint64_t pos, std::span<const std::byte> bytes) override {
        check(pos % 4096 == 0 && bytes.size() % 4096 == 0, "unaligned write");
        stream.write(pos, bytes);
    }
};

void exercise(bool uma, Id width) {
    constexpr Id blocks = 16;
    KvVirtualConfig c{blocks, width, 2, blocks, 32, uma, !uma, uma ? 0U : 8U, {}, {}};
    c.model_digest[0] = std::byte{42};
    c.layout_digest[0] = std::byte{17};
    Bytes ring(2 * width), hot(blocks * width), dma(2 * width), host(c.host_slots * width);
    KvDirEntry entries[blocks]{};
    Id owners[blocks]{}, misses[32]{}, slots[32]{};
    BailoutMailbox mailbox{};
    KvVirtualBuffers b{ring, hot, entries, owners, mailbox, misses, slots, dma, host};
    std::unique_ptr<std::FILE, FileCloser> stream(temporary());
    CheckedFile checked(stream.get());
    auto& file = checked.stream;
    auto bad = c;
    bad.uma = !uma;
    refuses([&] { plan_virtual_kv(bad); });
    auto short_buffers = b;
    short_buffers.hot = b.hot.subspan(1);
    refuses([&] { KvBlockDirectory invalid(c, short_buffers, &file); });
    for (Id pos : {24U, 56U, 124U}) {
        checked.corrupt = pos;
        refuses([&] { KvBlockDirectory invalid(c, b, &checked); });
    }
    checked.corrupt = checked.headers = 0;
    KvBlockDirectory pool(c, b, &checked);
    const auto& a = pool.accounting();
    check(a.total_device_bytes == ring.size() + hot.size() + sizeof(entries) + sizeof(owners)
           + sizeof(mailbox) + sizeof(misses) + sizeof(slots), "a.total_device_bytes == ring.size() + hot.size() + sizeof(entries) + sizeof(owners)            + sizeof(mailbox) + sizeof(misses) + sizeof(slots)");
    check(a.host_l2_bytes == host.size() && a.dma_bytes == dma.size(), "a.host_l2_bytes == host.size() && a.dma_bytes == dma.size()");
    check(a.disk_bytes == 4096 + (blocks - c.host_slots) * width, "a.disk_bytes == 4096 + (blocks - c.host_slots) * width");
    Bytes initial(a.disk_bytes);
    file.read(0, initial);
    check(initial[24] == c.model_digest[0] && initial[56] == c.layout_digest[0], "initial[24] == c.model_digest[0] && initial[56] == c.layout_digest[0]");

    std::mt19937 rng(173);
    Bytes reference(hot.size());
    for (auto& x : reference) x = static_cast<std::byte>(rng() & 255U);
    auto append = [&](Id token) {
        pool.append_provisional(std::span(reference).subspan(token * (width / 4), width / 4));
    };
    append(0);
    append(1);
    pool.commit(2);
    Bytes draft(width / 4, std::byte{255});
    for (int i = 0; i < 6; ++i) pool.append_provisional(draft);
    refuses([&] { pool.append_provisional(draft); });
    refuses([&] { pool.truncate(1); });
    refuses([&] { pool.archive(0); });
    refuses([&] { pool.archive(1); });
    pool.truncate(2);
    refuses([&] { pool.commit(4); });
    check(entries[0].state == KvState::PROVISIONAL, "entries[0].state == KvState::PROVISIONAL");
    check(std::ranges::all_of(host, [](auto v) { return v == std::byte{}; }), "host must be zero after truncate");
    Bytes snapshot(initial.size());
    file.read(0, snapshot);
    check(snapshot == initial, "snapshot == initial");

    for (Id id = 0; id < blocks; ++id) {
        for (Id t = id ? id * 4 : 2; t < (id + 1) * 4; ++t) append(t);
        pool.commit((id + 1) * 4);
        check(entries[id].state == KvState::RESIDENT_DIRTY, "entries[id].state == KvState::RESIDENT_DIRTY");
        refuses([&] { pool.evict(id); });
        pool.archive(id);
        check(entries[id].state == KvState::RESIDENT_BACKED, "entries[id].state == KvState::RESIDENT_BACKED");
        pool.evict(id);
        check(entries[id].state == (id < c.host_slots ? KvState::COLD_L2 : KvState::COLD_L3)
              && entries[id].slot == (id < c.host_slots ? id : kv_no_slot), "wrong cold tier");
        if (id < c.host_slots) {
            file.read(0, snapshot);
            check(snapshot == initial, "snapshot == initial");
        }
    }
    check(std::ranges::equal(host, std::span(reference).first(host.size())), "std::ranges::equal(host, std::span(reference).first(host.size()))");
    const auto stale = pool.begin_load(0, 3);
    check(entries[0].state == KvState::LOADING, "entries[0].state == KvState::LOADING");
    if (!pool.cancel(stale)) throw std::logic_error("cancel failed");
    refuses([&] { pool.begin_load(1, 3); });
    refuses([&] { pool.resident(3); });
    const auto retry = pool.begin_load(0, 2);
    check(!pool.complete(stale, std::span(reference).first(width)) && !pool.cancel(stale), "!pool.complete(stale, std::span(reference).first(width)) && !pool.cancel(stale)");
    check(entries[0].state == KvState::LOADING, "entries[0].state == KvState::LOADING");
    if (!pool.cancel(retry)) throw std::logic_error("retry failed");

    check(!pool.retire(stale) && pool.retire(retry) && !pool.retire(retry), "DMA retirement");
    {
        constexpr Id pos = 4096;
        auto byte = std::span(snapshot).subspan(pos, 1);
        file.read(pos, byte);
        byte[0] ^= std::byte{1};
        file.write(pos, byte);
        refuses([&] { pool.demand_fetch(c.host_slots, 0); });
        check(entries[c.host_slots].state == KvState::COLD, "entries[c.host_slots].state == KvState::COLD");
        byte[0] ^= std::byte{1};
        file.write(pos, byte);
    }

    std::array<Id, blocks> order{};
    std::iota(order.begin(), order.end(), 0U);
    std::array<Id, 32> selected{};
    for (Id i = 0; i < selected.size(); ++i) selected[i] = i % blocks;
    auto gather = [&] {
        return strix::attn::KvResidentView::gather(selected, pool.entries(), misses, slots, mailbox, 7);
    };
    for (int pass = 0; pass < 24; ++pass) {
        std::shuffle(order.begin(), order.end(), rng);
        std::shuffle(selected.begin(), selected.end(), rng);
        const auto io = gather();
        check(mailbox.miss_count == blocks && mailbox.layer == 7, "mailbox.miss_count == blocks && mailbox.layer == 7");
        Id next = 0;
        for (auto id : io.misses) {
            check(id == next, "id == next");
            pool.demand_fetch(id, order[next++]);
            check(entries[id].state == KvState::RESIDENT_BACKED, "entries[id].state == KvState::RESIDENT_BACKED");
        }
        const auto ready = gather();
        check(ready.misses.empty() && mailbox.miss_count == 0, "ready.misses.empty() && mailbox.miss_count == 0");
        for (Id i = 0; i < selected.size(); ++i) {
            const auto expected = std::span(reference).subspan(selected[i] * width, width);
            check(std::ranges::equal(pool.resident(ready.slots[i]), expected), "std::ranges::equal(pool.resident(ready.slots[i]), expected)");
        }
        for (auto id : order) pool.evict(id);
    }
    check(checked.headers == 1, "header reread");
}
} // namespace

int main() {
    crc_vector();
    spill_policy();
    lifecycle();
    pressure(false);
    pressure(true);
    exercise(true, 8192);
    exercise(false, 4608);
    exercise(true, 4608);
    std::puts("KV virtual EXACT host tests passed");
}
