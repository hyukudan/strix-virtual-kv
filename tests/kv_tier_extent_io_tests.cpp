#include "strix/tier/extent_io.hpp"
#include "strix/tier/io_arbiter.hpp"
#include <algorithm>
#include <array>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
using namespace strix::tier;
void check(bool condition) {
    if (!condition) throw std::runtime_error("extent test failed");
}
template <class F> void rejects(F call) {
    try {
        call();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("expected rejection");
}
void geometry() {
    for (auto size : {4096U, 8192U}) {
        auto block = map_block(3, size);
        check(block.extent_id == 3 && block.extent_offset == 3 * size && !block.offset && block.length == size);
    }
    std::array<std::uint64_t, 8> ids{};
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i] = i + 8;
        auto block = map_block(ids[i], 4608);
        check(block.extent_id == 1 && block.extent_offset == 36864 && block.offset == i * 4608);
        auto single = plan_extents({&ids[i], 1}, 4608);
        check(single.reads.front().offset == 36864 + i * 4096 && single.physical_bytes == 8192);
    }
    auto packed = plan_extents(ids, 4608);
    const std::uint64_t boundary[]{7, 8};
    auto crossing = plan_extents(boundary, 4608);
    check(crossing.reads.size() == 1 && crossing.reads.front().offset == 28672 && crossing.physical_bytes == 16384);
    check(packed.reads.size() == 1 && packed.logical_bytes == 36864 && packed.physical_bytes == 36864);
    const std::uint64_t sparse[]{3, 0, 3, 1};
    auto tight = plan_extents(sparse, 4096, 1.3);
    check(tight.reads.size() == 2 && tight.physical_bytes == 12288 && tight.logical_bytes == 12288);
    auto loose = plan_extents(sparse, 4096, 1.4);
    check(loose.reads.size() == 1 && loose.reads.front().offset == 0 && loose.physical_bytes == 16384);
    const std::uint64_t gap[]{0, 3};
    check(plan_extents(gap, 4608, 1.24).reads.size() == 2);
    check(plan_extents(gap, 4608, 1.25).physical_bytes == 20480);
    const auto capped = plan_extents(boundary, 4608, 2, 36864, 4096);
    check(capped.reads.size() == 2 && capped.reads[0].offset == 32768 && capped.reads[1].offset == 40960);
    check(map_block(8, 4608, 4096).extent_offset == 40960);
    check(plan_extents(ids, 8192, 1, 16384).reads.size() == 4);
    rejects([&] { plan_extents(ids, 4608, 1, 8192); });
    rejects([&] { plan_extents(ids, 8192, 1, 8192, 1); });
    rejects([&] { map_block(0, 8192, UINT64_MAX - 4095); });
    rejects([] { map_block(UINT64_MAX, 4608); });
    rejects([] { map_block(0, 512); });
    rejects([&] { plan_extents(ids, 4608, 0.9); });
    static_assert(ExtentTopology::for_device(true).uma_zero_copy_stage &&
                  !ExtentTopology::for_device(true).enable_host_l2);
    static_assert(ExtentTopology::for_device(false).enable_host_l2 &&
                  !ExtentTopology::for_device(false).uma_zero_copy_stage);
}
void arbitration() {
    IoArbiter queue(2, 12288);
    queue.enqueue({3, IoStream::KV, IoPriority::P3, 4096});
    queue.enqueue({2, IoStream::TierStream, IoPriority::P2, 4096});
    queue.enqueue({1, IoStream::Engram, IoPriority::P1, 8192});
    queue.enqueue({0, IoStream::KV, IoPriority::P0, 8192});
    rejects([&] { queue.enqueue({0, IoStream::TierStream, IoPriority::P0, 1}); });
    check(queue.dispatch(true).value().id == 0);
    check(!queue.dispatch());
    check(queue.stats().credit_stalls == 1 && queue.stats().in_flight_bytes[0] == 8192);
    queue.complete(0);
    rejects([&] { queue.complete(0); });
    check(queue.dispatch().value().id == 1);
    check(!queue.dispatch()); // reserve a demand slot
    queue.complete(1);
    check(queue.dispatch().value().id == 2);
    check(!queue.dispatch(true));
    queue.complete(2);
    queue.enqueue({4, IoStream::Engram, IoPriority::P2, 4096});
    check(queue.dispatch(true).value().id == 3);
    check(!queue.dispatch());
    queue.complete(3);
    check(queue.dispatch().value().id == 4);
    rejects([&] { queue.enqueue({5, IoStream::KV, IoPriority::P0, 12289}); });
}
void fairness() {
    IoArbiter queue(2, 8192);
    queue.enqueue({1, IoStream::KV, IoPriority::P2, 8192, std::chrono::steady_clock::time_point::min()});
    queue.enqueue({2, IoStream::KV, IoPriority::P2, 8192});
    check(queue.cancel(2) && !queue.cancel(2));
    queue.enqueue({3, IoStream::KV, IoPriority::P3, 8192});
    queue.enqueue({4, IoStream::KV, IoPriority::P2, 4096});
    for (std::uint64_t i = 0; i < IoArbiter::aging_interval; ++i) {
        queue.enqueue({10 + i, IoStream::KV, IoPriority::P0, 4096});
        check(queue.dispatch().value().id == 10 + i);
        check(!queue.cancel(10 + i));
        if (i + 1 < IoArbiter::aging_interval) queue.complete(10 + i);
    }
    queue.enqueue({5, IoStream::KV, IoPriority::P0, 4096});
    check(queue.dispatch(true).value().id == 5);
    queue.complete(5);
    queue.complete(9 + IoArbiter::aging_interval);
    queue.enqueue({6, IoStream::KV, IoPriority::P0, 4096});
    for (auto id : {6U, 3U, 4U}) {
        check(queue.dispatch().value().id == id);
        queue.complete(id);
    }
    auto stats = queue.stats();
    check(!queue.dispatch() && stats.aged == 2 && stats.cancelled == 1 && stats.expired == 1);
    check(stats.issued_bytes == stats.completed_bytes && stats.peak_bytes == 8192);
    check(stats.completed_bytes[2] == 4096 && stats.completed_bytes[3] == 8192);
}

void demand() {
    IoArbiter queue(4, 16384);
    queue.enqueue({1, IoStream::KV, IoPriority::P2, 12288});
    queue.enqueue({2, IoStream::KV, IoPriority::P3, 4096});
    check(queue.dispatch().value().id == 1 && !queue.dispatch());
    queue.enqueue({3, IoStream::KV, IoPriority::P0, 8192});
    check(queue.promote(2, IoPriority::P0));
    rejects([&] { queue.enqueue({2, IoStream::KV, IoPriority::P0, 1}); });
    auto promoted = queue.dispatch().value();
    check(promoted.id == 2 && promoted.priority == IoPriority::P0 && !queue.promote(2));
    queue.complete(2);
    check(queue.stats().completed_bytes[3] == 4096 && !queue.dispatch());
    queue.complete(1);
    check(queue.dispatch().value().id == 3);
    queue.complete(3);
    for (unsigned i = 0; i < 10000; ++i)
        queue.enqueue({i, IoStream::KV, IoPriority::P3, 1});
    for (unsigned i = 10000; i > 0; --i)
        check(queue.cancel(i - 1));
}

void checksum() {
    std::mt19937 rng(123);
    std::vector<std::byte> bytes(36866);
    for (auto &b : bytes) b = static_cast<std::byte>(rng() & 255U);
    for (auto n : {0U, 7U, 8U, 767U, 768U, 769U, 1536U, 8192U, 36864U, 36865U}) {
        auto data = std::span(bytes).subspan(1, n);
        auto crc = UINT32_MAX;
        for (auto b : data) {
            crc ^= std::to_integer<unsigned>(b);
            for (int i = 0; i < 8; ++i)
                crc = (crc >> 1) ^ ((crc & 1U) ? 0x82f63b78U : 0U);
        }
        check(extent_crc32c(data) == ~crc);
    }
}

void retries() {
    for (bool direct : {false, true}) {
        std::size_t position = 0;
        detail::transfer_all(36864, direct, [&](std::size_t offset, std::size_t remaining) {
            check(position == offset && remaining == 36864 - position);
            const auto chunk = std::min<std::size_t>(remaining, direct ? 4096 : 997);
            position += chunk;
            return chunk;
        });
        check(position == 36864);
    }
    for (auto bad : {0U, 1U, 8192U})
        rejects([&] { detail::transfer_all(8192, true, [&](auto pos, auto) { return pos ? bad : 4096U; }); });
}

void batches(const std::filesystem::path &path, bool direct) {
    constexpr char digits[] = "123456789";
    check(extent_crc32c(std::as_bytes(std::span(digits, 9))) == 0xe3069283U);
    ExtentIo io(path, 36864, direct, false, 2);
    std::vector<std::byte> a(8192, std::byte{1}), b(36864, std::byte{2}), c(8192, std::byte{3});
    auto x = a, y = b, z = c;
    x.front() = y.back() = z.front() = std::byte{};
    const ExtentWrite writes[]{{0, a}, {8192, b}, {45056, c}};
    const ExtentRead reads[]{{0, x, extent_crc32c(a)}, {8192, y, extent_crc32c(b)}, {45056, z, extent_crc32c(c)}};
    io.write_batch(writes);
    io.read_batch(reads);
    check(x == a && y == b && z == c && io.stats().hits == 6 && io.stats().high_water == 2);
    b.back() ^= std::byte{1};
    check(io.wait(io.write(8192, b, 7)));
    rejects([&] { io.read_batch(reads); });
    check(io.stats().failed == 1 && !io.stats().active && y.back() != b.back());
    auto partial = io.read({49152, 8192}, 8); // last page followed by EOF
    io.cancel(8);
    rejects([&] { io.wait(partial); });
    check(io.stats().failed == 2 && !io.stats().active);
    rejects([&] { io.read({UINT64_MAX - 4095, 4096}, 9); });
    auto last = io.read({49152, 4096}, 10);
    check(io.wait(last));
    auto data = io.begin_copy(last);
    check(reinterpret_cast<std::uintptr_t>(data.data()) % extent_page == 0 && data.back() == c.back());
    io.finish_copy(last);
}
void completions(const std::filesystem::path &path) {
    rejects([&] { ExtentIo bad(path, 4096, false, false, 0); });
    rejects([&] { ExtentIo bad(path, 4096, false, false, 65); });
    ExtentIo io(path, 4096, false, false, 64);
    std::array<std::byte, 4096> page{};
    check(io.wait(io.write(0, page, 0)));
    check(!io.poll());
    rejects([&] { io.wait_any(); });
    const auto wrong = extent_crc32c(page) ^ 1U;
    for (unsigned i = 0; i < 64; ++i)
        io.read({0, 4096}, i, wrong);
    check(io.stats().high_water == 64);
    while (io.stats().active) {
        const auto ticket = io.wait_any();
        io.cancel(ticket.generation);
        check(!io.wait(ticket));
    }
    check(!io.poll() && !io.stats().failed && io.stats().cancelled == 64);
}

void roundtrip(const std::filesystem::path &path, bool direct) {
    ExtentIo io(path, 36864, direct, false, 2);
    check(io.stats().direct_requested == direct);
    check(io.stats().direct == direct && !io.stats().direct_fallback);
    std::vector<std::byte> bytes(36864);
    for (std::size_t i = 0; i < bytes.size(); ++i)
        bytes[i] = static_cast<std::byte>((i ^ (i >> 9)) & 255);
    for (auto n : {4096U, 8192U, 36864U}) {
        auto expected = std::span(bytes).first(n);
        check(io.wait(io.write(36864, expected, 1)));
        auto t = io.read({36864, n}, 2);
        check(io.wait(t) && io.state(t.slot) == SlabState::READY);
        auto data = io.begin_copy(t);
        check(std::ranges::equal(data, expected));
        io.cancel(2);
        check(io.state(t.slot) == SlabState::GPU_COPY_ACTIVE);
        io.finish_copy(t);
        check(io.state(t.slot) == SlabState::FREE);
    }
    const auto block = map_block(13, 4608);
    const std::uint64_t id = 13;
    const auto range = plan_extents({&id, 1}, 4608).reads.front();
    auto a = io.read(range, 3);
    auto b = io.read(range, 4);
    io.cancel(3);
    check(io.state(a.slot) == SlabState::IO_ACTIVE);
    rejects([&] { io.read(range, 5); });
    check(!io.wait(a));
    auto c = io.read(range, 3);
    rejects([&] { io.wait(a); });
    check(io.wait(b));
    auto slice = io.begin_copy(b).subspan(static_cast<std::size_t>(block.extent_offset + block.offset - range.offset),
                                          block.length);
    check(std::ranges::equal(slice, std::span(bytes).subspan(block.offset, block.length)));
    io.finish_copy(b);
    check(io.wait(c));
    io.cancel(3);
    check(io.state(c.slot) == SlabState::FREE);
    rejects([&] { io.begin_copy(c); });
    rejects([&] { io.read({1, 4096}, 6); });
    rejects([&] { io.read({0, 40960}, 6); });
    auto eof = io.read({73728, 4096}, 6);
    rejects([&] { io.wait(eof); });
    auto stats = io.stats();
    check(stats.hits == 10 && stats.misses == 1 && !stats.active && stats.high_water == 2);
    check(stats.failed == 1 && stats.cancelled == 5 && stats.written_bytes == 49152 && stats.read_bytes == 73728);
    check(io.state(eof.slot) == SlabState::FREE);
    std::cout << "direct=" << stats.direct << " fallback=" << stats.direct_fallback.value() << " uring=" << stats.uring
              << " uring_fallback=" << stats.uring_fallback.value() << '\n';
}
} // namespace
int main() try {
    geometry();
    arbitration();
    fairness();
    demand();
    checksum();
    retries();
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / ("extent-" + std::to_string(std::random_device{}()));
    if (!fs::create_directory(dir)) throw std::runtime_error("temporary directory collision");
    completions(dir / "pool");
    fs::remove(dir / "pool");
    for (bool direct : {false, true}) {
        batches(dir / "batch", direct);
        fs::remove(dir / "batch");
        roundtrip(dir / "records", direct);
        fs::remove(dir / "records");
    }
    fs::remove(dir);
    std::cout << "extent tests passed\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
