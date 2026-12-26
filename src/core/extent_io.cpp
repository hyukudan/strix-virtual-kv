#include "strix/tier/extent_io.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <semaphore>
#include <thread>
#include <limits>
#include <stdexcept>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#ifdef STRIX_HAVE_LIBURING
#include <liburing.h>
#endif
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <nmmintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#define STRIX_CRC_TARGET
#else
#define STRIX_CRC_TARGET __attribute__((target("sse4.2")))
#endif
#elif defined(__aarch64__) && defined(__linux__)
#include <arm_acle.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#ifdef __clang__
#define STRIX_CRC_TARGET __attribute__((target("crc")))
#else
#define STRIX_CRC_TARGET __attribute__((target("+crc")))
#endif
#endif

namespace strix::tier {
namespace {
std::size_t blocks_per_extent(std::size_t bytes) {
    if (bytes == 4608) return 8;
    if (bytes == extent_page || bytes == 8192) return 1;
    throw std::invalid_argument("unsupported extent record size");
}
} // namespace
ExtentSlice map_block(std::uint64_t id, std::size_t record_bytes, std::uint64_t base_offset) {
    const auto count = blocks_per_extent(record_bytes);
    const auto size = count * record_bytes;
    const auto extent = id / count;
    if (base_offset % extent_page) throw std::invalid_argument("unaligned extent base");
    if (base_offset > INT64_MAX || extent >= (INT64_MAX - base_offset) / size)
        throw std::overflow_error("extent beyond file offset limit");
    return {extent, base_offset + extent * size, static_cast<std::size_t>(id % count) * record_bytes, record_bytes};
}

ExtentPlan plan_extents(std::span<const std::uint64_t> ids, std::size_t record_bytes, double max_read_amplification,
                        std::uint64_t max_extent_bytes, std::uint64_t base_offset) {
    const auto unit = blocks_per_extent(record_bytes) * record_bytes;
    if (max_extent_bytes % unit || base_offset % extent_page || base_offset > INT64_MAX)
        throw std::invalid_argument("invalid extent cap or base");
    if (!std::isfinite(max_read_amplification) || max_read_amplification < 1)
        throw std::invalid_argument("invalid read amplification");
    std::vector<std::uint64_t> sorted(ids.begin(), ids.end());
    std::ranges::sort(sorted);
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    ExtentPlan plan;
    std::uint64_t unmerged = 0;
    for (auto id : sorted) {
        const auto block = map_block(id, record_bytes, base_offset);
        const auto start = block.extent_offset + block.offset;
        const auto first = start / extent_page * extent_page;
        const auto end = (start + record_bytes + extent_page - 1) / extent_page * extent_page;
        plan.logical_bytes += record_bytes;
        if (!plan.reads.empty()) {
            auto &prev = plan.reads.back();
            const auto length = end - prev.offset;
            const auto extra = end - std::max(first, prev.offset + prev.length);
            const bool fits = !max_extent_bytes ||
                length <= max_extent_bytes - (prev.offset - base_offset) % max_extent_bytes;
            if (fits && (first <= prev.offset + prev.length ||
                         static_cast<double>(length) <= max_read_amplification * static_cast<double>(unmerged + extra))) {
                unmerged += extra;
                prev.length = length;
                continue;
            }
        }
        plan.reads.push_back({first, end - first});
        unmerged = end - first;
    }
    for (auto range : plan.reads)
        plan.physical_bytes += range.length;
    return plan;
}

namespace {
std::error_code os_error() {
#ifdef _WIN32
    return {static_cast<int>(GetLastError()), std::system_category()};
#else
    return {errno, std::generic_category()};
#endif
}


struct Slab {
    std::byte *data = nullptr;
    std::size_t capacity = 0, length = 0;
    SlabState state = SlabState::FREE;
    ExtentTicket ticket{};
    bool cancelled = false, writing = false, locked = false;
    std::uint64_t offset = 0;
    std::optional<std::uint32_t> expected_crc;
    std::exception_ptr error;
    std::binary_semaphore start{0}, finished{0};
    std::thread worker;
    bool stop = false;
#ifdef _WIN32
    HANDLE event = nullptr;
#endif
#ifdef STRIX_HAVE_LIBURING
    io_uring ring{};
    bool initialized = false, broken = false;
#endif

    void allocate(std::size_t bytes, ExtentStats &receipt) {
#ifdef _WIN32
        void *mem = VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!mem) throw std::system_error(os_error(), "extent slab alloc");
        data = static_cast<std::byte *>(mem);
        event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!event) throw std::system_error(os_error(), "extent event");
        if (VirtualLock(data, bytes)) {
            locked = true;
        } else if (!receipt.pin_fallback) {
            receipt.pin_fallback = os_error();
        }
#else
        void *mem = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) throw std::system_error(os_error(), "extent slab alloc");
        data = static_cast<std::byte *>(mem);
        if (mlock(data, bytes) == 0) {
            locked = true;
        } else if (!receipt.pin_fallback) {
            receipt.pin_fallback = os_error();
        }
#endif
        capacity = bytes;
    }
    ~Slab() {
        if (worker.joinable()) {
            // A submitted job may still be consuming the start signal.
            if (state == SlabState::IO_ACTIVE) finished.acquire();
            stop = true;
            start.release();
            worker.join();
        }
#ifdef _WIN32
        if (event) CloseHandle(event);
#endif
#ifdef STRIX_HAVE_LIBURING
        if (initialized) io_uring_queue_exit(&ring);
#endif
        if (data) {
#ifdef _WIN32
            if (locked) VirtualUnlock(data, capacity);
            VirtualFree(data, 0, MEM_RELEASE);
#else
            if (locked) munlock(data, capacity);
            munmap(data, capacity);
#endif
        }
    }
};

struct File {
    bool direct_mode = false;
#ifdef _WIN32
    HANDLE handle = INVALID_HANDLE_VALUE;
    ~File() {
        if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle);
    }
    bool open(const std::filesystem::path &path, bool direct, bool read_only) {
        direct_mode = direct;
        handle = CreateFileW(path.c_str(), GENERIC_READ | (read_only ? 0U : GENERIC_WRITE), FILE_SHARE_READ, nullptr,
                             read_only ? OPEN_EXISTING : OPEN_ALWAYS,
                             FILE_FLAG_OVERLAPPED | (direct ? FILE_FLAG_NO_BUFFERING : 0U), nullptr);
        return handle != INVALID_HANDLE_VALUE;
    }
    void transfer(Slab &slab, std::uint64_t offset) const {
        detail::transfer_all(slab.length, direct_mode, [&](std::size_t total, std::size_t remaining) {
            OVERLAPPED op{};
            op.Offset = static_cast<DWORD>(offset + total);
            op.OffsetHigh = static_cast<DWORD>((offset + total) >> 32);
            op.hEvent = slab.event;
            const auto bytes = static_cast<DWORD>(remaining);
            DWORD done = 0;
            const BOOL ok = slab.writing ? WriteFile(handle, slab.data + total, bytes, nullptr, &op)
                                         : ReadFile(handle, slab.data + total, bytes, nullptr, &op);
            if ((!ok && GetLastError() != ERROR_IO_PENDING) || !GetOverlappedResult(handle, &op, &done, TRUE))
                throw std::system_error(os_error(), "extent transfer");
            return done;
        });
    }
#else
    int fd = -1;
    ~File() {
        if (fd >= 0) close(fd);
    }
    bool open(const std::filesystem::path &path, bool direct, bool read_only) {
        int flags = read_only ? O_RDONLY : O_RDWR | O_CREAT;
#ifdef O_DIRECT
        if (direct) flags |= O_DIRECT;
#elif !defined(F_NOCACHE)
        if (direct) {
            errno = ENOTSUP;
            return false;
        }
#endif
        fd = ::open(path.c_str(), flags | O_CLOEXEC, 0600);
#if defined(F_NOCACHE) && !defined(O_DIRECT)
        if (fd >= 0 && direct && fcntl(fd, F_NOCACHE, 1) == -1) return false;
#endif
        if (fd >= 0) direct_mode = direct;
        return fd >= 0;
    }
    void transfer(Slab &slab, std::uint64_t offset) const {
        if (offset > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()) ||
            slab.length > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()) - offset)
            throw std::overflow_error("extent offset");
        detail::transfer_all(slab.length, direct_mode, [&](std::size_t total, std::size_t remaining) {
            const std::uint64_t cur_offset = offset + total;
            std::byte *cur_ptr = slab.data + total;
            ssize_t done = 0;
#ifdef STRIX_HAVE_LIBURING
            if (slab.broken) throw std::runtime_error("extent queue unavailable after failure");
            if (slab.initialized) {
                auto &ring = slab.ring;
                auto *entry = io_uring_get_sqe(&ring);
                if (!entry) throw std::runtime_error("extent queue full");
                const auto size = static_cast<unsigned>(remaining);
                if (slab.writing)
                    io_uring_prep_write(entry, fd, cur_ptr, size, cur_offset);
                else
                    io_uring_prep_read(entry, fd, cur_ptr, size, cur_offset);
                int result = io_uring_submit(&ring);
                io_uring_cqe *completion = nullptr;
                if (result == 1) {
                    do {
                        result = io_uring_wait_cqe(&ring, &completion);
                    } while (result == -EINTR);
                }
                if (!completion) {
                    io_uring_queue_exit(&ring);
                    slab.initialized = false;
                    slab.broken = true;
                    throw std::system_error(result < 0 ? -result : EIO, std::generic_category(), "extent queue");
                }
                done = completion->res;
                io_uring_cqe_seen(&ring, completion);
                if (done < 0)
                    throw std::system_error(static_cast<int>(-done), std::generic_category(), "extent completion");
            } else
#endif
            {
                const auto pos = static_cast<off_t>(cur_offset);
                do {
                    done = slab.writing ? pwrite(fd, cur_ptr, remaining, pos) : pread(fd, cur_ptr, remaining, pos);
                } while (done < 0 && errno == EINTR);
                if (done < 0) throw std::system_error(os_error(), "extent transfer");
            }
            return static_cast<std::size_t>(done);
        });
    }
#endif
};
} // namespace

namespace {
constexpr auto crc_table = [] {
    std::array<std::uint32_t, 256> entries{};
    for (std::uint32_t i = 0; i < entries.size(); ++i) {
        auto value = i;
        for (int bit = 0; bit < 8; ++bit)
            value = (value >> 1) ^ ((value & 1U) ? 0x82f63b78U : 0U);
        entries[i] = value;
    }
    return entries;
}();

#ifdef STRIX_CRC_TARGET
bool has_crc() noexcept {
#if defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 1);
    return (regs[2] & (1 << 20)) != 0;
#elif defined(__x86_64__)
    return __builtin_cpu_supports("sse4.2");
#else
    return (getauxval(AT_HWCAP) & HWCAP_CRC32) && std::endian::native == std::endian::little;
#endif
}

constexpr std::size_t lane = 256;
// Appending a lane of zeros is linear over GF(2). Expand the 32 basis
// vectors into four byte lookups to concatenate independent raw CRCs.
constexpr auto shifts = [] {
    std::array<std::array<std::uint32_t, 256>, 4> result{};
    for (unsigned bit = 0; bit < 32; ++bit) {
        auto x = 1U << bit;
        for (std::size_t n = 0; n < lane; ++n)
            x = crc_table[x & 255U] ^ (x >> 8);
        const auto mask = 1U << (bit % 8);
        for (unsigned i = 0; i < mask; ++i)
            result[bit / 8][mask + i] = result[bit / 8][i] ^ x;
    }
    return result;
}();

std::uint32_t shift_lane(std::uint32_t x) noexcept {
    return shifts[0][x & 255U] ^ shifts[1][(x >> 8) & 255U] ^
           shifts[2][(x >> 16) & 255U] ^ shifts[3][x >> 24];
}

STRIX_CRC_TARGET inline std::uint32_t crc_word(std::uint32_t crc, const std::byte *ptr) noexcept {
    std::uint64_t word;
    std::memcpy(&word, ptr, sizeof(word));
#if defined(__aarch64__)
    return __crc32cd(crc, word);
#else
    return static_cast<std::uint32_t>(_mm_crc32_u64(crc, word));
#endif
}

STRIX_CRC_TARGET std::uint32_t fast_crc(std::span<const std::byte> data) noexcept {
    auto a = UINT32_MAX;
    while (data.size() >= 3 * lane) {
        std::uint32_t b = 0, c = 0;
        for (std::size_t i = 0; i < lane; i += 8) {
            a = crc_word(a, data.data() + i);
            b = crc_word(b, data.data() + lane + i);
            c = crc_word(c, data.data() + 2 * lane + i);
        }
        a = shift_lane(shift_lane(a) ^ b) ^ c;
        data = data.subspan(3 * lane);
    }
    while (data.size() >= 8) {
        a = crc_word(a, data.data());
        data = data.subspan(8);
    }
    for (auto byte : data)
        a = crc_table[(a ^ std::to_integer<unsigned>(byte)) & 255U] ^ (a >> 8);
    return ~a;
}
#endif
} // namespace

std::uint32_t extent_crc32c(std::span<const std::byte> data) noexcept {
#ifdef STRIX_CRC_TARGET
    static const bool accelerated = has_crc();
    if (accelerated) return fast_crc(data);
#endif
    auto crc = UINT32_MAX;
    for (auto byte : data)
        crc = crc_table[(crc ^ std::to_integer<unsigned>(byte)) & 255U] ^ (crc >> 8);
    return ~crc;
}

struct ExtentIo::Impl {
    File file;
    ExtentStats receipt;
    std::uint64_t serial = 0;
    bool read_only = false;
    std::atomic<std::uint64_t> completed{0};
    std::vector<Slab> slabs;

    explicit Impl(std::size_t count) : slabs(count) {}

    Slab &require(ExtentTicket ticket, SlabState expected) {
        auto &slab = slabs.at(ticket.slot);
        if (slab.ticket != ticket || slab.state != expected) throw std::logic_error("invalid extent ticket or state");
        return slab;
    }
    ExtentTicket submit(ExtentRange range, std::uint32_t generation, const std::byte *input,
                        std::optional<std::uint32_t> crc = {}) {
        if (!range.length || range.length > slabs.front().capacity || range.length % extent_page ||
            range.offset % extent_page || range.offset > INT64_MAX - range.length)
            throw std::invalid_argument("invalid extent range or slab capacity");
        for (std::size_t i = 0; i < slabs.size(); ++i) {
            auto &slab = slabs[i];
            if (slab.state != SlabState::FREE) continue;
            slab.ticket = {i, generation, ++serial};
            slab.length = static_cast<std::size_t>(range.length);
            slab.writing = input != nullptr;
            slab.cancelled = false;
            if (input) std::memcpy(slab.data, input, slab.length);
            slab.offset = range.offset;
            slab.expected_crc = crc;
            ++receipt.hits;
            receipt.high_water = std::max(receipt.high_water, ++receipt.active);
            slab.state = SlabState::IO_ACTIVE;
            slab.start.release();
            return slab.ticket;
        }
        ++receipt.misses;
        throw std::runtime_error("no free extent slab");
    }
};

ExtentIo::ExtentIo(const std::filesystem::path &path, std::size_t slab_bytes, bool direct, bool read_only,
                   std::size_t count) {
    if (!count || count > max_slabs) throw std::invalid_argument("invalid extent slab count");
    impl_ = std::make_unique<Impl>(count);
    if (!slab_bytes || slab_bytes % extent_page || slab_bytes > INT32_MAX)
        throw std::invalid_argument("invalid extent slab size");
    auto &stats = impl_->receipt;
    impl_->read_only = read_only;
    for (auto &slab : impl_->slabs)
        slab.allocate(slab_bytes, stats);
    stats.pinned = !stats.pin_fallback;
    stats.direct_requested = direct;
    if (!impl_->file.open(path, direct, read_only))
        throw std::system_error(os_error(), direct ? "open direct extent file" : "open extent file");
    stats.direct = direct;
#ifdef STRIX_HAVE_LIBURING
    for (auto &slab : impl_->slabs) {
        const int rc = io_uring_queue_init(1, &slab.ring, 0);
        if (rc < 0) {
            stats.uring_fallback = {-rc, std::generic_category()};
            for (auto &prior : impl_->slabs) {
                if (prior.initialized) io_uring_queue_exit(&prior.ring);
                prior.initialized = false;
            }
            break;
        }
        slab.initialized = true;
    }
    stats.uring = !stats.uring_fallback;
#elif defined(__linux__)
    stats.uring_fallback = std::make_error_code(std::errc::not_supported);
#endif
    for (auto &slab : impl_->slabs) {
        slab.worker = std::thread([&slab, &file = impl_->file, &completed = impl_->completed] {
            for (;;) {
                slab.start.acquire();
                if (slab.stop) return;
                try {
                    file.transfer(slab, slab.offset);
                } catch (...) {
                    slab.error = std::current_exception();
                }
                completed.fetch_or(std::uint64_t{1} << slab.ticket.slot);
                completed.notify_one();
                slab.finished.release();
            }
        });
    }
}
ExtentIo::~ExtentIo() = default;
ExtentTicket ExtentIo::read(ExtentRange range, std::uint32_t generation, std::optional<std::uint32_t> crc) {
    return impl_->submit(range, generation, nullptr, crc);
}
ExtentTicket ExtentIo::write(std::uint64_t offset, std::span<const std::byte> data, std::uint32_t generation) {
    if (impl_->read_only) throw std::logic_error("read-only extent file");
    return impl_->submit({offset, data.size()}, generation, data.data());
}
namespace {
template <class Submit, class Consume>
void run_batch(ExtentIo &io, std::size_t count, Submit submit, Consume consume) {
    if (io.stats().active) throw std::logic_error("extent batch requires idle pool");
    std::array<std::size_t, ExtentIo::max_slabs> indices{};
    std::size_t issued = 0, drained = 0;
    std::exception_ptr failure;
    while (drained < issued || (!failure && issued < count)) {
        try {
            if (!failure && issued < count && issued - drained < io.slab_count()) {
                indices[submit(issued).slot] = issued;
                ++issued;
            } else {
                const auto ticket = io.wait_any();
                ++drained;
                const auto index = indices[ticket.slot];
                io.wait(ticket);
                consume(index, ticket);
            }
        } catch (...) {
            if (!failure) failure = std::current_exception();
        }
    }
    if (failure) std::rethrow_exception(failure);
}
} // namespace

void ExtentIo::read_batch(std::span<const ExtentRead> jobs) {
    run_batch(*this, jobs.size(), [&](std::size_t i) {
        return read({jobs[i].offset, jobs[i].output.size()}, 0, jobs[i].expected_crc);
    }, [&](std::size_t i, ExtentTicket ticket) {
        auto data = begin_copy(ticket);
        std::memcpy(jobs[i].output.data(), data.data(), data.size());
        finish_copy(ticket);
    });
}
void ExtentIo::write_batch(std::span<const ExtentWrite> jobs) {
    run_batch(*this, jobs.size(), [&](std::size_t i) {
        return write(jobs[i].offset, jobs[i].input, 0);
    }, [](std::size_t, ExtentTicket) {});
}
void ExtentIo::cancel(std::uint32_t generation) {
    for (auto &slab : impl_->slabs) {
        if (slab.state == SlabState::FREE || slab.ticket.generation != generation || slab.cancelled) continue;
        slab.cancelled = true;
        ++impl_->receipt.cancelled;
        if (slab.state == SlabState::READY) {
            slab.state = SlabState::FREE;
            --impl_->receipt.active;
        }
    }
}
std::size_t ExtentIo::slab_count() const { return impl_->slabs.size(); }

std::optional<ExtentTicket> ExtentIo::poll() const {
    const auto mask = impl_->completed.load();
    if (!mask) return {};
    return impl_->slabs[static_cast<std::size_t>(std::countr_zero(mask))].ticket;
}

ExtentTicket ExtentIo::wait_any() const {
    if (std::ranges::none_of(impl_->slabs, [](const Slab &s) { return s.state == SlabState::IO_ACTIVE; }))
        throw std::logic_error("no outstanding extent I/O");
    impl_->completed.wait(0);
    return poll().value();
}

bool ExtentIo::wait(ExtentTicket ticket) {
    auto &slab = impl_->require(ticket, SlabState::IO_ACTIVE);
    auto &stats = impl_->receipt;
    slab.finished.acquire();
    impl_->completed.fetch_and(~(std::uint64_t{1} << ticket.slot));
    // Check at reap time so even cancellation after transfer skips verification.
    const bool mismatch = !slab.error && !slab.cancelled && slab.expected_crc &&
                          extent_crc32c({slab.data, slab.length}) != *slab.expected_crc;
    if (slab.error || mismatch) {
        ++stats.failed;
        --stats.active;
        slab.state = SlabState::FREE;
        if (mismatch) throw std::runtime_error("extent CRC-32C mismatch");
        auto error = std::move(slab.error);
        slab.error = nullptr;
        std::rethrow_exception(error);
    }
    (slab.writing ? stats.written_bytes : stats.read_bytes) += slab.length;
    slab.state = slab.cancelled || slab.writing ? SlabState::FREE : SlabState::READY;
    if (slab.state == SlabState::FREE) --stats.active;
    return !slab.cancelled;
}
std::span<const std::byte> ExtentIo::begin_copy(ExtentTicket ticket) {
    auto &slab = impl_->require(ticket, SlabState::READY);
    slab.state = SlabState::GPU_COPY_ACTIVE;
    return {slab.data, slab.length};
}
void ExtentIo::finish_copy(ExtentTicket ticket) {
    impl_->require(ticket, SlabState::GPU_COPY_ACTIVE).state = SlabState::FREE;
    --impl_->receipt.active;
}
SlabState ExtentIo::state(std::size_t slot) const { return impl_->slabs.at(slot).state; }
ExtentStats ExtentIo::stats() const { return impl_->receipt; }
} // namespace strix::tier
