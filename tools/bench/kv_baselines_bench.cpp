#include "strix/attn/kv_resident_view.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <list>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using Id = std::uint32_t;
using Count = std::uint64_t;
using Query = std::array<Id, 4>;
constexpr Id layers = 4, slots = 1024, host = 4096, block = 65536, recent = 32;
enum Policy { exact, h2o, snap, pyramid, streaming, flex, shadow, policies };
constexpr std::array<std::string_view, policies> names{
    "strix-virtual-kv EXACT", "H2O", "SnapKV", "PyramidKV", "StreamingLLM", "FlexGen", "ShadowKV"};

struct Traffic {
    Count gpu = 0, disk = 0;
    Id reads = 0;
    void fetch(Id id, Id n) {
        gpu += block;
        if (id < n - std::min(n, host + slots)) {
            disk += block;
            ++reads;
        }
    }
};

// Fixed backing placement. Only the L1 mapping changes during replay.
class Cache {
    std::list<Id> order;
    std::vector<std::list<Id>::iterator> position;
    std::vector<strix::session::KvDirEntry> entries;
public:
    Cache(Id n, Id capacity) : position(n), entries(n) {
        for (Id i = 0; i < n; ++i) {
            entries[i].state = strix::session::KvState::COLD;
            if (i >= n - capacity) {
                position[i] = order.insert(order.end(), i);
                entries[i].state = strix::session::KvState::RESIDENT_BACKED;
                entries[i].slot = i % capacity;
            }
        }
    }
    bool touch(Id id) {
        auto& e = entries[id];
        const bool miss = e.state == strix::session::KvState::COLD;
        if (miss) {
            auto& old = entries[order.front()];
            e.slot = old.slot;
            old.slot = strix::session::kv_no_slot;
            old.state = strix::session::KvState::COLD;
            position[id] = order.begin();
            *position[id] = id;
            e.state = strix::session::KvState::RESIDENT_BACKED;
        }
        order.splice(order.end(), order, position[id]);
        return miss;
    }
    void page(const Query& q, Id layer, Id n, Traffic& traffic) {
        Query misses{}, physical{};
        strix::session::BailoutMailbox mailbox{};
        auto gather = [&] {
            return strix::attn::KvResidentView::gather(q, entries, misses, physical, mailbox, layer);
        };
        auto view = gather();
        for (Id id : q)
            if (entries[id].state != strix::session::KvState::COLD) touch(id);
        for (Id id : view.misses) {
            traffic.fetch(id, n);
            touch(id);
        }
        if (!gather().misses.empty()) throw std::logic_error("unserved EXACT winner");
        for (Id i = 0; i < q.size(); ++i)
            if (physical[i] >= slots || *position[q[i]] != q[i]) throw std::logic_error("bad mapping");
    }
};

using Mask = std::vector<bool>;
struct Selection {
    Mask heavy, pooled, tapered;
    std::vector<Id> landmark;
    Selection(Id n, Id layer, std::mt19937& rng)
        : heavy(n), pooled(n), tapered(n), landmark(n) {
        std::vector<Id> votes(n), observation(n);
        std::set<std::pair<Id, Id>> ranked;
        // Sparse prefill attention: 64 equal votes per causal row.
        for (Id i = 0; i < n; ++i) {
            landmark[i] = rng() & 4095U;
            heavy[i] = true;
            const std::array<Id, 4> ranges{i + 1, i + 1, std::min(i + 1, Id{256}), 4};
            for (Id vote = 0; vote < 64; ++vote) {
                Id j = static_cast<Id>(rng() % std::min(ranges[vote % 4], i + 1));
                if (i >= n - recent) ++observation[j];
                if (!heavy[j]) continue;
                if (ranked.erase({votes[j], j})) ranked.emplace(votes[j] + 1, j);
                ++votes[j];
            }
            if (i >= slots / 2 + 4) {
                Id j = i - slots / 2;
                ranked.emplace(votes[j], j);
            }
            if (i >= slots) {
                heavy[ranked.begin()->second] = false;
                ranked.erase(ranked.begin());
            }
        }
        std::vector<Id> ids(n - recent), score(n);
        std::iota(ids.begin(), ids.end(), 0U);
        for (Id i : ids)
            for (Id j = i > 2 ? i - 2 : 0; j <= std::min(n - recent - 1, i + 2); ++j)
                score[i] = std::max(score[i], observation[j]);
        std::sort(ids.begin(), ids.end(), [&](Id a, Id b) {
            return score[a] == score[b] ? a > b : score[a] > score[b];
        });
        auto select = [&](Mask& mask, Id quota) {
            std::fill(mask.end() - recent, mask.end(), true);
            for (Id i = 0; i < quota - recent; ++i) mask[ids[i]] = true;
        };
        select(pooled, slots);
        select(tapered, 1792 - 512 * layer);
    }

    // Rank-twelve sign coordinates shared by a block's keys. Dot product
    // equals 12 - 2 * Hamming distance. Newer blocks win ties.
    Mask retrieve(const Query& q, Cache& values, Traffic& traffic) const {
        Id n = static_cast<Id>(landmark.size());
        Mask selected(n);
        for (Id target : q) {
            std::array<std::vector<Id>, 13> bins;
            for (Id i = n; i-- > 0;) {
                auto& bin = bins[std::popcount(landmark[i] ^ landmark[target])];
                if (bin.size() < 8) bin.push_back(i);
                if (bins[0].size() == 8) break;
            }
            Id count = 0;
            for (const auto& bin : bins) {
                for (Id id : bin) {
                    if (!selected[id] && values.touch(id)) traffic.gpu += block / 2;
                    selected[id] = true;
                    if (++count == 8) break;
                }
                if (count == 8) break;
            }
        }
        return selected;
    }
};

struct Result {
    Count hits = 0, delayed = 0, gpu = 0, disk = 0;
    std::vector<Count> ns;
    void record(Traffic t) {
        gpu += t.gpu;
        disk += t.disk;
        ns.push_back(5000 + t.gpu / 24 + t.disk / 4 + 50000ULL * t.reads);
    }
};
using Results = std::array<Result, policies>;
Results simulate(Id n, Id steps, Id seed) {
    std::mt19937 rng(seed ^ n);
    std::vector<Query> trace;
    for (Id i = 0; i < steps; ++i) {
        auto pick = [&](Id range) { return static_cast<Id>(rng() % range); };
        trace.push_back({pick(n / 2), pick(n), pick(256), i < 32 ? pick(n / 2) : trace[i - 32][0]});
    }
    Results results;
    std::vector<std::array<Traffic, policies>> traffic(steps);
    Id total = 0;
    for (Id l = 0; l < layers; ++l) {
        Selection s(n, l, rng);
        total += static_cast<Id>(std::count(s.tapered.begin(), s.tapered.end(), true));
        // Reserve rank factors, one landmark per block, basis and scratch.
        const Id overhead = n * (64 * 12 * 2 + 512) + 12 * 512 + 32 * block;
        if (overhead >= slots * block) throw std::logic_error("shadow capacity");
        Cache pages(n, slots), values(n, (slots * block - overhead) / (block / 2));
        for (Id i = 0; i < steps; ++i) {
            auto& t = traffic[i];
            const auto& q = trace[i];
            pages.page(q, l, n, t[exact]);
            const auto selected = s.retrieve(q, values, t[shadow]);
            // Dense scan of the nonresident prefix, contiguous disk run.
            auto& dense = t[flex];
            constexpr Id pinned = slots - 1; // One streaming slot.
            dense.gpu += Count(n - pinned) * block;
            dense.disk += Count(n - std::min(n, pinned + host)) * block;
            dense.reads += dense.disk != 0;
            for (Id j = 0; j < q.size(); ++j) {
                Id id = q[j];
                std::array<bool, policies> served{true, s.heavy[id], s.pooled[id], s.tapered[id],
                    id < 4 || id >= n - slots + 4, true, selected[id]};
                for (Id p = 0; p < policies; ++p) {
                    results[p].hits += served[p];
                    if (i >= 32 && j == 3) results[p].delayed += served[p];
                }
            }
        }
    }
    if (total != slots * layers) throw std::logic_error("pyramid capacity");
    for (const auto& step : traffic)
        for (Id p = 0; p < policies; ++p) results[p].record(step[p]);
    for (auto& r : results) std::sort(r.ns.begin(), r.ns.end());
    if (results[exact].hits != Count(steps) * layers * 4 || results[flex].hits != results[exact].hits)
        throw std::logic_error("lost reference");
    return results;
}

void report(Id seed, Id steps, bool json) {
    auto& out = std::cout;
    out << std::fixed << std::setprecision(2);
    if (json)
        out << "{\"seed\":" << seed << ",\"steps\":" << steps << ",\"rows\":[\n";
    else
        out << "Algorithmic trace simulation, seed " << seed << ", " << steps << " steps.\n\n"
            "| Context | Policy | Recall % | Delayed % | L1 MiB | H2D B/step | Disk B/step | P50 us | P99 us |\n"
            "|---:|:---|---:|---:|---:|---:|---:|---:|---:|\n";
    bool first = true;
    for (Id n = 2048; n <= 16384; n *= 2) {
        auto results = simulate(n, steps, seed);
        for (Id p = 0; p < policies; ++p) {
            auto& r = results[p];
            auto pct = [&](Id q) { return double(r.ns[(Count(q) * steps - 1) / 100]) / 1000; };
            const auto recall = double(r.hits) * 100 / (4 * layers * steps);
            const auto delayed = steps <= 32 ? 0 : double(r.delayed) * 100 / (layers * (steps - 32));
            const auto gpu = double(r.gpu) / steps, disk = double(r.disk) / steps;
            constexpr Id mib = slots * layers * block / 1048576;
            if (json) {
                if (!first) out << ",\n";
                first = false;
                out << "{\"tokens\":" << n * 64 << ",\"policy\":\"" << names[p]
                    << "\",\"recall_pct\":" << recall << ",\"delayed_pct\":";
                if (steps > 32) out << delayed; else out << "null";
                out << ",\"l1_mib\":" << mib << ",\"h2d_bytes_per_step\":" << gpu
                    << ",\"disk_bytes_per_step\":" << disk << ",\"p50_us\":" << pct(50)
                    << ",\"p99_us\":" << pct(99) << "}";
            } else {
                out << "| ";
                if (n == 16384) out << "1M"; else out << n / 16 << "K";
                out << " | " << names[p] << " | " << recall << " | ";
                if (steps > 32) out << delayed; else out << "n/a";
                out << " | " << mib << " | " << gpu << " | " << disk << " | "
                    << pct(50) << " | " << pct(99) << " |\n";
            }
        }
    }
    if (json) out << "\n]}\n";
}
} // namespace

int main(int argc, char** argv) {
    Id seed = 42, steps = 256;
    bool json = true;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--json" || arg == "--markdown") {
            json = arg == "--json";
            continue;
        }
        if ((arg == "--steps" || arg == "--seed") && ++i < argc) {
            std::string_view value(argv[i]);
            auto end = value.data() + value.size();
            auto [ptr, ec] = std::from_chars(value.data(), end, arg == "--seed" ? seed : steps);
            if (ec == std::errc{} && ptr == end && steps && steps <= 1000000) continue;
        }
        std::cerr << "usage: kv_baselines_bench [--seed uint32] [--steps 1..1000000] [--json|--markdown]\n";
        return 2;
    }
    report(seed, steps, json);
}
