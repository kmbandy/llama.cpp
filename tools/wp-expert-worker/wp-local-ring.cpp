// wp-local-ring.cpp - static ring plan (build_plan) and the host-side pager (RingPager). See wp-local-ring.h.
//
// Pager protocol (request = generation g of layer L, ring slot s = L % R, K consumers):
//   1. wait (host, polling the pinned consumed[s] counter) until consumed[s] >= need[s], where need[s] is the sum of
//      the consumer counts of all earlier requests on slot s (their SIGNALs have run on the GPU);
//   2. borrow each streamed page from the pool's host tier and hipMemcpyAsync it into the ring slot, on the copy
//      stream; hipEventRecord after the group;
//   3. hipStreamWriteValue64(copy stream, flag[L], g): the device GATE of generation g spins on flag[L] >= g;
//   4. need[s] += K. The borrows are released when the group's event has completed (reap).
// The device side never waits on the host. The host waits on consumed counters the GPU writes, and on the
// copy events only when it reaps.

#include "wp-local-ring.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#if defined(GGML_USE_HIP)
#include <hip/hip_runtime.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace wp_local_ring {

using wp_expert_pool::OwnedPage;

Plan build_plan(const std::vector<std::vector<OwnedPage>> & pages, int n_expert, int ring_slots,
                uint64_t ring_slot_pages, uint64_t ring_region_offset, uint64_t slot_stride) {
    if (ring_slots <= 0 || n_expert <= 0 || ring_slot_pages == 0) {
        throw std::invalid_argument("wp_local_ring: ring_slots, ring_slot_pages and n_expert must be positive");
    }
    Plan p;
    p.n_layer = (int) pages.size();
    p.n_expert = n_expert;
    p.ring_slots = ring_slots;
    p.ring_slot_pages = ring_slot_pages;
    p.ring_region_offset = ring_region_offset;
    p.slot_stride = slot_stride;

    size_t n_layers_with_pages = 0;
    for (const auto & layer : pages) {
        if (layer.empty()) {
            continue;
        }
        ++n_layers_with_pages;
        for (const OwnedPage & pg : layer) {
            if (pg.device_size != pg.size) {
                throw std::runtime_error("wp_local_ring: page device image differs from its file bytes "
                                         "(ring needs raw moe_v1 pages)");
            }
            if (p.page_bytes == 0) {
                p.page_bytes = pg.size;
            } else if (pg.size != p.page_bytes) {
                throw std::runtime_error("wp_local_ring: expert pages differ in size");
            }
            if (pg.expert < 0 || pg.expert >= n_expert) {
                throw std::out_of_range("wp_local_ring: expert id out of range");
            }
        }
    }
    if (n_layers_with_pages == 0 || p.page_bytes == 0) {
        throw std::runtime_error("wp_local_ring: no owned pages to ring");
    }
    if (slot_stride < p.page_bytes) {
        throw std::runtime_error("wp_local_ring: arena slot stride is smaller than the expert page");
    }

    p.hot_list.assign(pages.size(), {});
    p.stream_list.assign(pages.size(), {});
    for (size_t l = 0; l < pages.size(); ++l) {
        for (const OwnedPage & pg : pages[l]) {
            if (pg.resident_offset >= 0) {
                p.hot_list[l].push_back(pg.expert);
            } else {
                p.stream_list[l].push_back(pg.expert);
            }
        }
        std::sort(p.hot_list[l].begin(), p.hot_list[l].end());
        std::sort(p.stream_list[l].begin(), p.stream_list[l].end());
        if (p.stream_list[l].size() > ring_slot_pages) {
            throw std::runtime_error("wp_local_ring: layer " + std::to_string(l) + " streams " +
                                     std::to_string(p.stream_list[l].size()) + " pages, ring slot holds " +
                                     std::to_string(ring_slot_pages));
        }
    }

    // Static offsets. Pinned pages: their arena offset. Streamed pages: ring slot of the layer.
    p.offsets.assign(pages.size() * 3 * (size_t) n_expert, 0);
    for (size_t l = 0; l < pages.size(); ++l) {
        for (const OwnedPage & pg : pages[l]) {
            uint64_t base = 0;
            if (pg.resident_offset >= 0) {
                base = (uint64_t) pg.resident_offset;
            } else {
                const auto & st = p.stream_list[l];
                const auto sp = std::lower_bound(st.begin(), st.end(), pg.expert);
                base = p.ring_base((int) l) + (uint64_t) (sp - st.begin()) * p.slot_stride;
            }
            for (int r = 0; r < 3; ++r) {
                if (pg.role_off[r] >= p.page_bytes) {
                    throw std::runtime_error("wp_local_ring: role offset outside the page");
                }
                p.offsets[p.offset_index((int) l, r, pg.expert)] = (int64_t) (base + pg.role_off[r]);
            }
        }
    }
    // Pinned pages must not overlap the ring region (it is carved from the free slots).
    const uint64_t ring_end = ring_region_offset + (uint64_t) ring_slots * ring_slot_pages * p.slot_stride;
    for (size_t l = 0; l < pages.size(); ++l) {
        for (const OwnedPage & pg : pages[l]) {
            if (pg.resident_offset >= 0 && (uint64_t) pg.resident_offset < ring_end &&
                    (uint64_t) pg.resident_offset + p.page_bytes > ring_region_offset) {
                throw std::runtime_error("wp_local_ring: pinned page overlaps the ring region");
            }
        }
    }
    return p;
}

#if defined(GGML_USE_HIP)

namespace {

void hip_check(hipError_t e, const char * what) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string("wp_local_ring: ") + what + ": " + hipGetErrorString(e));
    }
}

} // namespace

struct RingPager::Impl {
    struct Req {
        int      layer;
        uint64_t gen;
        uint64_t consumers;
        std::vector<wp_expert_pool::ExpertPool::RingSource> srcs;
    };
    using Held = RingPager::Released;
    std::mutex                                      rel_mu;
    std::vector<Held>                               released;      // completed copies, for the driver thread
    uint64_t                                        n_host = 0;    // pager thread only
    uint64_t                                        n_vram = 0;
    struct Inflight {
        hipEvent_t        ev;
        std::vector<Held> held;
    };

    int                                             device = -1;   // HIP ordinal, set by the constructor
    char *                                          arena = nullptr;
    wp_expert_pool::ExpertPool *                    pool = nullptr;
    Plan                                            plan;
    std::vector<std::vector<OwnedPage>>             pages;
    std::vector<std::vector<int>>                   page_of;   // [layer][expert] -> index into pages[layer], -1
    uint64_t                                        timeout_ms = 10000;

    hipStream_t                                     stream = nullptr;
    uint64_t *                                      flags = nullptr;      // device, [n_layer]
    uint64_t *                                      consumed = nullptr;   // host pinned, [ring_slots]
    uint64_t *                                      fail = nullptr;       // host pinned, 1 word
    uint64_t *                                      gen_done = nullptr;   // host pinned coherent, [n_layer]
    std::vector<uint64_t>                           slot_need;            // pager thread only
    std::deque<Inflight>                            inflight;             // pager thread only

    std::mutex                                      mu;
    std::condition_variable                         cv;
    std::deque<Req>                                 queue;
    bool                                            stop_flag = false;
    bool                                            joined = false;
    std::thread                                     thread;
    std::atomic<bool>                               failed_flag{ false };

    const OwnedPage & page(int layer, int expert) const {
        const int idx = page_of.at((size_t) layer).at((size_t) expert);
        if (idx < 0) {
            throw std::runtime_error("wp_local_ring: expert is not owned");
        }
        return pages[(size_t) layer][(size_t) idx];
    }

    // Releases the borrows of finished copy groups (in order). block = wait for all of them.
    void reap(bool block) {
        while (!inflight.empty()) {
            Inflight & g = inflight.front();
            if (block) {
                hip_check(hipEventSynchronize(g.ev), "ring event sync");
            } else if (hipEventQuery(g.ev) != hipSuccess) {
                (void) hipGetLastError();
                break;
            }
            {
                std::lock_guard<std::mutex> lk(rel_mu);
                released.insert(released.end(), g.held.begin(), g.held.end());
            }
            hipEventDestroy(g.ev);
            inflight.pop_front();
        }
    }

    // Host-side wait for the consumed counter of `slot` to reach `need`. False on timeout or stop.
    bool wait_consumed(int slot, uint64_t need) {
        const auto t0 = std::chrono::steady_clock::now();
        while (__atomic_load_n(&consumed[slot], __ATOMIC_ACQUIRE) < need) {
            {
                std::lock_guard<std::mutex> lk(mu);
                if (stop_flag) {
                    return false;
                }
            }
            const auto el = std::chrono::steady_clock::now() - t0;
            if (std::chrono::duration_cast<std::chrono::milliseconds>(el).count() > (long long) timeout_ms) {
                std::fprintf(stderr, "wp_local_ring: slot %d consumers did not finish (need %llu, have %llu)\n",
                             slot, (unsigned long long) need,
                             (unsigned long long) __atomic_load_n(&consumed[slot], __ATOMIC_ACQUIRE));
                return false;
            }
            reap(false);
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
        return true;
    }

    bool process(const Req & r) {
        const int slot = r.layer % plan.ring_slots;
        const uint64_t need = slot_need[(size_t) slot];
        if (need > 0 && !wait_consumed(slot, need)) {
            return false;
        }
        slot_need[(size_t) slot] = need + r.consumers;
        reap(false);

        Inflight g;
        hip_check(hipEventCreateWithFlags(&g.ev, hipEventDisableTiming), "ring event create");
        char * dst = arena + plan.ring_base(r.layer);
        const auto & list = plan.stream_list[(size_t) r.layer];
        if (r.srcs.size() != list.size()) {
            hipEventDestroy(g.ev);
            throw std::runtime_error("wp_local_ring: copy sources do not match the streamed page list");
        }
        for (size_t i = 0; i < list.size(); ++i) {
            const int expert = list[i];
            const auto & s = r.srcs[i];
            g.held.push_back(Held{ r.layer, expert, s });
            if (s.kind == 0) {
                ++n_host;
                hip_check(hipMemcpyAsync(dst + i * plan.slot_stride, s.src, plan.page_bytes,
                                         hipMemcpyHostToDevice, stream), "ring H2D");
            } else if (s.kind == 1) {
                ++n_vram;
                hip_check(hipMemcpyAsync(dst + i * plan.slot_stride, arena + s.offset, plan.page_bytes,
                                         hipMemcpyDeviceToDevice, stream), "ring D2D");
            } else {
                hipEventDestroy(g.ev);
                throw std::runtime_error("wp_local_ring: streamed page is neither in the host tier nor in VRAM");
            }
        }
        hip_check(hipEventRecord(g.ev, stream), "ring event");
        hip_check(hipStreamWriteValue64(stream, (void *) (flags + r.layer), r.gen, 0), "ring flag write");
        inflight.push_back(std::move(g));
        return true;
    }

    void run() {
        hipSetDevice(device);
        for (;;) {
            Req req{ 0, 0, 0 };
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop_flag || !queue.empty(); });
                if (queue.empty()) {
                    break;
                }
                req = queue.front();
                queue.pop_front();
            }
            bool ok = false;
            try {
                ok = process(req);
            } catch (const std::exception & e) {
                std::fprintf(stderr, "wp_local_ring: pager layer %d failed: %s\n", req.layer, e.what());
            }
            if (!ok) {
                failed_flag.store(true);
                __atomic_store_n(fail, (uint64_t) 1, __ATOMIC_RELEASE);
                break;
            }
        }
    }
};

RingPager::RingPager(int device, char * arena_base, wp_expert_pool::ExpertPool * pool, const Plan & plan,
                     const std::vector<std::vector<OwnedPage>> & pages, uint64_t timeout_ms) : impl_(new Impl()) {
    Impl & m = *impl_;
    if (device < 0) {
        throw std::invalid_argument("wp_local_ring: RingPager needs a HIP ordinal");
    }
    m.device = device;
    m.arena = arena_base;
    m.pool = pool;
    m.plan = plan;
    m.pages = pages;
    m.timeout_ms = timeout_ms;
    m.slot_need.assign((size_t) plan.ring_slots, 0);
    m.page_of.assign(pages.size(), std::vector<int>((size_t) plan.n_expert, -1));
    for (size_t l = 0; l < pages.size(); ++l) {
        for (size_t i = 0; i < pages[l].size(); ++i) {
            m.page_of[l][(size_t) pages[l][i].expert] = (int) i;
        }
    }
    hip_check(hipSetDevice(device), "hipSetDevice");
    hip_check(hipStreamCreateWithFlags(&m.stream, hipStreamNonBlocking), "ring stream");
    hip_check(hipMalloc((void **) &m.flags, plan.n_layer * sizeof(uint64_t)), "ring flags");
    hip_check(hipMemset(m.flags, 0, plan.n_layer * sizeof(uint64_t)), "ring flags clear");
    hip_check(hipHostMalloc((void **) &m.consumed, plan.ring_slots * sizeof(uint64_t),
                            hipHostMallocMapped | hipHostMallocCoherent), "ring consumed");
    std::memset(m.consumed, 0, plan.ring_slots * sizeof(uint64_t));
    hip_check(hipHostMalloc((void **) &m.fail, sizeof(uint64_t), hipHostMallocMapped | hipHostMallocCoherent),
              "ring fail latch");
    *m.fail = 0;
    hip_check(hipHostMalloc((void **) &m.gen_done, plan.n_layer * sizeof(uint64_t),
                            hipHostMallocMapped | hipHostMallocCoherent), "ring gen_done");
    std::memset(m.gen_done, 0, plan.n_layer * sizeof(uint64_t));
}

RingPager::~RingPager() {
    stop();
    Impl & m = *impl_;
    if (m.flags) { hipFree(m.flags); }
    if (m.consumed) { hipHostFree(m.consumed); }
    if (m.fail) { hipHostFree(m.fail); }
    if (m.gen_done) { hipHostFree(m.gen_done); }
    if (m.stream) { hipStreamDestroy(m.stream); }
    delete impl_;
}

void RingPager::start() {
    Impl & m = *impl_;
    if (m.thread.joinable()) {
        return;
    }
    m.thread = std::thread([&m] { m.run(); });
}

void RingPager::request(int layer, uint64_t gen, uint64_t consumers,
                        std::vector<wp_expert_pool::ExpertPool::RingSource> srcs) {
    Impl & m = *impl_;
    if (layer < 0 || layer >= m.plan.n_layer || gen == 0 || consumers == 0) {
        throw std::invalid_argument("wp_local_ring: bad request");
    }
    {
        std::lock_guard<std::mutex> lk(m.mu);
        if (m.stop_flag || m.failed_flag.load()) {
            throw std::runtime_error("wp_local_ring: pager is not running");
        }
        m.queue.push_back(Impl::Req{ layer, gen, consumers, std::move(srcs) });
    }
    m.cv.notify_one();
}

std::vector<RingPager::Released> RingPager::take_released() {
    Impl & m = *impl_;
    std::lock_guard<std::mutex> lk(m.rel_mu);
    std::vector<Released> out;
    out.swap(m.released);
    return out;
}

void RingPager::set_stream_list(int layer, const std::vector<int> & list) {
    Impl & m = *impl_;
    if (layer < 0 || layer >= m.plan.n_layer || list.size() != m.plan.stream_list[(size_t) layer].size()) {
        throw std::invalid_argument("wp_local_ring: set_stream_list: bad layer or length");
    }
    std::lock_guard<std::mutex> lk(m.mu);
    m.plan.stream_list[(size_t) layer] = list;
}

uint64_t * RingPager::flag(int layer) const { return impl_->flags + layer; }
uint64_t * RingPager::consumed(int ring_slot) const { return impl_->consumed + ring_slot; }
uint64_t * RingPager::fail_latch() const { return impl_->fail; }
uint64_t * RingPager::gen_done(int layer) const { return impl_->gen_done + layer; }
bool RingPager::failed() const { return impl_->failed_flag.load(); }

void RingPager::stop() {
    Impl & m = *impl_;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        m.stop_flag = true;
    }
    m.cv.notify_all();
    if (m.thread.joinable()) {
        m.thread.join();
    }
    if (!m.joined) {
        if (m.stream) {
            hipStreamSynchronize(m.stream);
        }
        m.reap(true);
        std::fprintf(stderr, "wp_local_ring: copies host_sourced=%llu vram_sourced=%llu\n",
                     (unsigned long long) m.n_host, (unsigned long long) m.n_vram);
        m.joined = true;
    }
}

#else  // !GGML_USE_HIP

struct RingPager::Impl {};

RingPager::RingPager(int, char *, wp_expert_pool::ExpertPool *, const Plan &,
                     const std::vector<std::vector<OwnedPage>> &, uint64_t) : impl_(nullptr) {
    throw std::runtime_error("WP_LOCAL_EXPERT_RING requires a HIP build");
}
RingPager::~RingPager() {}
void RingPager::start() {}
void RingPager::request(int, uint64_t, uint64_t,
                        std::vector<wp_expert_pool::ExpertPool::RingSource>) {}
std::vector<RingPager::Released> RingPager::take_released() { return {}; }
void RingPager::set_stream_list(int, const std::vector<int> &) {}
uint64_t * RingPager::flag(int) const { return nullptr; }
uint64_t * RingPager::consumed(int) const { return nullptr; }
uint64_t * RingPager::fail_latch() const { return nullptr; }
uint64_t * RingPager::gen_done(int) const { return nullptr; }
bool RingPager::failed() const { return true; }
void RingPager::stop() {}

#endif

} // namespace wp_local_ring
