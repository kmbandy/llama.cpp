#pragma once

// Parallel explicit-read helper for the weight-pager cold fill path.
//
// The startup pin of WP_EXPERT_PIN_FILE pages used to issue one blocking
// pread() per expert page, on one thread, with nothing else in flight. On a
// cold page cache that is queue-depth 1 and runs far below the device's
// bandwidth. This header provides the replacement primitive: split the reads
// into large sequential chunks, then drain them with several threads so the
// device sees many chunks in flight. Bytes land at the same destinations and
// offsets as the serial read, so the resulting arena contents are identical.
//
// Everything is header-only and dependency-free so that the worker and the
// standalone benchmark (scratch test) exercise the same code.
//
// Env knobs (all optional; defaults are computed from the host):
//   WP_ARENA_PARALLEL_READ=0   disable, fall back to the serial per-page pread
//   WP_ARENA_READ_THREADS=<n>  reader threads (default: hw_threads/2, in [4,16])
//   WP_ARENA_READ_CHUNK_MB=<n> chunk size in MiB (default 8, in [1,1024])
//   WP_ARENA_READ_WINDOW=<n>   pages reserved per parallel batch (default 16)

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <system_error>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/types.h>
#include <unistd.h>

namespace wp {

// One contiguous pread: `size` bytes at file `offset` into `dst`. `ok` is set
// by wp_run_read_tasks(); `tag` is free for the caller (e.g. an item index).
struct ReadTask {
    int       fd;
    void *    dst;
    uint64_t  offset;
    size_t    size;
    size_t    tag;
    bool      ok;
};

// Full pread with EINTR retry and short-read continuation (same loop the
// serial path used). Returns false on error or EOF before `size` bytes.
inline bool wp_pread_full(int fd, void * dst, size_t size, uint64_t offset) {
    size_t done = 0;
    while (done < size) {
        const ssize_t n = ::pread(fd, (char *) dst + done, size - done, (off_t) (offset + done));
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            return false;
        }
        done += (size_t) n;
    }
    return true;
}

// Append the reads for one contiguous range as chunks of at most `chunk`
// bytes. Chunks are sequential in the file, so each pread is a large
// sequential request.
inline void wp_append_chunked_reads(std::vector<ReadTask> & tasks, int fd, void * dst,
                                    uint64_t offset, size_t size, size_t chunk, size_t tag) {
    if (chunk == 0) {
        chunk = size;
    }
    for (size_t done = 0; done < size; done += chunk) {
        const size_t n = std::min(chunk, size - done);
        tasks.push_back(ReadTask{ fd, (char *) dst + done, offset + done, n, tag, false });
    }
}

// Run every task with up to `nthreads` threads (the calling thread works too).
// Each task's `ok` is set. Returns true iff all tasks succeeded. Threads pull
// from one shared index, so a slow chunk does not idle the others.
inline bool wp_run_read_tasks(std::vector<ReadTask> & tasks, unsigned nthreads) {
    if (tasks.empty()) {
        return true;
    }
    const size_t nt = std::min<size_t>(std::max<unsigned>(nthreads, 1u), tasks.size());
    std::atomic<size_t> next{ 0 };
    auto drain = [&tasks, &next]() {
        for (;;) {
            const size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= tasks.size()) {
                break;
            }
            ReadTask & t = tasks[i];
            t.ok = wp_pread_full(t.fd, t.dst, t.size, t.offset);
        }
    };
    std::vector<std::thread> helpers;
    helpers.reserve(nt > 0 ? nt - 1 : 0);
    for (size_t i = 1; i < nt; ++i) {
        try {
            helpers.emplace_back(drain);
        } catch (const std::system_error &) {
            break;   // thread limit: the remaining work is drained by the others
        }
    }
    drain();
    for (std::thread & th : helpers) {
        th.join();
    }
    bool all_ok = true;
    for (const ReadTask & t : tasks) {
        all_ok = all_ok && t.ok;
    }
    return all_ok;
}

inline bool wp_parallel_read_enabled() {
    const char * e = std::getenv("WP_ARENA_PARALLEL_READ");
    return e == nullptr || e[0] == '\0' || std::strcmp(e, "0") != 0;
}

inline unsigned wp_parallel_read_threads() {
    const char * e = std::getenv("WP_ARENA_READ_THREADS");
    if (e != nullptr && e[0] != '\0') {
        const long v = std::strtol(e, nullptr, 10);
        if (v > 0) {
            return (unsigned) std::min<long>(v, 256);
        }
    }
    // Default from the host: half the hardware threads, kept in [4, 16].
    const unsigned hw = std::thread::hardware_concurrency();
    return std::clamp(hw / 2u, 4u, 16u);
}

inline size_t wp_parallel_read_chunk_bytes() {
    const char * e = std::getenv("WP_ARENA_READ_CHUNK_MB");
    long mb = 8;
    if (e != nullptr && e[0] != '\0') {
        const long v = std::strtol(e, nullptr, 10);
        if (v > 0) {
            mb = v;
        }
    }
    mb = std::clamp(mb, 1L, 1024L);
    return (size_t) mb << 20;
}

inline size_t wp_parallel_read_window() {
    const char * e = std::getenv("WP_ARENA_READ_WINDOW");
    long n = 16;
    if (e != nullptr && e[0] != '\0') {
        const long v = std::strtol(e, nullptr, 10);
        if (v > 0) {
            n = v;
        }
    }
    return (size_t) std::clamp(n, 1L, 256L);
}

} // namespace wp
