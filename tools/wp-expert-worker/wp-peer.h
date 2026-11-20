// Header-only device and peer-access helpers shared by the tools/wp-expert-worker translation units.
//
// Devices are identified by ggml device handle. The HIP ordinal of a ggml GPU device is found by its PCI bus id (the
// ggml index in its name is not the HIP ordinal once devices are remapped). P2P access is a runtime query
// (hipDeviceCanAccessPeer), cached per ordinal pair. Every HIP call sits behind GGML_USE_HIP; other builds see no peers.

#pragma once

#include "ggml-backend.h"

#include <cctype>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <utility>

#if defined(GGML_USE_HIP)
#include <hip/hip_runtime.h>
#endif

// HIP ordinal of a ggml GPU device, matched by PCI bus id (ggml-cuda props.device_id, with any "-v<i>" virtual suffix
// stripped). -1 = unknown (no HIP build, no device id, or no HIP device on that bus).
inline int wp_hip_ordinal_of(ggml_backend_dev_t dev) {
#if defined(GGML_USE_HIP)
    if (dev == nullptr) {
        return -1;
    }
    ggml_backend_dev_props props = {};
    ggml_backend_dev_get_props(dev, &props);
    if (props.device_id == nullptr) {
        return -1;
    }
    std::string want = props.device_id;
    const size_t dash = want.find('-');   // ggml-cuda appends "-v<i>" to the bus id of a virtual device
    if (dash != std::string::npos) {
        want.resize(dash);
    }
    for (char & c : want) {
        c = (char) std::tolower((unsigned char) c);
    }
    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess) {
        return -1;
    }
    for (int i = 0; i < n; ++i) {
        char bus[32] = {};
        if (hipDeviceGetPCIBusId(bus, sizeof(bus), i) != hipSuccess) {
            continue;
        }
        std::string have = bus;
        for (char & c : have) {
            c = (char) std::tolower((unsigned char) c);
        }
        if (have == want) {
            return i;
        }
    }
    return -1;
#else
    (void) dev;
    return -1;
#endif
}

// True when a backend on device `from` may write into device `to`'s memory: the same device, or a HIP peer query
// that reports access from `from`'s ordinal to `to`'s. Any failed lookup or query counts as no access.
inline bool wp_dev_can_access(ggml_backend_dev_t from, ggml_backend_dev_t to) {
    if (from == nullptr || to == nullptr) {
        return false;
    }
    if (from == to) {
        return true;
    }
#if defined(GGML_USE_HIP)
    // Process-wide table keyed by the (initiator, target) device handles: the ordinal lookup (PCI bus-id scan) and the
    // peer query run once per pair, not on every call (this sits on the per-layer decode path). The peer topology does
    // not change while the process runs.
    static std::mutex                                                          mu;
    static std::map<std::pair<ggml_backend_dev_t, ggml_backend_dev_t>, bool>  table;
    std::lock_guard<std::mutex> lock(mu);
    const std::pair<ggml_backend_dev_t, ggml_backend_dev_t> key(from, to);
    const auto it = table.find(key);
    if (it != table.end()) {
        return it->second;
    }
    const int from_ord = wp_hip_ordinal_of(from);
    const int to_ord   = wp_hip_ordinal_of(to);
    bool can = false;
    if (from_ord >= 0 && to_ord >= 0) {
        int ok = 0;
        can = from_ord == to_ord || (hipDeviceCanAccessPeer(&ok, from_ord, to_ord) == hipSuccess && ok != 0);
    }
    table.emplace(key, can);   // an unknown ordinal is cached as "no access" too (devices are fixed after load)
    return can;
#else
    return false;
#endif
}
