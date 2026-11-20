#pragma once
// Device wall-clock rate (s_memrealtime / wall_clock64 ticks per millisecond) for a PHYSICAL HIP ordinal.
// The runtime query is the source of truth; the fallback is used only when the query fails and is the
// documented constant 100 MHz wall clock of the AMD GPUs this backend runs on. Cached per device.
#include <hip/hip_runtime.h>
#include "ggml-cuda.h"  // GGML_CUDA_MAX_DEVICES

static inline long long wp_wall_clock_khz(int physical_device) {
    static long long cache[GGML_CUDA_MAX_DEVICES] = {};
    const bool cacheable = physical_device >= 0 && physical_device < GGML_CUDA_MAX_DEVICES;
    if (cacheable && cache[physical_device] != 0) {
        return cache[physical_device];
    }
    int khz = 0;
    if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, physical_device) != hipSuccess || khz <= 0) {
        (void) hipGetLastError();
        khz = 100000;  // query failed: documented constant 100 MHz wall clock
    }
    if (cacheable) {
        cache[physical_device] = khz;
    }
    return khz;  // kHz == ticks per millisecond
}
