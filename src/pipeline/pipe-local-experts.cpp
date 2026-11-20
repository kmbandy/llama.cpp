#include "pipe-local-experts.h"

#include <atomic>

namespace pipe_local_experts {

namespace {
provider * g_provider = nullptr;
std::atomic<bool> g_async_decode_active{ false };
} // namespace

void set_async_decode_active(bool on) {
    g_async_decode_active.store(on, std::memory_order_release);
}

bool async_decode_active() {
    return g_async_decode_active.load(std::memory_order_acquire);
}

void set_provider(provider * p) {
    g_provider = p;
}

provider * get_provider() {
    return g_provider;
}

} // namespace pipe_local_experts
