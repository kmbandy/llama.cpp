// loadonly.cpp - LOAD ONLY. Calls hipModuleLoad on a .hsaco, reports the
// hipError_t, unloads, and EXITS. There is no hipModuleGetFunction and no
// hipModuleLaunchKernel anywhere in this file - it physically cannot dispatch a
// wave. Used to learn whether ROCr/HIP rejects a kernel descriptor with the
// reserved COMPUTE_PGM_RSRC3 bit 17 set, *without* launching it.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

// usage: loadonly <module.hsaco> <device>   (or HIP_DEVICE=<ordinal> and no <device> arg)
// No default device; a missing or out-of-range ordinal is an error.
int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s <module.hsaco> <device>\n", argv[0]); return 1;
  }
  const char* path = argv[1];

  int devCount = 0;
  hipError_t e = hipGetDeviceCount(&devCount);
  if (e != hipSuccess || devCount == 0) {
    fprintf(stderr, "no HIP device (err %d)\n", (int)e); return 2;
  }
  const char* dev_arg = argc >= 3 ? argv[2] : std::getenv("HIP_DEVICE");
  if (dev_arg == nullptr || dev_arg[0] == '\0') {
    fprintf(stderr, "no device: pass <device> or set HIP_DEVICE (0..%d)\n", devCount - 1);
    return 1;
  }
  char* dev_end = nullptr;
  const long dev_parsed = std::strtol(dev_arg, &dev_end, 10);
  if (dev_end == dev_arg || *dev_end != '\0' || dev_parsed < 0 || dev_parsed >= devCount) {
    fprintf(stderr, "bad device '%s' (visible: 0..%d)\n", dev_arg, devCount - 1);
    return 1;
  }
  if (hipSetDevice((int) dev_parsed) != hipSuccess) {
    fprintf(stderr, "hipSetDevice(%ld) failed\n", dev_parsed); return 2;
  }
  printf("device %ld\n", dev_parsed);

  printf("LOAD-ONLY test of: %s\n", path);
  hipModule_t mod = nullptr;
  e = hipModuleLoad(&mod, path);
  printf("hipModuleLoad -> hipError_t %d (%s)\n", (int)e, hipGetErrorString(e));
  if (e == hipSuccess) {
    printf("RESULT: LOAD ACCEPTED (module handle %p). NOT launching. Unloading.\n",
           (void*)mod);
    hipModuleUnload(mod);
  } else {
    printf("RESULT: LOAD REJECTED by ROCr/HIP.\n");
  }
  // No GetFunction, no LaunchKernel. Exit.
  return (e == hipSuccess) ? 0 : 3;
}
