/**
 * @file        ui/switch2_support.cpp
 * @brief       What the Switch 2 executable has in place of the first Switch's profiler, overlays
 * and clocks; FH1-nx
 *
 * switch_perf.cpp, switch_saltynx.cpp, switch_sysclk.cpp and switch_apm.cpp use named ports,
 * resource limits, shared memory and clock services a Switch 2 homebrew is not given, and there
 * raising the GPU's or the memory's clock takes the CPU's down. Their functions are called from all
 * over the SDK and the game, so they exist and do nothing.
 *
 * Compiled into the executable, with runtime_switch.cpp.
 */
#include <cstddef>
#include <cstdint>

#include <pthread.h>
#include <switch.h>

#include "rex/ui/switch_saltynx.h"
#include "rex/ui/switch_sysclk.h"

extern "C" {

void RexSwitchPerfCount(unsigned) {}
void RexSwitchPerfAdd(unsigned, u64) {}
void RexSwitchPerfMax(unsigned, u64) {}
bool RexSwitchPerfSkip(unsigned) {
  return false;
}
void RexSwitchPerfHitch(u64, u64) {}
void RexSwitchPerfExclusiveCore(int) {}
void RexSwitchPerfToggleAb(void) {}
void RexSwitchPerfResolution(unsigned, unsigned) {}
void RexSwitchPerfIntervalSwap(unsigned) {}
void RexSwitchPerfSetThreadName(u32, const char*) {}
size_t RexSwitchPerfThreadCpu(char* out, size_t cap) {
  if (out && cap)
    out[0] = '\0';
  return 0;
}

void RexSwitchApmRequestGpuMhz(int) {}
void RexSwitchApmAllowRam1600(int) {}
void RexSwitchApmApply(void) {}
void RexSwitchApmWatch(void) {}
void RexSwitchApmCpuBoost(int) {}  // the system's boost mode lowers the GPU's clock

void RexSwitchSaltyNxEnable(int) {}
void RexSwitchClocksReverseEnable(int) {}

// The capture button stays the system's: false is "refused", and the caller keeps its own shortcut.
uint32_t RexSwitchCaptureButtonPresses() {
  return 0;
}
bool RexSwitchWantCaptureButton(bool) {
  return false;
}

// libounce's returns ENOSYS, which std::thread::detach turns into an exception.
int __wrap_pthread_detach(pthread_t) {
  return 0;
}

}  // extern "C"

namespace rex::ui::switch_saltynx {
void Start() {}
void Update(double, double, uint32_t, uint32_t, uint64_t) {}
void Beat(uint32_t, uint32_t) {}
void Enable(bool) {}
bool BaseMode(bool real) {
  return real;
}
ReverseStateNx ReverseState() {
  return {false, false, false, false};
}
}  // namespace rex::ui::switch_saltynx

namespace rex::ui::switch_sysclk {
void FollowMode(bool, bool) {}
void Enable(bool) {}
}  // namespace rex::ui::switch_sysclk
