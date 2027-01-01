/**
 * @file        rex/input/switch/analog_triggers.h
 * @brief       Merging analog trigger data with the pad's presses. No libnx: tested on the host.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <algorithm>
#include <cstdint>

#include <rex/input/switch/stick_triggers.h>

namespace rex::input::nx {

// What the analog trigger provider answered for one poll.
struct AnalogTriggerSample {
  bool valid = false;
  uint8_t left = 0, right = 0;
};

struct TriggerValues {
  uint8_t left = 0, right = 0;
};

// Whether a value read at read_tick (0: never) is still usable at now, both in system ticks. A read_tick newer than now
// is fresh: another core may have stored it just after now was taken.
constexpr bool IsFreshSample(uint64_t now, uint64_t read_tick, uint64_t max_age) {
  return read_tick != 0 && (read_tick >= now || now - read_tick <= max_age);
}

// One trigger. mask is the buttons mapped to it, zl_bit and zr_bit the pad's own ZL and ZR. With analog data and either
// of those mapped, their analog values replace their presses (which would turn a light pull into 255), so swapped
// triggers stay analog; other buttons mapped to the trigger still press it whole. Otherwise any mapped button presses
// it whole.
constexpr uint8_t MergeTrigger(uint64_t held, uint64_t mask, uint64_t zl_bit, uint64_t zr_bit,
                               AnalogTriggerSample analog) {
  if (analog.valid && (mask & (zl_bit | zr_bit))) {
    if (held & mask & ~(zl_bit | zr_bit)) {
      return 0xFF;
    }
    return std::max<uint8_t>((mask & zl_bit) ? analog.left : 0, (mask & zr_bit) ? analog.right : 0);
  }
  return (held & mask) ? 0xFF : 0;
}

constexpr TriggerValues MergeTriggers(uint64_t held, uint64_t left_mask, uint64_t right_mask, uint64_t zl_bit,
                                      uint64_t zr_bit, AnalogTriggerSample analog) {
  return {MergeTrigger(held, left_mask, zl_bit, zr_bit, analog),
          MergeTrigger(held, right_mask, zl_bit, zr_bit, analog)};
}

// input_right_stick_triggers: the stick's push and the triggers, whichever is more; the axis then does nothing else.
constexpr void ApplyStickTriggers(bool enabled, TriggerValues& triggers, int16_t& thumb_ry) {
  if (!enabled) {
    return;
  }
  const StickTriggers stick = TriggersFromStick(thumb_ry);
  triggers.left = std::max(triggers.left, stick.left);
  triggers.right = std::max(triggers.right, stick.right);
  thumb_ry = 0;
}

}  // namespace rex::input::nx
