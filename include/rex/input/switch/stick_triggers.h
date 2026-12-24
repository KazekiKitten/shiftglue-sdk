/**
 * @file        rex/input/switch/stick_triggers.h
 * @brief       The right stick as analog triggers (input_right_stick_triggers). No libnx: tested on the host.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <cstdint>

namespace rex::input::nx {

struct StickTriggers {
  uint8_t left = 0, right = 0;
};

// XInput's own stick dead zone, and the push that already is a whole press: a thumb a little off the vertical does not
// reach the axis' end.
constexpr int32_t kStickTriggerDeadzone = 7849;
constexpr int32_t kStickTriggerFull = 30000;

// The stick's vertical axis (up positive): up presses the right trigger, down the left one, never both.
constexpr StickTriggers TriggersFromStick(int32_t y) {
  const int32_t push = (y < 0 ? -y : y) - kStickTriggerDeadzone;
  if (push <= 0) {
    return {};
  }
  constexpr int32_t kRange = kStickTriggerFull - kStickTriggerDeadzone;
  const uint8_t value = push >= kRange ? 0xFF : static_cast<uint8_t>(push * 0xFF / kRange);
  return y > 0 ? StickTriggers{0, value} : StickTriggers{value, 0};
}

}  // namespace rex::input::nx
