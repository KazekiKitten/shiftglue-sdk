#include <catch2/catch_test_macros.hpp>

#include <rex/input/switch/stick_triggers.h>

using namespace rex::input::nx;

TEST_CASE("The right stick at rest or drifting presses no trigger", "[input]") {
  for (int32_t y : {0, 1, -1, kStickTriggerDeadzone, -kStickTriggerDeadzone}) {
    REQUIRE(TriggersFromStick(y).left == 0);
    REQUIRE(TriggersFromStick(y).right == 0);
  }
}

TEST_CASE("The right stick presses one trigger: up the right, down the left", "[input]") {
  // INT16_MIN has no positive twin.
  REQUIRE(TriggersFromStick(32767).right == 255);
  REQUIRE(TriggersFromStick(32767).left == 0);
  REQUIRE(TriggersFromStick(-32768).left == 255);
  REQUIRE(TriggersFromStick(-32768).right == 0);
  REQUIRE(TriggersFromStick(kStickTriggerFull).right == 255);
  REQUIRE(TriggersFromStick(kStickTriggerFull - 100).right < 255);
}

TEST_CASE("The right stick's triggers grow with the push, the same both ways", "[input]") {
  uint8_t last = 0;
  for (int32_t y = 0; y <= 32767; ++y) {
    const StickTriggers up = TriggersFromStick(y), down = TriggersFromStick(-y);
    REQUIRE(up.right >= last);
    REQUIRE(up.right - last <= 1);  // from 0 at the dead zone's edge, no jump
    REQUIRE(up.right == down.left);
    last = up.right;
  }
  const int32_t half = (kStickTriggerDeadzone + kStickTriggerFull) / 2;
  REQUIRE(TriggersFromStick(half).right == 127);
}
