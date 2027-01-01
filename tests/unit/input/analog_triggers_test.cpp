#include <catch2/catch_test_macros.hpp>

#include <rex/input/switch/analog_triggers.h>

using namespace rex::input::nx;

namespace {

// libnx's HidNpadButton bits.
constexpr uint64_t kA = uint64_t(1) << 0;
constexpr uint64_t kZL = uint64_t(1) << 8;
constexpr uint64_t kZR = uint64_t(1) << 9;

constexpr TriggerValues Default(uint64_t held, AnalogTriggerSample analog) {
  return MergeTriggers(held, kZL, kZR, kZL, kZR, analog);
}

}  // namespace

TEST_CASE("Both analog triggers held keep their own values", "[input]") {
  const TriggerValues t = Default(kZL | kZR, {true, 200, 90});
  REQUIRE(t.left == 200);
  REQUIRE(t.right == 90);
}

TEST_CASE("A light pull stays light while ZL also reads as pressed", "[input]") {
  const TriggerValues t = Default(kZL, {true, 40, 0});
  REQUIRE(t.left == 40);
  REQUIRE(t.right == 0);
}

TEST_CASE("Without analog data ZL and ZR are whole presses", "[input]") {
  REQUIRE(Default(kZL | kZR, {}).left == 255);
  REQUIRE(Default(kZL | kZR, {}).right == 255);
  REQUIRE(Default(0, {}).left == 0);
  REQUIRE(Default(0, {}).right == 0);
}

TEST_CASE("A sample that is not valid is not used, whatever it holds", "[input]") {
  // The provider answers false for stale data: the values left in the sample must not matter.
  const AnalogTriggerSample stale{false, 40, 180};
  REQUIRE(Default(kZL, stale).left == 255);
  REQUIRE(Default(kZL, stale).right == 0);
}

TEST_CASE("A trigger remapped away from ZL ignores the analog value", "[input]") {
  const AnalogTriggerSample analog{true, 40, 0};
  REQUIRE(MergeTriggers(kA, kA, kZR, kZL, kZR, analog).left == 255);
  REQUIRE(MergeTriggers(kZL, kA, kZR, kZL, kZR, analog).left == 0);
}

TEST_CASE("Another button mapped to a trigger next to ZL still presses it whole", "[input]") {
  const AnalogTriggerSample analog{true, 40, 0};
  REQUIRE(MergeTriggers(kA, kA | kZL, kZR, kZL, kZR, analog).left == 255);
  REQUIRE(MergeTriggers(kA | kZL, kA | kZL, kZR, kZL, kZR, analog).left == 255);
  REQUIRE(MergeTriggers(kZL, kA | kZL, kZR, kZL, kZR, analog).left == 40);
}

TEST_CASE("Swapped triggers keep their analog values", "[input]") {
  const AnalogTriggerSample analog{true, 200, 90};
  const TriggerValues t = MergeTriggers(kZL | kZR, kZR, kZL, kZL, kZR, analog);
  REQUIRE(t.left == 90);
  REQUIRE(t.right == 200);
}

TEST_CASE("A sample is fresh up to the age limit", "[input]") {
  STATIC_REQUIRE_FALSE(IsFreshSample(1000, 0, 100));
  STATIC_REQUIRE(IsFreshSample(1000, 901, 100));
  STATIC_REQUIRE(IsFreshSample(1000, 900, 100));
  STATIC_REQUIRE_FALSE(IsFreshSample(1000, 899, 100));
  // Stored by another core after now was taken.
  STATIC_REQUIRE(IsFreshSample(1000, 1001, 100));
}

TEST_CASE("A trigger mapped to NONE stays released", "[input]") {
  const TriggerValues t = MergeTriggers(kZL | kZR, 0, 0, kZL, kZR, {true, 200, 200});
  REQUIRE(t.left == 0);
  REQUIRE(t.right == 0);
}

TEST_CASE("With right stick triggers off the stick and triggers are untouched", "[input]") {
  TriggerValues t{40, 0};
  int16_t ry = 32767;
  ApplyStickTriggers(false, t, ry);
  REQUIRE(ry == 32767);
  REQUIRE(t.left == 40);
  REQUIRE(t.right == 0);
}

TEST_CASE("With right stick triggers on the larger of stick and trigger wins", "[input]") {
  TriggerValues light{40, 40};
  int16_t ry = 32767;
  ApplyStickTriggers(true, light, ry);
  REQUIRE(ry == 0);
  REQUIRE(light.left == 40);
  REQUIRE(light.right == 255);

  TriggerValues hard{0, 200};
  ry = kStickTriggerDeadzone + 100;
  ApplyStickTriggers(true, hard, ry);
  REQUIRE(ry == 0);
  REQUIRE(hard.right == 200);
}
