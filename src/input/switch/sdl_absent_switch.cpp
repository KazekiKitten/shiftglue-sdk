/**
 * @file        input/switch/sdl_absent_switch.cpp
 * @brief       FH1-nx: the SDL controller API (joystick_mapping.h, SteamInputHidesDualSense) without SDL
 *
 * The Switch reads its pads through SwitchInputDriver (libnx HID) and has no SDL. Pinyon Shift's settings screens call
 * this API for the PC's controller mapping assistant and wheel list; here SDL sees no controllers, so those screens
 * list none and the assistant cannot start.
 */

#include <rex/input/sdl/joystick_mapping.h>

// The SDL driver's tilt-steering settings, which the settings screens show; the Switch driver does not read them yet.
REXCVAR_DEFINE_BOOL(pad_gyro_steering, false, "Input",
                    "Steer by tilting a controller with motion sensors like a wheel (not on the Switch yet)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(pad_gyro_sensitivity, 100, "Input",
                     "Tilt steering sensitivity in percent: 100 reaches full lock at 45 degrees of tilt")
    .range(25, 400)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

namespace rex::input::sdl {

bool SteamInputHidesDualSense() {
  return false;
}

std::vector<JoystickInfo> ListJoysticks() {
  return {};
}

bool JoystickCapture::Begin(uint32_t) {
  return false;
}
std::optional<std::string> JoystickCapture::Poll() {
  return std::nullopt;
}
void JoystickCapture::End() {}

std::string BuildMapping(const JoystickInfo&, const std::vector<std::pair<std::string, std::string>>&) {
  return {};
}
bool ApplyMapping(std::string_view) {
  return false;
}
bool SaveMapping(std::string_view) {
  return false;
}
bool RemoveUserMapping(std::string_view) {
  return false;
}

bool GamepadView::Begin(uint32_t) {
  return false;
}
std::vector<std::string> GamepadView::Held() {
  return {};
}
void GamepadView::End() {}

}  // namespace rex::input::sdl
