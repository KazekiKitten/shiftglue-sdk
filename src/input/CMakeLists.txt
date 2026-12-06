# rexinput - Input system library
# Input system and drivers for Xbox 360 controller emulation

add_library(rexinput OBJECT
    input_system.cpp
    ffb_trace.cpp
    pad_remap.cpp
    device_assignment.cpp
    state_merge.cpp
    dualsense.cpp
    xinputd_ffb.cpp
    mnk/mnk_input_driver.cpp
    nop/nop_input_driver.cpp
)
add_library(rex::input ALIAS rexinput)

rex_target_pch(rexinput
    <mutex>
    <rex/math.h>
    <rex/string.h>
    <rex/memory.h>
    <rex/filesystem.h>
    <rex/thread.h>
    <rex/thread/mutex.h>
    <rex/ppc/context.h>
    <rex/system/kernel_state.h>
    <rex/system/xthread.h>
    <rex/ui/window.h>
    <rex/ui/presenter.h>
)

target_include_directories(rexinput PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
if(REXGLUE_PLATFORM_SWITCH)
    # FH1-nx: the wheel shaping (no SDL in it) and the SDL controller API answering "no controllers", which Pinyon
    # Shift's settings screens call.
    target_sources(rexinput PRIVATE switch/switch_input_driver.cpp sdl/wheel.cpp switch/sdl_absent_switch.cpp)
elseif(WIN32)
    target_sources(rexinput PRIVATE sdl/sdl_input_driver.cpp sdl/joystick_mapping.cpp
        sdl/wheel.cpp sdl/wheel_mapping.cpp sdl/hid_direct_win.cpp xinput/xinput_input_driver.cpp)
else()
    target_sources(rexinput PRIVATE sdl/sdl_input_driver.cpp sdl/joystick_mapping.cpp
        sdl/wheel.cpp sdl/wheel_mapping.cpp)
endif()

target_link_libraries(rexinput PUBLIC rexcore rexui)
if(NOT REXGLUE_PLATFORM_SWITCH)
    target_link_libraries(rexinput PUBLIC SDL3::SDL3)
endif()
