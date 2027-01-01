/**
 * @file        rex/input/switch/analog_trigger_provider.h
 * @brief       Hook for an application that can read the pads' analog triggers
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <cstdint>

namespace rex::input::nx {

// Fills left/right (0-255) and returns true when the pad in npad_id (a HidNpadIdType value) has fresh analog trigger
// data. Called from SwitchInputDriver::Poll on the guest thread with the driver lock held: it must not block.
using AnalogTriggerProvider = bool (*)(uint32_t npad_id, uint8_t* left, uint8_t* right);

void SetAnalogTriggerProvider(AnalogTriggerProvider provider);  // nullptr removes it

}  // namespace rex::input::nx
