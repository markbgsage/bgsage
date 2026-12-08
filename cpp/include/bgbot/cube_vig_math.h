// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
#pragma once
#include <algorithm>

namespace bgbot::cube_vig_math {

// The [7/6] Pade approximant for tanh(x/2), followed by the double-angle
// identity. Clamping saturated inputs keeps its absolute error below 3e-7
// in float. This arithmetic can run across a whole layer in SIMD lanes.
inline float tanh(float x) {
    const float h = 0.5f * std::clamp(x, -9.f, 9.f);
    const float z = h * h;
    const float p = h * (135135.f + z * (17325.f + z * (378.f + z)));
    const float q = 135135.f + z * (62370.f + z * (3150.f + z * 28.f));
    return (2.f * p * q) / (p * p + q * q);
}

} // namespace bgbot::cube_vig_math
