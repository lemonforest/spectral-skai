/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Spectral synthesis noise primitive — the framework's eigenmode framing
 * applied to random-texture generation. See include/effects/SkSpectralNoiseShader.h
 * for the public-facing description.
 *
 * The internal entry point is `SkSpectralNoiseGenerateA8`, used by both
 * tests (directly, for primitive-level checks) and by the public shader
 * factory `SkShaders::SpectralNoise` (in this same translation unit).
 */

#ifndef SkSpectralNoise_DEFINED
#define SkSpectralNoise_DEFINED

#include "include/core/SkTypes.h"
#include "include/effects/SkSpectralNoiseShader.h"  // SkSpectralNoiseProfile

#include <cstdint>

// Generate a (W × H) A8 noise mask into caller-supplied storage `out`.
// `out` must have at least W·H bytes.
void SkSpectralNoiseGenerateA8(int W, int H,
                               SkSpectralNoiseProfile profile,
                               uint32_t seed,
                               uint8_t* out);

#endif
