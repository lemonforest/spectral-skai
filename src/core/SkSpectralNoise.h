/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Spectral synthesis noise primitive — the framework's eigenmode framing
 * applied to random-texture generation.
 *
 * Where Perlin / fractal noise is computed *procedurally* per pixel
 * (gradient interpolation on a lattice), spectral synthesis goes the
 * other direction: specify a *power spectrum* P(λ) directly, draw random
 * DCT coefficients with E[|ĉ_{k,l}|²] = P(λ_{k,l}), and inverse-DCT into
 * spatial noise. The caller controls the spectrum shape directly.
 *
 * Profile menu:
 *   White (P = 1)        — flat spectrum; per-pixel iid Gaussian.
 *                          High-frequency, salt-and-pepper appearance.
 *   Pink  (P = 1/√λ)     — 1/f amplitude in the small-k limit.
 *                          Smoother than white; canonical "natural" look.
 *   Brown (P = 1/λ)      — 1/f² amplitude. Very smooth, blob-like.
 *                          The integral of white noise.
 *   Blue  (P = √λ)       — high-frequency emphasis. Useful for dithering.
 *
 * λ_{k,l} = 2 (2 - cos(πk/W) - cos(πl/H)) is the lattice Laplacian
 * eigenvalue, matching the (πk/W)² + (πl/H)² Fourier "k²" in the
 * small-k limit. The DC coefficient (k=l=0, λ=0) is set to 0 for all
 * profiles — output has zero mean before [0, 255] normalization, which
 * leaves it centered around middle gray after.
 *
 * Reproducibility: a given (W, H, profile, seed) tuple produces
 * byte-identical output. RNG is a simple LCG + Box-Muller, sufficient
 * for visualization-grade noise; not cryptographic.
 */

#ifndef SkSpectralNoise_DEFINED
#define SkSpectralNoise_DEFINED

#include "include/core/SkTypes.h"

#include <cstdint>

enum class SkSpectralNoiseProfile {
    kWhite,
    kPink,
    kBrown,
    kBlue,
};

// Generate a (W × H) A8 noise mask into caller-supplied storage `out`.
// `out` must have at least W·H bytes.
void SkSpectralNoiseGenerateA8(int W, int H,
                               SkSpectralNoiseProfile profile,
                               uint32_t seed,
                               uint8_t* out);

#endif
