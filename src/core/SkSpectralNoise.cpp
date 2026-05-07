/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Spectral synthesis noise — see SkSpectralNoise.h.
 */

#include "src/core/SkSpectralNoise.h"

#include "include/core/SkData.h"
#include "include/core/SkImage.h"
#include "include/core/SkImageInfo.h"
#include "include/core/SkRefCnt.h"
#include "include/core/SkSamplingOptions.h"
#include "include/core/SkShader.h"
#include "include/core/SkTileMode.h"
#include "include/core/SkTypes.h"
#include "include/effects/SkSpectralNoiseShader.h"
#include "include/private/base/SkTemplates.h"
#include "src/core/SkLatticeDCT.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

constexpr double kPi = 3.14159265358979323846;

// Numerical Recipes LCG. Visualization-grade; not cryptographic.
// Seed-bit-0 is preserved (the original `seed | 1u` defensive init
// would have collapsed it). LCG starting from 0 is safe — the additive
// constant immediately drives the state non-zero on the first step.
struct LCG {
    uint32_t s;
    explicit LCG(uint32_t seed) : s(seed) {}
    uint32_t next() { s = s * 1664525u + 1013904223u; return s; }
    // Uniform in (0, 1] — exclude 0 so log() is safe in Box-Muller.
    double uniform() {
        return ((next() >> 8) + 1u) / static_cast<double>(1u << 24);
    }
};

// Box-Muller — two uniforms produce one Gaussian sample with mean 0,
// variance 1. We only consume one of the two outputs per call to keep
// the code straightforward; the other half of the transform is unused.
double next_normal(LCG* rng) {
    const double u1 = rng->uniform();
    const double u2 = rng->uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
}

double power_at_lambda(SkSpectralNoiseProfile profile, double lambda) {
    if (lambda <= 0.0) return 0.0;  // DC coefficient — explicit zero
    switch (profile) {
        case SkSpectralNoiseProfile::kWhite: return 1.0;
        case SkSpectralNoiseProfile::kPink:  return 1.0 / std::sqrt(lambda);
        case SkSpectralNoiseProfile::kBrown: return 1.0 / lambda;
        case SkSpectralNoiseProfile::kBlue:  return std::sqrt(lambda);
    }
    return 0.0;
}

void normalize_to_uint8(const double* in, uint8_t* out, int n) {
    double minV = in[0], maxV = in[0];
    for (int i = 1; i < n; ++i) {
        if (in[i] < minV) minV = in[i];
        if (in[i] > maxV) maxV = in[i];
    }
    const double range = maxV - minV;
    const double inv   = (range > 1e-12) ? 1.0 / range : 0.0;
    for (int i = 0; i < n; ++i) {
        const double v = (in[i] - minV) * inv * 255.0;
        const int    iv = (v < 0.0) ? 0 : (v > 255.0) ? 255
                                    : static_cast<int>(v + 0.5);
        out[i] = static_cast<uint8_t>(iv);
    }
}

}  // namespace

void SkSpectralNoiseGenerateA8(int W, int H,
                                SkSpectralNoiseProfile profile,
                                uint32_t seed,
                                uint8_t* out) {
    SkASSERT(W > 0 && H > 0);
    SkASSERT(out != nullptr);

    // Precompute per-axis 1D eigenvalues so the inner loop stays scalar.
    skia_private::AutoTMalloc<double> lambdaX(W);
    skia_private::AutoTMalloc<double> lambdaY(H);
    for (int k = 0; k < W; ++k) {
        lambdaX[k] = 2.0 * (1.0 - std::cos(kPi * k / W));
    }
    for (int l = 0; l < H; ++l) {
        lambdaY[l] = 2.0 * (1.0 - std::cos(kPi * l / H));
    }

    const size_t N = static_cast<size_t>(W) * static_cast<size_t>(H);
    skia_private::AutoTMalloc<double> coeffs(N);
    skia_private::AutoTMalloc<double> spatial(N);

    LCG rng(seed);
    for (int l = 0; l < H; ++l) {
        for (int k = 0; k < W; ++k) {
            const double lambda = lambdaX[k] + lambdaY[l];
            const double power  = power_at_lambda(profile, lambda);
            // E[|ĉ|²] = power; ĉ = √power · N(0, 1).
            coeffs[l * W + k] = std::sqrt(power) * next_normal(&rng);
        }
    }

    // Inverse DCT-III maps eigenmode-space coefficients back to the
    // spatial domain. SkDCT3_2d is the orthonormal inverse of SkDCT2_2d.
    SkDCT3_2d(coeffs.get(), spatial.get(), W, H);

    normalize_to_uint8(spatial.get(), out, static_cast<int>(N));
}

namespace SkShaders {

sk_sp<SkShader> SpectralNoise(int tileW, int tileH,
                              SkSpectralNoiseProfile profile,
                              uint32_t seed,
                              SkTileMode tileMode) {
    if (tileW <= 0 || tileH <= 0) {
        return nullptr;
    }

    // Generate the A8 noise tile, then expand to RGBA8 grayscale
    // (R = G = B = v, A = 255) so the shader's output is opaque grayscale.
    // RGBA8 backing also matches what most consumers expect from a noise
    // shader and removes any kAlpha_8 sampling surprise.
    const size_t pixels = static_cast<size_t>(tileW) * static_cast<size_t>(tileH);
    skia_private::AutoTMalloc<uint8_t> a8(pixels);
    SkSpectralNoiseGenerateA8(tileW, tileH, profile, seed, a8.get());

    sk_sp<SkData> rgba = SkData::MakeUninitialized(pixels * 4);
    uint8_t* out = static_cast<uint8_t*>(rgba->writable_data());
    for (size_t i = 0; i < pixels; ++i) {
        const uint8_t v = a8[i];
        out[i * 4 + 0] = v;
        out[i * 4 + 1] = v;
        out[i * 4 + 2] = v;
        out[i * 4 + 3] = 255;
    }

    SkImageInfo info = SkImageInfo::Make(tileW, tileH,
                                          kRGBA_8888_SkColorType,
                                          kOpaque_SkAlphaType);
    sk_sp<SkImage> image = SkImages::RasterFromData(info, std::move(rgba),
                                                     static_cast<size_t>(tileW) * 4);
    if (!image) {
        return nullptr;
    }
    return image->makeShader(tileMode, tileMode, SkSamplingOptions(),
                              /*localMatrix=*/nullptr);
}

}  // namespace SkShaders
