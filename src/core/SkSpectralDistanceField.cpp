/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Heat-kernel signed distance field — Varadhan's formula on top of the
 * shared SkApplySpectralHeatKernelA8 operator. See header for the
 * mathematical rationale.
 */

#include "src/core/SkSpectralDistanceField.h"

#include "include/private/base/SkAssert.h"
#include "include/private/base/SkTemplates.h"
#include "src/core/SkSpectralBlur.h"

#include <cmath>
#include <cstring>

namespace {

// Below this normalized diffused value, the log evaluation is dominated
// by uint8 quantization noise (one quantum is 1/255 ≈ 0.004) and the
// distance estimate becomes meaningless. Clamping to the sentinel here
// is honest about that limit.
constexpr double kLogFloor = 1.0 / 255.0;

// d(x) = σ · √(-2 · log u_norm)
// where u_norm = u(x, t)/255  ∈ (0, 1].
inline float distance_from_diffused(uint8_t diffused, double sigmaSpatial) {
    const double uNorm = static_cast<double>(diffused) / 255.0;
    if (uNorm <= kLogFloor) {
        return kSkSpectralDistanceFieldFar;
    }
    return static_cast<float>(sigmaSpatial * std::sqrt(-2.0 * std::log(uNorm)));
}

}  // namespace

void SkSpectralDistanceFieldA8(int W, int H,
                                const uint8_t* binaryMask,
                                float* outDistance,
                                double sigmaSpatial) {
    SkASSERT(binaryMask && outDistance);
    SkASSERT(W > 0 && H > 0);
    SkASSERT(sigmaSpatial > 0);

    // Diffuse a private copy — we don't want to mutate the caller's input.
    skia_private::AutoTMalloc<uint8_t> diffused(SkToSizeT(W) * SkToSizeT(H));
    std::memcpy(diffused.get(), binaryMask, SkToSizeT(W) * SkToSizeT(H));
    SkApplySpectralHeatKernelA8(W, H, diffused.get(), sigmaSpatial, sigmaSpatial);

    // Per-pixel: invert Varadhan to get distance from each pixel to the
    // nearest "inside" point. Pixels that started at 255 self-evaluate
    // to ~0 (strictly: σ · √(-2·log u_inside_max)) — the operator's own
    // numerical floor.
    for (int i = 0; i < W * H; ++i) {
        outDistance[i] = distance_from_diffused(diffused[i], sigmaSpatial);
    }
}

void SkSpectralSignedDistanceFieldA8(int W, int H,
                                      const uint8_t* binaryMask,
                                      float* outDistance,
                                      double sigmaSpatial) {
    SkASSERT(binaryMask && outDistance);
    SkASSERT(W > 0 && H > 0);
    SkASSERT(sigmaSpatial > 0);

    const size_t N = SkToSizeT(W) * SkToSizeT(H);

    // Distance from each pixel to the nearest foreground pixel.
    skia_private::AutoTMalloc<float> dOut(N);
    SkSpectralDistanceFieldA8(W, H, binaryMask, dOut.get(), sigmaSpatial);

    // Distance from each pixel to the nearest background pixel
    // (= distance into the foreground for inside pixels).
    skia_private::AutoTMalloc<uint8_t> inverted(N);
    for (size_t i = 0; i < N; ++i) {
        inverted[i] = static_cast<uint8_t>(255 - binaryMask[i]);
    }
    skia_private::AutoTMalloc<float> dIn(N);
    SkSpectralDistanceFieldA8(W, H, inverted.get(), dIn.get(), sigmaSpatial);

    // Sign by which side of the half-coverage line the original pixel
    // lies on. The 128 threshold matches the standard SDF convention
    // (the zero level set bisects the antialiased boundary band).
    for (size_t i = 0; i < N; ++i) {
        const bool inside = binaryMask[i] >= 128;
        outDistance[i] = inside ? -dIn[i] : dOut[i];
    }
}
