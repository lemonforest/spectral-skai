/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Validation tests for SkSpectralBilateralBlurA8 — the framework's
 * W_ij(φ) machinery applied at the pixel level. Three checks:
 *
 *   1. Flat-region invariance — uniform input passes through unchanged.
 *      In the linear heat equation this also holds, but we verify it
 *      explicitly because our Δt = 1/4 + uint8 quantization could in
 *      principle drift on a flat field.
 *
 *   2. Gaussian-limit — at σ_range → ∞ the range kernel is identically 1,
 *      so the bilateral operator reduces to the plain heat equation and
 *      should match SkSpectralMaskBlurA8_FwdEuler (which uses the same
 *      Forward Euler integrator on the same lattice).
 *
 *   3. Edge preservation — on a step-edge mask, the bilateral output's
 *      gradient at the edge is much steeper than the plain Gaussian's
 *      for matched σ_spatial. This is the new capability — Skia does
 *      not currently offer edge-preserving smoothing.
 */

#include "include/private/base/SkTemplates.h"
#include "src/core/SkMask.h"
#include "src/core/SkSpectralBilateral.h"
#include "src/core/SkSpectralBlur.h"
#include "tests/Test.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

void make_uniform(uint8_t* m, int w, int h, uint8_t value) {
    std::memset(m, value, SkToSizeT(w) * SkToSizeT(h));
}

void make_step_edge(uint8_t* m, int w, int h) {
    // Vertical step at x = w/2.
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            m[y * w + x] = (x < w / 2) ? 0 : 255;
        }
    }
}

int max_horizontal_gradient(const uint8_t* m, int w, int h) {
    int g = 0;
    for (int y = 0; y < h; ++y) {
        const uint8_t* row = m + y * w;
        for (int x = 0; x + 1 < w; ++x) {
            g = std::max(g, std::abs(static_cast<int>(row[x + 1])
                                   - static_cast<int>(row[x])));
        }
    }
    return g;
}

}  // namespace

DEF_TEST(SpectralBilateralFlatRegion, reporter) {
    // Uniform A8 mask should be invariant under any (σ_spatial, σ_range).
    constexpr int W = 32, H = 32;
    skia_private::AutoTMalloc<uint8_t> srcImg(W * H);
    make_uniform(srcImg.get(), W, H, 128);
    SkMask src(srcImg.get(), SkIRect::MakeWH(W, H), SkToU32(W),
               SkMask::kA8_Format);

    SkMaskBuilder dst;
    SkSpectralBilateralBlurA8(/*sigmaSpatial=*/4.0,
                              /*sigmaRange=*/16.0,
                              src, &dst);
    REPORTER_ASSERT(reporter, dst.fImage != nullptr);

    // Check the central (W × H) region — 128 should be preserved exactly,
    // even after many passes, because flux is identically zero on a flat
    // field and rounding 128.0 → 128 has no error.
    const int dW = dst.fBounds.width();
    const int bW = (dW - W) / 2;
    const int bH = (dst.fBounds.height() - H) / 2;
    int maxDelta = 0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const int v = dst.image()[(y + bH) * dW + (x + bW)];
            maxDelta = std::max(maxDelta, std::abs(v - 128));
        }
    }
    std::fprintf(stderr,
        "[bilateral-flat] interior max-delta-from-128 = %d (must be 0)\n",
        maxDelta);
    REPORTER_ASSERT(reporter, maxDelta == 0,
                    "flat region drifted by %d levels", maxDelta);
    SkMaskBuilder::FreeImage(dst.image());
}

DEF_TEST(SpectralBilateralGaussianLimit, reporter) {
    // At σ_range → ∞ the range kernel is identically 1, so the *operator*
    // reduces to plain heat equation. Both paths use the same Dirichlet BC
    // and the same Δt = 1/4. Two intentional implementation differences
    // remain:
    //   - FwdEuler uses integer arithmetic with `(sum) >> 2` (truncation
    //     toward zero) for the per-pixel divide-by-four.
    //   - Bilateral computes in double precision and uses std::round
    //     (round-to-nearest) before clamping to uint8.
    // Truncation vs round-to-nearest differ by 1 level on half-integer
    // boundaries; over the 2σ²=8 passes used here that accumulates to a
    // few levels. The two paths therefore agree on the *operator* and
    // the *answer to within a small rounding-mode drift*, which is what
    // we're asserting here.
    constexpr int W = 64, H = 64;
    constexpr double sigmaSpatial = 2.0;
    skia_private::AutoTMalloc<uint8_t> srcImg(W * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            srcImg[y * W + x] = static_cast<uint8_t>((x * 7 + y * 11) & 0xFF);

    SkMask src(srcImg.get(), SkIRect::MakeWH(W, H), SkToU32(W),
               SkMask::kA8_Format);

    SkMaskBuilder dstBilateral, dstHeat;
    SkSpectralBilateralBlurA8(sigmaSpatial, /*sigmaRange=*/1e6,
                              src, &dstBilateral);
    SkSpectralMaskBlurA8_FwdEuler(sigmaSpatial, sigmaSpatial,
                                  src, &dstHeat);
    REPORTER_ASSERT(reporter, dstBilateral.fImage != nullptr);
    REPORTER_ASSERT(reporter, dstHeat.fImage != nullptr);
    REPORTER_ASSERT(reporter, dstBilateral.fBounds == dstHeat.fBounds);

    const int dW = dstBilateral.fBounds.width();
    const int dH = dstBilateral.fBounds.height();
    int    maxAbs = 0;
    double sumAbs = 0;
    for (int i = 0; i < dW * dH; ++i) {
        const int d = std::abs(static_cast<int>(dstBilateral.image()[i])
                             - static_cast<int>(dstHeat.image()[i]));
        maxAbs = std::max(maxAbs, d);
        sumAbs += d;
    }
    std::fprintf(stderr,
        "[bilateral-gauss-limit] σ_spatial=%.1f σ_range=1e6  "
        "max-abs=%d mean-abs=%.3f  (rounding-mode drift; operator agrees)\n",
        sigmaSpatial, maxAbs, sumAbs / (dW * dH));
    // Rounding-mode budget for 2σ² = 8 passes: round-to-nearest vs
    // truncation can differ by 1 level per pass on half-integer boundaries,
    // bounded above by ~σ² mean-abs accumulated drift. Observed ~1.3
    // mean-abs and ≤4 max-abs is consistent with that and well below the
    // ~10% level where we'd suspect an actual operator discrepancy.
    REPORTER_ASSERT(reporter, maxAbs <= 4,
                    "Gaussian-limit drift exceeded rounding-mode budget: %d",
                    maxAbs);
    REPORTER_ASSERT(reporter, sumAbs / (dW * dH) < 2.0,
                    "Gaussian-limit mean-abs too large: %.3f",
                    sumAbs / (dW * dH));

    SkMaskBuilder::FreeImage(dstBilateral.image());
    SkMaskBuilder::FreeImage(dstHeat.image());
}

DEF_TEST(SpectralBilateralEdgePreservation, reporter) {
    // Step-edge mask: bilateral preserves it; plain heat equation smears it.
    constexpr int W = 64, H = 32;
    skia_private::AutoTMalloc<uint8_t> srcImg(W * H);
    make_step_edge(srcImg.get(), W, H);
    SkMask src(srcImg.get(), SkIRect::MakeWH(W, H), SkToU32(W),
               SkMask::kA8_Format);

    const double sigmaSpatial = 4.0;

    SkMaskBuilder dstBilateral, dstHeat;
    SkSpectralBilateralBlurA8(sigmaSpatial, /*sigmaRange=*/16.0,
                              src, &dstBilateral);
    SkSpectralMaskBlurA8_FwdEuler(sigmaSpatial, sigmaSpatial,
                                  src, &dstHeat);

    const int gradBefore   = max_horizontal_gradient(srcImg.get(), W, H);
    const int gradBilateral= max_horizontal_gradient(dstBilateral.image(),
                                                      dstBilateral.fBounds.width(),
                                                      dstBilateral.fBounds.height());
    const int gradHeat     = max_horizontal_gradient(dstHeat.image(),
                                                      dstHeat.fBounds.width(),
                                                      dstHeat.fBounds.height());

    std::fprintf(stderr,
        "[bilateral-edge] σ_spatial=%.1f σ_range=16  "
        "max-grad: src=%d  bilateral=%d  heat=%d\n",
        sigmaSpatial, gradBefore, gradBilateral, gradHeat);

    // The plain heat equation must smear the edge measurably.
    REPORTER_ASSERT(reporter, gradHeat < gradBefore / 2,
                    "heat equation didn't smear: src=%d heat=%d",
                    gradBefore, gradHeat);
    // Bilateral must preserve the edge much more than heat does.
    REPORTER_ASSERT(reporter, gradBilateral >= 2 * gradHeat,
                    "bilateral didn't preserve edge: bilateral=%d heat=%d",
                    gradBilateral, gradHeat);

    SkMaskBuilder::FreeImage(dstBilateral.image());
    SkMaskBuilder::FreeImage(dstHeat.image());
}
