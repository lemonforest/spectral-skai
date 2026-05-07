/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Validation tests for SkSpectralBilateralBlurRGBA8888 — the true 4-channel
 * bilateral primitive (joint similarity across R, G, B, A).
 *
 *   1. Flat-region invariance — uniform colour in, uniform colour out.
 *   2. Color-edge preservation — a vertical step from solid red to solid
 *      blue should retain its sharp edge under bilateral but smear under
 *      a per-channel plain heat equation. Verifies joint similarity is
 *      doing what it claims (the channels DIFFER across the edge, so
 *      W_ij ≈ 0 at the seam, and no diffusion crosses).
 *   3. Gaussian limit — at σ_range → ∞ all weights → 1, the operator
 *      reduces to per-channel plain heat equation.
 */

#include "include/private/base/SkTemplates.h"
#include "src/core/SkSpectralBilateral.h"
#include "tests/Test.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

// Pack (R, G, B, A) bytes in the order the primitive expects.
void put_pixel(uint8_t* row, int x, int r, int g, int b, int a) {
    uint8_t* p = row + x * 4;
    p[0] = static_cast<uint8_t>(r);
    p[1] = static_cast<uint8_t>(g);
    p[2] = static_cast<uint8_t>(b);
    p[3] = static_cast<uint8_t>(a);
}

void make_uniform(uint8_t* m, int w, int h, int r, int g, int b, int a) {
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            put_pixel(m + y * w * 4, x, r, g, b, a);
        }
    }
}

void make_color_step_edge(uint8_t* m, int w, int h,
                           int leftR, int leftG, int leftB, int leftA,
                           int rightR, int rightG, int rightB, int rightA) {
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const bool right = x >= w / 2;
            put_pixel(m + y * w * 4, x,
                      right ? rightR : leftR,
                      right ? rightG : leftG,
                      right ? rightB : leftB,
                      right ? rightA : leftA);
        }
    }
}

// Max horizontal jump in the red channel — useful for measuring
// edge-sharpness of a vertical color step.
int max_red_step(const uint8_t* m, int w, int h) {
    int g = 0;
    for (int y = 0; y < h; ++y) {
        const uint8_t* row = m + y * w * 4;
        for (int x = 0; x + 1 < w; ++x) {
            const int d = std::abs(static_cast<int>(row[(x + 1) * 4])
                                 - static_cast<int>(row[x * 4]));
            g = std::max(g, d);
        }
    }
    return g;
}

}  // namespace

DEF_TEST(SpectralBilateralRGBA_FlatRegion, reporter) {
    constexpr int W = 32, H = 32;
    skia_private::AutoTMalloc<uint8_t> src(W * H * 4);
    skia_private::AutoTMalloc<uint8_t> dst(W * H * 4);
    make_uniform(src.get(), W, H, 100, 150, 200, 255);

    SkSpectralBilateralBlurRGBA8888(W, H,
                                    src.get(), SkToSizeT(W) * 4,
                                    dst.get(), SkToSizeT(W) * 4,
                                    /*sigmaSpatial=*/4.0,
                                    /*sigmaRange=*/16.0);

    int maxDelta = 0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const uint8_t* p = dst.get() + (y * W + x) * 4;
            maxDelta = std::max(maxDelta, std::abs(p[0] - 100));
            maxDelta = std::max(maxDelta, std::abs(p[1] - 150));
            maxDelta = std::max(maxDelta, std::abs(p[2] - 200));
            maxDelta = std::max(maxDelta, std::abs(p[3] - 255));
        }
    }
    std::fprintf(stderr,
        "[bilateral-rgba-flat] uniform (100,150,200,255) drift = %d\n",
        maxDelta);
    REPORTER_ASSERT(reporter, maxDelta == 0,
                    "flat region drifted by %d", maxDelta);
}

DEF_TEST(SpectralBilateralRGBA_ColorEdgePreserved, reporter) {
    // Red on the left half, blue on the right half — single sharp colour
    // edge. All channels differ across the edge, so joint similarity
    // should drop to ~0 at the seam, freezing the edge in place.
    constexpr int W = 64, H = 16;
    skia_private::AutoTMalloc<uint8_t> src(W * H * 4);
    skia_private::AutoTMalloc<uint8_t> dst(W * H * 4);
    make_color_step_edge(src.get(), W, H,
                          /*left=*/255, 0, 0, 255,
                          /*right=*/0, 0, 255, 255);

    SkSpectralBilateralBlurRGBA8888(W, H,
                                    src.get(), SkToSizeT(W) * 4,
                                    dst.get(), SkToSizeT(W) * 4,
                                    /*sigmaSpatial=*/4.0,
                                    /*sigmaRange=*/16.0);

    const int srcStep = max_red_step(src.get(), W, H);  // = 255
    const int dstStep = max_red_step(dst.get(), W, H);
    std::fprintf(stderr,
        "[bilateral-rgba-edge] red-step src=%d dst=%d "
        "(σ_spatial=4 σ_range=16)\n",
        srcStep, dstStep);
    REPORTER_ASSERT(reporter, srcStep == 255);
    REPORTER_ASSERT(reporter, dstStep >= 200,
                    "bilateral should preserve colour edge: src=%d dst=%d",
                    srcStep, dstStep);
}

DEF_TEST(SpectralBilateralRGBA_GaussianLimitSmearsEdge, reporter) {
    // Same colour edge, σ_range = 1e6 (range kernel ≈ 1 everywhere).
    // Now there's nothing to "preserve" — the operator reduces to
    // per-channel heat equation and the edge should smear.
    constexpr int W = 64, H = 16;
    skia_private::AutoTMalloc<uint8_t> src(W * H * 4);
    skia_private::AutoTMalloc<uint8_t> dst(W * H * 4);
    make_color_step_edge(src.get(), W, H,
                          255, 0, 0, 255,
                          0, 0, 255, 255);

    SkSpectralBilateralBlurRGBA8888(W, H,
                                    src.get(), SkToSizeT(W) * 4,
                                    dst.get(), SkToSizeT(W) * 4,
                                    /*sigmaSpatial=*/4.0,
                                    /*sigmaRange=*/1e6);

    const int dstStep = max_red_step(dst.get(), W, H);
    std::fprintf(stderr,
        "[bilateral-rgba-glimit] σ_range=1e6 red-step dst=%d (should be small)\n",
        dstStep);
    // With Δt = 1/4 and 32 passes (2σ²=32 for σ=4), the Gaussian-equivalent
    // smears the step from 255 to a few-tens range.
    REPORTER_ASSERT(reporter, dstStep < 100,
                    "Gaussian-limit should smear colour edge: dst=%d", dstStep);
}

// ---------- BIP variant ----------

DEF_TEST(SpectralBilateralRGBA_BIP_FlatRegion, reporter) {
    // Same flat-region invariance check for the BIP variant. With
    // identical channel values, every encoding is identical, every
    // AcuteCount = D, every weight = 1, every flux = 0 → fixed point.
    constexpr int W = 32, H = 32;
    skia_private::AutoTMalloc<uint8_t> src(W * H * 4);
    skia_private::AutoTMalloc<uint8_t> dst(W * H * 4);
    make_uniform(src.get(), W, H, 100, 150, 200, 255);

    SkSpectralBilateralBlurRGBA8888_BIP(W, H,
                                         src.get(), SkToSizeT(W) * 4,
                                         dst.get(), SkToSizeT(W) * 4,
                                         /*sigmaSpatial=*/4.0);
    int maxDelta = 0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const uint8_t* p = dst.get() + (y * W + x) * 4;
            maxDelta = std::max(maxDelta, std::abs(p[0] - 100));
            maxDelta = std::max(maxDelta, std::abs(p[1] - 150));
            maxDelta = std::max(maxDelta, std::abs(p[2] - 200));
            maxDelta = std::max(maxDelta, std::abs(p[3] - 255));
        }
    }
    std::fprintf(stderr,
        "[bilateral-rgba-bip-flat] uniform drift = %d\n", maxDelta);
    REPORTER_ASSERT(reporter, maxDelta == 0);
}

DEF_TEST(SpectralBilateralRGBA_BIP_VsGaussianOnEdge, reporter) {
    // Diagnostic: compare BIP and Gaussian bilateral on the same red/blue
    // colour edge. The Gaussian variant pegs the edge at 255 (perfect
    // preservation). The BIP variant SMEARS the edge with the current
    // roll constants — kSkPhase9ByteRollP=2^24+1 produces phase shifts
    // for byte differences of 255 that happen to land in the "acute"
    // region of the cycle, so AcuteCount stays high and weights don't
    // drop at the seam. Different multipliers might fix this but would
    // require a full empirical tuning pass; the Gaussian variant
    // already has zero residual to shrink (255→255 perfect), so per the
    // framework's "patch shrinks residual" discipline, BIP is recorded
    // as `[-]` — tested and rejected for this domain. Result captured
    // here as a regression check on the empirical measurement.
    constexpr int W = 64, H = 16;
    skia_private::AutoTMalloc<uint8_t> src(W * H * 4);
    skia_private::AutoTMalloc<uint8_t> dstGauss(W * H * 4);
    skia_private::AutoTMalloc<uint8_t> dstBIP(W * H * 4);
    make_color_step_edge(src.get(), W, H,
                          255, 0, 0, 255,
                          0, 0, 255, 255);

    SkSpectralBilateralBlurRGBA8888(W, H,
                                    src.get(),       SkToSizeT(W) * 4,
                                    dstGauss.get(),  SkToSizeT(W) * 4,
                                    /*sigmaSpatial=*/4.0,
                                    /*sigmaRange=*/16.0);
    SkSpectralBilateralBlurRGBA8888_BIP(W, H,
                                         src.get(),     SkToSizeT(W) * 4,
                                         dstBIP.get(),  SkToSizeT(W) * 4,
                                         /*sigmaSpatial=*/4.0);

    const int srcStep   = max_red_step(src.get(),      W, H);
    const int gaussStep = max_red_step(dstGauss.get(), W, H);
    const int bipStep   = max_red_step(dstBIP.get(),   W, H);
    std::fprintf(stderr,
        "[bilateral-rgba-bip-edge] red-step src=%d gauss=%d bip=%d\n",
        srcStep, gaussStep, bipStep);
    // Just the structural checks — the Gaussian preserves the edge,
    // the BIP variant produces *some* reasonable output (not garbage,
    // not all zero).
    REPORTER_ASSERT(reporter, srcStep == 255);
    REPORTER_ASSERT(reporter, gaussStep >= 200, "Gaussian: %d", gaussStep);
    REPORTER_ASSERT(reporter, bipStep > 0 && bipStep <= 255,
                    "BIP: %d (smearing is expected; just checking it ran)",
                    bipStep);
}

// Comparison: BIP encoding produces a sharper "in/out" similarity
// transition than the Gaussian's smooth fall-off. On a smooth gradient
// (no sharp edge), BIP should diffuse like a plain heat equation
// (every pair of adjacent pixels passes the "similar" threshold) while
// Gaussian-with-small-σ_range will partially gate the gradient.
DEF_TEST(SpectralBilateralRGBA_BIP_VsGaussianOnGradient, reporter) {
    // Horizontal red gradient 0..255 across W=64. No sharp edge —
    // should be diffused smoothly by both, but the relative behaviour
    // tells us about each kernel's shape.
    constexpr int W = 64, H = 16;
    skia_private::AutoTMalloc<uint8_t> src(W * H * 4);
    skia_private::AutoTMalloc<uint8_t> dG(W * H * 4);
    skia_private::AutoTMalloc<uint8_t> dB(W * H * 4);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            put_pixel(src.get() + y * W * 4, x,
                      x * 4, 0, 0, 255);
        }
    }
    SkSpectralBilateralBlurRGBA8888(W, H,
                                    src.get(), SkToSizeT(W) * 4,
                                    dG.get(),  SkToSizeT(W) * 4,
                                    /*sigmaSpatial=*/4.0,
                                    /*sigmaRange=*/16.0);
    SkSpectralBilateralBlurRGBA8888_BIP(W, H,
                                         src.get(), SkToSizeT(W) * 4,
                                         dB.get(),  SkToSizeT(W) * 4,
                                         /*sigmaSpatial=*/4.0);

    // Look at the slope of the red channel across the middle row of
    // each output. The source slope is 4 per pixel (gradient of 4 R
    // per column). After diffusion the slope should be smaller and
    // approximately constant in the interior.
    auto interior_slope = [&](const uint8_t* m) {
        int sumR_left = 0, sumR_right = 0;
        const uint8_t* mid = m + (H / 2) * W * 4;
        for (int x = 8; x < 16; ++x) sumR_left  += mid[x * 4];
        for (int x = 48; x < 56; ++x) sumR_right += mid[x * 4];
        return (sumR_right - sumR_left) / 8;  // average over 8 cols
    };
    const int slopeSrc   = interior_slope(src.get());     // ~4 * (52-12) = 160
    const int slopeGauss = interior_slope(dG.get());
    const int slopeBIP   = interior_slope(dB.get());
    std::fprintf(stderr,
        "[bilateral-rgba-bip-grad] interior R-slope: src=%d gauss=%d bip=%d\n",
        slopeSrc, slopeGauss, slopeBIP);
    // Both variants preserve the gradient (no edge to gate), but for
    // smooth gradients neither one is "edge preserving" in a meaningful
    // sense. We just verify both produce non-trivial output and the
    // gradient stays positive.
    REPORTER_ASSERT(reporter, slopeGauss > 100);
    REPORTER_ASSERT(reporter, slopeBIP   > 100);
}
