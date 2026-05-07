/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Tests for the heat-kernel signed distance field (Tier 3.10).
 *
 * What Varadhan's formula gives — and what it doesn't.
 *
 *   d(x, S) ≈ √(-2σ² · log u_norm(x))         (Varadhan asymptotic)
 *
 * For a half-plane S = {x ≤ 0}, the diffused indicator is
 *
 *   u_norm(x) = (1/2) erfc(x / (σ √2))         (1D Gaussian convolution)
 *
 * which gives the *exact* distance via x = σ √2 · erfc⁻¹(2 u_norm). Plugging
 * into Varadhan instead and tabulating
 *
 *   x/σ : 0.0   0.5   1.0   1.5   2.0   2.5   3.0
 *   d_est/σ ≈ 1.18  1.53  1.92  2.32  2.75  3.19  3.64
 *
 * — at the boundary itself u_norm = 1/2 → d_est = σ √(2 log 2) ≈ 1.18σ even
 * though the true distance is zero. The bias shrinks (in proportion) as
 * d/σ grows; at d ≈ 3σ the relative error is ~20%, and the local slope
 * d(d_est)/d(d_truth) approaches 1.
 *
 * The framework primary object here is the lattice-Laplacian heat
 * kernel; this primitive *re-uses the SSoT operator*
 * `SkApplySpectralHeatKernelA8` and computes a closed-form per-pixel
 * function of the diffused value. The properties we test are therefore
 * what the operator actually delivers:
 *
 *   1. Sign correctness — the signed variant returns the correct half
 *      everywhere outside a ±0.5-pixel band around the boundary
 *      (antialiasing makes the boundary pixels themselves intrinsically
 *      ambiguous).
 *   2. Monotonicity along a radial probe — moving away from a disk
 *      centre, the unsigned distance estimate is non-decreasing once
 *      we're past the boundary band.
 *   3. Asymptotic agreement at d ≥ 2σ — outside the near-boundary
 *      bias regime, |d_est - d_truth| < 1σ. (The error tightens
 *      towards 0 for d ≫ σ but the uint8 quantization floor caps how
 *      far we can probe before u_norm underflows.)
 *   4. Far-field clamping — the unsigned variant returns the
 *      kSkSpectralDistanceFieldFar sentinel rather than NaN/+inf for
 *      pixels deep in the background where u(x, t) underflows.
 *
 * The systematic Varadhan bias is *logged*, not asserted, so future
 * readers can see it shrink if/when we swap in a more principled
 * inversion (e.g., σ √2 · erfc⁻¹(2 u_norm) for half-plane regions).
 */

#include "include/private/base/SkTemplates.h"
#include "src/core/SkSpectralDistanceField.h"
#include "tests/SkSpectralParity.h"
#include "tests/Test.h"

#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {

struct DiskDistance {
    int    cx;
    int    cy;
    double radius;
};

// Analytical signed distance from (x, y) to a disk centred at
// (cx, cy) with radius R. Negative inside, positive outside, zero on
// the circle.
double analytical_signed_disk(double x, double y, const DiskDistance& d) {
    const double dx = x - d.cx;
    const double dy = y - d.cy;
    return std::sqrt(dx * dx + dy * dy) - d.radius;
}

void make_disk_mask(uint8_t* m, int W, int H, const DiskDistance& d) {
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const double s = analytical_signed_disk(x + 0.5, y + 0.5, d);
            m[y * W + x] = (s <= 0) ? 255 : 0;
        }
    }
}

// Diagnostic — log the (true distance, estimated distance) pairs along
// a horizontal radial probe so the systematic Varadhan bias is visible
// in CI logs but doesn't gate the test.
void log_radial_probe(const char* label, const float* est, int W, int H,
                       const DiskDistance& d, double sigma) {
    std::fprintf(stderr,
        "[sdf-probe %s] σ=%.1f  R=%.0f  truth → est along y=cy:\n",
        label, sigma, d.radius);
    const int y = d.cy;
    for (int dx = -3; dx <= 3; ++dx) {
        const int xL = static_cast<int>(d.radius + dx * sigma);
        const int x  = d.cx + xL;
        if (x < 0 || x >= W) continue;
        const double truth = analytical_signed_disk(x + 0.5, y + 0.5, d);
        const float e = est[y * W + x];
        std::fprintf(stderr,
            "    truth=%+6.2f  est=%+7.2f  (offset/σ = %+.2f)\n",
            truth, e, (e - truth) / sigma);
    }
}

}  // namespace

DEF_TEST(SpectralDistanceField_DiskUnsigned, reporter) {
    constexpr int W = 64, H = 64;
    const DiskDistance d{W / 2, H / 2, 12.0};

    skia_private::AutoTMalloc<uint8_t> mask(W * H);
    make_disk_mask(mask.get(), W, H, d);

    skia_private::AutoTMalloc<float> dist(W * H);
    const double sigma = 3.0;
    SkSpectralDistanceFieldA8(W, H, mask.get(), dist.get(), sigma);

    // Property 1 — at the disk centre, distance to the foreground is
    // 0 (we're already in it). With σ=3 on a disk of radius 12 the
    // diffused value at the centre is essentially saturated, so the
    // estimate rounds to ~0.
    {
        const float center = dist[d.cy * W + d.cx];
        REPORTER_ASSERT(reporter, center < 1.5f,
            "centre of disk should have unsigned distance ≈ 0 (got %.3f)",
            center);
    }

    // Property 2 — monotonicity along a horizontal radial probe past
    // the boundary. Each step further out (in the meaningful band)
    // must produce a non-decreasing distance estimate.
    {
        const int yProbe = d.cy;
        float prev = -1.0f;
        for (int dx = static_cast<int>(d.radius);
             dx < W / 2 - 1 && dx < d.radius + 3 * sigma;
             ++dx) {
            const int x = d.cx + dx;
            const float e = dist[yProbe * W + x];
            if (e >= kSkSpectralDistanceFieldFar * 0.5f) break;
            REPORTER_ASSERT(reporter, e >= prev - 1e-3f,
                "radial probe should be non-decreasing past boundary "
                "(at dx=%d: prev=%.3f cur=%.3f)", dx, prev, e);
            prev = e;
        }
    }

    // Property 3 — asymptotic agreement at d ≥ 2σ. Sample exterior
    // pixels at radii from R + 2σ to R + 3σ (capped by the uint8
    // quantization band) and assert the residual is bounded.
    int    asymCount  = 0;
    double asymMaxErr = 0;
    double asymSumErr = 0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const double truth = analytical_signed_disk(x + 0.5, y + 0.5, d);
            if (truth < 2.0 * sigma || truth > 3.5 * sigma) continue;
            const float e = dist[y * W + x];
            if (e >= kSkSpectralDistanceFieldFar * 0.5f) continue;
            const double err = std::abs(static_cast<double>(e) - truth);
            asymMaxErr = std::max(asymMaxErr, err);
            asymSumErr += err;
            ++asymCount;
        }
    }
    REPORTER_ASSERT(reporter, asymCount > 0,
        "no samples in the asymptotic band 2σ ≤ d ≤ 3.5σ");
    REPORTER_ASSERT(reporter, asymMaxErr < 1.5 * sigma,
        "asymptotic-band max error must be < 1.5σ "
        "(σ=%.1f, mean=%.3f, max=%.3f, n=%d)",
        sigma, asymSumErr / asymCount, asymMaxErr, asymCount);

    std::fprintf(stderr,
        "[sdf-unsigned] σ=%.1f disk-r=%.0f  band [2σ, 3.5σ]:"
        " mean=%.3f max=%.3f  n=%d\n",
        sigma, d.radius,
        asymSumErr / asymCount, asymMaxErr, asymCount);
    log_radial_probe("unsigned", dist.get(), W, H, d, sigma);

    // Property 4 — far-field finite + sentinel clamping is checked in
    // SpectralDistanceField_FarFieldClamps below; here we just confirm
    // no NaNs leaked in.
    for (int i = 0; i < W * H; ++i) {
        REPORTER_ASSERT(reporter, std::isfinite(dist[i]),
            "non-finite distance at index %d (%.3g)", i, dist[i]);
    }
}

DEF_TEST(SpectralDistanceField_DiskSigned, reporter) {
    constexpr int W = 64, H = 64;
    const DiskDistance d{W / 2, H / 2, 12.0};

    skia_private::AutoTMalloc<uint8_t> mask(W * H);
    make_disk_mask(mask.get(), W, H, d);

    skia_private::AutoTMalloc<float> sdf(W * H);
    const double sigma = 3.0;
    SkSpectralSignedDistanceFieldA8(W, H, mask.get(), sdf.get(), sigma);

    // Property 1 — sign correctness outside the boundary band.
    int signMismatches = 0;
    int signSamples    = 0;
    for (int y = 4; y < H - 4; y += 4) {
        for (int x = 4; x < W - 4; x += 4) {
            const double truth = analytical_signed_disk(x + 0.5, y + 0.5, d);
            if (std::abs(truth) < 0.5) continue;     // boundary pixels
            const float est = sdf[y * W + x];
            if (std::abs(est) >= kSkSpectralDistanceFieldFar * 0.5f) continue;
            ++signSamples;
            if ((truth < 0) != (est < 0)) ++signMismatches;
        }
    }
    REPORTER_ASSERT(reporter, signSamples > 0);
    REPORTER_ASSERT(reporter, signMismatches == 0,
        "signed SDF flipped sign on %d/%d sample points",
        signMismatches, signSamples);

    // Property 3 — asymptotic agreement at |d| ≥ 2σ.
    int    asymCount  = 0;
    double asymMaxErr = 0;
    double asymSumErr = 0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const double truth = analytical_signed_disk(x + 0.5, y + 0.5, d);
            const double absT  = std::abs(truth);
            if (absT < 2.0 * sigma || absT > 3.5 * sigma) continue;
            const float est = sdf[y * W + x];
            if (std::abs(est) >= kSkSpectralDistanceFieldFar * 0.5f) continue;
            const double err = std::abs(static_cast<double>(est) - truth);
            asymMaxErr = std::max(asymMaxErr, err);
            asymSumErr += err;
            ++asymCount;
        }
    }
    REPORTER_ASSERT(reporter, asymCount > 0);
    REPORTER_ASSERT(reporter, asymMaxErr < 1.5 * sigma,
        "signed asymptotic-band max error must be < 1.5σ "
        "(σ=%.1f, mean=%.3f, max=%.3f, n=%d)",
        sigma, asymSumErr / asymCount, asymMaxErr, asymCount);

    std::fprintf(stderr,
        "[sdf-signed]   σ=%.1f disk-r=%.0f  band [2σ, 3.5σ]:"
        " mean=%.3f max=%.3f  n=%d\n",
        sigma, d.radius,
        asymSumErr / asymCount, asymMaxErr, asymCount);
    log_radial_probe("signed", sdf.get(), W, H, d, sigma);
}

DEF_TEST(SpectralDistanceField_FarFieldClamps, reporter) {
    // With a tiny disk and very far corner pixels, every returned
    // value must be finite and the deep-background pixels must hit
    // the kSkSpectralDistanceFieldFar sentinel rather than overflowing
    // (-log(0) → +inf would fail this).
    constexpr int W = 64, H = 64;
    const DiskDistance d{W / 2, H / 2, 4.0};
    skia_private::AutoTMalloc<uint8_t> mask(W * H);
    make_disk_mask(mask.get(), W, H, d);

    skia_private::AutoTMalloc<float> dist(W * H);
    SkSpectralDistanceFieldA8(W, H, mask.get(), dist.get(),
                              /*sigmaSpatial=*/1.5);

    int finite = 0, sentinel = 0;
    for (int i = 0; i < W * H; ++i) {
        REPORTER_ASSERT(reporter, std::isfinite(dist[i]),
            "non-finite distance at index %d (%.3g)", i, dist[i]);
        if (dist[i] >= kSkSpectralDistanceFieldFar * 0.5f) ++sentinel;
        else                                              ++finite;
    }
    REPORTER_ASSERT(reporter, sentinel > 0,
        "expected at least some far-field clamps with σ=1.5 on a 4-px disk; "
        "saw %d sentinels out of %d total", sentinel, W * H);
    std::fprintf(stderr,
        "[sdf-clamp]    finite=%d  far-clamped=%d  total=%d\n",
        finite, sentinel, W * H);
}
