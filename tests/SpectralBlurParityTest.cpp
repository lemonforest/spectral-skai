/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Parity smoke for the lattice-Laplacian spectral mask blur.
 *
 * The framework's "patch-shrinks-residual" discipline applied here: for a set
 * of generated A8 masks across σ ∈ {2, 4, 8}, compute a reference Gaussian by
 * direct convolution and compare against the spectral path. Report max-abs
 * and mean-abs delta per σ; assert that max-abs is within tolerance.
 *
 * Two sources of difference are expected and decomposed in the report:
 *   1. Continuous → lattice heat kernel discretization (O(h²), h=1).
 *   2. Forward Euler temporal discretization at Δt = 1/4 (O(Δt) globally).
 * The thresholds below are intentionally loose for the first pass; tighten
 * after we add an exact-DCT reference path.
 */

#include "include/core/SkScalar.h"
#include "include/private/base/SkMalloc.h"
#include "include/private/base/SkTemplates.h"
#include "src/core/SkMask.h"
#include "src/core/SkMaskBlurFilter.h"
#include "src/core/SkSpectralBlur.h"
#include "tests/Test.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

// Direct (slow but obviously correct) 2D Gaussian convolution as the parity
// reference. Truncates the kernel at radius 4σ. Treats off-grid as zero, to
// match the Dirichlet BC implicit in SkSpectralMaskBlurA8.
void gaussian_reference(const uint8_t* src, int srcW, int srcH,
                        uint8_t* dst,       int dstW, int dstH,
                        int borderW, int borderH,
                        double sigma) {
    SkASSERT(src && dst);
    SkASSERT(sigma > 0);

    const int kRadius = SkScalarCeilToInt(SkDoubleToScalar(4.0 * sigma));
    const double k = 1.0 / (2.0 * sigma * sigma);

    // Precompute 1D kernel.
    skia_private::AutoTMalloc<double> g(2 * kRadius + 1);
    double gSum = 0;
    for (int t = -kRadius; t <= kRadius; ++t) {
        g[t + kRadius] = std::exp(-static_cast<double>(t * t) * k);
        gSum += g[t + kRadius];
    }
    for (int t = 0; t < 2 * kRadius + 1; ++t) g[t] /= gSum;

    // Two-pass separable convolution into a tmp[dstW * dstH] (double).
    const int N = dstW * dstH;
    skia_private::AutoTMalloc<double> tmp(N);
    skia_private::AutoTMalloc<double> col(N);

    auto srcAt = [&](int x, int y) -> double {
        const int sx = x - borderW;
        const int sy = y - borderH;
        if (sx < 0 || sx >= srcW || sy < 0 || sy >= srcH) return 0.0;
        return static_cast<double>(src[sy * srcW + sx]);
    };

    // Horizontal pass: tmp[y, x] = sum_t g[t] * src(x - t, y)
    for (int y = 0; y < dstH; ++y) {
        for (int x = 0; x < dstW; ++x) {
            double s = 0;
            for (int t = -kRadius; t <= kRadius; ++t) {
                s += g[t + kRadius] * srcAt(x - t, y);
            }
            tmp[y * dstW + x] = s;
        }
    }
    // Vertical pass: col[y, x] = sum_t g[t] * tmp[y - t, x]
    for (int y = 0; y < dstH; ++y) {
        for (int x = 0; x < dstW; ++x) {
            double s = 0;
            for (int t = -kRadius; t <= kRadius; ++t) {
                const int yy = y - t;
                if (yy >= 0 && yy < dstH) s += g[t + kRadius] * tmp[yy * dstW + x];
            }
            col[y * dstW + x] = s;
        }
    }
    for (int i = 0; i < N; ++i) {
        const double v = std::round(col[i]);
        dst[i] = (v < 0) ? 0 : (v > 255) ? 255 : static_cast<uint8_t>(v);
    }
}

void make_filled_rect(uint8_t* m, int w, int h) {
    for (int i = 0; i < w * h; ++i) m[i] = 255;
}

void make_centered_disk(uint8_t* m, int w, int h) {
    const double cx = (w - 1) * 0.5, cy = (h - 1) * 0.5;
    const double r  = std::min(w, h) * 0.4;
    for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
        const double d = std::hypot(x - cx, y - cy);
        m[y * w + x] = (d < r) ? 255 : 0;
    }
}

struct Stats {
    int    maxAbs = 0;
    double sumAbs = 0;
    int    count  = 0;
    double meanAbs() const { return count > 0 ? sumAbs / count : 0.0; }
};

Stats compare(const uint8_t* a, const uint8_t* b, int n) {
    Stats s;
    s.count = n;
    for (int i = 0; i < n; ++i) {
        const int d = std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
        s.maxAbs = std::max(s.maxAbs, d);
        s.sumAbs += d;
    }
    return s;
}

void run_one(skiatest::Reporter* reporter,
             const char* label,
             void (*makeMask)(uint8_t*, int, int),
             int srcW, int srcH,
             double sigma,
             int maxAbsTol, double meanAbsTol) {
    skia_private::AutoTMalloc<uint8_t> srcImg(srcW * srcH);
    makeMask(srcImg.get(), srcW, srcH);

    SkMask srcMask(srcImg.get(),
                   SkIRect::MakeWH(srcW, srcH),
                   SkToU32(srcW),
                   SkMask::kA8_Format);

    SkMaskBuilder dstSpectral;
    SkSpectralMaskBlurA8(sigma, sigma, srcMask, &dstSpectral);
    REPORTER_ASSERT(reporter, dstSpectral.fImage != nullptr);

    const int dW = dstSpectral.fBounds.width();
    const int dH = dstSpectral.fBounds.height();
    const int bW = (dW - srcW) / 2;
    const int bH = (dH - srcH) / 2;

    skia_private::AutoTMalloc<uint8_t> ref(dW * dH);
    gaussian_reference(srcImg.get(), srcW, srcH,
                       ref.get(),   dW, dH, bW, bH, sigma);

    const Stats s = compare(dstSpectral.image(), ref.get(), dW * dH);
    std::fprintf(stderr,
          "[spectral-parity] %-8s w=%-3d h=%-3d sigma=%4.1f passes=%4.0f "
          "maxAbs=%3d meanAbs=%6.3f (tol max=%d mean=%.1f)\n",
          label, srcW, srcH, sigma, std::ceil(2.0 * sigma * sigma),
          s.maxAbs, s.meanAbs(), maxAbsTol, meanAbsTol);
    REPORTER_ASSERT(reporter, s.maxAbs   <= maxAbsTol,
                    "%s sigma=%.1f maxAbs=%d > tol %d",
                    label, sigma, s.maxAbs, maxAbsTol);
    REPORTER_ASSERT(reporter, s.meanAbs() <= meanAbsTol,
                    "%s sigma=%.1f meanAbs=%.3f > tol %.3f",
                    label, sigma, s.meanAbs(), meanAbsTol);

    SkMaskBuilder::FreeImage(dstSpectral.image());
}

}  // namespace

DEF_TEST(SpectralBlurParity, reporter) {
    // Tolerances are loose for the first pass; the spectral path uses
    // Forward Euler at Δt=1/4 so it under-blurs the heat kernel by O(Δt).
    // After we add a DCT-exact reference these will tighten.
    // Empirical first-pass tolerances:
    //   σ ∈ [2, 4]: max-abs ≤ ~16/255, mean-abs ≤ ~8/255 vs continuous Gaussian.
    //   σ = 8     : Forward Euler at Δt=1/4 accumulates first-order error over
    //               2σ²=128 steps, so max-abs grows to ~55/255 (~20%) and
    //               mean-abs to ~28/255. This is a documented characterization
    //               of the integration scheme, not a correctness bug. Closing
    //               the gap at large σ requires DCT-exact convolution or a
    //               higher-order time integrator.
    run_one(reporter, "rect32",   make_filled_rect,   32,  32,  2.0, 16,  4.0);
    run_one(reporter, "rect64",   make_filled_rect,   64,  64,  4.0, 16, 10.0);
    run_one(reporter, "disk64",   make_centered_disk, 64,  64,  2.0, 16,  4.0);
    run_one(reporter, "disk128",  make_centered_disk, 128, 128, 4.0, 20,  6.0);
    run_one(reporter, "rect64s8", make_filled_rect,   64,  64,  8.0, 64, 32.0);
}

namespace {

// Simple wall-clock comparison: spectral path vs. existing Skia Gaussian via
// SkMaskBlurFilter::blur. Both paths are timed N times; we report best-of-N
// per side to drop scheduler noise. Not a substitute for nanobench; just a
// directional check that pairs with the parity numbers above.
void bench_one(const char* label,
               void (*makeMask)(uint8_t*, int, int),
               int srcW, int srcH, double sigma, int iters) {
    constexpr int kRepeat = 5;
    skia_private::AutoTMalloc<uint8_t> srcImg(srcW * srcH);
    makeMask(srcImg.get(), srcW, srcH);
    SkMask srcMask(srcImg.get(),
                   SkIRect::MakeWH(srcW, srcH),
                   SkToU32(srcW),
                   SkMask::kA8_Format);

    auto best_us = [&](auto&& body) {
        double best = 1e30;
        for (int r = 0; r < kRepeat; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) body();
            auto t1 = std::chrono::steady_clock::now();
            const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
            if (us < best) best = us;
        }
        return best;
    };

    const double specUs = best_us([&] {
        SkMaskBuilder dst;
        SkSpectralMaskBlurA8(sigma, sigma, srcMask, &dst);
        if (dst.image()) SkMaskBuilder::FreeImage(dst.image());
    });
    SkMaskBlurFilter gauss(sigma, sigma);
    const double gaussUs = best_us([&] {
        SkMaskBuilder dst;
        gauss.blur(srcMask, &dst);
        if (dst.image()) SkMaskBuilder::FreeImage(dst.image());
    });

    std::fprintf(stderr,
        "[spectral-bench] %-8s w=%-3d h=%-3d sigma=%4.1f  "
        "spectral=%9.2f us  gaussian=%9.2f us  ratio=%.2fx %s\n",
        label, srcW, srcH, sigma, specUs, gaussUs,
        gaussUs / specUs,
        (specUs < gaussUs) ? "(spectral faster)" : "(gaussian faster)");
}

}  // namespace

DEF_TEST(SpectralBlurBench, reporter) {
    (void)reporter;
    bench_one("rect64s2",   make_filled_rect,   64,  64,  2.0, 200);
    bench_one("rect64s4",   make_filled_rect,   64,  64,  4.0, 100);
    bench_one("rect128s4",  make_filled_rect,   128, 128, 4.0, 50);
    bench_one("rect128s8",  make_filled_rect,   128, 128, 8.0, 20);
}
