/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Spectral error-mode diagnostic.
 *
 * Idea: parity numbers tell us *how big* the error is. They do not tell us
 * *which modes* the error lives in. This test computes the residual between
 * the spectral DCT blur and a reference Gaussian, then projects that
 * residual onto the lattice Laplacian eigenbasis (DCT of the error) and
 * reports its energy distribution by band:
 *
 *   - DC mode (k=0, l=0): mass-conservation error.
 *   - Axis-aligned bands (k=0 or l=0): boundary-condition effects.
 *   - Low-frequency band (k+l < N/8): lattice vs continuous Laplacian mismatch.
 *   - Mid band (N/8 ≤ k+l < N/4): edge-ringing region.
 *   - High band (k+l ≥ N/4): aliasing / uint8 quantization.
 *
 * "Direct fiber belonging" — each error mode gets attributed to the physical
 * cause whose signature owns that band. This is the framework's
 * patch-shrinks-residual posture applied as a diagnostic rather than a gate.
 */

#include "include/private/base/SkTemplates.h"
#include "src/core/SkLatticeDCT.h"
#include "src/core/SkMask.h"
#include "src/core/SkSpectralBlur.h"
#include "tests/Test.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

void make_disk(uint8_t* m, int w, int h) {
    const double cx = (w - 1) * 0.5, cy = (h - 1) * 0.5;
    const double r  = std::min(w, h) * 0.4;
    for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
        const double d = std::hypot(x - cx, y - cy);
        m[y * w + x] = (d < r) ? 255 : 0;
    }
}

// Direct Gaussian (matches SpectralBlurParityTest's reference).
void gaussian_reference(const uint8_t* src, int srcW, int srcH,
                        uint8_t* dst, int dstW, int dstH,
                        int borderW, int borderH, double sigma) {
    const int kRadius = static_cast<int>(std::ceil(4.0 * sigma));
    const double k = 1.0 / (2.0 * sigma * sigma);

    skia_private::AutoTMalloc<double> g(2 * kRadius + 1);
    double gSum = 0;
    for (int t = -kRadius; t <= kRadius; ++t) {
        g[t + kRadius] = std::exp(-static_cast<double>(t * t) * k);
        gSum += g[t + kRadius];
    }
    for (int t = 0; t < 2 * kRadius + 1; ++t) g[t] /= gSum;

    auto srcAt = [&](int x, int y) -> double {
        const int sx = x - borderW, sy = y - borderH;
        if (sx < 0 || sx >= srcW || sy < 0 || sy >= srcH) return 0.0;
        return static_cast<double>(src[sy * srcW + sx]);
    };

    skia_private::AutoTMalloc<double> tmp(dstW * dstH);
    skia_private::AutoTMalloc<double> col(dstW * dstH);

    for (int y = 0; y < dstH; ++y)
    for (int x = 0; x < dstW; ++x) {
        double s = 0;
        for (int t = -kRadius; t <= kRadius; ++t) s += g[t + kRadius] * srcAt(x - t, y);
        tmp[y * dstW + x] = s;
    }
    for (int y = 0; y < dstH; ++y)
    for (int x = 0; x < dstW; ++x) {
        double s = 0;
        for (int t = -kRadius; t <= kRadius; ++t) {
            const int yy = y - t;
            if (yy >= 0 && yy < dstH) s += g[t + kRadius] * tmp[yy * dstW + x];
        }
        col[y * dstW + x] = s;
    }
    for (int i = 0; i < dstW * dstH; ++i) {
        const double v = std::round(col[i]);
        dst[i] = (v < 0) ? 0 : (v > 255) ? 255 : static_cast<uint8_t>(v);
    }
}

struct ModeBands {
    double dc;             // (0, 0)
    double axisX;          // l == 0 except (0,0)
    double axisY;          // k == 0 except (0,0)
    double low;            // k+l in (0, N/8)
    double mid;            // [N/8, N/4)
    double high;           // [N/4, ...)
    double total;
};

// Sum |error_dct[k,l]|² in each band. N := max(W, H) for the band thresholds.
ModeBands accumulate_bands(const double* errDct, int W, int H) {
    ModeBands b{};
    const int N    = std::max(W, H);
    const int low  = N / 8;
    const int mid  = N / 4;
    for (int l = 0; l < H; ++l) {
        for (int k = 0; k < W; ++k) {
            const double e = errDct[l * W + k];
            const double e2 = e * e;
            b.total += e2;
            if (k == 0 && l == 0) {
                b.dc += e2;
            } else if (l == 0) {
                b.axisX += e2;
            } else if (k == 0) {
                b.axisY += e2;
            } else {
                const int s = k + l;
                if      (s <  low) b.low  += e2;
                else if (s <  mid) b.mid  += e2;
                else               b.high += e2;
            }
        }
    }
    return b;
}

void report_bands(const char* label, double sigma, int dstW, int dstH,
                  const ModeBands& b) {
    auto pct = [&](double x) {
        return b.total > 0 ? 100.0 * x / b.total : 0.0;
    };
    std::fprintf(stderr,
        "[error-modes] %-12s  σ=%4.1f  %dx%d  total-L²=%.4g\n"
        "                DC=%6.2f%%  axisX=%5.2f%%  axisY=%5.2f%%  "
        "low=%5.2f%%  mid=%5.2f%%  high=%5.2f%%\n",
        label, sigma, dstW, dstH, std::sqrt(b.total),
        pct(b.dc), pct(b.axisX), pct(b.axisY),
        pct(b.low), pct(b.mid), pct(b.high));
}

void diagnose(const char* label, double sigma, int srcW, int srcH) {
    skia_private::AutoTMalloc<uint8_t> srcImg(srcW * srcH);
    make_disk(srcImg.get(), srcW, srcH);

    SkMask srcMask(srcImg.get(),
                   SkIRect::MakeWH(srcW, srcH),
                   SkToU32(srcW),
                   SkMask::kA8_Format);

    SkMaskBuilder dst;
    SkSpectralMaskBlurA8_DCT(sigma, sigma, srcMask, &dst);
    const int dW = dst.fBounds.width();
    const int dH = dst.fBounds.height();
    const int bW = (dW - srcW) / 2;
    const int bH = (dH - srcH) / 2;

    skia_private::AutoTMalloc<uint8_t> ref(dW * dH);
    gaussian_reference(srcImg.get(), srcW, srcH, ref.get(),
                       dW, dH, bW, bH, sigma);

    // Pixel-domain error (signed, in float) and its DCT.
    skia_private::AutoTMalloc<double> err(dW * dH);
    skia_private::AutoTMalloc<double> errDct(dW * dH);
    for (int i = 0; i < dW * dH; ++i) {
        err[i] = static_cast<double>(dst.image()[i])
               - static_cast<double>(ref[i]);
    }
    SkDCT2_2d(err.get(), errDct.get(), dW, dH);

    const ModeBands b = accumulate_bands(errDct.get(), dW, dH);
    report_bands(label, sigma, dW, dH, b);

    SkMaskBuilder::FreeImage(dst.image());
}

}  // namespace

DEF_TEST(SpectralBlurErrorModes, /*reporter*/ unused) {
    (void)unused;
    diagnose("disk32",   2.0,  32,  32);
    diagnose("disk64",   2.0,  64,  64);
    diagnose("disk64s4", 4.0,  64,  64);
    diagnose("disk128",  4.0, 128, 128);
    diagnose("disk128s8",8.0, 128, 128);
}
