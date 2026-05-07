/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Lattice-Laplacian heat-equation mask blur. See SkSpectralBlur.h.
 */

#include "src/core/SkSpectralBlur.h"

#include "include/core/SkScalar.h"
#include "include/private/base/SkMalloc.h"
#include "include/private/base/SkTemplates.h"
#include "include/private/base/SkTo.h"
#include "src/base/SkVx.h"
#include "src/core/SkMask.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

// One Forward Euler pass, interior row only (y in [1, h-2], w >= 2).
// Update rule: u_new[y,x] = (up + down + left + right) / 4. SIMD over the
// interior x range; scalar fix-ups at x=0 and x=w-1 (Dirichlet BC = 0).
void heat_row_interior(const uint8_t* upR,
                       const uint8_t* curR,
                       const uint8_t* downR,
                       uint8_t* dstR,
                       int w) {
    SkASSERT(upR && curR && downR && dstR);
    SkASSERT(w >= 2);

    // x=0: left neighbour is 0 (off-grid).
    dstR[0] = SkToU8((upR[0] + downR[0] + 0 + curR[1]) >> 2);

    int x = 1;
    for (; x + 16 <= w - 1; x += 16) {
        auto vU = skvx::cast<uint16_t>(skvx::byte16::Load(upR + x));
        auto vD = skvx::cast<uint16_t>(skvx::byte16::Load(downR + x));
        auto vL = skvx::cast<uint16_t>(skvx::byte16::Load(curR + x - 1));
        auto vR = skvx::cast<uint16_t>(skvx::byte16::Load(curR + x + 1));
        skvx::cast<uint8_t>((vU + vD + vL + vR) >> 2).store(dstR + x);
    }
    for (; x < w - 1; ++x) {
        dstR[x] = SkToU8((upR[x] + downR[x] + curR[x - 1] + curR[x + 1]) >> 2);
    }

    // x=w-1: right neighbour is 0 (off-grid).
    dstR[w - 1] = SkToU8((upR[w - 1] + downR[w - 1] + curR[w - 2] + 0) >> 2);
    SkASSERT(x == w - 1);
}

// Boundary row: top (otherR == src+w) or bottom (otherR == src+(h-2)*w).
// One out-of-grid neighbour is 0; the other is otherR. Scalar — boundary rows
// are always fewer than interior rows, so the SIMD ROI is the interior loop.
void heat_row_boundary(const uint8_t* curR,
                       const uint8_t* otherR,   // nullptr ⇒ also off-grid
                       uint8_t* dstR,
                       int w) {
    SkASSERT(curR && dstR);
    SkASSERT(w >= 1);
    for (int x = 0; x < w; ++x) {
        const int other = otherR ? otherR[x] : 0;
        const int left  = (x > 0)     ? curR[x - 1] : 0;
        const int right = (x < w - 1) ? curR[x + 1] : 0;
        dstR[x] = SkToU8((other + 0 + left + right) >> 2);
    }
}

// One full diffusion pass over the (w x h) grid. src must not alias dst.
void heat_pass(const uint8_t* src, uint8_t* dst, int w, int h) {
    SkASSERT(src && dst && src != dst);
    SkASSERT(w > 0 && h > 0);

    if (h == 1) {
        heat_row_boundary(src, nullptr, dst, w);
        return;
    }
    if (w == 1) {
        // Vertical strip: horizontal neighbours are always off-grid (0).
        for (int y = 0; y < h; ++y) {
            const int up   = (y > 0)     ? src[y - 1] : 0;
            const int down = (y < h - 1) ? src[y + 1] : 0;
            dst[y] = SkToU8((up + down) >> 2);
        }
        SkASSERT(h > 0);
        return;
    }

    heat_row_boundary(src, src + w, dst, w);                              // top
    for (int y = 1; y < h - 1; ++y) {
        heat_row_interior(src + (y - 1) * w,
                          src + y * w,
                          src + (y + 1) * w,
                          dst + y * w, w);
    }
    heat_row_boundary(src + (h - 1) * w, src + (h - 2) * w,
                      dst + (h - 1) * w, w);                              // bottom
}

// Forward Euler at Δt = 1/4 → total diffusion time t = passes/4. Heat kernel
// e^{-tL} matches Gaussian with σ² = 2t in the small-k limit, so for a target
// σ we want passes = 2σ². Round up so we never under-blur the requested σ.
int passes_for_sigma(double sigmaW, double sigmaH) {
    SkASSERT(sigmaW >= 1.0 || sigmaH >= 1.0);
    const double sigma  = std::sqrt(std::max(sigmaW, 1.0) * std::max(sigmaH, 1.0));
    const int    passes = SkScalarCeilToInt(SkDoubleToScalar(2.0 * sigma * sigma));
    SkASSERT(passes >= 1);
    return std::max(passes, 1);
}

void blit_src_into_dst_center(const SkMask& src, SkMaskBuilder* dst,
                              int borderW, int borderH) {
    SkASSERT(dst != nullptr && dst->image() != nullptr);
    SkASSERT(src.fImage != nullptr);
    const int srcW = src.fBounds.width();
    const int srcH = src.fBounds.height();
    const int dstW = dst->fBounds.width();
    const int dstH = dst->fBounds.height();
    sk_bzero(dst->image(), SkToSizeT(dstW) * SkToSizeT(dstH));
    for (int y = 0; y < srcH; ++y) {
        std::memcpy(dst->image() + (y + borderH) * dstW + borderW,
                    src.fImage + SkToSizeT(y) * src.fRowBytes,
                    SkToSizeT(srcW));
    }
}

}  // namespace

SkIPoint SkSpectralMaskBlurA8(double sigmaW,
                              double sigmaH,
                              const SkMask& src,
                              SkMaskBuilder* dst) {
    SkASSERT(dst != nullptr);
    SkASSERT(src.fFormat == SkMask::kA8_Format);

    const int borderW = SkScalarCeilToInt(SkDoubleToScalar(sigmaW * 3.0));
    const int borderH = SkScalarCeilToInt(SkDoubleToScalar(sigmaH * 3.0));

    *dst = SkMaskBuilder::PrepareDestination(borderW, borderH, src);
    if (src.fImage == nullptr) {
        return {borderW, borderH};
    }
    if (dst->fImage == nullptr) {
        dst->bounds().setEmpty();
        return {0, 0};
    }

    const int dstW = dst->fBounds.width();
    const int dstH = dst->fBounds.height();
    SkASSERT(dstW > 0 && dstH > 0);

    blit_src_into_dst_center(src, dst, borderW, borderH);

    const int    passes = passes_for_sigma(sigmaW, sigmaH);
    const size_t N      = SkToSizeT(dstW) * SkToSizeT(dstH);
    skia_private::AutoTMalloc<uint8_t> scratch(N);
    uint8_t* a = dst->image();
    uint8_t* b = scratch.get();

    for (int p = 0; p < passes; ++p) {
        heat_pass(a, b, dstW, dstH);
        std::swap(a, b);
    }

    // Final result is in 'a'. If 'a' is the scratch, copy back.
    if (a != dst->image()) {
        std::memcpy(dst->image(), a, N);
    }

    return {borderW, borderH};
}
