/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Anisotropic diffusion (Perona-Malik 1990) on the image lattice. See
 * SkSpectralBilateral.h for the operator and parameterization.
 */

#include "src/core/SkSpectralBilateral.h"

#include "include/core/SkScalar.h"
#include "include/private/base/SkMalloc.h"
#include "include/private/base/SkTemplates.h"
#include "include/private/base/SkTo.h"
#include "src/core/SkMask.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

// Δt = 1/4 — the same max-stable timestep as the linear heat equation on a
// 4-neighbour stencil. State-dependent weights w_ij ≤ 1 only tighten
// stability, so 1/4 stays correct.
constexpr double kDeltaT = 0.25;

// Range kernel as a 511-entry table indexed by (Δ + 255) for Δ ∈ [-255, +255].
// Caller-owned storage; one fill per blur (cheap — 511 std::exp calls).
void make_weight_table(double sigmaRange, double* table) {
    SkASSERT(sigmaRange > 0);
    const double inv2 = 1.0 / (2.0 * sigmaRange * sigmaRange);
    for (int d = -255; d <= 255; ++d) {
        table[d + 255] = std::exp(-static_cast<double>(d * d) * inv2);
    }
}

// One Forward Euler pass:
//   u_new = u + Δt · ∑_n w_n · (u_n - u)
// where w_n = exp(-(u - u_n)² / (2σ_range²)) is read from the table.
//
// Boundary condition: missing neighbour = 0 (Dirichlet), matching
// SkSpectralMaskBlurA8_FwdEuler. At large σ_range the operator reduces
// to plain heat equation and the two paths agree pixel-for-pixel; for
// graphics callers, the dst is already zero outside the source mask
// (3σ-border halo), so "missing = 0" matches the conceptual extent of
// the data. (Neumann/Mass-conserving BC would be cleaner for a
// stand-alone bilateral filter but breaks compatibility with the
// existing blur path; that's a separate decision tracked in
// SPECTRAL_PROGRESS.md §8.)
void bilateral_pass(const uint8_t* src, uint8_t* dst, int w, int h,
                    const double* weightTable) {
    SkASSERT(src && dst && src != dst);
    SkASSERT(w > 0 && h > 0);

    for (int y = 0; y < h; ++y) {
        const uint8_t* up   = (y > 0)     ? src + (y - 1) * w : nullptr;
        const uint8_t* dn   = (y < h - 1) ? src + (y + 1) * w : nullptr;
        const uint8_t* curR = src + y * w;
        uint8_t*       dstR = dst + y * w;

        for (int x = 0; x < w; ++x) {
            const int u_i  = curR[x];
            const int u_up = up   ? up[x] : 0;
            const int u_dn = dn   ? dn[x] : 0;
            const int u_lf = (x > 0)     ? curR[x - 1] : 0;
            const int u_rt = (x < w - 1) ? curR[x + 1] : 0;

            const double w_up = weightTable[u_up - u_i + 255];
            const double w_dn = weightTable[u_dn - u_i + 255];
            const double w_lf = weightTable[u_lf - u_i + 255];
            const double w_rt = weightTable[u_rt - u_i + 255];

            const double flux = w_up * (u_up - u_i)
                              + w_dn * (u_dn - u_i)
                              + w_lf * (u_lf - u_i)
                              + w_rt * (u_rt - u_i);

            const double v = u_i + kDeltaT * flux;
            const int    iv = (v < 0.0) ? 0 : (v > 255.0) ? 255
                                        : static_cast<int>(std::round(v));
            dstR[x] = static_cast<uint8_t>(iv);
        }
    }
}

int passes_for_sigma(double sigmaSpatial) {
    SkASSERT(sigmaSpatial >= 0);
    const int passes = SkScalarCeilToInt(SkDoubleToScalar(2.0 * sigmaSpatial * sigmaSpatial));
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

SkIPoint SkSpectralBilateralBlurA8(double sigmaSpatial,
                                   double sigmaRange,
                                   const SkMask& src,
                                   SkMaskBuilder* dst) {
    SkASSERT(dst != nullptr);
    SkASSERT(src.fFormat == SkMask::kA8_Format);
    SkASSERT(sigmaSpatial >= 0);
    SkASSERT(sigmaRange > 0);

    const int borderW = SkScalarCeilToInt(SkDoubleToScalar(sigmaSpatial * 3.0));
    const int borderH = SkScalarCeilToInt(SkDoubleToScalar(sigmaSpatial * 3.0));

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

    double weightTable[511];
    make_weight_table(sigmaRange, weightTable);

    const int    passes = passes_for_sigma(sigmaSpatial);
    const size_t N      = SkToSizeT(dstW) * SkToSizeT(dstH);
    skia_private::AutoTMalloc<uint8_t> scratch(N);
    uint8_t* a = dst->image();
    uint8_t* b = scratch.get();

    for (int p = 0; p < passes; ++p) {
        bilateral_pass(a, b, dstW, dstH, weightTable);
        std::swap(a, b);
    }
    if (a != dst->image()) {
        std::memcpy(dst->image(), a, N);
    }

    return {borderW, borderH};
}
