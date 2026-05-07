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
#include "src/core/SkExtractAlpha.h"
#include "src/core/SkLatticeDCT.h"
#include "src/core/SkMask.h"
#include "src/core/SkRadix2FFT.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

// 2D 5-point Forward Euler at Δt = 1/4:
//   u_new[y,x] = (up + down + left + right) / 4
// Calibrated against the continuous Gaussian — the operator the existing
// parity test was tuned for. Central coefficient is exactly zero at
// Δt = 1/4, so a constant field is preserved without rounding loss; this
// is what makes the integer-ALU formulation viable at this Δt.
//
// Used when σ_x ≈ σ_y. For anisotropic σ the dispatcher routes to the
// DCT path instead — see SkSpectralMaskBlurA8_FwdEuler. (A separable
// 1D Forward Euler scheme is mathematically clean for anisotropy but
// breaks down in integer arithmetic at the pass counts σ ≥ ~4 needs:
// the central coefficient (2u + l + r) >> 2 with l ≈ r ≈ u-Δ accumulates
// O(N · 1/2) LSBs of truncation drift over N passes, wiping the signal.
// The DCT path doesn't have this problem because it operates on the
// eigenbasis at full float precision.)
//
// Boundary condition: Dirichlet (off-grid → 0). Matches the DCT path.

// 2D 5-point — interior row.
void heat_row_interior(const uint8_t* upR,
                       const uint8_t* curR,
                       const uint8_t* downR,
                       uint8_t* dstR,
                       int w) {
    SkASSERT(upR && curR && downR && dstR);
    SkASSERT(w >= 2);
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
    dstR[w - 1] = SkToU8((upR[w - 1] + downR[w - 1] + curR[w - 2] + 0) >> 2);
}

void heat_row_boundary(const uint8_t* curR,
                       const uint8_t* otherR,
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

void heat_pass_2d(const uint8_t* src, uint8_t* dst, int w, int h) {
    SkASSERT(src && dst && src != dst);
    SkASSERT(w > 0 && h > 0);
    if (h == 1) { heat_row_boundary(src, nullptr, dst, w); return; }
    if (w == 1) {
        for (int y = 0; y < h; ++y) {
            const int up   = (y > 0)     ? src[y - 1] : 0;
            const int down = (y < h - 1) ? src[y + 1] : 0;
            dst[y] = SkToU8((up + down) >> 2);
        }
        return;
    }
    heat_row_boundary(src, src + w, dst, w);
    for (int y = 1; y < h - 1; ++y) {
        heat_row_interior(src + (y - 1) * w,
                          src + y * w,
                          src + (y + 1) * w,
                          dst + y * w, w);
    }
    heat_row_boundary(src + (h - 1) * w, src + (h - 2) * w,
                      dst + (h - 1) * w, w);
}

int passes_for_sigma_2d(double sigma) {
    SkASSERT(sigma >= 0);
    const int passes = SkScalarCeilToInt(SkDoubleToScalar(2.0 * sigma * sigma));
    return std::max(passes, 1);
}

// (Anisotropic σ for FwdEuler routes to the DCT path; no 1D scheme here.)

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

// Common destination-prep used by both spectral paths: PrepareDestination,
// then blit src into the center. Returns the (dstW, dstH, borderW, borderH).
// On a degenerate dst (allocation failed), sets *outOk=false and returns.
struct DstPrep {
    int dstW, dstH;
    int borderW, borderH;
    bool ok;
};

DstPrep prepare_dst(double sigmaW, double sigmaH,
                    const SkMask& src, SkMaskBuilder* dst) {
    DstPrep p{};
    p.borderW = SkScalarCeilToInt(SkDoubleToScalar(sigmaW * 3.0));
    p.borderH = SkScalarCeilToInt(SkDoubleToScalar(sigmaH * 3.0));
    *dst = SkMaskBuilder::PrepareDestination(p.borderW, p.borderH, src);
    if (src.fImage == nullptr) {
        p.ok = false;
        p.dstW = p.dstH = 0;
        return p;  // caller returns {borderW, borderH} (empty-mask case)
    }
    if (dst->fImage == nullptr) {
        dst->bounds().setEmpty();
        p.ok = false;
        return p;  // caller returns {0, 0}
    }
    p.dstW = dst->fBounds.width();
    p.dstH = dst->fBounds.height();
    SkASSERT(p.dstW > 0 && p.dstH > 0);
    blit_src_into_dst_center(src, dst, p.borderW, p.borderH);
    p.ok = true;
    return p;
}

}  // namespace

SkIPoint SkSpectralMaskBlurA8_FwdEuler(double sigmaW,
                                       double sigmaH,
                                       const SkMask& src,
                                       SkMaskBuilder* dst) {
    SkASSERT(dst != nullptr);
    SkASSERT(src.fFormat == SkMask::kA8_Format);

    const DstPrep p = prepare_dst(sigmaW, sigmaH, src, dst);
    if (!p.ok) {
        if (src.fImage == nullptr) return {p.borderW, p.borderH};
        return {0, 0};
    }

    // Anisotropic σ in pure-integer Forward Euler is hostile: the
    // separable 1D scheme that would naturally support it accumulates
    // truncation drift over the 2σ² passes large σ needs and wipes
    // the signal. The DCT path already supports anisotropic σ exactly
    // via per-axis decay tables — route through it. We accept the
    // FPU cost here; the integer-ALU "first stage" claim only applies
    // to the isotropic case where Δt = 1/4 makes the central
    // coefficient exactly zero.
    const double sigmaMax = std::max(sigmaW, sigmaH);
    const double sigmaMin = std::min(sigmaW, sigmaH);
    const bool isotropic = sigmaMax <= 0 ||
                           (sigmaMin / sigmaMax) >= 0.95;

    if (!isotropic) {
        return SkSpectralMaskBlurA8_DCT(sigmaW, sigmaH, src, dst);
    }

    const size_t N = SkToSizeT(p.dstW) * SkToSizeT(p.dstH);
    skia_private::AutoTMalloc<uint8_t> scratch(N);
    uint8_t* a = dst->image();
    uint8_t* b = scratch.get();

    const double sigma = 0.5 * (sigmaW + sigmaH);
    const int    passes = passes_for_sigma_2d(sigma);
    for (int pi = 0; pi < passes; ++pi) {
        heat_pass_2d(a, b, p.dstW, p.dstH);
        std::swap(a, b);
    }
    if (a != dst->image()) {
        std::memcpy(dst->image(), a, N);
    }

    return {p.borderW, p.borderH};
}

namespace {

// SSoT operator: apply the lattice Laplacian heat kernel e^{-tL} to an
// A8 buffer in place. Pads to next-pow-2 internally for the FFT-based
// DCT, then crops back to the original (W × H) dimensions on the way
// out. This is the actual *operator*; everything else (mask-filter
// border expansion, RGBA channel deinterleaving, image-filter pipeline
// integration) is plumbing that calls this.
//
// The pad-to-pow2 approach changes the operator slightly (Neumann
// reflections occur at the padded boundary, not the natural one) but
// for callers using a 3σ halo around their content the difference is
// numerically tiny and bounded by the parity test in
// SpectralBlurParityTest.
void apply_spectral_heat_kernel_a8(int W, int H, uint8_t* buf,
                                    double sigmaX, double sigmaY) {
    SkASSERT(buf != nullptr);
    SkASSERT(W > 0 && H > 0);

    const int    padW  = SkNextPow2(W);
    const int    padH  = SkNextPow2(H);
    const size_t N     = SkToSizeT(padW) * SkToSizeT(padH);
    skia_private::AutoTMalloc<double> work(N);
    skia_private::AutoTMalloc<double> spec(N);

    // Lift uint8 → double, copy buf into top-left of padded grid, zero
    // the right and bottom strips.
    std::memset(work.get(), 0, N * sizeof(double));
    for (int y = 0; y < H; ++y) {
        const uint8_t* srcRow = buf + y * W;
        double*        dstRow = work.get() + y * padW;
        for (int x = 0; x < W; ++x) dstRow[x] = static_cast<double>(srcRow[x]);
    }

    SkDCT2_2d(work.get(), spec.get(), padW, padH);
    SkApplyLatticeHeatKernel(spec.get(), padW, padH, sigmaX, sigmaY);
    SkDCT3_2d(spec.get(), work.get(), padW, padH);

    // Crop back to (W × H), clamping to uint8.
    for (int y = 0; y < H; ++y) {
        uint8_t*      dstRow = buf       + y * W;
        const double* srcRow = work.get() + y * padW;
        for (int x = 0; x < W; ++x) {
            const double v  = std::round(srcRow[x]);
            const int    iv = (v < 0.0) ? 0 : (v > 255.0) ? 255 : static_cast<int>(v);
            dstRow[x] = static_cast<uint8_t>(iv);
        }
    }
}

}  // namespace

SkIPoint SkSpectralMaskBlurA8_DCT(double sigmaW,
                                  double sigmaH,
                                  const SkMask& src,
                                  SkMaskBuilder* dst) {
    SkASSERT(dst != nullptr);
    SkASSERT(src.fFormat == SkMask::kA8_Format);

    const DstPrep p = prepare_dst(sigmaW, sigmaH, src, dst);
    if (!p.ok) {
        if (src.fImage == nullptr) return {p.borderW, p.borderH};
        return {0, 0};
    }

    // Mask-filter shape: dst already has src blitted into its centre with
    // a 3σ halo of zeros. Apply the operator in place on the dst buffer.
    apply_spectral_heat_kernel_a8(p.dstW, p.dstH, dst->image(),
                                   sigmaW, sigmaH);
    return {p.borderW, p.borderH};
}

SkIPoint SkSpectralMaskBlurA8(double sigmaW,
                              double sigmaH,
                              const SkMask& src,
                              SkMaskBuilder* dst) {
    // Default: DCT (closed-form on the lattice Laplacian eigenbasis).
    return SkSpectralMaskBlurA8_DCT(sigmaW, sigmaH, src, dst);
}

SkIPoint SkSpectralMaskBlur(double sigmaW,
                            double sigmaH,
                            const SkMask& src,
                            SkMaskBuilder* dst) {
    if (src.fFormat == SkMask::kA8_Format) {
        return SkSpectralMaskBlurA8(sigmaW, sigmaH, src, dst);
    }
    // Non-A8: extract alpha to a temporary A8 plane and blur that.
    skia_private::AutoTMalloc<uint8_t> alphaBuf;
    const SkMask alpha = SkExtractAlphaToA8(src, &alphaBuf);
    return SkSpectralMaskBlurA8(sigmaW, sigmaH, alpha, dst);
}

// 4-channel blur: deinterleave RGBA into 4 A8 planes, run the operator
// on each, reinterleave. Same-size in/out — no mask-filter-style border
// expansion. Channel-independent (no joint similarity).
void SkSpectralBlurRGBA8888(int W, int H,
                             const uint8_t* src, size_t srcRowBytes,
                             uint8_t* dst,       size_t dstRowBytes,
                             double sigmaX,
                             double sigmaY) {
    SkASSERT(src && dst);
    SkASSERT(W > 0 && H > 0);
    SkASSERT(sigmaX >= 0 && sigmaY >= 0);
    SkASSERT(srcRowBytes >= SkToSizeT(W) * 4);
    SkASSERT(dstRowBytes >= SkToSizeT(W) * 4);

    // No-blur fast path.
    if (sigmaX <= 0 && sigmaY <= 0) {
        for (int y = 0; y < H; ++y) {
            std::memcpy(dst + y * dstRowBytes,
                        src + y * srcRowBytes,
                        SkToSizeT(W) * 4);
        }
        return;
    }

    const size_t plane = SkToSizeT(W) * SkToSizeT(H);
    skia_private::AutoTMalloc<uint8_t> r(plane), g(plane), b(plane), a(plane);

    // Deinterleave once.
    for (int y = 0; y < H; ++y) {
        const uint8_t* sRow = src + y * srcRowBytes;
        uint8_t* rRow = r.get() + y * W;
        uint8_t* gRow = g.get() + y * W;
        uint8_t* bRow = b.get() + y * W;
        uint8_t* aRow = a.get() + y * W;
        for (int x = 0; x < W; ++x) {
            const uint8_t* p = sRow + x * 4;
            rRow[x] = p[0];
            gRow[x] = p[1];
            bRow[x] = p[2];
            aRow[x] = p[3];
        }
    }

    // Apply the SSoT operator to each channel in place.
    apply_spectral_heat_kernel_a8(W, H, r.get(), sigmaX, sigmaY);
    apply_spectral_heat_kernel_a8(W, H, g.get(), sigmaX, sigmaY);
    apply_spectral_heat_kernel_a8(W, H, b.get(), sigmaX, sigmaY);
    apply_spectral_heat_kernel_a8(W, H, a.get(), sigmaX, sigmaY);

    // Reinterleave.
    for (int y = 0; y < H; ++y) {
        const uint8_t* rRow = r.get() + y * W;
        const uint8_t* gRow = g.get() + y * W;
        const uint8_t* bRow = b.get() + y * W;
        const uint8_t* aRow = a.get() + y * W;
        uint8_t* dRow = dst + y * dstRowBytes;
        for (int x = 0; x < W; ++x) {
            uint8_t* p = dRow + x * 4;
            p[0] = rRow[x];
            p[1] = gRow[x];
            p[2] = bRow[x];
            p[3] = aRow[x];
        }
    }
}
