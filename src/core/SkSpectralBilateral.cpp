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
#include "src/core/SkPhase9BIP.h"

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

// ============================================================================
// True 4-channel bilateral on RGBA8888 — see SkSpectralBilateral.h for the
// math. Joint similarity across all four channels via Euclidean distance²
// in (R, G, B, A) space; the same scalar weight diffuses every channel.
// Neumann BC (off-image neighbour replaced by self) for image-filter use.
// ============================================================================

namespace {

// Force-inline pixel access. The implementation operates in unpacked
// per-channel uint8 form; the byte layout of the input/output stays in the
// caller's memory.
struct Pixel { uint8_t r, g, b, a; };

inline Pixel load_pixel(const uint8_t* row, int x) {
    const uint8_t* p = row + x * 4;
    return Pixel{ p[0], p[1], p[2], p[3] };
}
inline void store_pixel(uint8_t* row, int x, Pixel p) {
    uint8_t* d = row + x * 4;
    d[0] = p.r; d[1] = p.g; d[2] = p.b; d[3] = p.a;
}

// Squared distance² between two pixels (always fits in int — max value
// 4 * 255² ≈ 260K).
inline int dist2(Pixel a, Pixel b) {
    const int dr = int(a.r) - int(b.r);
    const int dg = int(a.g) - int(b.g);
    const int db = int(a.b) - int(b.b);
    const int da = int(a.a) - int(b.a);
    return dr*dr + dg*dg + db*db + da*da;
}

// Single Forward Euler pass on RGBA8888. Same Δt = 1/4 stability bound
// as the A8 case, since W_ij ≤ 1 means the modified operator is no more
// diffusive than the plain heat equation.
void bilateral_rgba_pass(int W, int H,
                          const uint8_t* src, size_t srcStride,
                          uint8_t* dst, size_t dstStride,
                          double inv2sigmaR2) {
    constexpr double kDeltaT = 0.25;
    SkASSERT(src && dst && src != dst);
    SkASSERT(W > 0 && H > 0);

    for (int y = 0; y < H; ++y) {
        const uint8_t* sRow      = src + y * srcStride;
        const uint8_t* sRowUp    = (y > 0)     ? src + (y - 1) * srcStride : sRow;
        const uint8_t* sRowDown  = (y < H - 1) ? src + (y + 1) * srcStride : sRow;
        uint8_t*       dRow      = dst + y * dstStride;

        for (int x = 0; x < W; ++x) {
            const Pixel pi = load_pixel(sRow, x);
            const Pixel pUp = load_pixel(sRowUp,   x);
            const Pixel pDn = load_pixel(sRowDown, x);
            const Pixel pLf = (x > 0)     ? load_pixel(sRow, x - 1) : pi;
            const Pixel pRt = (x < W - 1) ? load_pixel(sRow, x + 1) : pi;

            const double wU = std::exp(-dist2(pUp, pi) * inv2sigmaR2);
            const double wD = std::exp(-dist2(pDn, pi) * inv2sigmaR2);
            const double wL = std::exp(-dist2(pLf, pi) * inv2sigmaR2);
            const double wR = std::exp(-dist2(pRt, pi) * inv2sigmaR2);

            // Per-channel flux — same scalar weights, different channel deltas.
            auto chFlux = [&](int ci, int cU, int cD, int cL, int cR) {
                return wU * (cU - ci) + wD * (cD - ci)
                     + wL * (cL - ci) + wR * (cR - ci);
            };
            const double fR = chFlux(pi.r, pUp.r, pDn.r, pLf.r, pRt.r);
            const double fG = chFlux(pi.g, pUp.g, pDn.g, pLf.g, pRt.g);
            const double fB = chFlux(pi.b, pUp.b, pDn.b, pLf.b, pRt.b);
            const double fA = chFlux(pi.a, pUp.a, pDn.a, pLf.a, pRt.a);

            auto clamp_round = [](double v) -> uint8_t {
                const double r = std::round(v);
                return r < 0.0 ? 0 : r > 255.0 ? 255 : static_cast<uint8_t>(r);
            };
            store_pixel(dRow, x, Pixel{
                clamp_round(pi.r + kDeltaT * fR),
                clamp_round(pi.g + kDeltaT * fG),
                clamp_round(pi.b + kDeltaT * fB),
                clamp_round(pi.a + kDeltaT * fA),
            });
        }
    }
}

int passes_for_sigma_rgba(double sigmaSpatial) {
    SkASSERT(sigmaSpatial > 0);
    return std::max(1,
        SkScalarCeilToInt(SkDoubleToScalar(2.0 * sigmaSpatial * sigmaSpatial)));
}

}  // namespace

void SkSpectralBilateralBlurRGBA8888(int W, int H,
                                      const uint8_t* src, size_t srcRowBytes,
                                      uint8_t* dst,       size_t dstRowBytes,
                                      double sigmaSpatial,
                                      double sigmaRange) {
    SkASSERT(src && dst);
    SkASSERT(W > 0 && H > 0);
    SkASSERT(sigmaSpatial > 0 && sigmaRange > 0);
    SkASSERT(srcRowBytes >= SkToSizeT(W) * 4);
    SkASSERT(dstRowBytes >= SkToSizeT(W) * 4);

    const int    passes      = passes_for_sigma_rgba(sigmaSpatial);
    const double inv2sigmaR2 = 1.0 / (2.0 * sigmaRange * sigmaRange);
    const size_t bytes       = SkToSizeT(W) * 4 * SkToSizeT(H);

    // Working buffers: contiguous (W*4 stride). One holds current state, the
    // other receives the next pass; we swap each iteration. Initial state is
    // copied from src (which may have a non-contiguous srcRowBytes).
    skia_private::AutoTMalloc<uint8_t> bufA(bytes);
    skia_private::AutoTMalloc<uint8_t> bufB(bytes);
    for (int y = 0; y < H; ++y) {
        std::memcpy(bufA.get() + y * SkToSizeT(W) * 4,
                    src + y * srcRowBytes,
                    SkToSizeT(W) * 4);
    }
    uint8_t* a = bufA.get();
    uint8_t* b = bufB.get();
    const size_t stride = SkToSizeT(W) * 4;

    for (int p = 0; p < passes; ++p) {
        bilateral_rgba_pass(W, H, a, stride, b, stride, inv2sigmaR2);
        std::swap(a, b);
    }

    // Copy result out, accounting for caller-supplied dstRowBytes.
    for (int y = 0; y < H; ++y) {
        std::memcpy(dst + y * dstRowBytes,
                    a + y * stride,
                    SkToSizeT(W) * 4);
    }
}

// ============================================================================
// Phase-9 BIP variant of the RGBA bilateral.
// ============================================================================

namespace {

// Encode every pixel into a SkPhase9 vector once per pass. The encoding is
// deterministic per (R, G, B, A) so an LRU could in principle help, but
// for now we re-encode each pixel-pair access during the pass.
//
// AcuteCount-derived weight, rescaled so identical pixels give 1 and
// random-vs-random gives 0:  W = max(0, 2·acute/D − 1).
inline double bip_weight(const SkPhase9& a, const SkPhase9& b) {
    const int acute = SkPhase9AcuteCount(a, b);
    constexpr double kInvD = 1.0 / static_cast<double>(kSkPhase9D);
    const double w = 2.0 * acute * kInvD - 1.0;
    return w > 0.0 ? w : 0.0;
}

void bilateral_rgba_pass_bip(int W, int H,
                              const uint8_t* src, size_t srcStride,
                              uint8_t* dst, size_t dstStride) {
    constexpr double kDeltaT = 0.25;
    SkASSERT(src && dst && src != dst);
    SkASSERT(W > 0 && H > 0);

    // Pre-encode every pixel into a SkPhase9 plane. One encode per pixel
    // per pass; AcuteCount per pixel pair (4 per interior pixel) is then
    // an integer-only loop.
    skia_private::AutoTMalloc<SkPhase9> phi(SkToSizeT(W) * SkToSizeT(H));
    for (int y = 0; y < H; ++y) {
        const uint8_t* sRow = src + y * srcStride;
        for (int x = 0; x < W; ++x) {
            const uint8_t* p = sRow + x * 4;
            SkPhase9EncodeRGBA(&phi[y * W + x], p[0], p[1], p[2], p[3]);
        }
    }

    for (int y = 0; y < H; ++y) {
        const uint8_t* sRow = src + y * srcStride;
        const SkPhase9* phiRow = phi.get() + y * W;
        const SkPhase9* phiUp  = (y > 0)     ? phi.get() + (y - 1) * W : phiRow;
        const SkPhase9* phiDn  = (y < H - 1) ? phi.get() + (y + 1) * W : phiRow;
        const uint8_t*  sUp    = (y > 0)     ? src + (y - 1) * srcStride : sRow;
        const uint8_t*  sDn    = (y < H - 1) ? src + (y + 1) * srcStride : sRow;
        uint8_t*        dRow   = dst + y * dstStride;

        for (int x = 0; x < W; ++x) {
            const uint8_t* pi = sRow + x * 4;
            const uint8_t* pU = sUp  + x * 4;
            const uint8_t* pD = sDn  + x * 4;
            const uint8_t* pL = (x > 0)     ? sRow + (x - 1) * 4 : pi;
            const uint8_t* pR = (x < W - 1) ? sRow + (x + 1) * 4 : pi;

            const SkPhase9& phiI  = phiRow[x];
            const SkPhase9& phiUpx = phiUp[x];
            const SkPhase9& phiDnx = phiDn[x];
            const SkPhase9& phiLf = (x > 0)     ? phiRow[x - 1] : phiI;
            const SkPhase9& phiRt = (x < W - 1) ? phiRow[x + 1] : phiI;

            const double wU = bip_weight(phiUpx, phiI);
            const double wD = bip_weight(phiDnx, phiI);
            const double wL = bip_weight(phiLf,  phiI);
            const double wR = bip_weight(phiRt,  phiI);

            auto chFlux = [&](int ci, int cU, int cD, int cL, int cR) {
                return wU * (cU - ci) + wD * (cD - ci)
                     + wL * (cL - ci) + wR * (cR - ci);
            };
            const double fR = chFlux(pi[0], pU[0], pD[0], pL[0], pR[0]);
            const double fG = chFlux(pi[1], pU[1], pD[1], pL[1], pR[1]);
            const double fB = chFlux(pi[2], pU[2], pD[2], pL[2], pR[2]);
            const double fA = chFlux(pi[3], pU[3], pD[3], pL[3], pR[3]);

            auto clamp_round = [](double v) -> uint8_t {
                const double r = std::round(v);
                return r < 0.0 ? 0 : r > 255.0 ? 255 : static_cast<uint8_t>(r);
            };
            uint8_t* d = dRow + x * 4;
            d[0] = clamp_round(pi[0] + kDeltaT * fR);
            d[1] = clamp_round(pi[1] + kDeltaT * fG);
            d[2] = clamp_round(pi[2] + kDeltaT * fB);
            d[3] = clamp_round(pi[3] + kDeltaT * fA);
        }
    }
}

}  // namespace

void SkSpectralBilateralBlurRGBA8888_BIP(int W, int H,
                                          const uint8_t* src, size_t srcRowBytes,
                                          uint8_t* dst,       size_t dstRowBytes,
                                          double sigmaSpatial) {
    SkASSERT(src && dst);
    SkASSERT(W > 0 && H > 0);
    SkASSERT(sigmaSpatial > 0);
    SkASSERT(srcRowBytes >= SkToSizeT(W) * 4);
    SkASSERT(dstRowBytes >= SkToSizeT(W) * 4);

    const int    passes = passes_for_sigma_rgba(sigmaSpatial);
    const size_t bytes  = SkToSizeT(W) * 4 * SkToSizeT(H);

    skia_private::AutoTMalloc<uint8_t> bufA(bytes);
    skia_private::AutoTMalloc<uint8_t> bufB(bytes);
    for (int y = 0; y < H; ++y) {
        std::memcpy(bufA.get() + y * SkToSizeT(W) * 4,
                    src + y * srcRowBytes,
                    SkToSizeT(W) * 4);
    }
    uint8_t* a = bufA.get();
    uint8_t* b = bufB.get();
    const size_t stride = SkToSizeT(W) * 4;

    for (int p = 0; p < passes; ++p) {
        bilateral_rgba_pass_bip(W, H, a, stride, b, stride);
        std::swap(a, b);
    }
    for (int y = 0; y < H; ++y) {
        std::memcpy(dst + y * dstRowBytes, a + y * stride, SkToSizeT(W) * 4);
    }
}
