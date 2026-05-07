/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Spectral mask blur — two implementations of the lattice-Laplacian heat
 * kernel e^{-tL} acting on an A8 mask, with t = σ²/2.
 *
 *  1. SkSpectralMaskBlurA8_FwdEuler — Forward Euler at Δt = 1/4 on the
 *     5-point stencil with Dirichlet BC. Integer-ALU hot path
 *     (the (neighbours)/4 update is a shift); per the framework's
 *     two-stage architecture this is the integer-stage operator.
 *     O(σ²) ops/pixel; first-order temporal error accumulates with σ.
 *
 *  2. SkSpectralMaskBlurA8_DCT — closed-form heat kernel via the lattice
 *     Laplacian's eigendecomposition (DCT-II, Neumann BC). Pointwise
 *     multiplication of DCT coefficients by exp(−(σ²/2)·λ_{k,l}) followed
 *     by inverse DCT. FPU-stage operator (lifted complex / trigonometric
 *     channel). Exact in the time-domain (no discretization tax); only
 *     space discretization (h=1) and float precision contribute error.
 *     O(WH(W+H)) total — better-than-quadratic at large σ.
 *
 * SkSpectralMaskBlurA8 dispatches to one of the two paths. The default is
 * the DCT path because it is more faithful to the framework's eigenmode
 * primary object and produces tighter parity with the continuous Gaussian.
 *
 * All paths cover SkMask::kA8_Format only; other formats fall through to
 * the FPU-ref Gaussian in SkMaskBlurFilter::blur.
 */

#ifndef SkSpectralBlur_DEFINED
#define SkSpectralBlur_DEFINED

#include "include/core/SkPoint.h"

#include <cstddef>
#include <cstdint>

class SkMask;
class SkMaskBuilder;

// Default dispatch — currently the DCT path.
SkIPoint SkSpectralMaskBlurA8(double sigmaW,
                              double sigmaH,
                              const SkMask& src,
                              SkMaskBuilder* dst);

// Format-aware entry point: accepts any SkMask::Format. For non-A8
// inputs (BW / ARGB32 / LCD16), the mask's alpha channel is extracted
// to a temporary A8 plane (matching Skia's convention — coverage is
// always single-channel) and then blurred via SkSpectralMaskBlurA8.
// Output is always A8, matching SkMaskBuilder::PrepareDestination.
SkIPoint SkSpectralMaskBlur(double sigmaW,
                            double sigmaH,
                            const SkMask& src,
                            SkMaskBuilder* dst);

// True 4-channel spectral blur on packed RGBA8888 pixels.
// Same-size in/out (no border expansion — caller pre-pads if they want
// the diffusion to spread beyond the input bounds). Each channel is
// blurred independently using the same lattice-Laplacian heat kernel as
// the mask blur — the shared `SkApplySpectralHeatKernelA8` operator.
// Channel-independent: there's no joint cross-channel coupling here.
// (For joint similarity / edge-preserving smoothing on color images,
// see `SkSpectralBilateralBlurRGBA8888`.)
//
// rowBytes is in bytes (a row of W pixels occupies 4·W bytes minimum).
void SkSpectralBlurRGBA8888(int W, int H,
                            const uint8_t* src, size_t srcRowBytes,
                            uint8_t* dst,       size_t dstRowBytes,
                            double sigmaX,
                            double sigmaY);

// Apply the lattice-Laplacian heat kernel e^{-tL} (with t = σ²/2) to an
// A8 buffer in place. The operator: pad to next pow-2 internally for the
// FFT-based DCT, lift uint8 → double, DCT-II → multiply by per-mode
// transfer exp(-(σ²/2)·λ_{k,l}) → DCT-III, clamp back to uint8.
//
// This is the SSoT operator for spectral heat-equation evolution. Other
// primitives that need it (mask blur, RGBA blur, distance field) call
// this directly rather than reimplementing the math.
//
// The pad-to-pow-2 introduces a small numerical drift vs the unpadded
// natural-grid Laplacian (Neumann reflections occur at the padded
// boundary, not the natural one) — for callers using a 3σ halo around
// their content the difference is bounded by the parity test in
// SpectralBlurParityTest.
void SkApplySpectralHeatKernelA8(int W, int H, uint8_t* buf,
                                  double sigmaX, double sigmaY);

// Forward Euler heat-equation path. Δt = 1/4 on the 5-point lattice
// Laplacian; passes = ⌈2 σ²⌉. Dirichlet BC.
SkIPoint SkSpectralMaskBlurA8_FwdEuler(double sigmaW,
                                       double sigmaH,
                                       const SkMask& src,
                                       SkMaskBuilder* dst);

// Closed-form lattice heat kernel via DCT. Neumann BC.
SkIPoint SkSpectralMaskBlurA8_DCT(double sigmaW,
                                  double sigmaH,
                                  const SkMask& src,
                                  SkMaskBuilder* dst);

#endif
