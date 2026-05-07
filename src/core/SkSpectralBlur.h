/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Spectral mask blur — lattice-Laplacian heat-equation implementation.
 *
 * Operator: discrete 5-point Laplacian on the image lattice, evolved by
 * Forward Euler at Δt = 1/4 (max stable for the 5-point stencil with unit
 * spacing). Pass count N satisfies N · Δt = σ²/2, i.e., N = 2σ², which
 * matches the Gaussian heat kernel e^{-tL} at t = σ²/2 in the small-k limit.
 *
 * Faithful to the antikythera-maths spectral procedure: the lattice graph's
 * normal modes (DCT basis) carry the diffusion exactly; for finite passes
 * the operator is the lattice-Laplacian heat kernel, which converges to the
 * Gaussian as the grid spacing → 0. This implementation operates only on
 * SkMask::kA8_Format; other formats fall through to the FPU-ref Gaussian.
 */

#ifndef SkSpectralBlur_DEFINED
#define SkSpectralBlur_DEFINED

#include "include/core/SkPoint.h"

class SkMask;
class SkMaskBuilder;

// Spectral mask blur for kA8_Format. Returns the (borderW, borderH) offset
// applied to the destination, matching SkMaskBlurFilter::blur's contract.
// Caller must ensure src.fFormat == SkMask::kA8_Format and at least one of
// sigmaW/sigmaH is >= 2.0 (small-blur path is owned by the existing Gaussian).
SkIPoint SkSpectralMaskBlurA8(double sigmaW,
                              double sigmaH,
                              const SkMask& src,
                              SkMaskBuilder* dst);

#endif
