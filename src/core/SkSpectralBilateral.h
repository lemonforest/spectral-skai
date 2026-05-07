/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Bilateral / state-dependent diffusion mask filter — the framework's
 * W_ij(φ) machinery applied at the pixel level.
 *
 * Operator:
 *   du_i/dt = ∑_j W_ij · (u_j - u_i)        (j over 4-connected lattice)
 *
 * with state-dependent edge weight
 *
 *   W_ij = exp(-(u_i - u_j)² / (2 σ_range²)).
 *
 * In the framework's notation this is the discrete-graph specialization of
 *   W_ij(φ) = W_ij^(0) · g(φ_i, φ_j)
 * where W_ij^(0) ∈ {0, 1} is the lattice adjacency and g is a similarity
 * kernel — the standard Gaussian range kernel here, chosen because its
 * monotone falloff matches graphics intuition (pixel difference → less
 * diffusion, always). The framework's pure cosine form
 *   g(φ_i, φ_j) = 1 + α cos(φ_i - φ_j)
 * is a parametric variation we could plug in once a Phase-9 BIP encoding
 * for pixel state is wired up.
 *
 * Forward Euler integration with Δt = 1/4 (max stable for the 4-neighbour
 * stencil; weights ≤ 1 only make stability tighter). Total integration
 * time t = N·Δt = σ_spatial²/2 matches the heat-kernel correspondence to
 * Gaussian blur — but in flat regions only. At edges, diffusion stalls
 * and the edge is preserved.
 *
 * Skia does not currently expose a bilateral filter; this is a new
 * primitive. A8 only in this iteration; ARGB32 / LCD16 / BW deferred.
 */

#ifndef SkSpectralBilateral_DEFINED
#define SkSpectralBilateral_DEFINED

#include "include/core/SkPoint.h"

class SkMask;
class SkMaskBuilder;

// Bilateral / edge-preserving blur on an A8 mask.
//   sigmaSpatial: spatial spread (analogous to Gaussian σ; controls passes).
//   sigmaRange:   edge sensitivity in alpha units (typical 8..64). Smaller →
//                 sharper edges preserved; larger → closer to plain Gaussian.
SkIPoint SkSpectralBilateralBlurA8(double sigmaSpatial,
                                   double sigmaRange,
                                   const SkMask& src,
                                   SkMaskBuilder* dst);

#endif
