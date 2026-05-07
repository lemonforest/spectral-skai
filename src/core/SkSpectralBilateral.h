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

#include <cstddef>
#include <cstdint>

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

// True 4-channel bilateral on packed RGBA pixels (kRGBA_8888 / kBGRA_8888 /
// kN32 — anything with one byte per channel). Joint similarity across all
// four channels:
//
//   W_ij = exp(-||p_i - p_j||² / 2 σ_range²)
//
// where ||p_i - p_j||² = Σ_c (c_i - c_j)² over R, G, B, A. The same scalar
// W_ij weights the diffusion of every channel — adjacent pixels differing
// jointly across multiple channels diffuse less than pixels matching closely.
//
// Boundary condition: Neumann (off-image neighbour replaced by self), so
// boundary pixels are mass-conserving and don't darken. This differs from
// the A8 mask-filter convention (Dirichlet) — for an image filter Neumann is
// the natural choice since "outside the image" is undefined rather than zero.
//
// Operates in place on the buffer when src == dst is acceptable; the
// implementation uses a scratch buffer internally for ping-pong, so callers
// don't need to pre-allocate.
//
// Pixel layout: assumes 4-byte-per-pixel packed format. The same scalar
// weight is applied per channel, so endianness of the (R, G, B, A) ordering
// doesn't matter for the *operator* — but the alpha channel is treated like
// any other channel here, so callers using premultiplied alpha should
// unpremultiply before calling and re-premultiply after.
//
// rowBytes is in bytes (a row of W pixels occupies 4·W bytes minimum).
void SkSpectralBilateralBlurRGBA8888(int W, int H,
                                     const uint8_t* src, size_t srcRowBytes,
                                     uint8_t* dst,       size_t dstRowBytes,
                                     double sigmaSpatial,
                                     double sigmaRange);

// Variant: instead of the multi-dim Gaussian range kernel, use the
// framework's Phase-9 BIP joint-similarity. Each pixel is encoded via
// `SkPhase9EncodeRGBA` (binding R/G/B/A atoms via roll-bind), and the
// edge weight is derived from `SkPhase9AcuteCount`:
//
//   W_ij = max(0, 2 · AcuteCount(φ_i, φ_j) / D − 1)
//
// (rescaled so that identical pixels give 1.0 and random-vs-random gives
// 0; the raw count has a D/2 baseline floor.)
//
// The BIP encoding's transition from "similar" to "different" is sharper
// than the Gaussian's smooth fall-off — small byte differences keep
// AcuteCount near D, larger differences scatter the high residues
// quickly. There is no analog of σ_range here; the transition shape is
// determined by the byte-range roll constants in `SkPhase9BIP.h`.
void SkSpectralBilateralBlurRGBA8888_BIP(int W, int H,
                                         const uint8_t* src, size_t srcRowBytes,
                                         uint8_t* dst,       size_t dstRowBytes,
                                         double sigmaSpatial);

#endif
