/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Heat-kernel signed distance field (Tier 3.10).
 *
 * Varadhan's formula relates the short-time heat kernel to geodesic
 * distance: for a binary indicator u₀(x) = χ_S(x), the diffused field
 * u(x, t) = (e^{-tL} u₀)(x) satisfies
 *
 *     lim_{t → 0}  -4t · log u(x, t)  =  d²(x, S)
 *
 * so
 *
 *     d(x, S)  ≈  √(-4t · log u(x, t))
 *              =  √(-2σ² · log u(x, t))     (since σ² = 2t in our convention)
 *              =  σ · √(-2 · log u_normalized(x))
 *
 * Implementation: re-use the SSoT SkApplySpectralHeatKernelA8 operator
 * for the diffusion step, then evaluate the closed-form distance per
 * pixel. No new mathematical primitives — the primary object remains the
 * lattice-Laplacian heat kernel.
 *
 * The smaller σ (and therefore t), the more accurate Varadhan's
 * approximation; but smaller σ also means the diffused signal collapses
 * to ≈0 farther from the boundary (taking log fails). σ ≈ 1–4 pixels is
 * the practical sweet spot — accurate within ~3σ of the boundary, which
 * is the useful range for SDF text rendering and similar consumers.
 */

#ifndef SkSpectralDistanceField_DEFINED
#define SkSpectralDistanceField_DEFINED

#include <cstdint>

// Compute an unsigned heat-kernel distance field from a binary mask.
//
//   binaryMask:    W × H uint8 buffer; values are interpreted as the
//                  indicator function (0 = outside, 255 = inside).
//                  Values strictly between 0 and 255 are treated as
//                  partial coverage (the diffusion is linear, so the
//                  output stays meaningful for antialiased input).
//   outDistance:   W × H float buffer; on return, outDistance[y*W + x]
//                  is the approximate Euclidean distance (in pixel units)
//                  from (x, y) to the nearest "inside" point.
//   sigmaSpatial:  diffusion length scale. The distance approximation is
//                  accurate within ~3·sigmaSpatial of the boundary;
//                  beyond that the diffused value underflows below the
//                  log-floor and the output is clamped to a sentinel
//                  (kSkSpectralDistanceFieldFar).
//
// Per-pixel cost is dominated by the heat-kernel pass (one DCT round
// trip, O(WH·log(W+H))). The log/sqrt loop is O(WH).
constexpr float kSkSpectralDistanceFieldFar = 1.0e9f;

void SkSpectralDistanceFieldA8(int W, int H,
                                const uint8_t* binaryMask,
                                float* outDistance,
                                double sigmaSpatial);

// Signed variant. Negative inside, positive outside, zero on the
// boundary. Computed by running SkSpectralDistanceFieldA8 once on the
// input mask (distance from "outside" pixels to the foreground) and
// once on the inverted mask (distance from "inside" pixels to the
// background), then signing by which side each pixel originally lies on.
//
// The boundary itself is defined by mask[i] >= 128 (foreground) vs
// mask[i] < 128 (background); for antialiased input the half-coverage
// pixels straddle the zero level set, which is the standard SDF
// convention.
void SkSpectralSignedDistanceFieldA8(int W, int H,
                                      const uint8_t* binaryMask,
                                      float* outDistance,
                                      double sigmaSpatial);

#endif
