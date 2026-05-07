/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Lattice DCT-II / DCT-III (orthonormalized) for the discrete Laplacian
 * eigendecomposition on a finite grid with Neumann (zero-flux) boundary
 * conditions.
 *
 * The discrete 1D Laplacian on N points with Neumann BC has eigenvectors
 *   v_k[n] = α_k · cos(π · (n + 1/2) · k / N)         k, n in [0, N)
 * with α_0 = √(1/N), α_{k>0} = √(2/N), and eigenvalues
 *   λ_k = 2 · (1 − cos(π k / N))   = 4 · sin²(π k / (2N)).
 *
 * Forward DCT-II projects onto this basis; inverse DCT-III reconstructs.
 * Together they form an orthonormal pair (DCT-III(DCT-II(x)) = x exactly,
 * up to floating-point).
 *
 * The 2D Laplacian on a W×H grid with Neumann BC is separable; its
 * eigenvalues are λ_{k,l} = λ_k^x + λ_l^y, so the 2D DCT-II/III is the
 * row pass composed with the column pass.
 *
 * This is the substrate for SkSpectralMaskBlurA8_DCT (heat kernel via
 * pointwise multiplication of DCT coefficients by exp(−(σ²/2) · λ_{k,l})).
 *
 * Implementation: direct O(N²) per 1D transform; for an W×H grid the 2D
 * transform is O(WH (W+H)). Cosine tables precomputed once per call.
 * No FFT; no external dependencies.
 */

#ifndef SkLatticeDCT_DEFINED
#define SkLatticeDCT_DEFINED

#include <cstddef>

// Forward DCT-II of length N. `in` and `out` may not alias.
// scratchN is a caller-supplied buffer of length >= N (used as the cosine row).
// out[k] = α_k · sum_n in[n] · cos(π · (n + 1/2) · k / N)
void SkDCT2_1d(const double* in, double* out, int N);

// Inverse DCT-III of length N (mathematical inverse of SkDCT2_1d).
// out[n] = sum_k α_k · in[k] · cos(π · (n + 1/2) · k / N)
void SkDCT3_1d(const double* in, double* out, int N);

// 2D forward DCT-II on a row-major (W × H) image. `in` and `out` may alias.
void SkDCT2_2d(const double* in, double* out, int W, int H);

// 2D inverse DCT-III on a row-major (W × H) image. `in` and `out` may alias.
void SkDCT3_2d(const double* in, double* out, int W, int H);

// Multiply every (k, l) DCT coefficient by exp(−(σ²/2) · λ_{k,l}), where
// λ_{k,l} = 2(2 − cos(π k / W) − cos(π l / H)) is the 2D lattice Laplacian
// eigenvalue with Neumann BC. Operates in place. Supports anisotropic σ.
void SkApplyLatticeHeatKernel(double* dctCoeffs,
                              int W, int H,
                              double sigmaX, double sigmaY);

#endif
