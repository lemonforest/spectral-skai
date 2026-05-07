/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * True 4-channel bilateral / edge-preserving smoothing for color SkImages.
 *
 * Wraps the `SkSpectralBilateralBlurRGBA8888` primitive (joint similarity
 * across R, G, B, A via `W_ij = exp(-||p_i - p_j||² / 2σ_range²)`) behind a
 * caller-friendly SkImage-in / SkImage-out API. Per-channel diffusion is
 * gated by the *same* scalar weight, so pixels differing across multiple
 * channels jointly (e.g., across a colour edge) get a tiny weight even
 * when any individual channel difference looks moderate.
 *
 * For mask-filter use (single-channel coverage in, single-channel coverage
 * out) see `SkMaskFilter::MakeBilateral`. This is the colour-image
 * counterpart.
 *
 * CPU-only in this revision. Full SkImageFilter pipeline integration —
 * including GPU paths and chaining — is a follow-on; see
 * SPECTRAL_TODO.md §9 for the roadmap. Callers who want pipeline
 * integration today can apply this function to their input SkImage and
 * then wrap the result with `SkImageFilters::Image(...)`.
 *
 * --- Removal note for upstream maintainers ---
 * This API was contributed alongside the spectral effects family
 * (SkImageFilters::SpectralBlur, SkShaders::SpectralNoise,
 * SkMaskFilter::MakeBilateral). It has no current downstream consumer
 * inside Skia, Chrome, Android, or Flutter. If carrying a public CPU
 * bilateral primitive isn't a fit for the project, deleting this
 * header + its corresponding `src/effects/SkBilateralImage.cpp` is a
 * clean removal — the underlying operator
 * (`SkSpectralBilateralBlurRGBA8888`) lives in `src/core/` and stays
 * available for any internal consumer. See SPECTRAL_PROGRESS.md for
 * the full provenance.
 */

#ifndef SkBilateralImage_DEFINED
#define SkBilateralImage_DEFINED

#include "include/core/SkImage.h"  // IWYU pragma: keep
#include "include/core/SkRefCnt.h"
#include "include/private/base/SkAPI.h"

namespace SkBilateralImage {

/**
 *  Apply edge-preserving bilateral smoothing to a colour SkImage.
 *
 *  @param src           The input SkImage. Must be a CPU image with a
 *                       single byte per channel (kRGBA_8888,
 *                       kBGRA_8888, or kN32). GPU-backed images and
 *                       other colour types are not supported in this
 *                       revision (returns null).
 *  @param sigmaSpatial  Blur radius (analogous to a Gaussian σ;
 *                       controls the number of diffusion passes:
 *                       N = ⌈2σ²⌉). Must be > 0.
 *  @param sigmaRange    Edge sensitivity in 0..255 scale. Smaller →
 *                       sharper edges preserved; larger → closer to a
 *                       plain colour-channel Gaussian. Typical 8..64.
 *                       Must be > 0.
 *  @return A new CPU-backed SkImage with the smoothed result, or null
 *          on parameter error or unsupported input format.
 */
SK_API sk_sp<SkImage> Apply(sk_sp<SkImage> src,
                             double sigmaSpatial,
                             double sigmaRange);

}  // namespace SkBilateralImage

#endif
