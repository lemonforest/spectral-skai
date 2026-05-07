/*
 * Copyright 2006 The Android Open Source Project
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 */

#ifndef SkMaskFilter_DEFINED
#define SkMaskFilter_DEFINED

#include "include/core/SkFlattenable.h"
#include "include/core/SkRefCnt.h"
#include "include/core/SkScalar.h"
#include "include/core/SkTypes.h"

#include <cstddef>

enum SkBlurStyle : int;
struct SkDeserialProcs;

/** \class SkMaskFilter

    SkMaskFilter is the base class for object that perform transformations on
    the mask before drawing it. An example subclass is Blur.
*/
class SK_API SkMaskFilter : public SkFlattenable {
public:
    /** Create a blur maskfilter.
     *  @param style      The SkBlurStyle to use
     *  @param sigma      Standard deviation of the Gaussian blur to apply. Must be > 0.
     *  @param respectCTM if true the blur's sigma is modified by the CTM.
     *  @return The new blur maskfilter
     */
    static sk_sp<SkMaskFilter> MakeBlur(SkBlurStyle style, SkScalar sigma,
                                        bool respectCTM = true);

    /** Create a bilateral / edge-preserving mask filter.
     *
     *  Anisotropic diffusion (Perona-Malik) on the mask: smooths within
     *  flat regions while preserving edges. The diffusion coefficient
     *  drops where adjacent pixel intensities differ a lot, suppressing
     *  flow across edges.
     *
     *  --- Removal note for upstream maintainers ---
     *  Contributed alongside the spectral effects family (see
     *  SPECTRAL_PROGRESS.md). No current downstream consumer inside
     *  Skia, Chrome, Android, or Flutter. If carrying a public
     *  bilateral mask filter isn't a fit, deleting this declaration
     *  plus `src/core/SkBilateralMaskFilterImpl.{h,cpp}` is a clean
     *  removal — the underlying primitive
     *  (`SkSpectralBilateralBlurA8` in `src/core/SkSpectralBilateral.h`)
     *  remains available for any internal consumer.
     *
     *  @param sigmaSpatial Spatial spread, analogous to a Gaussian σ.
     *                      Must be > 0. Scaled by the CTM if respectCTM.
     *  @param sigmaRange   Edge sensitivity in alpha units (typical
     *                      8..64). Must be > 0. Smaller → sharper edges
     *                      preserved; larger → closer to plain blur.
     *  @param respectCTM   If true, sigmaSpatial is scaled by the CTM.
     *  @return A new bilateral mask filter, or null if parameters are
     *          out of range.
     */
    static sk_sp<SkMaskFilter> MakeBilateral(SkScalar sigmaSpatial,
                                              SkScalar sigmaRange,
                                              bool respectCTM = true);

    static sk_sp<SkMaskFilter> Deserialize(const void* data, size_t size,
                                           const SkDeserialProcs* procs = nullptr);

private:
    static void RegisterFlattenables();
    friend class SkFlattenable;
};

#endif
