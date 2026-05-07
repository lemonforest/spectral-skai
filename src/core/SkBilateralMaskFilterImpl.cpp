/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Public mask-filter wrapper around SkSpectralBilateralBlurA8.
 *
 * Acts the same way SkBlurMaskFilterImpl wraps the Gaussian blur — accepts
 * an A8 mask, calls the spectral primitive, returns the filtered mask.
 * Spatial sigma scales with the CTM (when respectCTM is true), matching
 * the blur convention; range sigma is in alpha units and is CTM-invariant.
 */

#include "src/core/SkBilateralMaskFilterImpl.h"

#include "include/core/SkFlattenable.h"
#include "include/core/SkMaskFilter.h"
#include "include/core/SkMatrix.h"
#include "include/core/SkRect.h"
#include "include/core/SkRefCnt.h"
#include "include/core/SkScalar.h"
#include "include/private/base/SkAssert.h"
#include "include/private/base/SkFloatingPoint.h"
#include "include/private/base/SkTemplates.h"
#include "src/core/SkExtractAlpha.h"
#include "src/core/SkMask.h"
#include "src/core/SkReadBuffer.h"
#include "src/core/SkSpectralBilateral.h"
#include "src/core/SkWriteBuffer.h"

#include <algorithm>

SkBilateralMaskFilterImpl::SkBilateralMaskFilterImpl(SkScalar sigmaSpatial,
                                                     SkScalar sigmaRange,
                                                     bool respectCTM)
    : fSigmaSpatial(sigmaSpatial)
    , fSigmaRange(sigmaRange)
    , fRespectCTM(respectCTM) {
    SkASSERT(fSigmaSpatial > 0);
    SkASSERT(fSigmaRange   > 0);
}

SkMask::Format SkBilateralMaskFilterImpl::getFormat() const {
    return SkMask::kA8_Format;
}

SkScalar SkBilateralMaskFilterImpl::computeXformedSigmaSpatial(const SkMatrix& ctm) const {
    constexpr SkScalar kMaxSigma = SkIntToScalar(128);
    SkScalar s = fRespectCTM ? ctm.mapRadius(fSigmaSpatial) : fSigmaSpatial;
    return std::min(s, kMaxSigma);
}

bool SkBilateralMaskFilterImpl::filterMask(SkMaskBuilder* dst,
                                            const SkMask& src,
                                            const SkMatrix& matrix,
                                            SkIPoint* margin) const {
    const SkScalar sigmaSpatial = this->computeXformedSigmaSpatial(matrix);
    if (!SkIsFinite(sigmaSpatial) || sigmaSpatial <= 0) {
        return false;
    }
    // For non-A8 formats, extract alpha to a temporary A8 plane and run
    // the bilateral on that. Mask filters always emit single-channel
    // coverage (A8), so this matches the existing convention.
    skia_private::AutoTMalloc<uint8_t> alphaBuf;
    const SkMask srcA8 = (src.fFormat == SkMask::kA8_Format)
                            ? src
                            : SkExtractAlphaToA8(src, &alphaBuf);
    const SkIPoint m = SkSpectralBilateralBlurA8(sigmaSpatial,
                                                 fSigmaRange,
                                                 srcA8,
                                                 dst);
    if (margin) {
        *margin = m;
    }
    return dst->fImage != nullptr;
}

void SkBilateralMaskFilterImpl::computeFastBounds(const SkRect& src,
                                                   SkRect* dst) const {
    const SkScalar pad = 3.0f * fSigmaSpatial;
    dst->setLTRB(src.fLeft  - pad, src.fTop    - pad,
                 src.fRight + pad, src.fBottom + pad);
}

sk_sp<SkFlattenable> SkBilateralMaskFilterImpl::CreateProc(SkReadBuffer& buffer) {
    const SkScalar sigmaSpatial = buffer.readScalar();
    const SkScalar sigmaRange   = buffer.readScalar();
    const bool     respectCTM   = buffer.readBool();
    return SkMaskFilter::MakeBilateral(sigmaSpatial, sigmaRange, respectCTM);
}

void SkBilateralMaskFilterImpl::flatten(SkWriteBuffer& buffer) const {
    buffer.writeScalar(fSigmaSpatial);
    buffer.writeScalar(fSigmaRange);
    buffer.writeBool(fRespectCTM);
}

void sk_register_bilateral_maskfilter_createproc() {
    SK_REGISTER_FLATTENABLE(SkBilateralMaskFilterImpl);
}

sk_sp<SkMaskFilter> SkMaskFilter::MakeBilateral(SkScalar sigmaSpatial,
                                                 SkScalar sigmaRange,
                                                 bool respectCTM) {
    if (!SkIsFinite(sigmaSpatial) || sigmaSpatial <= 0) {
        return nullptr;
    }
    if (!SkIsFinite(sigmaRange) || sigmaRange <= 0) {
        return nullptr;
    }
    return sk_sp<SkMaskFilter>(
        new SkBilateralMaskFilterImpl(sigmaSpatial, sigmaRange, respectCTM));
}
