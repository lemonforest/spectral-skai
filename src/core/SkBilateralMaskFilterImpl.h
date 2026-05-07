/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 */

#ifndef SkBilateralMaskFilterImpl_DEFINED
#define SkBilateralMaskFilterImpl_DEFINED

#include "include/core/SkFlattenable.h"
#include "include/core/SkScalar.h"
#include "src/core/SkMask.h"
#include "src/core/SkMaskFilterBase.h"

class SkMatrix;
class SkReadBuffer;
class SkWriteBuffer;
struct SkIPoint;
struct SkRect;

class SkBilateralMaskFilterImpl : public SkMaskFilterBase {
public:
    SkBilateralMaskFilterImpl(SkScalar sigmaSpatial,
                              SkScalar sigmaRange,
                              bool respectCTM);

    SkMask::Format getFormat() const override;
    bool filterMask(SkMaskBuilder* dst, const SkMask& src, const SkMatrix&,
                    SkIPoint* margin) const override;
    SkMaskFilterBase::Type type() const override {
        return SkMaskFilterBase::Type::kBilateral;
    }
    void computeFastBounds(const SkRect&, SkRect*) const override;

    SkScalar sigmaSpatial() const { return fSigmaSpatial; }
    SkScalar sigmaRange()   const { return fSigmaRange; }
    bool     respectCTM()   const { return fRespectCTM; }

private:
    SkScalar fSigmaSpatial;
    SkScalar fSigmaRange;
    bool     fRespectCTM;

    SkScalar computeXformedSigmaSpatial(const SkMatrix& ctm) const;

    SK_FLATTENABLE_HOOKS(SkBilateralMaskFilterImpl)
    void flatten(SkWriteBuffer&) const override;

    friend class SkMaskFilter;
    friend void sk_register_bilateral_maskfilter_createproc();
};

#endif
