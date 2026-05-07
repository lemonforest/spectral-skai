/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 */

#include "include/effects/SkBilateralImage.h"

#include "include/core/SkAlphaType.h"
#include "include/core/SkBitmap.h"
#include "include/core/SkColorType.h"
#include "include/core/SkData.h"
#include "include/core/SkImage.h"
#include "include/core/SkImageInfo.h"
#include "include/core/SkPixmap.h"
#include "include/core/SkRefCnt.h"
#include "include/private/base/SkAssert.h"
#include "include/private/base/SkFloatingPoint.h"
#include "src/core/SkSpectralBilateral.h"

#include <cstdint>
#include <cstring>

namespace SkBilateralImage {

sk_sp<SkImage> Apply(sk_sp<SkImage> src,
                      double sigmaSpatial,
                      double sigmaRange) {
    if (!src) return nullptr;
    if (!SkIsFinite(sigmaSpatial) || sigmaSpatial <= 0) return nullptr;
    if (!SkIsFinite(sigmaRange)   || sigmaRange   <= 0) return nullptr;

    // The primitive operates on packed 4-byte-per-pixel data. Read the
    // source into a CPU pixmap; if it isn't already in a single-byte-per-
    // channel form we read it back through readPixels into kRGBA_8888.
    const int W = src->width();
    const int H = src->height();
    if (W <= 0 || H <= 0) return nullptr;

    SkBitmap srcBm;
    SkImageInfo bgra = SkImageInfo::Make(W, H,
                                          kRGBA_8888_SkColorType,
                                          kUnpremul_SkAlphaType);
    if (!srcBm.tryAllocPixels(bgra)) return nullptr;
    SkPixmap srcPm;
    if (!srcBm.peekPixels(&srcPm)) return nullptr;
    if (!src->readPixels(/*context=*/nullptr, srcPm, /*srcX=*/0, /*srcY=*/0)) {
        return nullptr;
    }

    // Allocate destination in the same format.
    SkBitmap dstBm;
    if (!dstBm.tryAllocPixels(bgra)) return nullptr;

    // Run the primitive. The pixel layout matches what
    // SkSpectralBilateralBlurRGBA8888 expects: contiguous RGBA bytes
    // per pixel.
    SkSpectralBilateralBlurRGBA8888(
        W, H,
        static_cast<const uint8_t*>(srcBm.getPixels()), srcBm.rowBytes(),
        static_cast<uint8_t*>(dstBm.getPixels()),       dstBm.rowBytes(),
        sigmaSpatial, sigmaRange);

    // Wrap the result as an SkImage. asImage() ref-counts the bitmap's
    // pixel ref; the returned SkImage is CPU-backed and immutable.
    dstBm.setImmutable();
    return dstBm.asImage();
}

}  // namespace SkBilateralImage
