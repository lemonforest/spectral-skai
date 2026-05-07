/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Integration tests for SkImageFilters::SpectralDropShadow and
 * SpectralDropShadowOnly. Drop shadow is composition of
 *   SpectralBlur + ColorFilter(tint, SrcIn) + Translate(dx, dy) + Merge(orig)
 * — same recipe Skia's regular DropShadow uses, with SpectralBlur as the
 * blur step. These tests verify the composition is wired correctly:
 *
 *   1. The factory rejects bad parameters (non-finite, negative σ).
 *   2. DropShadow renders BOTH the original AND a tinted/offset/blurred
 *      shadow underneath.
 *   3. DropShadowOnly renders ONLY the shadow (no original on top).
 *   4. Distinguishing the two is observable on a small bitmap.
 */

#include "include/core/SkBitmap.h"
#include "include/core/SkCanvas.h"
#include "include/core/SkColor.h"
#include "include/core/SkImage.h"
#include "include/core/SkImageFilter.h"
#include "include/core/SkImageInfo.h"
#include "include/core/SkPaint.h"
#include "include/core/SkRect.h"
#include "include/core/SkRefCnt.h"
#include "include/core/SkSamplingOptions.h"
#include "include/core/SkSurface.h"
#include "include/effects/SkImageFilters.h"
#include "tests/Test.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {

sk_sp<SkImage> make_white_square_on_clear(int W, int H, int side) {
    SkBitmap bm;
    bm.allocN32Pixels(W, H);
    bm.eraseColor(SK_ColorTRANSPARENT);
    SkCanvas c(bm);
    SkPaint p;
    p.setColor(SK_ColorWHITE);
    const int x0 = (W - side) / 2;
    const int y0 = (H - side) / 2;
    c.drawRect(SkRect::MakeXYWH(x0, y0, side, side), p);
    bm.setImmutable();
    return bm.asImage();
}

SkBitmap render_with_filter(int W, int H,
                             const sk_sp<SkImage>& src,
                             sk_sp<SkImageFilter> filter,
                             SkColor canvasClear) {
    auto surf = SkSurfaces::Raster(SkImageInfo::MakeN32Premul(W, H));
    SkASSERT(surf);
    surf->getCanvas()->clear(canvasClear);
    SkPaint paint;
    paint.setImageFilter(std::move(filter));
    surf->getCanvas()->drawImage(src, 0, 0, SkSamplingOptions{}, &paint);
    SkBitmap dst;
    dst.allocN32Pixels(W, H);
    surf->readPixels(dst, 0, 0);
    return dst;
}

}  // namespace

DEF_TEST(SkSpectralDropShadow_PublicAPI, reporter) {
    REPORTER_ASSERT(reporter,
        SkImageFilters::SpectralDropShadow(
            4.0f, 4.0f, 2.0f, 2.0f, SK_ColorBLACK, nullptr) != nullptr);
    REPORTER_ASSERT(reporter,
        SkImageFilters::SpectralDropShadowOnly(
            4.0f, 4.0f, 2.0f, 2.0f, SK_ColorBLACK, nullptr) != nullptr);
    // Negative σ is rejected by SpectralBlur (the inner filter), which
    // returns null, and the resulting filter graph is null.
    REPORTER_ASSERT(reporter,
        SkImageFilters::SpectralDropShadow(
            4.0f, 4.0f, -1.0f, 2.0f, SK_ColorBLACK, nullptr) == nullptr);
    REPORTER_ASSERT(reporter,
        SkImageFilters::SpectralDropShadow(
            4.0f, 4.0f, 2.0f, NAN, SK_ColorBLACK, nullptr) == nullptr);
}

DEF_TEST(SkSpectralDropShadow_RendersOriginalAndShadow, reporter) {
    // White square, drop shadow offset down-right with a black blurred
    // shadow underneath. The original white square stays where it was,
    // and a black-ish region appears at the offset position.
    constexpr int W = 64, H = 64, kSquare = 16;
    sk_sp<SkImage> src = make_white_square_on_clear(W, H, kSquare);

    auto filter = SkImageFilters::SpectralDropShadow(
        /*dx=*/8.0f, /*dy=*/8.0f,
        /*sigmaX=*/2.0f, /*sigmaY=*/2.0f,
        SK_ColorBLACK, nullptr);
    REPORTER_ASSERT(reporter, filter != nullptr);

    SkBitmap dst = render_with_filter(W, H, src, std::move(filter),
                                       SK_ColorTRANSPARENT);

    // The centre of the original square (white) should still be white-ish.
    const SkColor centre = dst.getColor(W / 2, H / 2);
    // The offset position (down-right of centre) should be tinted black-ish
    // by the shadow (R, G, B near 0; A non-trivial).
    const SkColor shadow = dst.getColor(W / 2 + 8, H / 2 + 8);
    std::fprintf(stderr,
        "[spectral-drop-shadow] centre=#%08x  shadow-at-offset=#%08x\n",
        centre, shadow);

    // Original white square preserved at the centre.
    REPORTER_ASSERT(reporter, SkColorGetR(centre) > 200);
    REPORTER_ASSERT(reporter, SkColorGetG(centre) > 200);
    REPORTER_ASSERT(reporter, SkColorGetB(centre) > 200);

    // Shadow visible at the offset position — alpha well above zero,
    // luminance below the original.
    REPORTER_ASSERT(reporter, SkColorGetA(shadow) > 32,
                    "shadow alpha too low: %d", SkColorGetA(shadow));
}

DEF_TEST(SkSpectralDropShadow_OnlyRendersShadow, reporter) {
    // ShadowOnly variant — the original input does NOT appear in the
    // output. At the original square's centre we should see *only* the
    // (offset, blurred, tinted) shadow's tail, which for an 8-pixel
    // offset is largely transparent at the centre of a 16-square.
    constexpr int W = 64, H = 64, kSquare = 16;
    sk_sp<SkImage> src = make_white_square_on_clear(W, H, kSquare);

    auto filter = SkImageFilters::SpectralDropShadowOnly(
        /*dx=*/8.0f, /*dy=*/8.0f,
        /*sigmaX=*/2.0f, /*sigmaY=*/2.0f,
        SK_ColorBLACK, nullptr);
    REPORTER_ASSERT(reporter, filter != nullptr);

    SkBitmap dst = render_with_filter(W, H, src, std::move(filter),
                                       SK_ColorTRANSPARENT);

    const SkColor centre = dst.getColor(W / 2, H / 2);
    const SkColor shadow = dst.getColor(W / 2 + 8, H / 2 + 8);
    std::fprintf(stderr,
        "[spectral-drop-shadow-only] centre=#%08x  shadow-at-offset=#%08x\n",
        centre, shadow);

    // No white original — RGB at centre should be near zero, alpha low.
    REPORTER_ASSERT(reporter, SkColorGetR(centre) < 64,
                    "shadow-only: centre R should be low: %d",
                    SkColorGetR(centre));
    REPORTER_ASSERT(reporter, SkColorGetG(centre) < 64);
    REPORTER_ASSERT(reporter, SkColorGetB(centre) < 64);

    // Shadow body still present at the offset.
    REPORTER_ASSERT(reporter, SkColorGetA(shadow) > 32,
                    "shadow alpha too low: %d", SkColorGetA(shadow));
}
