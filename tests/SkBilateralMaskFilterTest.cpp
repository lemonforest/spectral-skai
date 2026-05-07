/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Public-API integration tests for SkMaskFilter::MakeBilateral.
 *
 *   1. Factory rejects invalid parameters.
 *   2. filterMask() through the public mask-filter pipeline produces the
 *      same edge-preserving behaviour we measured at the primitive level.
 *   3. Serialization round-trips: data == original after flatten/deserialize.
 */

#include "include/core/SkData.h"
#include "include/core/SkMaskFilter.h"
#include "include/core/SkMatrix.h"
#include "include/core/SkRect.h"
#include "include/core/SkRefCnt.h"
#include "include/private/base/SkTemplates.h"
#include "src/core/SkMask.h"
#include "src/core/SkMaskFilterBase.h"
#include "tests/Test.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

void make_step_edge(uint8_t* m, int w, int h) {
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            m[y * w + x] = (x < w / 2) ? 0 : 255;
}

int max_horizontal_gradient(const uint8_t* m, int w, int h) {
    int g = 0;
    for (int y = 0; y < h; ++y) {
        const uint8_t* row = m + y * w;
        for (int x = 0; x + 1 < w; ++x) {
            g = std::max(g, std::abs(static_cast<int>(row[x + 1])
                                   - static_cast<int>(row[x])));
        }
    }
    return g;
}

}  // namespace

DEF_TEST(SkBilateralMaskFilter_PublicAPI, reporter) {
    // Valid → non-null.
    REPORTER_ASSERT(reporter,
                    SkMaskFilter::MakeBilateral(/*spatial=*/4, /*range=*/16) != nullptr);
    REPORTER_ASSERT(reporter,
                    SkMaskFilter::MakeBilateral(2, 8, /*respectCTM=*/false) != nullptr);

    // Invalid → null.
    REPORTER_ASSERT(reporter, SkMaskFilter::MakeBilateral(0, 16) == nullptr);
    REPORTER_ASSERT(reporter, SkMaskFilter::MakeBilateral(4, 0) == nullptr);
    REPORTER_ASSERT(reporter, SkMaskFilter::MakeBilateral(-1, 16) == nullptr);
    REPORTER_ASSERT(reporter, SkMaskFilter::MakeBilateral(4, -1) == nullptr);
    REPORTER_ASSERT(reporter, SkMaskFilter::MakeBilateral(NAN, 16) == nullptr);

    // computeFastBounds: pad by 3·σ_spatial on each side.
    auto mf = SkMaskFilter::MakeBilateral(4, 16);
    SkRect src = SkRect::MakeWH(100, 100);
    SkRect dst;
    as_MFB(mf)->computeFastBounds(src, &dst);
    REPORTER_ASSERT(reporter, dst.fLeft   == src.fLeft   - 12);
    REPORTER_ASSERT(reporter, dst.fTop    == src.fTop    - 12);
    REPORTER_ASSERT(reporter, dst.fRight  == src.fRight  + 12);
    REPORTER_ASSERT(reporter, dst.fBottom == src.fBottom + 12);
}

DEF_TEST(SkBilateralMaskFilter_FilterMaskEdgePreservation, reporter) {
    // The skeleton-level test (SpectralBilateralEdgePreservation) verifies
    // SkSpectralBilateralBlurA8 directly. This test verifies that the same
    // edge-preserving behaviour is reachable through the public mask-filter
    // API — proving the wiring (filterMask, CTM handling, dst allocation)
    // is correct.
    constexpr int W = 64, H = 32;
    skia_private::AutoTMalloc<uint8_t> srcImg(W * H);
    make_step_edge(srcImg.get(), W, H);
    SkMask src(srcImg.get(), SkIRect::MakeWH(W, H), SkToU32(W),
               SkMask::kA8_Format);

    auto mf = SkMaskFilter::MakeBilateral(/*spatial=*/4, /*range=*/16,
                                          /*respectCTM=*/false);
    REPORTER_ASSERT(reporter, mf != nullptr);

    SkMaskBuilder dst;
    SkIPoint margin = {-1, -1};
    bool ok = as_MFB(mf)->filterMask(&dst, src, SkMatrix::I(), &margin);
    REPORTER_ASSERT(reporter, ok);
    REPORTER_ASSERT(reporter, dst.fImage != nullptr);
    REPORTER_ASSERT(reporter, margin.x() == 12 && margin.y() == 12);

    const int gradOut = max_horizontal_gradient(dst.image(),
                                                 dst.fBounds.width(),
                                                 dst.fBounds.height());
    std::fprintf(stderr,
        "[bilateral-mf] through-filter step-edge max-grad = %d (expect ≥ 200)\n",
        gradOut);
    REPORTER_ASSERT(reporter, gradOut >= 200,
                    "edge gradient %d too low — wiring may be wrong", gradOut);

    SkMaskBuilder::FreeImage(dst.image());
}

DEF_TEST(SkBilateralMaskFilter_SerializationRoundTrip, reporter) {
    auto mf = SkMaskFilter::MakeBilateral(/*spatial=*/3.5f, /*range=*/12.5f,
                                          /*respectCTM=*/false);
    REPORTER_ASSERT(reporter, mf != nullptr);

    sk_sp<SkData> data = mf->serialize();
    REPORTER_ASSERT(reporter, data != nullptr && data->size() > 0);

    auto mf2 = SkMaskFilter::Deserialize(data->data(), data->size());
    REPORTER_ASSERT(reporter, mf2 != nullptr);

    // Both should produce identical output on the same input.
    constexpr int W = 32, H = 32;
    skia_private::AutoTMalloc<uint8_t> srcImg(W * H);
    for (int i = 0; i < W * H; ++i) {
        srcImg[i] = static_cast<uint8_t>((i * 17) & 0xFF);
    }
    SkMask src(srcImg.get(), SkIRect::MakeWH(W, H), SkToU32(W),
               SkMask::kA8_Format);

    SkMaskBuilder d1, d2;
    SkIPoint m1{}, m2{};
    REPORTER_ASSERT(reporter,
                    as_MFB(mf )->filterMask(&d1, src, SkMatrix::I(), &m1));
    REPORTER_ASSERT(reporter,
                    as_MFB(mf2)->filterMask(&d2, src, SkMatrix::I(), &m2));
    REPORTER_ASSERT(reporter, d1.fBounds == d2.fBounds);
    REPORTER_ASSERT(reporter, m1 == m2);
    const size_t n = SkToSizeT(d1.fBounds.width())
                   * SkToSizeT(d1.fBounds.height());
    REPORTER_ASSERT(reporter, std::memcmp(d1.image(), d2.image(), n) == 0,
                    "deserialized filter produced different output");

    SkMaskBuilder::FreeImage(d1.image());
    SkMaskBuilder::FreeImage(d2.image());
}
