/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Spectral blur image filter — Gaussian blur computed via the
 * lattice-Laplacian heat kernel on the eigenmode (DCT) basis. The
 * mathematical engine is `apply_spectral_heat_kernel_a8` from
 * `SkSpectralBlur.cpp`, called per-channel by `SkSpectralBlurRGBA8888`.
 * This file is the SkImageFilter pipeline integration: bounds
 * management, child resolution, CPU-bitmap intermediate, FilterResult
 * packaging.
 *
 * The structure mirrors `SkBlurImageFilter` deliberately so future
 * readers can A/B them. The substantive difference is that
 * `SkBlurImageFilter::onFilterImage` calls into `SkBlurEngine` through
 * `Builder::blur(sigma)` (which has CPU and GPU paths), while we
 * resolve the child output to a CPU bitmap and run our own primitive
 * on it. CPU-only is a deliberate constraint for the first revision —
 * GPU integration is a follow-on (see SPECTRAL_TODO.md §2.4).
 */

#include "include/core/SkAlphaType.h"
#include "include/core/SkBitmap.h"
#include "include/core/SkBlendMode.h"
#include "include/core/SkColor.h"
#include "include/core/SkColorFilter.h"
#include "include/core/SkColorSpace.h"
#include "include/core/SkColorType.h"
#include "include/core/SkFlattenable.h"
#include "include/core/SkImage.h"
#include "include/core/SkImageFilter.h"
#include "include/core/SkImageInfo.h"
#include "include/core/SkMatrix.h"
#include "include/core/SkPixmap.h"
#include "include/core/SkPoint.h"
#include "include/core/SkRect.h"
#include "include/core/SkRefCnt.h"
#include "include/core/SkSamplingOptions.h"
#include "include/core/SkScalar.h"
#include "include/core/SkSize.h"
#include "include/core/SkSurfaceProps.h"
#include "include/core/SkTypes.h"
#include "include/effects/SkImageFilters.h"
#include "include/private/base/SkAssert.h"
#include "include/private/base/SkFloatingPoint.h"
#include "src/core/SkImageFilterTypes.h"
#include "src/core/SkImageFilter_Base.h"
#include "src/core/SkReadBuffer.h"
#include "src/core/SkSpecialImage.h"
#include "src/core/SkSpectralBlur.h"
#include "src/core/SkWriteBuffer.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>

namespace {

class SkSpectralBlurImageFilter final : public SkImageFilter_Base {
public:
    SkSpectralBlurImageFilter(SkSize sigma, sk_sp<SkImageFilter> input)
            : SkImageFilter_Base(&input, 1)
            , fSigma(sigma) {}

    SkRect computeFastBounds(const SkRect&) const override;

protected:
    void flatten(SkWriteBuffer&) const override;

private:
    friend void ::SkRegisterSpectralBlurImageFilterFlattenable();
    SK_FLATTENABLE_HOOKS(SkSpectralBlurImageFilter)

    skif::FilterResult onFilterImage(const skif::Context& context) const override;

    skif::LayerSpace<SkIRect> onGetInputLayerBounds(
            const skif::Mapping& mapping,
            const skif::LayerSpace<SkIRect>& desiredOutput,
            std::optional<skif::LayerSpace<SkIRect>> contentBounds) const override;

    std::optional<skif::LayerSpace<SkIRect>> onGetOutputLayerBounds(
            const skif::Mapping& mapping,
            std::optional<skif::LayerSpace<SkIRect>> contentBounds) const override;

    // Map sigma from parameter space to layer space, clamped to a sane
    // upper bound. (`SkBlurImageFilter` has the same bracket; we use the
    // same number for consistency.)
    skif::LayerSpace<SkSize> mapSigma(const skif::Mapping& mapping) const;

    // 3σ kernel reach in each direction.
    skif::LayerSpace<SkIRect> kernelBounds(const skif::Mapping& mapping,
                                            skif::LayerSpace<SkIRect> bounds) const {
        const skif::LayerSpace<SkSize> sigma = this->mapSigma(mapping);
        bounds.outset(skif::LayerSpace<SkSize>(
            {3 * sigma.width(), 3 * sigma.height()}).ceil());
        return bounds;
    }

    skif::ParameterSpace<SkSize> fSigma;
};

constexpr SkScalar kMaxSigma = 128.f;

}  // namespace

sk_sp<SkImageFilter> SkImageFilters::SpectralBlur(
        SkScalar sigmaX, SkScalar sigmaY,
        sk_sp<SkImageFilter> input,
        const CropRect& cropRect) {
    if (!SkIsFinite(sigmaX, sigmaY) || sigmaX < 0.f || sigmaY < 0.f) {
        return nullptr;
    }
    sk_sp<SkImageFilter> filter = sk_make_sp<SkSpectralBlurImageFilter>(
        SkSize{sigmaX, sigmaY}, std::move(input));
    if (cropRect) {
        filter = SkImageFilters::Crop(*cropRect, SkTileMode::kDecal,
                                       std::move(filter));
    }
    return filter;
}

void SkRegisterSpectralBlurImageFilterFlattenable() {
    SK_REGISTER_FLATTENABLE(SkSpectralBlurImageFilter);
}

sk_sp<SkFlattenable> SkSpectralBlurImageFilter::CreateProc(SkReadBuffer& buffer) {
    SK_IMAGEFILTER_UNFLATTEN_COMMON(common, 1);
    const SkScalar sigmaX = buffer.readScalar();
    const SkScalar sigmaY = buffer.readScalar();
    return SkImageFilters::SpectralBlur(
        sigmaX, sigmaY, common.getInput(0), common.cropRect());
}

void SkSpectralBlurImageFilter::flatten(SkWriteBuffer& buffer) const {
    this->SkImageFilter_Base::flatten(buffer);
    buffer.writeScalar(SkSize(fSigma).fWidth);
    buffer.writeScalar(SkSize(fSigma).fHeight);
}

skif::LayerSpace<SkSize> SkSpectralBlurImageFilter::mapSigma(
        const skif::Mapping& mapping) const {
    skif::LayerSpace<SkSize> sigma = mapping.paramToLayer(fSigma);
    sigma = skif::LayerSpace<SkSize>({std::min(sigma.width(),  kMaxSigma),
                                       std::min(sigma.height(), kMaxSigma)});
    if (!SkIsFinite(sigma.width()) || sigma.width() < 0.f) {
        sigma = skif::LayerSpace<SkSize>({0.f, sigma.height()});
    }
    if (!SkIsFinite(sigma.height()) || sigma.height() < 0.f) {
        sigma = skif::LayerSpace<SkSize>({sigma.width(), 0.f});
    }
    return sigma;
}

skif::FilterResult SkSpectralBlurImageFilter::onFilterImage(
        const skif::Context& ctx) const {
    // Request the input image expanded by the 3σ kernel reach so the
    // diffusion has room to spread without leaking off the edge of the
    // child's content. The same pattern SkBlurImageFilter uses.
    const skif::Context inputCtx = ctx.withNewDesiredOutput(
        this->kernelBounds(ctx.mapping(), ctx.desiredOutput()));
    skif::FilterResult childOutput = this->getChildOutput(0, inputCtx);

    const skif::LayerSpace<SkSize> sigma = this->mapSigma(ctx.mapping());
    if (sigma.width() == 0.f && sigma.height() == 0.f) {
        return childOutput;
    }

    // Resolve the child output to a CPU SkSpecialImage at a known
    // origin in layer space.
    SkIPoint childOriginOffset = {0, 0};
    sk_sp<SkSpecialImage> childImage =
        childOutput.imageAndOffset(ctx, &childOriginOffset);
    if (!childImage) {
        return {};
    }

    // Pull the special image's pixels into a CPU bitmap. If
    // SkSpecialImages::AsBitmap fails (GPU-only image with no readback),
    // we have to bail; GPU-side spectral blur is the follow-on item.
    SkBitmap childBm;
    if (!SkSpecialImages::AsBitmap(childImage.get(), &childBm)) {
        return {};
    }
    // Force an N32 / unpremul-byte working format. asImage() above may
    // hand back any colour type; the primitive operates on packed RGBA8.
    const int W = childBm.width();
    const int H = childBm.height();
    if (W <= 0 || H <= 0) {
        return {};
    }
    const SkImageInfo workInfo = SkImageInfo::Make(
        W, H, kRGBA_8888_SkColorType, kUnpremul_SkAlphaType);
    SkBitmap srcBm;
    if (!srcBm.tryAllocPixels(workInfo)) {
        return {};
    }
    {
        SkPixmap srcPm;
        if (!srcBm.peekPixels(&srcPm)) return {};
        if (!childBm.readPixels(srcPm, 0, 0)) {
            return {};
        }
    }
    SkBitmap dstBm;
    if (!dstBm.tryAllocPixels(workInfo)) {
        return {};
    }

    SkSpectralBlurRGBA8888(W, H,
                            static_cast<const uint8_t*>(srcBm.getPixels()),
                            srcBm.rowBytes(),
                            static_cast<uint8_t*>(dstBm.getPixels()),
                            dstBm.rowBytes(),
                            sigma.width(), sigma.height());
    dstBm.setImmutable();
    sk_sp<SkImage> dstImage = dstBm.asImage();
    if (!dstImage) {
        return {};
    }

    // Wrap the result as a FilterResult positioned at the child's origin.
    // MakeFromImage takes a src rect (in image space) and a dst rect (in
    // parameter space); for our pixel-aligned same-size output, both
    // rects are identical.
    const SkRect srcRect = SkRect::MakeIWH(W, H);
    const skif::ParameterSpace<SkRect> dstRect{
        SkRect::MakeXYWH(static_cast<SkScalar>(childOriginOffset.x()),
                          static_cast<SkScalar>(childOriginOffset.y()),
                          static_cast<SkScalar>(W),
                          static_cast<SkScalar>(H))};
    return skif::FilterResult::MakeFromImage(
        ctx, std::move(dstImage), srcRect, dstRect,
        skif::FilterResult::kDefaultSampling);
}

skif::LayerSpace<SkIRect> SkSpectralBlurImageFilter::onGetInputLayerBounds(
        const skif::Mapping& mapping,
        const skif::LayerSpace<SkIRect>& desiredOutput,
        std::optional<skif::LayerSpace<SkIRect>> contentBounds) const {
    const skif::LayerSpace<SkIRect> requiredInput =
        this->kernelBounds(mapping, desiredOutput);
    return this->getChildInputLayerBounds(0, mapping, requiredInput, contentBounds);
}

std::optional<skif::LayerSpace<SkIRect>>
SkSpectralBlurImageFilter::onGetOutputLayerBounds(
        const skif::Mapping& mapping,
        std::optional<skif::LayerSpace<SkIRect>> contentBounds) const {
    auto childOutput = this->getChildOutputLayerBounds(0, mapping, contentBounds);
    if (childOutput) {
        return this->kernelBounds(mapping, *childOutput);
    }
    return skif::LayerSpace<SkIRect>::Unbounded();
}

SkRect SkSpectralBlurImageFilter::computeFastBounds(const SkRect& src) const {
    SkRect bounds = this->getInput(0) ? this->getInput(0)->computeFastBounds(src) : src;
    bounds.outset(SkSize(fSigma).width()  * 3,
                  SkSize(fSigma).height() * 3);
    return bounds;
}

// ============================================================================
// SpectralDropShadow / SpectralDropShadowOnly
//
// Drop shadow ≡ blur + tint(SrcIn, color) + offset(translate) + merge(orig).
// Same recipe Skia's existing `DropShadow` uses (see
// `make_drop_shadow_graph` in SkDropShadowImageFilter.cpp); only the blur
// node is different — `SpectralBlur` instead of `Blur`. The recipe itself
// is the SSoT for "what is a drop shadow" and is mirrored here exactly so
// that a future change to either path can be diffed against the other.
// ============================================================================

namespace {

sk_sp<SkImageFilter> make_spectral_drop_shadow_graph(
        SkVector offset, SkSize sigma, SkColor4f color,
        sk_sp<SkColorSpace> colorSpace, bool shadowOnly,
        sk_sp<SkImageFilter> input,
        const SkImageFilters::CropRect& cropRect) {
    sk_sp<SkImageFilter> filter = input;
    filter = SkImageFilters::SpectralBlur(sigma.fWidth, sigma.fHeight,
                                           std::move(filter));
    filter = SkImageFilters::ColorFilter(
        SkColorFilters::Blend(color, std::move(colorSpace),
                               SkBlendMode::kSrcIn),
        std::move(filter));
    filter = SkImageFilters::MatrixTransform(
        SkMatrix::Translate(offset.fX, offset.fY),
        SkFilterMode::kLinear,
        std::move(filter));
    if (!shadowOnly) {
        filter = SkImageFilters::Merge(std::move(filter), std::move(input));
    }
    if (cropRect) {
        filter = SkImageFilters::Crop(*cropRect, std::move(filter));
    }
    return filter;
}

}  // namespace

// Both factory variants share input-validation. Invalid σ would otherwise
// silently produce a no-blur shadow because SpectralBlur returns null for
// bad sigma and the surrounding chain treats a null filter as "use source."
static bool drop_shadow_args_valid(SkScalar dx, SkScalar dy,
                                    SkScalar sigmaX, SkScalar sigmaY) {
    return SkIsFinite(dx, dy)
        && SkIsFinite(sigmaX, sigmaY)
        && sigmaX >= 0.0f && sigmaY >= 0.0f;
}

sk_sp<SkImageFilter> SkImageFilters::SpectralDropShadow(
        SkScalar dx, SkScalar dy, SkScalar sigmaX, SkScalar sigmaY,
        SkColor4f color, sk_sp<SkColorSpace> colorSpace,
        sk_sp<SkImageFilter> input,
        const CropRect& cropRect) {
    if (!drop_shadow_args_valid(dx, dy, sigmaX, sigmaY)) {
        return nullptr;
    }
    return make_spectral_drop_shadow_graph(
        {dx, dy}, {sigmaX, sigmaY}, color, std::move(colorSpace),
        /*shadowOnly=*/false, std::move(input), cropRect);
}

sk_sp<SkImageFilter> SkImageFilters::SpectralDropShadowOnly(
        SkScalar dx, SkScalar dy, SkScalar sigmaX, SkScalar sigmaY,
        SkColor4f color, sk_sp<SkColorSpace> colorSpace,
        sk_sp<SkImageFilter> input,
        const CropRect& cropRect) {
    if (!drop_shadow_args_valid(dx, dy, sigmaX, sigmaY)) {
        return nullptr;
    }
    return make_spectral_drop_shadow_graph(
        {dx, dy}, {sigmaX, sigmaY}, color, std::move(colorSpace),
        /*shadowOnly=*/true, std::move(input), cropRect);
}
