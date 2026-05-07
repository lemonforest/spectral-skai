/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Operator-level benchmarks for the spectral primitives. These bypass
 * the SkImageFilter pipeline and time the underlying operators
 * directly so reviewers can see the intrinsic per-pixel cost without
 * any pipeline overhead. Backend::kNonRendering — runs on the perf
 * bots independent of any GPU configuration.
 *
 * Each bench has a *paired vanilla* counterpart in
 * `SpectralImageFilterBench.cpp` for the integrated cost; together the
 * two files give reviewers the full picture: integrated cost (under
 * the `SkImageFilter` pipeline) and intrinsic operator cost.
 *
 * What the numbers will show:
 *
 *   - `SkApplySpectralHeatKernelA8` is *flat in σ* (one DCT round
 *     trip + per-mode multiply + DCT⁻¹). Its cost depends on grid
 *     size, not blur radius.
 *   - `SkSpectralBlurRGBA8888` is the same operator applied 4× (one
 *     channel each), so 4× the cost of the A8 version at the same
 *     grid size.
 *   - `SkSpectralBilateralBlurA8` runs N forward-Euler passes with
 *     state-dependent W_ij weights — cost grows linearly with σ²
 *     (passes ≈ 2σ²) but each pass is a 5-point stencil.
 *   - `SkSpectralDistanceFieldA8` is one heat-kernel pass + an O(WH)
 *     log/sqrt loop. Should track the heat kernel within ~5%.
 */

#include "bench/Benchmark.h"
#include "include/core/SkString.h"
#include "include/private/base/SkTemplates.h"
#include "src/base/SkRandom.h"
#include "src/core/SkMask.h"
#include "src/core/SkSpectralBilateral.h"
#include "src/core/SkSpectralBlur.h"
#include "src/core/SkSpectralDistanceField.h"

#include <cstdint>
#include <cstring>

namespace {

void fill_disk_a8(uint8_t* m, int w, int h) {
    const double cx = w * 0.5, cy = h * 0.5;
    const double r  = 0.4 * std::min(w, h);
    const double r2 = r * r;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const double dx = (x + 0.5) - cx, dy = (y + 0.5) - cy;
            m[y * w + x] = (dx * dx + dy * dy <= r2) ? 255 : 0;
        }
    }
}

void fill_random_rgba(uint8_t* m, int w, int h) {
    SkRandom rand(0x5C04F4F1u);
    for (int i = 0; i < 4 * w * h; ++i) {
        m[i] = rand.nextBits(8);
    }
}

}  // namespace

class SpectralHeatKernelBench : public Benchmark {
public:
    SpectralHeatKernelBench(int side, double sigma)
        : fSide(side), fSigma(sigma) {
        fName.printf("spectral_op_heat_kernel_a8_%dx%d_s%.0f",
                     side, side, sigma);
    }
    bool isSuitableFor(Backend backend) override {
        return backend == Backend::kNonRendering;
    }
    const char* onGetName() override { return fName.c_str(); }

    void onDelayedSetup() override {
        fSrc.reset(SkToSizeT(fSide) * SkToSizeT(fSide));
        fBuf.reset(SkToSizeT(fSide) * SkToSizeT(fSide));
        fill_disk_a8(fSrc.get(), fSide, fSide);
    }

    void onDraw(int loops, SkCanvas*) override {
        const size_t N = SkToSizeT(fSide) * SkToSizeT(fSide);
        for (int i = 0; i < loops; ++i) {
            std::memcpy(fBuf.get(), fSrc.get(), N);
            SkApplySpectralHeatKernelA8(fSide, fSide, fBuf.get(),
                                         fSigma, fSigma);
        }
    }

private:
    SkString                            fName;
    int                                 fSide;
    double                              fSigma;
    skia_private::AutoTMalloc<uint8_t>  fSrc;
    skia_private::AutoTMalloc<uint8_t>  fBuf;
};

class SpectralBlurRGBA8888Bench : public Benchmark {
public:
    SpectralBlurRGBA8888Bench(int side, double sigma)
        : fSide(side), fSigma(sigma) {
        fName.printf("spectral_op_blur_rgba_%dx%d_s%.0f",
                     side, side, sigma);
    }
    bool isSuitableFor(Backend backend) override {
        return backend == Backend::kNonRendering;
    }
    const char* onGetName() override { return fName.c_str(); }

    void onDelayedSetup() override {
        const size_t N = SkToSizeT(fSide) * SkToSizeT(fSide) * 4;
        fSrc.reset(N);
        fDst.reset(N);
        fill_random_rgba(fSrc.get(), fSide, fSide);
    }

    void onDraw(int loops, SkCanvas*) override {
        const size_t rb = SkToSizeT(fSide) * 4;
        for (int i = 0; i < loops; ++i) {
            SkSpectralBlurRGBA8888(fSide, fSide,
                                    fSrc.get(), rb,
                                    fDst.get(), rb,
                                    fSigma, fSigma);
        }
    }

private:
    SkString                            fName;
    int                                 fSide;
    double                              fSigma;
    skia_private::AutoTMalloc<uint8_t>  fSrc;
    skia_private::AutoTMalloc<uint8_t>  fDst;
};

class SpectralBilateralA8Bench : public Benchmark {
public:
    SpectralBilateralA8Bench(int side, double sigmaSpatial, double sigmaRange)
        : fSide(side), fSigmaSpatial(sigmaSpatial), fSigmaRange(sigmaRange) {
        fName.printf("spectral_op_bilateral_a8_%dx%d_s%.0f_r%.0f",
                     side, side, sigmaSpatial, sigmaRange);
    }
    bool isSuitableFor(Backend backend) override {
        return backend == Backend::kNonRendering;
    }
    const char* onGetName() override { return fName.c_str(); }

    void onDelayedSetup() override {
        const size_t N = SkToSizeT(fSide) * SkToSizeT(fSide);
        fSrc.reset(N);
        fDst.reset(N);
        fill_disk_a8(fSrc.get(), fSide, fSide);
    }

    void onDraw(int loops, SkCanvas*) override {
        SkMask srcMask(fSrc.get(),
                       SkIRect::MakeWH(fSide, fSide),
                       SkToU32(fSide),
                       SkMask::kA8_Format);
        for (int i = 0; i < loops; ++i) {
            SkMaskBuilder dst;
            SkSpectralBilateralBlurA8(fSigmaSpatial, fSigmaRange,
                                       srcMask, &dst);
            if (dst.image()) SkMaskBuilder::FreeImage(dst.image());
        }
    }

private:
    SkString                            fName;
    int                                 fSide;
    double                              fSigmaSpatial;
    double                              fSigmaRange;
    skia_private::AutoTMalloc<uint8_t>  fSrc;
    skia_private::AutoTMalloc<uint8_t>  fDst;
};

class SpectralDistanceFieldBench : public Benchmark {
public:
    SpectralDistanceFieldBench(int side, double sigma)
        : fSide(side), fSigma(sigma) {
        fName.printf("spectral_op_sdf_a8_%dx%d_s%.0f",
                     side, side, sigma);
    }
    bool isSuitableFor(Backend backend) override {
        return backend == Backend::kNonRendering;
    }
    const char* onGetName() override { return fName.c_str(); }

    void onDelayedSetup() override {
        const size_t N = SkToSizeT(fSide) * SkToSizeT(fSide);
        fSrc.reset(N);
        fDst.reset(N);
        fill_disk_a8(fSrc.get(), fSide, fSide);
    }

    void onDraw(int loops, SkCanvas*) override {
        for (int i = 0; i < loops; ++i) {
            SkSpectralDistanceFieldA8(fSide, fSide,
                                       fSrc.get(), fDst.get(), fSigma);
        }
    }

private:
    SkString                            fName;
    int                                 fSide;
    double                              fSigma;
    skia_private::AutoTMalloc<uint8_t>  fSrc;
    skia_private::AutoTMalloc<float>    fDst;
};

// Heat-kernel A8 — flat-in-σ at fixed grid size.
DEF_BENCH(return new SpectralHeatKernelBench(64,  2);)
DEF_BENCH(return new SpectralHeatKernelBench(64,  4);)
DEF_BENCH(return new SpectralHeatKernelBench(64,  8);)
DEF_BENCH(return new SpectralHeatKernelBench(128, 4);)
DEF_BENCH(return new SpectralHeatKernelBench(128, 8);)
DEF_BENCH(return new SpectralHeatKernelBench(128, 16);)
DEF_BENCH(return new SpectralHeatKernelBench(256, 8);)
DEF_BENCH(return new SpectralHeatKernelBench(256, 32);)

// RGBA — 4× heat kernel on independent channel planes.
DEF_BENCH(return new SpectralBlurRGBA8888Bench(64,   4);)
DEF_BENCH(return new SpectralBlurRGBA8888Bench(128,  8);)
DEF_BENCH(return new SpectralBlurRGBA8888Bench(256, 16);)

// Bilateral — quadratic-in-σ via FwdEuler passes; 5-point stencil
// per pass with state-dependent weights.
DEF_BENCH(return new SpectralBilateralA8Bench(64,  2, 16);)
DEF_BENCH(return new SpectralBilateralA8Bench(64,  4, 16);)
DEF_BENCH(return new SpectralBilateralA8Bench(128, 4, 32);)

// Distance field — heat kernel + per-pixel log/sqrt; should track
// SpectralHeatKernelBench within ~5%.
DEF_BENCH(return new SpectralDistanceFieldBench(64,  3);)
DEF_BENCH(return new SpectralDistanceFieldBench(128, 4);)
DEF_BENCH(return new SpectralDistanceFieldBench(256, 6);)
