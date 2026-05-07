/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Multi-backend parity-testing scaffolding for spectral primitives.
 *
 * Codifies the framework's "bip / c / fpu-ref" three-backend discipline
 * (see https://mlehaptics.readthedocs.io/en/latest/antikythera-maths/) for
 * the Skia spectral subsystem. Each new primitive is expected to land
 * with at least two backends — typically an integer-ALU implementation
 * and an FPU-lifted reference — and a parity test that runs both on the
 * same standard inputs and reports per-pixel agreement.
 *
 * This header is the shared vocabulary for those tests:
 *   • Pattern generators — make_uniform_a8, make_step_edge_a8,
 *     make_color_step_rgba, etc. Eliminates the per-test duplicates
 *     scattered across the spectral test files.
 *   • ParityStats + Compare helpers — uniform max-abs / mean-abs
 *     reporting across A8 and RGBA inputs.
 *   • Edge and roughness metrics — common shape-of-output checks.
 *   • Standard log format — one fprintf macro every test prints with.
 *
 * Convention: every new spectral primitive's parity test names its
 * backends explicitly in the log lines so the regressed pair is obvious
 * from a single line of CI output. The format is:
 *   [parity:<primitive>] <pattern> σ=<...> A vs B: max=N mean=N.NN [...]
 */

#ifndef SkSpectralParity_DEFINED
#define SkSpectralParity_DEFINED

#include "include/core/SkTypes.h"
#include "include/private/base/SkAssert.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace SkSpectralParity {

// =========================================================================
// Pattern generators — standard test inputs
// =========================================================================

// All caller-supplied buffers; no allocation here.

// A8: single byte per pixel.
inline void MakeUniformA8(uint8_t* m, int w, int h, uint8_t value) {
    std::memset(m, value, static_cast<size_t>(w) * static_cast<size_t>(h));
}

inline void MakeFilledRectA8(uint8_t* m, int w, int h) {
    MakeUniformA8(m, w, h, 255);
}

inline void MakeCenteredDiskA8(uint8_t* m, int w, int h,
                                double radiusFraction = 0.4,
                                uint8_t fill = 255) {
    const double cx = (w - 1) * 0.5;
    const double cy = (h - 1) * 0.5;
    const double r  = std::min(w, h) * radiusFraction;
    for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
        const double d = std::hypot(x - cx, y - cy);
        m[y * w + x] = (d < r) ? fill : 0;
    }
}

inline void MakeCenteredSquareA8(uint8_t* m, int w, int h,
                                  int side, uint8_t fill = 255) {
    std::memset(m, 0, static_cast<size_t>(w) * static_cast<size_t>(h));
    const int x0 = (w - side) / 2;
    const int y0 = (h - side) / 2;
    for (int y = y0; y < y0 + side; ++y)
        for (int x = x0; x < x0 + side; ++x)
            m[y * w + x] = fill;
}

// Vertical step edge: left half = leftValue, right half = rightValue.
inline void MakeVerticalStepEdgeA8(uint8_t* m, int w, int h,
                                    uint8_t leftValue = 0,
                                    uint8_t rightValue = 255) {
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            m[y * w + x] = (x < w / 2) ? leftValue : rightValue;
}

// RGBA: 4 bytes per pixel, contiguous (no row padding).
inline void MakeUniformRGBA(uint8_t* m, int w, int h,
                             uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    for (int i = 0; i < w * h; ++i) {
        m[i * 4 + 0] = r;
        m[i * 4 + 1] = g;
        m[i * 4 + 2] = b;
        m[i * 4 + 3] = a;
    }
}

// Vertical color step: left half = leftRGBA, right half = rightRGBA.
inline void MakeColorStepEdgeRGBA(uint8_t* m, int w, int h,
                                   uint8_t lR, uint8_t lG, uint8_t lB, uint8_t lA,
                                   uint8_t rR, uint8_t rG, uint8_t rB, uint8_t rA) {
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const bool right = x >= w / 2;
            uint8_t* p = m + (y * w + x) * 4;
            p[0] = right ? rR : lR;
            p[1] = right ? rG : lG;
            p[2] = right ? rB : lB;
            p[3] = right ? rA : lA;
        }
    }
}

// =========================================================================
// Parity statistics — uniform reporting across all primitives
// =========================================================================

struct ParityStats {
    int    maxAbs    = 0;
    double sumAbs    = 0.0;
    int    sampleCount = 0;
    double meanAbs() const {
        return sampleCount > 0 ? sumAbs / sampleCount : 0.0;
    }
};

inline ParityStats CompareA8(const uint8_t* a, const uint8_t* b, int w, int h) {
    ParityStats s;
    s.sampleCount = w * h;
    for (int i = 0; i < s.sampleCount; ++i) {
        const int d = std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
        s.maxAbs = std::max(s.maxAbs, d);
        s.sumAbs += d;
    }
    return s;
}

inline ParityStats CompareRGBA(const uint8_t* a, const uint8_t* b, int w, int h) {
    ParityStats s;
    s.sampleCount = w * h * 4;
    for (int i = 0; i < s.sampleCount; ++i) {
        const int d = std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
        s.maxAbs = std::max(s.maxAbs, d);
        s.sumAbs += d;
    }
    return s;
}

// =========================================================================
// Shape-of-output metrics
// =========================================================================

// Maximum absolute horizontal first-difference across the grid.
// For a step-edge input, a value of ~255 means the edge is preserved;
// a small value means the edge has been smeared.
inline int MaxHorizontalGradientA8(const uint8_t* m, int w, int h) {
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

// Same metric, looking at one channel of an RGBA buffer.
//   channelOffset ∈ {0=R, 1=G, 2=B, 3=A}
inline int MaxHorizontalGradientChannel(const uint8_t* m, int w, int h,
                                         int channelOffset) {
    SkASSERT(channelOffset >= 0 && channelOffset < 4);
    int g = 0;
    for (int y = 0; y < h; ++y) {
        const uint8_t* row = m + y * w * 4;
        for (int x = 0; x + 1 < w; ++x) {
            g = std::max(g,
                std::abs(static_cast<int>(row[(x + 1) * 4 + channelOffset])
                       - static_cast<int>(row[x * 4 + channelOffset])));
        }
    }
    return g;
}

// Mean absolute neighbour difference across the grid (horizontal only).
// Useful as a "roughness" or "smoothness" metric — high for white noise,
// low for smooth gradients.
inline double MeanAbsNeighbourDiffA8(const uint8_t* m, int w, int h) {
    double sum = 0;
    int    n   = 0;
    for (int y = 0; y < h; ++y) {
        const uint8_t* row = m + y * w;
        for (int x = 0; x + 1 < w; ++x) {
            sum += std::abs(static_cast<int>(row[x + 1])
                          - static_cast<int>(row[x]));
            ++n;
        }
    }
    return n > 0 ? sum / n : 0.0;
}

// =========================================================================
// Logging — one canonical format
// =========================================================================

// Pretty-print a parity comparison line. The convention is:
//   [parity:<primitive>] <pattern> <param> A vs B: max=N mean=N.NN
inline void LogParity(const char* primitive,
                       const char* pattern,
                       const char* params,
                       const char* labelA,
                       const char* labelB,
                       const ParityStats& stats) {
    std::fprintf(stderr,
        "[parity:%s] %s %s  %s vs %s: max=%3d mean=%6.3f (n=%d)\n",
        primitive, pattern, params, labelA, labelB,
        stats.maxAbs, stats.meanAbs(), stats.sampleCount);
}

}  // namespace SkSpectralParity

#endif
