/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Phase-9 BIP roll-constant characterization sweep (Tier-3 §11.2 retry).
 *
 * Background. The original byte-range roll constants in `SkPhase9BIP.h`
 * are P = 2^24 + 1 = 16777217 and Q = 2^16 + 1 = 65537. With the linear
 * roll formula
 *
 *     residue[i] += coord · (P · i + Q)   (all mod 2^32)
 *
 * a Δ_coord shift moves residue i by Δ · (P · i + Q) phase units. The
 * "AcuteCount" similarity proxy classifies each residue as similar
 * (acute) iff its phase delta lands in the upper-quarter or lower-quarter
 * of the unit cycle: d/2^32 ∈ [0, 0.25) ∪ [0.75, 1.0). Anything in the
 * middle half [0.25, 0.75) is "obtuse" → counts as dissimilar.
 *
 * The current (P, Q) was selected so a Δ=1 byte shift produces visible
 * phase rotation (vs the chess-spectral (67, 7) which barely moves at
 * byte scale). But for Δ=255, the per-residue shift Δ·(P·i+Q) wraps the
 * 32-bit cycle several times for high i — and the wraparound point
 * happens to land *back* in the acute zone, so AcuteCount stays high
 * even at the largest possible byte difference. That breaks bilateral
 * edge detection: a red→blue colour edge should drop similarity to ~0
 * but instead stays well above the random baseline.
 *
 * This sweep evaluates candidate (P, Q) pairs for the property we
 * actually want — *monotone AcuteCount falloff in Δ_byte*. The criterion:
 *
 *   - At Δ=0: AcuteCount = 32 (identity).
 *   - As Δ grows from 0 to 255, AcuteCount should monotonically
 *     decrease (or at least not increase past Δ ≈ 128).
 *   - At Δ=255: AcuteCount should be close to 0 (the maximally
 *     dissimilar case).
 *
 * Theoretical guidance. Pick Q so that Δ=255 lands residue 0 near
 * the antipode of the cycle:
 *     255 · Q ≈ 2^31  →  Q ≈ 2^31 / 255 ≈ 8421504.
 * Pick P small enough that the highest residue (i=31) doesn't wrap
 * past 3·2^30 (the upper acute boundary):
 *     255 · (P·31 + Q) < 3·2^30  →  P · 31 < 12631474 - Q.
 * Both constants must be coprime to D=32 (i.e., odd) for full-period
 * roll permutations.
 *
 * Candidates evaluated below are constructed from this analysis.
 */

#include "src/core/SkPhase9BIP.h"
#include "tests/Test.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace {

// Encode a single byte into a fresh atom, using arbitrary (P, Q).
// Mirrors SkPhase9EncodeRGBA's per-channel roll-bind.
SkPhase9 encode_byte(uint32_t seed, uint8_t value, uint32_t P, uint32_t Q) {
    SkPhase9 atom;
    SkPhase9Seed(&atom, seed);
    SkPhase9RollBind(&atom, static_cast<uint32_t>(value), P, Q);
    return atom;
}

// Sweep AcuteCount(encode(0), encode(Δ)) for Δ ∈ deltas, with the given
// (P, Q). Returns whether the curve is monotone non-increasing past
// Δ ≈ 32 (allowing some early noise from individual-residue boundaries).
struct CurveStats {
    int  countAtZero;
    int  countAt32;
    int  countAt128;
    int  countAt255;
    int  maxRecovery;        // worst Δ_i+1 - Δ_i increase past Δ=32
    int  argmaxRecovery;     // Δ where worst recovery happens
};

CurveStats sweep_curve(uint32_t P, uint32_t Q) {
    constexpr int kMaxDelta = 256;
    int counts[kMaxDelta];
    for (int d = 0; d < kMaxDelta; ++d) {
        const SkPhase9 a = encode_byte(0xC04F4F11u, 0,        P, Q);
        const SkPhase9 b = encode_byte(0xC04F4F11u,
                                        static_cast<uint8_t>(d), P, Q);
        counts[d] = SkPhase9AcuteCount(a, b);
    }
    CurveStats s{};
    s.countAtZero = counts[0];
    s.countAt32   = counts[32];
    s.countAt128  = counts[128];
    s.countAt255  = counts[255];
    for (int d = 33; d < kMaxDelta; ++d) {
        const int rise = counts[d] - counts[d - 1];
        if (rise > s.maxRecovery) {
            s.maxRecovery    = rise;
            s.argmaxRecovery = d;
        }
    }
    return s;
}

void log_candidate(const char* label, uint32_t P, uint32_t Q) {
    const CurveStats s = sweep_curve(P, Q);
    std::fprintf(stderr,
        "[bip-roll-sweep %-12s] P=%10u Q=%10u  "
        "count: Δ=0→%2d  Δ=32→%2d  Δ=128→%2d  Δ=255→%2d  "
        "max-rise-past-32=%+2d at Δ=%d\n",
        label, P, Q,
        s.countAtZero, s.countAt32, s.countAt128, s.countAt255,
        s.maxRecovery, s.argmaxRecovery);
}

}  // namespace

// Print a sampled AcuteCount(Δ) curve at fixed-stride Δ values for
// detailed inspection of the transition shape.
void log_curve_detail(const char* label, uint32_t P, uint32_t Q) {
    std::fprintf(stderr,
        "[bip-roll-detail %s] P=%u Q=%u  AcuteCount(Δ):\n", label, P, Q);
    constexpr int kStride = 8;
    for (int d = 0; d <= 255; d += kStride) {
        const SkPhase9 a = encode_byte(0xC04F4F11u, 0,
                                        P, Q);
        const SkPhase9 b = encode_byte(0xC04F4F11u,
                                        static_cast<uint8_t>(d), P, Q);
        std::fprintf(stderr, "    Δ=%3d → %2d\n", d, SkPhase9AcuteCount(a, b));
    }
}

DEF_TEST(Phase9BIP_RollConstantSweep, /*reporter*/ unused) {
    (void)unused;
    // Baseline — current production constants.
    log_candidate("current", kSkPhase9ByteRollP, kSkPhase9ByteRollQ);

    // From the analysis above. Q = 2^23+1 puts residue 0 near antipode
    // at Δ=255; small P keeps high residues in obtuse zone (no wrap).
    log_candidate("Q=2^23+1,P=1",     1u,        8388609u);
    log_candidate("Q=2^23+1,P=2^14+1",16385u,    8388609u);
    log_candidate("Q=2^23+1,P=2^17+1",131073u,   8388609u);

    // Bigger P — risks wraparound but smears the Δ-transition.
    log_candidate("Q=2^23+1,P=2^19+1",524289u,   8388609u);
    log_candidate("Q=2^23+1,P=2^20+1",1048577u,  8388609u);

    // Variant: Q just below 2^23 (so 255·Q < 2^31 — slightly favouring
    // obtuse for Δ=255 rather than landing exactly at antipode).
    log_candidate("Q=2^22+1,P=2^14+1",16385u,    4194305u);

    // Variant: Q chosen so 256·Q = 2^31 exactly (Δ=128 lands at acute
    // boundary, smooth transition centred on Δ=128).
    log_candidate("Q=2^23/2+1,P=2^14+1",16385u, 4194305u);

    // Coordinate-roll style — what (67, 7) does on byte input. For
    // calibration: shows what near-zero per-byte rotation looks like.
    log_candidate("chess(67,7)",      67u,       7u);

    // Detailed curve for the leading candidate.
    log_curve_detail("Q=2^23+1,P=2^14+1", 16385u, 8388609u);
    // And for current production, to make the wraparound visible.
    log_curve_detail("current",
                      kSkPhase9ByteRollP, kSkPhase9ByteRollQ);
}

// Cross-channel cancellation diagnostic — even with the best per-channel
// (P, Q), if all four channels share the same constants, the linear
// roll-bind makes
//
//     Δresidue[i] = (ΔR + ΔG + ΔB + ΔA) · (P·i + Q)
//
// so a red→blue swap (ΔR = -255, ΔB = +255) contributes Δresidue = 0
// and the encoding sees the two pixels as *identical*. The per-channel
// atom seeds cancel under subtraction; the roll factors share (P, Q)
// and combine linearly.
//
// This is a *structural* limitation of single-roll-space BIP for
// multi-channel inputs. It is not fixed by tuning P, Q. To fix
// properly we would need either per-channel (P_X, Q_X) chosen so that
// (Q_X - Q_Y)·255 lands near antipode (which conflicts with each
// channel individually wanting Q_X ≈ 2^23 for monotone single-channel
// falloff — see SPECTRAL_PROGRESS §11.2 retry analysis), or a
// fundamentally different encoding (per-channel sub-vectors, or
// hash-projected random binding).
DEF_TEST(Phase9BIP_CrossChannelCancellation, /*reporter*/ unused) {
    (void)unused;
    auto encode_rgba_with = [](uint8_t r, uint8_t g, uint8_t b, uint8_t a,
                                uint32_t P, uint32_t Q) {
        SkPhase9 atomR, atomG, atomB, atomA, out;
        SkPhase9Seed(&atomR, 0xC04F4F11u);
        SkPhase9Seed(&atomG, 0x21EE2233u);
        SkPhase9Seed(&atomB, 0xB10E5577u);
        SkPhase9Seed(&atomA, 0xA1A0A100u);
        SkPhase9RollBind(&atomR, r, P, Q);
        SkPhase9RollBind(&atomG, g, P, Q);
        SkPhase9RollBind(&atomB, b, P, Q);
        SkPhase9RollBind(&atomA, a, P, Q);
        SkPhase9Bind(&out, atomR, atomG);
        SkPhase9Bind(&out, out, atomB);
        SkPhase9Bind(&out, out, atomA);
        return out;
    };

    auto report = [&](const char* label, uint32_t P, uint32_t Q) {
        const SkPhase9 red  = encode_rgba_with(255,   0,   0, 255, P, Q);
        const SkPhase9 blue = encode_rgba_with(  0,   0, 255, 255, P, Q);
        const SkPhase9 green= encode_rgba_with(  0, 255,   0, 255, P, Q);
        const SkPhase9 dark = encode_rgba_with( 64,  64,  64, 255, P, Q);
        std::fprintf(stderr,
            "[bip-cross-channel %-18s] P=%u Q=%u  AcuteCount: "
            "red↔blue=%2d  red↔green=%2d  red↔(64,64,64)=%2d\n",
            label, P, Q,
            SkPhase9AcuteCount(red, blue),
            SkPhase9AcuteCount(red, green),
            SkPhase9AcuteCount(red, dark));
    };
    report("current",         kSkPhase9ByteRollP, kSkPhase9ByteRollQ);
    report("Q=2^23+1,P=2^14+1",     16385u,           8388609u);
}
