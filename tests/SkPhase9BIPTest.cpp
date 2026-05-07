/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Direct unit tests for the Phase-9 BIP substrate. These verify the
 * algebraic primitive in isolation — Seed, Bind, RollBind, AcuteCount,
 * InnerProduct — rather than only via consumers (bilateral, coordinate
 * encoding). Reviewers should be able to read this file and convince
 * themselves that the math primitive is well-defined before chasing
 * its uses through the rest of the codebase.
 */

#include "src/core/SkPhase9BIP.h"
#include "tests/Test.h"

#include <cmath>
#include <cstdint>

DEF_TEST(SkPhase9_Seed_Deterministic, reporter) {
    // Same seed → same residues, every time.
    SkPhase9 a, b;
    SkPhase9Seed(&a, 0xCAFEBABEu);
    SkPhase9Seed(&b, 0xCAFEBABEu);
    for (int i = 0; i < kSkPhase9D; ++i) {
        REPORTER_ASSERT(reporter, a.fResidues[i] == b.fResidues[i]);
    }

    // Different seeds → different residues.
    SkPhase9 c;
    SkPhase9Seed(&c, 0xCAFEBABFu);
    int sameCount = 0;
    for (int i = 0; i < kSkPhase9D; ++i) {
        if (a.fResidues[i] == c.fResidues[i]) ++sameCount;
    }
    REPORTER_ASSERT(reporter, sameCount < 2,
        "different seeds should produce nearly-disjoint vectors "
        "(matching residues = %d / %d)",
        sameCount, kSkPhase9D);

    // Seed of 0 is permitted and produces the LCG's natural orbit
    // starting at zero.
    SkPhase9 zero;
    SkPhase9Seed(&zero, 0u);
    bool anyNonZero = false;
    for (int i = 0; i < kSkPhase9D; ++i) {
        if (zero.fResidues[i] != 0u) { anyNonZero = true; break; }
    }
    REPORTER_ASSERT(reporter, anyNonZero,
                    "seed=0 must still produce a non-trivial vector");
}

DEF_TEST(SkPhase9_Bind_AlgebraicProperties, reporter) {
    SkPhase9 a, b, c;
    SkPhase9Seed(&a, 0x1111u);
    SkPhase9Seed(&b, 0x2222u);
    SkPhase9Seed(&c, 0x3333u);

    // Identity: bind with zero vector returns the input.
    SkPhase9 zeroV{};   // value-init zeros all residues
    SkPhase9 result;
    SkPhase9Bind(&result, a, zeroV);
    for (int i = 0; i < kSkPhase9D; ++i) {
        REPORTER_ASSERT(reporter, result.fResidues[i] == a.fResidues[i]);
    }

    // Commutativity: bind(a, b) == bind(b, a).
    SkPhase9 ab, ba;
    SkPhase9Bind(&ab, a, b);
    SkPhase9Bind(&ba, b, a);
    for (int i = 0; i < kSkPhase9D; ++i) {
        REPORTER_ASSERT(reporter, ab.fResidues[i] == ba.fResidues[i]);
    }

    // Associativity: bind(bind(a, b), c) == bind(a, bind(b, c)).
    SkPhase9 abThenC, aThenBc;
    SkPhase9Bind(&abThenC, ab, c);
    SkPhase9 bc;
    SkPhase9Bind(&bc, b, c);
    SkPhase9Bind(&aThenBc, a, bc);
    for (int i = 0; i < kSkPhase9D; ++i) {
        REPORTER_ASSERT(reporter,
            abThenC.fResidues[i] == aThenBc.fResidues[i]);
    }
}

DEF_TEST(SkPhase9_Bind_AliasingSafe, reporter) {
    // Aliased dst == lhs. Per the per-element semantics
    // (`dst[i] = a[i] + b[i]`), the result must equal the
    // unaliased computation.
    SkPhase9 a, b, dst, expected;
    SkPhase9Seed(&a, 0xAAAAu);
    SkPhase9Seed(&b, 0xBBBBu);
    SkPhase9Bind(&expected, a, b);
    dst = a;
    SkPhase9Bind(&dst, dst, b);
    for (int i = 0; i < kSkPhase9D; ++i) {
        REPORTER_ASSERT(reporter, dst.fResidues[i] == expected.fResidues[i]);
    }

    // Aliased dst == rhs.
    SkPhase9 dst2 = b;
    SkPhase9Bind(&dst2, a, dst2);
    for (int i = 0; i < kSkPhase9D; ++i) {
        REPORTER_ASSERT(reporter, dst2.fResidues[i] == expected.fResidues[i]);
    }
}

DEF_TEST(SkPhase9_RollBind_FullPeriod, reporter) {
    // With (p, q) coprime to D=32 (i.e., both odd), the roll
    // permutation has full period — incrementing the coord by
    // multiples of the residue-modulus would cycle, but for any
    // reasonable coord range the residue values stay distinct.
    // The test below verifies an even simpler property: rolling
    // the same atom by *different* coords produces *different*
    // vectors when (p, q) are coprime to D.
    SkPhase9 atom;
    SkPhase9Seed(&atom, 0xC04F4F11u);

    SkPhase9 r0 = atom, r1 = atom, r2 = atom;
    SkPhase9RollBind(&r0, /*coord=*/0, kSkPhase9ByteRollP, kSkPhase9ByteRollQ);
    SkPhase9RollBind(&r1, /*coord=*/1, kSkPhase9ByteRollP, kSkPhase9ByteRollQ);
    SkPhase9RollBind(&r2, /*coord=*/2, kSkPhase9ByteRollP, kSkPhase9ByteRollQ);

    // r0 should be unchanged from atom (coord=0 → no rotation).
    for (int i = 0; i < kSkPhase9D; ++i) {
        REPORTER_ASSERT(reporter, r0.fResidues[i] == atom.fResidues[i]);
    }
    // r1 must differ from r0 in at least kSkPhase9D - 1 residues
    // (residue 0 may collide if Q happens to be tiny — for our
    // production constants Q ≥ 2^16 so Δ=1 moves residue 0 by ≥ 65537).
    int diffR1 = 0;
    for (int i = 0; i < kSkPhase9D; ++i) {
        if (r1.fResidues[i] != atom.fResidues[i]) ++diffR1;
    }
    REPORTER_ASSERT(reporter, diffR1 == kSkPhase9D,
        "all residues should change under coord=1 with our (P, Q): %d/%d",
        diffR1, kSkPhase9D);
    // r2's deltas should be exactly twice r1's (linearity in coord).
    for (int i = 0; i < kSkPhase9D; ++i) {
        const uint32_t d1 = r1.fResidues[i] - atom.fResidues[i];
        const uint32_t d2 = r2.fResidues[i] - atom.fResidues[i];
        REPORTER_ASSERT(reporter, d2 == d1 + d1,
            "residue %d: linearity in coord broken (Δ1=%u  Δ2=%u)",
            i, d1, d2);
    }
}

DEF_TEST(SkPhase9_AcuteCount_Boundaries, reporter) {
    // Self-similarity: AcuteCount(a, a) = D (all residues identical
    // → phase delta = 0 → in acute zone).
    SkPhase9 a;
    SkPhase9Seed(&a, 0xDEADu);
    REPORTER_ASSERT(reporter, SkPhase9AcuteCount(a, a) == kSkPhase9D);

    // Antipode: shift every residue by exactly 2^31 (half cycle)
    // — every phase delta lands in the obtuse middle, AcuteCount = 0.
    SkPhase9 antipode = a;
    for (int i = 0; i < kSkPhase9D; ++i) {
        antipode.fResidues[i] += 0x80000000u;
    }
    REPORTER_ASSERT(reporter, SkPhase9AcuteCount(a, antipode) == 0);

    // Random pair: AcuteCount around D/2 with high variance — sample
    // many pairs and verify the mean is within tolerance.
    constexpr int kTrials = 64;
    int sum = 0;
    for (int i = 0; i < kTrials; ++i) {
        SkPhase9 p, q;
        SkPhase9Seed(&p, 0x100u + 13u * i);
        SkPhase9Seed(&q, 0x9000u + 17u * i);
        sum += SkPhase9AcuteCount(p, q);
    }
    const double mean = static_cast<double>(sum) / kTrials;
    REPORTER_ASSERT(reporter, std::abs(mean - kSkPhase9D / 2.0) < 4.0,
        "random-pair AcuteCount mean should be ~D/2 (got %.2f)", mean);
}

DEF_TEST(SkPhase9_InnerProduct_BoundsAndSelf, reporter) {
    // Self-inner-product equals D exactly — every cos(0) = 1.
    SkPhase9 a;
    SkPhase9Seed(&a, 0xF00Du);
    const double selfIP = SkPhase9InnerProduct(a, a);
    REPORTER_ASSERT(reporter, std::abs(selfIP - kSkPhase9D) < 1e-9,
        "self inner product should equal D = %d (got %.6f)",
        kSkPhase9D, selfIP);

    // For any pair, |inner product| <= D (each residue contributes
    // cos in [-1, 1]).
    SkPhase9 b;
    SkPhase9Seed(&b, 0xBA5Eu);
    const double crossIP = SkPhase9InnerProduct(a, b);
    REPORTER_ASSERT(reporter, std::abs(crossIP) <= kSkPhase9D + 1e-9,
        "inner product magnitude bound violated: |%.6f| > D=%d",
        crossIP, kSkPhase9D);

    // Antipode: every residue contributes cos(π) = -1, so IP = -D.
    SkPhase9 antipode = a;
    for (int i = 0; i < kSkPhase9D; ++i) {
        antipode.fResidues[i] += 0x80000000u;
    }
    const double antiIP = SkPhase9InnerProduct(a, antipode);
    REPORTER_ASSERT(reporter, std::abs(antiIP - (-double(kSkPhase9D))) < 1e-9,
        "antipode inner product should equal -D (got %.6f)", antiIP);
}

DEF_TEST(SkPhase9_EncodePixel_PositionEncoding, reporter) {
    // Two pixels at the same (x, y) with the same alpha → identical
    // encodings → AcuteCount = D and InnerProduct = D exactly.
    SkPhase9 p1, p2;
    SkPhase9EncodePixel(&p1, /*alpha=*/200, /*x=*/10, /*y=*/20);
    SkPhase9EncodePixel(&p2, /*alpha=*/200, /*x=*/10, /*y=*/20);
    REPORTER_ASSERT(reporter, SkPhase9AcuteCount(p1, p2) == kSkPhase9D);
    REPORTER_ASSERT(reporter,
        std::abs(SkPhase9InnerProduct(p1, p2) - kSkPhase9D) < 1e-9);

    // SkPhase9EncodePixel uses chess-spectral (31, 7) roll constants,
    // chosen for full-period coprimality on small-integer coordinates,
    // *not* for byte-scale phase visibility. A Δ of a few pixels
    // produces sub-microcycle rotations that AcuteCount (a discrete
    // acute/obtuse classifier) cannot resolve — every residue stays
    // acute. The FPU-lifted inner product *can* resolve them: it sees
    // each tiny phase delta as a tiny cosine deviation from 1.
    SkPhase9 p3;
    SkPhase9EncodePixel(&p3, /*alpha=*/200, /*x=*/12, /*y=*/22);
    const double ip = SkPhase9InnerProduct(p1, p3);
    REPORTER_ASSERT(reporter, ip < kSkPhase9D - 1e-12,
        "InnerProduct must distinguish positions (got %.12f, D=%d)",
        ip, kSkPhase9D);
    // ...but should still be very close to D since the rotation is
    // sub-microcycle.
    REPORTER_ASSERT(reporter, ip > kSkPhase9D - 1e-3,
        "small-Δ position rotations should leave InnerProduct near D "
        "(got %.6f)", ip);

    // Far-apart positions: still tiny per-residue rotation in
    // absolute terms (the (31, 7) constants are *very* small for
    // byte-scale operands). Used here as a regression check rather
    // than a strong distinguishability claim.
    SkPhase9 pFar;
    SkPhase9EncodePixel(&pFar, /*alpha=*/200, /*x=*/10000, /*y=*/20000);
    const double ipFar = SkPhase9InnerProduct(p1, pFar);
    REPORTER_ASSERT(reporter, ipFar < ip,
        "larger position delta should produce larger InnerProduct drop "
        "(small-Δ ip=%.6f far ip=%.6f)", ip, ipFar);
}

DEF_TEST(SkPhase9_EncodeRGBA_ChannelDistinguishability, reporter) {
    // Identical RGBA → AcuteCount = D.
    SkPhase9 v1, v2;
    SkPhase9EncodeRGBA(&v1, /*r=*/100, /*g=*/100, /*b=*/100, /*a=*/255);
    SkPhase9EncodeRGBA(&v2, /*r=*/100, /*g=*/100, /*b=*/100, /*a=*/255);
    REPORTER_ASSERT(reporter, SkPhase9AcuteCount(v1, v2) == kSkPhase9D);

    // The byte-roll constants (Q = 2^23+1, P = 2^14+1) place the
    // acute/obtuse transition at single-channel Δ = 128. Below that
    // every residue stays acute → AcuteCount = D; above, every
    // residue lands in the obtuse half → AcuteCount = 0. So:
    //
    //  - Δ_R = 64: still all-acute, AcuteCount = D.
    //  - Δ_R = 200: well past the boundary, AcuteCount = 0.
    //
    // The sharp step (rather than a smooth ramp) is documented in
    // SPECTRAL_PROGRESS §11.2 retry — it's a property of the
    // single-shared-(P,Q) linear roll, not a tunable.
    SkPhase9 vSmallDelta;
    SkPhase9EncodeRGBA(&vSmallDelta, /*r=*/164, /*g=*/100, /*b=*/100, /*a=*/255);
    REPORTER_ASSERT(reporter,
        SkPhase9AcuteCount(v1, vSmallDelta) == kSkPhase9D,
        "Δ=64 should land all residues in the acute zone");

    SkPhase9 vLargeDelta;
    SkPhase9EncodeRGBA(&vLargeDelta, /*r=*/250, /*g=*/100, /*b=*/100, /*a=*/255);
    const int largeAcute = SkPhase9AcuteCount(v1, vLargeDelta);
    REPORTER_ASSERT(reporter, largeAcute < kSkPhase9D / 2,
        "Δ=150 should drop AcuteCount substantially (got %d)", largeAcute);

    // Documented structural limitation — see
    // Phase9BIP_CrossChannelCancellation and SPECTRAL_PROGRESS §11.2.
    // Red↔blue swap (ΔR + ΔB = 0) cancels under the additive
    // `SkPhase9Bind`. Test pinned so future encoder rewrites can spot
    // when this changes (would require non-additive bind, per-channel
    // sub-vectors, or hash-projected random binding).
    SkPhase9 vRed, vBlue;
    SkPhase9EncodeRGBA(&vRed,  /*r=*/255, 0, 0, 255);
    SkPhase9EncodeRGBA(&vBlue, /*r=*/0,   0, 255, 255);
    REPORTER_ASSERT(reporter,
        SkPhase9AcuteCount(vRed, vBlue) == kSkPhase9D,
        "structural cross-channel cancellation should still hold "
        "(otherwise SPECTRAL_PROGRESS §11.2 needs updating)");
}
