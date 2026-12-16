// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

//! SSE2 implementations of Forward 4x4 DCT and Inverse DCT (IDCT) with Prediction Addition.
#![deny(unsafe_code)]

use super::lanes::{ld8_i16, ld16, st8_i16, st16};
use super::sse2_token;
use crate::safe::plane::{
    BlockRows, PlaneCursor, PlaneCursorMut, PlaneSpanMut, RefSamples, SampleCursor,
};
use crate::simd::{
    simd_entry,
    tokens::{Avx2Token, Sse2Token},
};
use core::arch::x86_64::*;

// ============================================================================
// Forward 4x4 Integer DCT
// ============================================================================

/// Butterfly stage for 4-point 1D integer DCT on 16-bit lanes.
///
/// Computes:
///   y0 = s0 + s1
///   y1 = (s3 << 1) + s2
///   y2 = s0 - s1
///   y3 = s3 - (s2 << 1)
/// where:
///   s0 = d0 + d3, s3 = d0 - d3
///   s1 = d1 + d2, s2 = d1 - d2
///
/// Operates in parallel across all lanes of `__m128i`.
#[target_feature(enable = "sse2")]
#[inline]
fn dct_pass(
    d0: __m128i,
    d1: __m128i,
    d2: __m128i,
    d3: __m128i,
) -> (__m128i, __m128i, __m128i, __m128i) {
    let s0 = _mm_add_epi16(d0, d3);
    let s3 = _mm_sub_epi16(d0, d3);
    let s1 = _mm_add_epi16(d1, d2);
    let s2 = _mm_sub_epi16(d1, d2);

    let y0 = _mm_add_epi16(s0, s1);
    let y1 = _mm_add_epi16(_mm_slli_epi16(s3, 1), s2);
    let y2 = _mm_sub_epi16(s0, s1);
    let y3 = _mm_sub_epi16(s3, _mm_slli_epi16(s2, 1));

    (y0, y1, y2, y3)
}

/// In-register transpose of a 4x4 matrix of 16-bit integers stored in the lower 64 bits of 4 registers.
#[target_feature(enable = "sse2")]
#[inline]
fn transpose4(
    v0: __m128i,
    v1: __m128i,
    v2: __m128i,
    v3: __m128i,
) -> (__m128i, __m128i, __m128i, __m128i) {
    let t0 = _mm_unpacklo_epi16(v0, v1);
    let t1 = _mm_unpacklo_epi16(v2, v3);
    let u0 = _mm_unpacklo_epi32(t0, t1);
    let u1 = _mm_unpackhi_epi32(t0, t1);

    let c0 = u0;
    let c1 = _mm_srli_si128(u0, 8);
    let c2 = u1;
    let c3 = _mm_srli_si128(u1, 8);

    (c0, c1, c2, c3)
}

/// In-register transpose of two 4x4 blocks stored side-by-side in four 8-word registers.
#[target_feature(enable = "sse2")]
#[inline]
fn transpose8(
    v0: __m128i,
    v1: __m128i,
    v2: __m128i,
    v3: __m128i,
) -> (__m128i, __m128i, __m128i, __m128i) {
    let t0 = _mm_unpacklo_epi16(v0, v1);
    let t1 = _mm_unpackhi_epi16(v0, v1);
    let t2 = _mm_unpacklo_epi16(v2, v3);
    let t3 = _mm_unpackhi_epi16(v2, v3);

    let u0 = _mm_unpacklo_epi32(t0, t2);
    let u1 = _mm_unpackhi_epi32(t0, t2);
    let u2 = _mm_unpacklo_epi32(t1, t3);
    let u3 = _mm_unpackhi_epi32(t1, t3);

    let c0 = _mm_unpacklo_epi64(u0, u2);
    let c1 = _mm_unpackhi_epi64(u0, u2);
    let c2 = _mm_unpacklo_epi64(u1, u3);
    let c3 = _mm_unpackhi_epi64(u1, u3);

    (c0, c1, c2, c3)
}

/// Transforms two horizontally adjacent 4x4 blocks side-by-side using 8-wide SSE2 SIMD
/// over an already bounds-checked `BlockRows` span.
macro_rules! dct_two_4x4_from_span {
    ($out:expr, $s1:expr, $s2:expr, $y0:expr) => {{
        let (out, s1, s2, y0) = ($out, $s1, $s2, $y0);
        let zero = _mm_setzero_si128();
        let r1_0 = s1.row::<8>(y0, 0);
        let r2_0 = s2.row::<8>(y0, 0);
        let diff0 = _mm_sub_epi16(
            _mm_unpacklo_epi8(_mm_cvtsi64_si128(i64::from_ne_bytes(r1_0)), zero),
            _mm_unpacklo_epi8(_mm_cvtsi64_si128(i64::from_ne_bytes(r2_0)), zero),
        );

        let r1_1 = s1.row::<8>(y0 + 1, 0);
        let r2_1 = s2.row::<8>(y0 + 1, 0);
        let diff1 = _mm_sub_epi16(
            _mm_unpacklo_epi8(_mm_cvtsi64_si128(i64::from_ne_bytes(r1_1)), zero),
            _mm_unpacklo_epi8(_mm_cvtsi64_si128(i64::from_ne_bytes(r2_1)), zero),
        );

        let r1_2 = s1.row::<8>(y0 + 2, 0);
        let r2_2 = s2.row::<8>(y0 + 2, 0);
        let diff2 = _mm_sub_epi16(
            _mm_unpacklo_epi8(_mm_cvtsi64_si128(i64::from_ne_bytes(r1_2)), zero),
            _mm_unpacklo_epi8(_mm_cvtsi64_si128(i64::from_ne_bytes(r2_2)), zero),
        );

        let r1_3 = s1.row::<8>(y0 + 3, 0);
        let r2_3 = s2.row::<8>(y0 + 3, 0);
        let diff3 = _mm_sub_epi16(
            _mm_unpacklo_epi8(_mm_cvtsi64_si128(i64::from_ne_bytes(r1_3)), zero),
            _mm_unpacklo_epi8(_mm_cvtsi64_si128(i64::from_ne_bytes(r2_3)), zero),
        );

        let (v0, v1, v2, v3) = dct_pass(diff0, diff1, diff2, diff3);
        let (c0, c1, c2, c3) = transpose8(v0, v1, v2, v3);
        let (w0, w1, w2, w3) = dct_pass(c0, c1, c2, c3);

        let t0 = _mm_unpacklo_epi16(w0, w1);
        let t1 = _mm_unpacklo_epi16(w2, w3);
        let left_r01 = _mm_unpacklo_epi32(t0, t1);
        let left_r23 = _mm_unpackhi_epi32(t0, t1);

        let t2 = _mm_unpackhi_epi16(w0, w1);
        let t3 = _mm_unpackhi_epi16(w2, w3);
        let right_r01 = _mm_unpacklo_epi32(t2, t3);
        let right_r23 = _mm_unpackhi_epi32(t2, t3);

        st8_i16(&mut out[..8], left_r01);
        st8_i16(&mut out[8..16], left_r23);
        st8_i16(&mut out[16..24], right_r01);
        st8_i16(&mut out[24..32], right_r23);
    }};
}

#[target_feature(enable = "sse2")]
#[inline]
fn add_res_and_clip(pred_4bytes: [u8; 4], res: __m128i) -> [u8; 4] {
    let p_vec = _mm_cvtsi32_si128(i32::from_ne_bytes(pred_4bytes));
    let p_unp = _mm_unpacklo_epi8(p_vec, _mm_setzero_si128());
    let sum = _mm_add_epi16(p_unp, res);
    let packed = _mm_packus_epi16(sum, sum);
    _mm_cvtsi128_si32(packed).to_ne_bytes()
}

#[target_feature(enable = "sse2")]
#[inline]
fn add_res_and_clip8(pred_8bytes: [u8; 8], res: __m128i) -> [u8; 8] {
    let p_vec = _mm_cvtsi64_si128(i64::from_ne_bytes(pred_8bytes));
    let p_unp = _mm_unpacklo_epi8(p_vec, _mm_setzero_si128());
    let sum = _mm_add_epi16(p_unp, res);
    let packed = _mm_packus_epi16(sum, sum);
    _mm_cvtsi128_si64(packed).to_ne_bytes()
}

#[target_feature(enable = "sse2")]
#[inline]
fn idct_col_butterfly_i32(
    s0_32: __m128i,
    s4_32: __m128i,
    s8_32: __m128i,
    s12_32: __m128i,
) -> (__m128i, __m128i, __m128i, __m128i) {
    let c32 = _mm_set1_epi32(32);
    let t1_a = _mm_add_epi32(s0_32, s8_32);
    let t2_a = _mm_add_epi32(s4_32, _mm_srai_epi32(s12_32, 1));
    let res0 = _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(t1_a, t2_a), c32), 6);
    let res3 = _mm_srai_epi32(_mm_add_epi32(_mm_sub_epi32(t1_a, t2_a), c32), 6);

    let t1_b = _mm_sub_epi32(s0_32, s8_32);
    let t2_b = _mm_sub_epi32(_mm_srai_epi32(s4_32, 1), s12_32);
    let res1 = _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(t1_b, t2_b), c32), 6);
    let res2 = _mm_srai_epi32(_mm_add_epi32(_mm_sub_epi32(t1_b, t2_b), c32), 6);
    (res0, res1, res2, res3)
}

#[target_feature(enable = "avx2")]
#[inline]
fn load_quad_masked_avx2(rs: &[i16; 64], mask: u8) -> (__m256i, __m256i, __m256i, __m256i) {
    let mv = _mm256_set1_epi32(mask as i32);
    let bl_bits = _mm256_setr_epi32(1, 1, 1, 1, 4, 4, 4, 4);
    let br_bits = _mm256_setr_epi32(2, 2, 2, 2, 8, 8, 8, 8);
    let ml = _mm256_cmpeq_epi32(_mm256_and_si256(mv, bl_bits), bl_bits);
    let mr = _mm256_cmpeq_epi32(_mm256_and_si256(mv, br_bits), br_bits);
    let l01 = _mm256_and_si256(
        _mm256_set_m128i(ld8_i16(&rs[32..40]), ld8_i16(&rs[0..8])),
        ml,
    );
    let l23 = _mm256_and_si256(
        _mm256_set_m128i(ld8_i16(&rs[40..48]), ld8_i16(&rs[8..16])),
        ml,
    );
    let r01 = _mm256_and_si256(
        _mm256_set_m128i(ld8_i16(&rs[48..56]), ld8_i16(&rs[16..24])),
        mr,
    );
    let r23 = _mm256_and_si256(
        _mm256_set_m128i(ld8_i16(&rs[56..64]), ld8_i16(&rs[24..32])),
        mr,
    );
    (l01, l23, r01, r23)
}

/// 8-column vertical 4-point IDCT pass in 256-bit `i32` lanes (required to avoid 16-bit wrap
/// before rounding and `>> 6`, matching `idct_res_add_pred_c`). Adds `+32` once to `s0`.
#[target_feature(enable = "avx2")]
#[inline]
fn idct_col_butterfly_i32_avx2(g0: __m128i, g1: __m128i, g2: __m128i, g3: __m128i) -> [__m128i; 4] {
    let s0 = _mm256_add_epi32(_mm256_cvtepi16_epi32(g0), _mm256_set1_epi32(32));
    let s4 = _mm256_cvtepi16_epi32(g1);
    let s8 = _mm256_cvtepi16_epi32(g2);
    let s12 = _mm256_cvtepi16_epi32(g3);

    let t1a = _mm256_add_epi32(s0, s8);
    let t2a = _mm256_add_epi32(s4, _mm256_srai_epi32::<1>(s12));
    let r0 = _mm256_srai_epi32::<6>(_mm256_add_epi32(t1a, t2a));
    let r3 = _mm256_srai_epi32::<6>(_mm256_sub_epi32(t1a, t2a));

    let t1b = _mm256_sub_epi32(s0, s8);
    let t2b = _mm256_sub_epi32(_mm256_srai_epi32::<1>(s4), s12);
    let r1 = _mm256_srai_epi32::<6>(_mm256_add_epi32(t1b, t2b));
    let r2 = _mm256_srai_epi32::<6>(_mm256_sub_epi32(t1b, t2b));

    let pack =
        |v: __m256i| _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    [pack(r0), pack(r1), pack(r2), pack(r3)]
}

#[target_feature(enable = "avx2")]
#[inline]
fn idct_four_horiz_avx2(rs: &[i16; 64], mask: u8) -> (__m256i, __m256i, __m256i, __m256i) {
    let (l01, l23, r01, r23) = load_quad_masked_avx2(rs, mask);

    // Transpose each 4x4 block in-lane into columns `c0..c3` (12 unpacks instead of 16).
    let la0 = _mm256_unpacklo_epi16(l01, l23);
    let la1 = _mm256_unpackhi_epi16(l01, l23);
    let lc01 = _mm256_unpacklo_epi16(la0, la1);
    let lc23 = _mm256_unpackhi_epi16(la0, la1);

    let ra0 = _mm256_unpacklo_epi16(r01, r23);
    let ra1 = _mm256_unpackhi_epi16(r01, r23);
    let rc01 = _mm256_unpacklo_epi16(ra0, ra1);
    let rc23 = _mm256_unpackhi_epi16(ra0, ra1);

    let c0 = _mm256_unpacklo_epi64(lc01, rc01);
    let c1 = _mm256_unpackhi_epi64(lc01, rc01);
    let c2 = _mm256_unpacklo_epi64(lc23, rc23);
    let c3 = _mm256_unpackhi_epi64(lc23, rc23);

    // Horizontal 1D IDCT butterfly (wrapping i16, matching `idct_res_add_pred_c`).
    let t0 = _mm256_add_epi16(c0, c2);
    let t1 = _mm256_sub_epi16(c0, c2);
    let t2 = _mm256_sub_epi16(_mm256_srai_epi16::<1>(c1), c3);
    let t3 = _mm256_add_epi16(c1, _mm256_srai_epi16::<1>(c3));

    let s0 = _mm256_add_epi16(t0, t3);
    let s1 = _mm256_add_epi16(t1, t2);
    let s2 = _mm256_sub_epi16(t1, t2);
    let s3 = _mm256_sub_epi16(t0, t3);

    // Transpose back in-lane so `g0..g3` hold rows 0..3 as `[left 4 | right 4]`.
    let p0 = _mm256_unpacklo_epi16(s0, s1);
    let p1 = _mm256_unpackhi_epi16(s0, s1);
    let p2 = _mm256_unpacklo_epi16(s2, s3);
    let p3 = _mm256_unpackhi_epi16(s2, s3);

    let q0 = _mm256_unpacklo_epi32(p0, p2);
    let q1 = _mm256_unpackhi_epi32(p0, p2);
    let q2 = _mm256_unpacklo_epi32(p1, p3);
    let q3 = _mm256_unpackhi_epi32(p1, p3);

    (
        _mm256_unpacklo_epi64(q0, q2),
        _mm256_unpackhi_epi64(q0, q2),
        _mm256_unpacklo_epi64(q1, q3),
        _mm256_unpackhi_epi64(q1, q3),
    )
}

#[target_feature(enable = "avx2")]
#[cold]
#[inline(never)]
fn idct_quad_col_i32_avx2_cold(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 64], mask: u8) {
    let (g0, g1, g2, g3) = idct_four_horiz_avx2(rs, mask);
    let mut span = pred.span_mut::<8, 8>(0, 0);
    let top_rows = idct_col_butterfly_i32_avx2(
        _mm256_castsi256_si128(g0),
        _mm256_castsi256_si128(g1),
        _mm256_castsi256_si128(g2),
        _mm256_castsi256_si128(g3),
    );
    let mut top = span.window_mut::<8>(0, 4);
    add_res_4x8_avx2(&mut top, top_rows);
    let bot_rows = idct_col_butterfly_i32_avx2(
        _mm256_extracti128_si256::<1>(g0),
        _mm256_extracti128_si256::<1>(g1),
        _mm256_extracti128_si256::<1>(g2),
        _mm256_extracti128_si256::<1>(g3),
    );
    let mut bot = span.window_mut::<8>(4, 4);
    add_res_4x8_avx2(&mut bot, bot_rows);
}

#[target_feature(enable = "avx2")]
#[inline]
fn add_res_4x8_avx2(s: &mut PlaneSpanMut<'_>, rows: [__m128i; 4]) {
    let r0 = s.row_mut::<8>(0, 0);
    let s0 = _mm_add_epi16(
        _mm_cvtepu8_epi16(_mm_cvtsi64_si128(i64::from_ne_bytes(*r0))),
        rows[0],
    );
    *r0 = _mm_cvtsi128_si64(_mm_packus_epi16(s0, s0)).to_ne_bytes();

    let r1 = s.row_mut::<8>(1, 0);
    let s1 = _mm_add_epi16(
        _mm_cvtepu8_epi16(_mm_cvtsi64_si128(i64::from_ne_bytes(*r1))),
        rows[1],
    );
    *r1 = _mm_cvtsi128_si64(_mm_packus_epi16(s1, s1)).to_ne_bytes();

    let r2 = s.row_mut::<8>(2, 0);
    let s2 = _mm_add_epi16(
        _mm_cvtepu8_epi16(_mm_cvtsi64_si128(i64::from_ne_bytes(*r2))),
        rows[2],
    );
    *r2 = _mm_cvtsi128_si64(_mm_packus_epi16(s2, s2)).to_ne_bytes();

    let r3 = s.row_mut::<8>(3, 0);
    let s3 = _mm_add_epi16(
        _mm_cvtepu8_epi16(_mm_cvtsi64_si128(i64::from_ne_bytes(*r3))),
        rows[3],
    );
    *r3 = _mm_cvtsi128_si64(_mm_packus_epi16(s3, s3)).to_ne_bytes();
}

/// Branchless 4-block AVX2 body of `idct_four_res_add_pred` (caller guarantees `stride >= 8`).
/// Runs all four 4x4 horizontal passes concurrently (top pair in low 128-bit lane, bottom pair
/// in high 128-bit lane) with inactive sub-blocks masked to zero so adding residuals leaves
/// inactive prediction samples unchanged with zero per-block branch mispredictions.
#[target_feature(enable = "avx2")]
#[inline]
fn idct_four_active_avx2_impl(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 64], mask: u8) {
    let (g0, g1, g2, g3) = idct_four_horiz_avx2(rs, mask);

    // Exact 16-lane i16 vertical butterfly whenever every horizontal-pass output lies in
    // `[-8191, 8192]` (`(g + 8191) & 0xc000 == 0`). Then every intermediate sits strictly
    // inside `[-28639, 28704]`, matching the widening `i32` butterfly bit-for-bit.
    let bias = _mm256_set1_epi16(8191);
    let oob = _mm256_or_si256(
        _mm256_or_si256(_mm256_add_epi16(g0, bias), _mm256_add_epi16(g1, bias)),
        _mm256_or_si256(_mm256_add_epi16(g2, bias), _mm256_add_epi16(g3, bias)),
    );
    if _mm256_testz_si256(oob, _mm256_set1_epi16(0xc000u16 as i16)) == 0 {
        idct_quad_col_i32_avx2_cold(pred, rs, mask);
        return;
    }
    let s0 = _mm256_add_epi16(g0, _mm256_set1_epi16(32));
    let t1a = _mm256_add_epi16(s0, g2);
    let t2a = _mm256_add_epi16(g1, _mm256_srai_epi16::<1>(g3));
    let r0 = _mm256_srai_epi16::<6>(_mm256_add_epi16(t1a, t2a));
    let r3 = _mm256_srai_epi16::<6>(_mm256_sub_epi16(t1a, t2a));

    let t1b = _mm256_sub_epi16(s0, g2);
    let t2b = _mm256_sub_epi16(_mm256_srai_epi16::<1>(g1), g3);
    let r1 = _mm256_srai_epi16::<6>(_mm256_add_epi16(t1b, t2b));
    let r2 = _mm256_srai_epi16::<6>(_mm256_sub_epi16(t1b, t2b));

    let mut span = pred.span_mut::<8, 8>(0, 0);
    let mut top = span.window_mut::<8>(0, 4);
    add_res_4x8_avx2(
        &mut top,
        [
            _mm256_castsi256_si128(r0),
            _mm256_castsi256_si128(r1),
            _mm256_castsi256_si128(r2),
            _mm256_castsi256_si128(r3),
        ],
    );
    let mut bot = span.window_mut::<8>(4, 4);
    add_res_4x8_avx2(
        &mut bot,
        [
            _mm256_extracti128_si256::<1>(r0),
            _mm256_extracti128_si256::<1>(r1),
            _mm256_extracti128_si256::<1>(r2),
            _mm256_extracti128_si256::<1>(r3),
        ],
    );
}

/// Branchless DC-only AVX2 fast path when all four `nzc` entries are zero (chroma `cbp == 1`
/// or I16x16 DC-only). Verifies active AC lanes are zero with `vptest` so stale AC bytes in
/// synthetic inputs fall back bit-exactly to `idct_four_active_avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn idct_four_dc_only_avx2_impl(
    pred: &mut PlaneCursorMut<'_>,
    rs: &[i16; 64],
    mask: u8,
    token: Avx2Token,
) {
    let (l01, l23, r01, r23) = load_quad_masked_avx2(rs, mask);
    let ac_or = _mm256_or_si256(
        _mm256_or_si256(_mm256_srli_si256::<2>(l01), l23),
        _mm256_or_si256(_mm256_srli_si256::<2>(r01), r23),
    );
    if _mm256_testz_si256(ac_or, ac_or) == 0 {
        idct_four_active_avx2(pred, rs, mask, token);
        return;
    }
    // Every `nzc` entry is zero, so inactive sub-blocks already have `rs[k << 4] == 0`.
    let d0 = ((rs[0] as i32 + 32) >> 6) as i16;
    let d1 = ((rs[16] as i32 + 32) >> 6) as i16;
    let d2 = ((rs[32] as i32 + 32) >> 6) as i16;
    let d3 = ((rs[48] as i32 + 32) >> 6) as i16;
    let top_dc = _mm_set_epi16(d1, d1, d1, d1, d0, d0, d0, d0);
    let bot_dc = _mm_set_epi16(d3, d3, d3, d3, d2, d2, d2, d2);
    let mut span = pred.span_mut::<8, 8>(0, 0);
    let mut top = span.window_mut::<8>(0, 4);
    add_res_4x8_avx2(&mut top, [top_dc; 4]);
    let mut bot = span.window_mut::<8>(4, 4);
    add_res_4x8_avx2(&mut bot, [bot_dc; 4]);
}

#[target_feature(enable = "sse2")]
#[inline]
fn compute_idct_residuals_pair_masked_sse2(
    pair: &[i16; 32],
    pair_mask: u8,
) -> [__m128i; 4] {
    let m = pair_mask as i32;
    let ml = _mm_set1_epi32(-(m & 1));
    let mr = _mm_set1_epi32(-((m >> 1) & 1));
    let l01 = _mm_and_si128(ld8_i16(&pair[0..8]), ml);
    let l23 = _mm_and_si128(ld8_i16(&pair[8..16]), ml);
    let r01 = _mm_and_si128(ld8_i16(&pair[16..24]), mr);
    let r23 = _mm_and_si128(ld8_i16(&pair[24..32]), mr);

    let la0 = _mm_unpacklo_epi16(l01, l23);
    let la1 = _mm_unpackhi_epi16(l01, l23);
    let lc01 = _mm_unpacklo_epi16(la0, la1);
    let lc23 = _mm_unpackhi_epi16(la0, la1);
    let ra0 = _mm_unpacklo_epi16(r01, r23);
    let ra1 = _mm_unpackhi_epi16(r01, r23);
    let rc01 = _mm_unpacklo_epi16(ra0, ra1);
    let rc23 = _mm_unpackhi_epi16(ra0, ra1);

    let c0 = _mm_unpacklo_epi64(lc01, rc01);
    let c1 = _mm_unpackhi_epi64(lc01, rc01);
    let c2 = _mm_unpacklo_epi64(lc23, rc23);
    let c3 = _mm_unpackhi_epi64(lc23, rc23);

    let t0 = _mm_add_epi16(c0, c2);
    let t1 = _mm_sub_epi16(c0, c2);
    let t2 = _mm_sub_epi16(_mm_srai_epi16::<1>(c1), c3);
    let t3 = _mm_add_epi16(c1, _mm_srai_epi16::<1>(c3));

    let s0 = _mm_add_epi16(t0, t3);
    let s1 = _mm_add_epi16(t1, t2);
    let s2 = _mm_sub_epi16(t1, t2);
    let s3 = _mm_sub_epi16(t0, t3);

    let (g0, g1, g2, g3) = transpose8(s0, s1, s2, s3);

    let (l_res0, l_res1, l_res2, l_res3) = idct_col_butterfly_i32(
        _mm_srai_epi32::<16>(_mm_unpacklo_epi16(g0, g0)),
        _mm_srai_epi32::<16>(_mm_unpacklo_epi16(g1, g1)),
        _mm_srai_epi32::<16>(_mm_unpacklo_epi16(g2, g2)),
        _mm_srai_epi32::<16>(_mm_unpacklo_epi16(g3, g3)),
    );
    let (r_res0, r_res1, r_res2, r_res3) = idct_col_butterfly_i32(
        _mm_srai_epi32::<16>(_mm_unpackhi_epi16(g0, g0)),
        _mm_srai_epi32::<16>(_mm_unpackhi_epi16(g1, g1)),
        _mm_srai_epi32::<16>(_mm_unpackhi_epi16(g2, g2)),
        _mm_srai_epi32::<16>(_mm_unpackhi_epi16(g3, g3)),
    );

    [
        _mm_packs_epi32(l_res0, r_res0),
        _mm_packs_epi32(l_res1, r_res1),
        _mm_packs_epi32(l_res2, r_res2),
        _mm_packs_epi32(l_res3, r_res3),
    ]
}

#[cold]
#[inline(never)]
fn idct_four_res_add_pred_narrow(
    pred: &mut PlaneCursorMut<'_>,
    rs: &[i16; 64],
    nzc: &[i8; 6],
) {
    crate::decoder::decode_mb_aux::idct_four_res_add_pred_c(pred, rs, nzc);
}

#[cold]
#[inline(never)]
fn idct_four_res_add_pred_fallback(
    pred: &mut PlaneCursorMut<'_>,
    rs: &[i16; 64],
    mask: u8,
    all_nzc_zero: bool,
) {
    if let Some(token) = Avx2Token::try_new_enabled() {
        if all_nzc_zero {
            idct_four_dc_only_avx2(pred, rs, mask, token);
        } else {
            idct_four_active_avx2(pred, rs, mask, token);
        }
    } else {
        idct_four_active_sse2(pred, rs, mask, sse2_token());
    }
}

/// Computes the 4x4 IDCT residual vectors for 4 rows using baseline SSE2.
macro_rules! compute_idct_residuals {
    ($dct:expr) => {{
        let dct: &[i16; 16] = $dct;
        let r01 = ld8_i16(&dct[..8]);
        let r23 = ld8_i16(&dct[8..]);

        let row0 = r01;
        let row1 = _mm_srli_si128(r01, 8);
        let row2 = r23;
        let row3 = _mm_srli_si128(r23, 8);

        let (c0, c1, c2, c3) = transpose4(row0, row1, row2, row3);

        let t0 = _mm_add_epi16(c0, c2);
        let t1 = _mm_sub_epi16(c0, c2);
        let t2 = _mm_sub_epi16(_mm_srai_epi16(c1, 1), c3);
        let t3 = _mm_add_epi16(c1, _mm_srai_epi16(c3, 1));

        let s0 = _mm_add_epi16(t0, t3);
        let s1 = _mm_add_epi16(t1, t2);
        let s2 = _mm_sub_epi16(t1, t2);
        let s3 = _mm_sub_epi16(t0, t3);

        let (r0, r1, r2, r3) = transpose4(s0, s1, s2, s3);

        let s0_32 = _mm_srai_epi32(_mm_unpacklo_epi16(r0, r0), 16);
        let s4_32 = _mm_srai_epi32(_mm_unpacklo_epi16(r1, r1), 16);
        let s8_32 = _mm_srai_epi32(_mm_unpacklo_epi16(r2, r2), 16);
        let s12_32 = _mm_srai_epi32(_mm_unpacklo_epi16(r3, r3), 16);

        let (res0, res1, res2, res3) = idct_col_butterfly_i32(s0_32, s4_32, s8_32, s12_32);

        let zero = _mm_setzero_si128();
        (
            _mm_packs_epi32(res0, zero),
            _mm_packs_epi32(res1, zero),
            _mm_packs_epi32(res2, zero),
            _mm_packs_epi32(res3, zero),
        )
    }};
}

/// Computes the IDCT residuals of two horizontally adjacent 4x4 blocks (`&[i16; 32]`)
/// in parallel across 8 lanes (`[left 4 | right 4]` per row).
macro_rules! compute_idct_residuals_two {
    ($dct:expr) => {{
        let dct: &[i16; 32] = $dct;
        let l01 = ld8_i16(&dct[..8]);
        let l23 = ld8_i16(&dct[8..16]);
        let r01 = ld8_i16(&dct[16..24]);
        let r23 = ld8_i16(&dct[24..32]);

        let row0 = _mm_unpacklo_epi64(l01, r01);
        let row1 = _mm_unpackhi_epi64(l01, r01);
        let row2 = _mm_unpacklo_epi64(l23, r23);
        let row3 = _mm_unpackhi_epi64(l23, r23);

        let (c0, c1, c2, c3) = transpose8(row0, row1, row2, row3);

        let t0 = _mm_add_epi16(c0, c2);
        let t1 = _mm_sub_epi16(c0, c2);
        let t2 = _mm_sub_epi16(_mm_srai_epi16(c1, 1), c3);
        let t3 = _mm_add_epi16(c1, _mm_srai_epi16(c3, 1));

        let s0 = _mm_add_epi16(t0, t3);
        let s1 = _mm_add_epi16(t1, t2);
        let s2 = _mm_sub_epi16(t1, t2);
        let s3 = _mm_sub_epi16(t0, t3);

        let (g0, g1, g2, g3) = transpose8(s0, s1, s2, s3);

        let (l_res0, l_res1, l_res2, l_res3) = idct_col_butterfly_i32(
            _mm_srai_epi32(_mm_unpacklo_epi16(g0, g0), 16),
            _mm_srai_epi32(_mm_unpacklo_epi16(g1, g1), 16),
            _mm_srai_epi32(_mm_unpacklo_epi16(g2, g2), 16),
            _mm_srai_epi32(_mm_unpacklo_epi16(g3, g3), 16),
        );
        let (r_res0, r_res1, r_res2, r_res3) = idct_col_butterfly_i32(
            _mm_srai_epi32(_mm_unpackhi_epi16(g0, g0), 16),
            _mm_srai_epi32(_mm_unpackhi_epi16(g1, g1), 16),
            _mm_srai_epi32(_mm_unpackhi_epi16(g2, g2), 16),
            _mm_srai_epi32(_mm_unpackhi_epi16(g3, g3), 16),
        );

        [
            _mm_packs_epi32(l_res0, r_res0),
            _mm_packs_epi32(l_res1, r_res1),
            _mm_packs_epi32(l_res2, r_res2),
            _mm_packs_epi32(l_res3, r_res3),
        ]
    }};
}

#[target_feature(enable = "sse2")]
#[inline]
fn transpose8x8_i16(r: [__m128i; 8]) -> [__m128i; 8] {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = r;
    let t0 = _mm_unpacklo_epi16(r0, r1);
    let t4 = _mm_unpackhi_epi16(r0, r1);
    let t1 = _mm_unpacklo_epi16(r2, r3);
    let t5 = _mm_unpackhi_epi16(r2, r3);
    let u0 = _mm_unpacklo_epi32(t0, t1);
    let u1 = _mm_unpackhi_epi32(t0, t1);
    let u4 = _mm_unpacklo_epi32(t4, t5);
    let u5 = _mm_unpackhi_epi32(t4, t5);

    let t2 = _mm_unpacklo_epi16(r4, r5);
    let t6 = _mm_unpackhi_epi16(r4, r5);
    let t3 = _mm_unpacklo_epi16(r6, r7);
    let t7 = _mm_unpackhi_epi16(r6, r7);
    let u2 = _mm_unpacklo_epi32(t2, t3);
    let u3 = _mm_unpackhi_epi32(t2, t3);
    let u6 = _mm_unpacklo_epi32(t6, t7);
    let u7 = _mm_unpackhi_epi32(t6, t7);

    [
        _mm_unpacklo_epi64(u0, u2),
        _mm_unpackhi_epi64(u0, u2),
        _mm_unpacklo_epi64(u1, u3),
        _mm_unpackhi_epi64(u1, u3),
        _mm_unpacklo_epi64(u4, u6),
        _mm_unpackhi_epi64(u4, u6),
        _mm_unpacklo_epi64(u5, u7),
        _mm_unpackhi_epi64(u5, u7),
    ]
}

/// 8-point 1D H.264 inverse integer DCT butterfly across 8 parallel `i16` lanes.
/// Every intermediate sum/difference wraps modulo `2^16` and every shift acts on an
/// already-narrowed `i16`, matching `idct_res_add_pred8x8_c` bit-for-bit.
#[target_feature(enable = "sse2")]
#[inline]
fn idct8_1d_i16(p: [__m128i; 8]) -> [__m128i; 8] {
    let [p0, p1, p2, p3, p4, p5, p6, p7] = p;

    let e0 = _mm_add_epi16(p0, p4);
    let e1 = _mm_sub_epi16(p0, p4);
    let e2 = _mm_sub_epi16(p6, _mm_srai_epi16::<1>(p2));
    let e3 = _mm_add_epi16(p2, _mm_srai_epi16::<1>(p6));

    let b0 = _mm_add_epi16(e0, e3);
    let b6 = _mm_sub_epi16(e0, e3);
    let b2 = _mm_sub_epi16(e1, e2);
    let b4 = _mm_add_epi16(e1, e2);

    let a0 = _mm_sub_epi16(
        _mm_sub_epi16(p5, p3),
        _mm_add_epi16(p7, _mm_srai_epi16::<1>(p7)),
    );
    let a1 = _mm_sub_epi16(
        _mm_add_epi16(p1, p7),
        _mm_add_epi16(p3, _mm_srai_epi16::<1>(p3)),
    );
    let a2 = _mm_add_epi16(
        _mm_sub_epi16(p7, p1),
        _mm_add_epi16(p5, _mm_srai_epi16::<1>(p5)),
    );
    let a3 = _mm_add_epi16(
        _mm_add_epi16(p3, p5),
        _mm_add_epi16(p1, _mm_srai_epi16::<1>(p1)),
    );

    let b1 = _mm_add_epi16(a0, _mm_srai_epi16::<2>(a3));
    let b7 = _mm_sub_epi16(a3, _mm_srai_epi16::<2>(a0));
    let b3 = _mm_add_epi16(a1, _mm_srai_epi16::<2>(a2));
    let b5 = _mm_sub_epi16(a2, _mm_srai_epi16::<2>(a1));

    [
        _mm_add_epi16(b0, b7),
        _mm_sub_epi16(b2, b5),
        _mm_add_epi16(b4, b3),
        _mm_add_epi16(b6, b1),
        _mm_sub_epi16(b6, b1),
        _mm_sub_epi16(b4, b3),
        _mm_add_epi16(b2, b5),
        _mm_sub_epi16(b0, b7),
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
fn transpose8x8_i16_x2(r: [__m256i; 8]) -> [__m256i; 8] {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = r;
    let t0 = _mm256_unpacklo_epi16(r0, r1);
    let t4 = _mm256_unpackhi_epi16(r0, r1);
    let t1 = _mm256_unpacklo_epi16(r2, r3);
    let t5 = _mm256_unpackhi_epi16(r2, r3);
    let u0 = _mm256_unpacklo_epi32(t0, t1);
    let u1 = _mm256_unpackhi_epi32(t0, t1);
    let u4 = _mm256_unpacklo_epi32(t4, t5);
    let u5 = _mm256_unpackhi_epi32(t4, t5);

    let t2 = _mm256_unpacklo_epi16(r4, r5);
    let t6 = _mm256_unpackhi_epi16(r4, r5);
    let t3 = _mm256_unpacklo_epi16(r6, r7);
    let t7 = _mm256_unpackhi_epi16(r6, r7);
    let u2 = _mm256_unpacklo_epi32(t2, t3);
    let u3 = _mm256_unpackhi_epi32(t2, t3);
    let u6 = _mm256_unpacklo_epi32(t6, t7);
    let u7 = _mm256_unpackhi_epi32(t6, t7);

    [
        _mm256_unpacklo_epi64(u0, u2),
        _mm256_unpackhi_epi64(u0, u2),
        _mm256_unpacklo_epi64(u1, u3),
        _mm256_unpackhi_epi64(u1, u3),
        _mm256_unpacklo_epi64(u4, u6),
        _mm256_unpackhi_epi64(u4, u6),
        _mm256_unpacklo_epi64(u5, u7),
        _mm256_unpackhi_epi64(u5, u7),
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
fn idct8_1d_i16_x2(p: [__m256i; 8]) -> [__m256i; 8] {
    let [p0, p1, p2, p3, p4, p5, p6, p7] = p;

    let e0 = _mm256_add_epi16(p0, p4);
    let e1 = _mm256_sub_epi16(p0, p4);
    let e2 = _mm256_sub_epi16(p6, _mm256_srai_epi16::<1>(p2));
    let e3 = _mm256_add_epi16(p2, _mm256_srai_epi16::<1>(p6));

    let b0 = _mm256_add_epi16(e0, e3);
    let b6 = _mm256_sub_epi16(e0, e3);
    let b2 = _mm256_sub_epi16(e1, e2);
    let b4 = _mm256_add_epi16(e1, e2);

    let a0 = _mm256_sub_epi16(
        _mm256_sub_epi16(p5, p3),
        _mm256_add_epi16(p7, _mm256_srai_epi16::<1>(p7)),
    );
    let a1 = _mm256_sub_epi16(
        _mm256_add_epi16(p1, p7),
        _mm256_add_epi16(p3, _mm256_srai_epi16::<1>(p3)),
    );
    let a2 = _mm256_add_epi16(
        _mm256_sub_epi16(p7, p1),
        _mm256_add_epi16(p5, _mm256_srai_epi16::<1>(p5)),
    );
    let a3 = _mm256_add_epi16(
        _mm256_add_epi16(p3, p5),
        _mm256_add_epi16(p1, _mm256_srai_epi16::<1>(p1)),
    );

    let b1 = _mm256_add_epi16(a0, _mm256_srai_epi16::<2>(a3));
    let b7 = _mm256_sub_epi16(a3, _mm256_srai_epi16::<2>(a0));
    let b3 = _mm256_add_epi16(a1, _mm256_srai_epi16::<2>(a2));
    let b5 = _mm256_sub_epi16(a2, _mm256_srai_epi16::<2>(a1));

    [
        _mm256_add_epi16(b0, b7),
        _mm256_sub_epi16(b2, b5),
        _mm256_add_epi16(b4, b3),
        _mm256_add_epi16(b6, b1),
        _mm256_sub_epi16(b6, b1),
        _mm256_sub_epi16(b4, b3),
        _mm256_add_epi16(b2, b5),
        _mm256_sub_epi16(b0, b7),
    ]
}

simd_entry! {
    #[target_feature(enable = "sse2")]
    fn dct_4x4_sse2<A: SampleCursor, B: SampleCursor>(
        dct: &mut [i16; 16],
        pix1: &A,
        pix2: &B,
        _token: Sse2Token,
    ) {
        let (s1, s2) = (pix1.span::<4, 4>(0, 0), pix2.span::<4, 4>(0, 0));
        let zero = _mm_setzero_si128();

        // 1. Compute pixel differences for each 4-sample row
        let r1_0 = s1.row::<4>(0, 0);
        let r2_0 = s2.row::<4>(0, 0);
        let diff0 = _mm_sub_epi16(
            _mm_unpacklo_epi8(_mm_cvtsi32_si128(i32::from_ne_bytes(r1_0)), zero),
            _mm_unpacklo_epi8(_mm_cvtsi32_si128(i32::from_ne_bytes(r2_0)), zero),
        );

        let r1_1 = s1.row::<4>(1, 0);
        let r2_1 = s2.row::<4>(1, 0);
        let diff1 = _mm_sub_epi16(
            _mm_unpacklo_epi8(_mm_cvtsi32_si128(i32::from_ne_bytes(r1_1)), zero),
            _mm_unpacklo_epi8(_mm_cvtsi32_si128(i32::from_ne_bytes(r2_1)), zero),
        );

        let r1_2 = s1.row::<4>(2, 0);
        let r2_2 = s2.row::<4>(2, 0);
        let diff2 = _mm_sub_epi16(
            _mm_unpacklo_epi8(_mm_cvtsi32_si128(i32::from_ne_bytes(r1_2)), zero),
            _mm_unpacklo_epi8(_mm_cvtsi32_si128(i32::from_ne_bytes(r2_2)), zero),
        );

        let r1_3 = s1.row::<4>(3, 0);
        let r2_3 = s2.row::<4>(3, 0);
        let diff3 = _mm_sub_epi16(
            _mm_unpacklo_epi8(_mm_cvtsi32_si128(i32::from_ne_bytes(r1_3)), zero),
            _mm_unpacklo_epi8(_mm_cvtsi32_si128(i32::from_ne_bytes(r2_3)), zero),
        );

        // 2. Vertical 1D DCT across all 4 columns simultaneously
        let (v0, v1, v2, v3) = dct_pass(diff0, diff1, diff2, diff3);

        // 3. In-register transpose to columns
        let (c0, c1, c2, c3) = transpose4(v0, v1, v2, v3);

        // 4. Horizontal 1D DCT across all 4 rows simultaneously
        let (w0, w1, w2, w3) = dct_pass(c0, c1, c2, c3);

        // 5. Pack transposed columns back into row order and store
        let r01 = _mm_unpacklo_epi16(w0, w1);
        let r23 = _mm_unpacklo_epi16(w2, w3);
        let out01 = _mm_unpacklo_epi32(r01, r23);
        let out23 = _mm_unpackhi_epi32(r01, r23);

        st8_i16(&mut dct[..8], out01);
        st8_i16(&mut dct[8..], out23);
    }

    #[target_feature(enable = "sse2")]
    fn dct_four_4x4_sse2<A: SampleCursor, B: SampleCursor>(
        dct: &mut [i16; 64],
        pix1: &A,
        pix2: &B,
        _token: Sse2Token,
    ) {
        let (s1, s2) = (pix1.span::<8, 8>(0, 0), pix2.span::<8, 8>(0, 0));
        let (lo, hi) = dct.split_at_mut(32);
        let lo: &mut [i16; 32] = lo.try_into().unwrap();
        let hi: &mut [i16; 32] = hi.try_into().unwrap();
        dct_two_4x4_from_span!(lo, &s1, &s2, 0);
        dct_two_4x4_from_span!(hi, &s1, &s2, 4);
    }

    #[target_feature(enable = "sse2")]
    fn idct_res_add_pred_sse2(
        pred: &mut PlaneCursorMut<'_>,
        rs: &[i16; 16],
        _token: Sse2Token,
    ) {
        let (res0, res1, res2, res3) = compute_idct_residuals!(rs);
        let mut s = pred.span_mut::<4, 4>(0, 0);
        for (dy, res) in [res0, res1, res2, res3].into_iter().enumerate() {
            let row = s.row_mut::<4>(dy, 0);
            *row = add_res_and_clip(*row, res);
        }
    }

    #[target_feature(enable = "avx2")]
    fn idct_four_active_avx2(
        pred: &mut PlaneCursorMut<'_>,
        rs: &[i16; 64],
        mask: u8,
        _token: Avx2Token,
    ) {
        idct_four_active_avx2_impl(pred, rs, mask);
    }

    #[target_feature(enable = "avx2")]
    fn idct_four_dc_only_avx2(
        pred: &mut PlaneCursorMut<'_>,
        rs: &[i16; 64],
        mask: u8,
        token: Avx2Token,
    ) {
        idct_four_dc_only_avx2_impl(pred, rs, mask, token);
    }

    #[target_feature(enable = "sse2")]
    fn idct_four_active_sse2(
        pred: &mut PlaneCursorMut<'_>,
        rs: &[i16; 64],
        mask: u8,
        _token: Sse2Token,
    ) {
        let mut span = pred.span_mut::<8, 8>(0, 0);
        if (mask & 3) != 0 {
            let pair: &[i16; 32] = rs[0..32].first_chunk::<32>().unwrap();
            let rows = compute_idct_residuals_pair_masked_sse2(pair, mask & 3);
            let mut top = span.window_mut::<8>(0, 4);
            for (dy, res) in rows.into_iter().enumerate() {
                let row = top.row_mut::<8>(dy, 0);
                *row = add_res_and_clip8(*row, res);
            }
        }
        if (mask >> 2) != 0 {
            let pair: &[i16; 32] = rs[32..64].first_chunk::<32>().unwrap();
            let rows = compute_idct_residuals_pair_masked_sse2(pair, mask >> 2);
            let mut bot = span.window_mut::<8>(4, 4);
            for (dy, res) in rows.into_iter().enumerate() {
                let row = bot.row_mut::<8>(dy, 0);
                *row = add_res_and_clip8(*row, res);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    fn idct_res_add_pred_avx2(
        pred: &mut PlaneCursorMut<'_>,
        rs: &[i16; 16],
        _token: Avx2Token,
    ) {
        let r01 = ld8_i16(&rs[..8]);
        let r23 = ld8_i16(&rs[8..]);
        let (c0, c1, c2, c3) = transpose4(r01, _mm_srli_si128::<8>(r01), r23, _mm_srli_si128::<8>(r23));

        let t0 = _mm_add_epi16(c0, c2);
        let t1 = _mm_sub_epi16(c0, c2);
        let t2 = _mm_sub_epi16(_mm_srai_epi16::<1>(c1), c3);
        let t3 = _mm_add_epi16(c1, _mm_srai_epi16::<1>(c3));

        let s0 = _mm_add_epi16(t0, t3);
        let s1 = _mm_add_epi16(t1, t2);
        let s2 = _mm_sub_epi16(t1, t2);
        let s3 = _mm_sub_epi16(t0, t3);

        let (g0, g1, g2, g3) = transpose4(s0, s1, s2, s3);
        let v0 = _mm_add_epi32(_mm_cvtepi16_epi32(g0), _mm_set1_epi32(32));
        let v4 = _mm_cvtepi16_epi32(g1);
        let v8 = _mm_cvtepi16_epi32(g2);
        let v12 = _mm_cvtepi16_epi32(g3);

        let t1a = _mm_add_epi32(v0, v8);
        let t2a = _mm_add_epi32(v4, _mm_srai_epi32::<1>(v12));
        let res0 = _mm_packs_epi32(_mm_srai_epi32::<6>(_mm_add_epi32(t1a, t2a)), v0);
        let res3 = _mm_packs_epi32(_mm_srai_epi32::<6>(_mm_sub_epi32(t1a, t2a)), v0);

        let t1b = _mm_sub_epi32(v0, v8);
        let t2b = _mm_sub_epi32(_mm_srai_epi32::<1>(v4), v12);
        let res1 = _mm_packs_epi32(_mm_srai_epi32::<6>(_mm_add_epi32(t1b, t2b)), v0);
        let res2 = _mm_packs_epi32(_mm_srai_epi32::<6>(_mm_sub_epi32(t1b, t2b)), v0);

        let mut s = pred.span_mut::<4, 4>(0, 0);
        for (dy, res) in [res0, res1, res2, res3].into_iter().enumerate() {
            let row = s.row_mut::<4>(dy, 0);
            let p = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(i32::from_ne_bytes(*row)));
            let sum = _mm_add_epi16(p, res);
            *row = _mm_cvtsi128_si32(_mm_packus_epi16(sum, sum)).to_ne_bytes();
        }
    }

    /// 128-bit VEX/AVX2 8x8 inverse integer DCT (High Profile / FRExt). Uses only `__m128i`
    /// so LLVM emits non-destructive 3-operand VEX ops (eliminating ~55 SSE2 `movdqa` copies)
    /// and `vpmovzxbw` loads without needing `vzeroupper`.
    #[target_feature(enable = "avx2")]
    fn idct_res_add_pred8x8_avx2(
        pred: &mut PlaneCursorMut<'_>,
        rs: &[i16; 64],
        _token: Avx2Token,
    ) {
        let mut s = pred.span_mut::<8, 8>(0, 0);
        let rows = [
            ld8_i16(&rs[0..8]),
            ld8_i16(&rs[8..16]),
            ld8_i16(&rs[16..24]),
            ld8_i16(&rs[24..32]),
            ld8_i16(&rs[32..40]),
            ld8_i16(&rs[40..48]),
            ld8_i16(&rs[48..56]),
            ld8_i16(&rs[56..64]),
        ];
        let tmp_t = idct8_1d_i16(transpose8x8_i16(rows));
        let out = idct8_1d_i16(transpose8x8_i16(tmp_t));

        let round32 = _mm_set1_epi16(32);
        let top_rows = [
            _mm_srai_epi16::<6>(_mm_adds_epi16(out[0], round32)),
            _mm_srai_epi16::<6>(_mm_adds_epi16(out[1], round32)),
            _mm_srai_epi16::<6>(_mm_adds_epi16(out[2], round32)),
            _mm_srai_epi16::<6>(_mm_adds_epi16(out[3], round32)),
        ];
        let bot_rows = [
            _mm_srai_epi16::<6>(_mm_adds_epi16(out[4], round32)),
            _mm_srai_epi16::<6>(_mm_adds_epi16(out[5], round32)),
            _mm_srai_epi16::<6>(_mm_adds_epi16(out[6], round32)),
            _mm_srai_epi16::<6>(_mm_adds_epi16(out[7], round32)),
        ];
        let mut top = s.window_mut::<8>(0, 4);
        add_res_4x8_avx2(&mut top, top_rows);
        let mut bot = s.window_mut::<8>(4, 4);
        add_res_4x8_avx2(&mut bot, bot_rows);
    }

    /// 256-bit AVX2 paired 8x8 inverse integer DCT for two horizontally adjacent 8x8 blocks
    /// (left block in the low 128-bit lane, right block in the high 128-bit lane).
    #[target_feature(enable = "avx2")]
    fn idct_two_res_add_pred8x8_avx2(
        pred: &mut PlaneCursorMut<'_>,
        rs: &[i16; 128],
        _token: Avx2Token,
    ) {
        let mut s = pred.span_mut::<16, 8>(0, 0);
        let rows = [
            _mm256_set_m128i(ld8_i16(&rs[64..72]), ld8_i16(&rs[0..8])),
            _mm256_set_m128i(ld8_i16(&rs[72..80]), ld8_i16(&rs[8..16])),
            _mm256_set_m128i(ld8_i16(&rs[80..88]), ld8_i16(&rs[16..24])),
            _mm256_set_m128i(ld8_i16(&rs[88..96]), ld8_i16(&rs[24..32])),
            _mm256_set_m128i(ld8_i16(&rs[96..104]), ld8_i16(&rs[32..40])),
            _mm256_set_m128i(ld8_i16(&rs[104..112]), ld8_i16(&rs[40..48])),
            _mm256_set_m128i(ld8_i16(&rs[112..120]), ld8_i16(&rs[48..56])),
            _mm256_set_m128i(ld8_i16(&rs[120..128]), ld8_i16(&rs[56..64])),
        ];
        let tmp_t = idct8_1d_i16_x2(transpose8x8_i16_x2(rows));
        let out = idct8_1d_i16_x2(transpose8x8_i16_x2(tmp_t));
        let round32 = _mm256_set1_epi16(32);
        for (dy, o) in out.into_iter().enumerate() {
            let res = _mm256_srai_epi16::<6>(_mm256_adds_epi16(o, round32));
            let row = s.row_mut::<16>(dy, 0);
            let pv = _mm256_cvtepu8_epi16(ld16(row));
            let sum = _mm256_add_epi16(pv, res);
            st16(
                row,
                _mm_packus_epi16(
                    _mm256_castsi256_si128(sum),
                    _mm256_extracti128_si256::<1>(sum),
                ),
            );
        }
    }

    #[target_feature(enable = "sse2")]
    fn idct_res_add_pred8x8_sse2(
        pred: &mut PlaneCursorMut<'_>,
        rs: &[i16; 64],
        _token: Sse2Token,
    ) {
        let mut s = pred.span_mut::<8, 8>(0, 0);
        let rows = [
            ld8_i16(&rs[0..8]),
            ld8_i16(&rs[8..16]),
            ld8_i16(&rs[16..24]),
            ld8_i16(&rs[24..32]),
            ld8_i16(&rs[32..40]),
            ld8_i16(&rs[40..48]),
            ld8_i16(&rs[48..56]),
            ld8_i16(&rs[56..64]),
        ];
        let tmp_t = idct8_1d_i16(transpose8x8_i16(rows));
        let out = idct8_1d_i16(transpose8x8_i16(tmp_t));

        // Saturating `+32` matches `(32 + v as i32) >> 6` after clamping to `[0, 255]`:
        // `32736..=32767` saturate to `32767 >> 6 = 511`, which still clips to `255`.
        let round32 = _mm_set1_epi16(32);
        for (y, v) in out.into_iter().enumerate() {
            let res = _mm_srai_epi16::<6>(_mm_adds_epi16(v, round32));
            let row = s.row_mut::<8>(y, 0);
            *row = add_res_and_clip8(*row, res);
        }
    }

    #[target_feature(enable = "sse2")]
    fn idct_t4_rec_sse2(
        rec: &mut PlaneCursorMut<'_>,
        pred: &PlaneCursor<'_>,
        dct: &[i16; 16],
        _token: Sse2Token,
    ) {
        let (res0, res1, res2, res3) = compute_idct_residuals!(dct);
        let sp = pred.span::<4, 4>(0, 0);
        let mut sr = rec.span_mut::<4, 4>(0, 0);
        for (dy, res) in [res0, res1, res2, res3].into_iter().enumerate() {
            let p = sp.row::<4>(dy, 0);
            *sr.row_mut::<4>(dy, 0) = add_res_and_clip(p, res);
        }
    }

    #[target_feature(enable = "sse2")]
    fn idct_four_t4_rec_sse2(
        rec: &mut PlaneCursorMut<'_>,
        pred: &PlaneCursor<'_>,
        dct: &[i16; 64],
        _token: Sse2Token,
    ) {
        let sp = pred.span::<8, 8>(0, 0);
        let mut sr = rec.span_mut::<8, 8>(0, 0);
        for k in 0..2usize {
            let sub: &[i16; 32] = (&dct[k * 32..][..32]).try_into().unwrap();
            let rows = compute_idct_residuals_two!(sub);
            for (j, res) in rows.into_iter().enumerate() {
                let y = 4 * k + j;
                let p = sp.row::<8>(y, 0);
                *sr.row_mut::<8>(y, 0) = add_res_and_clip8(p, res);
            }
        }
    }

    #[target_feature(enable = "sse2")]
    fn idct_four_t4_rec_in_place_sse2(
        rec: &mut PlaneCursorMut<'_>,
        dct: &[i16; 64],
        _token: Sse2Token,
    ) {
        let mut sr = rec.span_mut::<8, 8>(0, 0);
        for k in 0..2usize {
            let sub: &[i16; 32] = (&dct[k * 32..][..32]).try_into().unwrap();
            let rows = compute_idct_residuals_two!(sub);
            for (j, res) in rows.into_iter().enumerate() {
                let y = 4 * k + j;
                let row = sr.row_mut::<8>(y, 0);
                *row = add_res_and_clip8(*row, res);
            }
        }
    }

    #[target_feature(enable = "sse2")]
    fn idct_rec_i16x16_dc_sse2_impl(
        rec: &mut PlaneCursorMut<'_>,
        pred: &PlaneCursor<'_>,
        dc: &[i16; 16],
        _token: Sse2Token,
    ) {
        let zero = _mm_setzero_si128();
        let sp = pred.span::<16, 16>(0, 0);
        let mut sr = rec.span_mut::<16, 16>(0, 0);

        for k in 0..4usize {
            let ws = sp.window::<16>(4 * k, 4);
            let mut wd = sr.window_mut::<16>(4 * k, 4);
            let dc_row = 4 * k;
            let d0 = ((dc[dc_row] as i32 + 32) >> 6) as i16;
            let d1 = ((dc[dc_row + 1] as i32 + 32) >> 6) as i16;
            let d2 = ((dc[dc_row + 2] as i32 + 32) >> 6) as i16;
            let d3 = ((dc[dc_row + 3] as i32 + 32) >> 6) as i16;
            let dc_lo = _mm_set_epi16(d1, d1, d1, d1, d0, d0, d0, d0);
            let dc_hi = _mm_set_epi16(d3, d3, d3, d3, d2, d2, d2, d2);
            for j in 0..4usize {
                let p_vec = ld16(&ws.row::<16>(j, 0));
                let sum_lo = _mm_add_epi16(_mm_unpacklo_epi8(p_vec, zero), dc_lo);
                let sum_hi = _mm_add_epi16(_mm_unpackhi_epi8(p_vec, zero), dc_hi);
                st16(wd.row_mut::<16>(j, 0), _mm_packus_epi16(sum_lo, sum_hi));
            }
        }
    }
}

/// 4x4 Forward Integer DCT of the pixel difference `(pix1 - pix2)` using SSE2.
///
/// C++: `WelsDctT4_sse2`, `codec/common/x86/dct.asm`.
#[inline(always)]
pub fn dct_4x4<A: SampleCursor, B: SampleCursor>(dct: &mut [i16; 16], pix1: &A, pix2: &B) {
    dct_4x4_sse2(dct, pix1, pix2, sse2_token());
}

/// Performs 4x4 FDCT on four adjacent 4x4 blocks forming an 8x8 quadrant using SSE2.
///
/// C++: `WelsDctFourT4_sse2`, `codec/common/x86/dct.asm`.
#[inline(always)]
pub fn dct_four_4x4<A: SampleCursor, B: SampleCursor>(dct: &mut [i16; 64], pix1: &A, pix2: &B) {
    dct_four_4x4_sse2(dct, pix1, pix2, sse2_token());
}

// ============================================================================
// Inverse 4x4 Integer DCT & Prediction Addition
// ============================================================================

#[cold]
#[inline(never)]
fn idct_res_add_pred_fallback(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 16]) {
    if let Some(token) = Avx2Token::try_new_enabled() {
        idct_res_add_pred_avx2(pred, rs, token);
    } else {
        idct_res_add_pred_sse2(pred, rs, sse2_token());
    }
}

#[cold]
#[inline(never)]
fn idct_res_add_pred8x8_fallback(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 64]) {
    if let Some(token) = Avx2Token::try_new_enabled() {
        idct_res_add_pred8x8_avx2(pred, rs, token);
    } else {
        idct_res_add_pred8x8_sse2(pred, rs, sse2_token());
    }
}

#[inline(never)]
fn idct_res_add_pred_avx2_call(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 16], token: Avx2Token) {
    idct_res_add_pred_avx2(pred, rs, token);
}

#[inline(never)]
fn idct_four_active_avx2_call(
    pred: &mut PlaneCursorMut<'_>,
    rs: &[i16; 64],
    mask: u8,
    token: Avx2Token,
) {
    idct_four_active_avx2(pred, rs, mask, token);
}

#[inline(never)]
fn idct_four_dc_only_avx2_call(
    pred: &mut PlaneCursorMut<'_>,
    rs: &[i16; 64],
    mask: u8,
    token: Avx2Token,
) {
    idct_four_dc_only_avx2(pred, rs, mask, token);
}

#[inline(never)]
fn idct_res_add_pred8x8_avx2_call(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 64], token: Avx2Token) {
    idct_res_add_pred8x8_avx2(pred, rs, token);
}

#[inline(never)]
fn idct_two_res_add_pred8x8_avx2_call(
    pred: &mut PlaneCursorMut<'_>,
    rs: &[i16; 128],
    token: Avx2Token,
) {
    idct_two_res_add_pred8x8_avx2(pred, rs, token);
}

#[cold]
#[inline(never)]
fn idct_two_res_add_pred8x8_fallback(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 128]) {
    let left: &[i16; 64] = rs[..64].first_chunk::<64>().unwrap();
    let right: &[i16; 64] = rs[64..128].first_chunk::<64>().unwrap();
    idct_res_add_pred8x8(pred, left);
    pred.with_offset(8, 0, |c| idct_res_add_pred8x8(c, right));
}

/// 4x4 inverse integer DCT of `rs`, added to `pred` and saturated to `[0, 255]` in place.
///
/// C++: `IdctResAddPred_sse2`, `codec/common/x86/dct.asm`.
#[inline(always)]
pub fn idct_res_add_pred(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 16]) {
    if let Some(token) = Avx2Token::try_fast_enabled() {
        idct_res_add_pred_avx2_call(pred, rs, token);
    } else {
        idct_res_add_pred_fallback(pred, rs);
    }
}

/// Four 4x4 inverse integer DCTs forming an 8x8 quadrant, skipped per `nzc`/DC, using
/// branchless AVX2 with an SSE2 fallback.
///
/// C++: `IdctFourResAddPred_sse2`.
#[inline(always)]
pub fn idct_four_res_add_pred(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 64], nzc: &[i8; 6]) {
    let n0 = nzc[0];
    let mut n_or = n0;
    let mut mask = ((n0 as u8 as u16 | rs[0] as u16) != 0) as u8;
    let n1 = nzc[1];
    n_or |= n1;
    mask |= (((n1 as u8 as u16 | rs[16] as u16) != 0) as u8) << 1;
    let n4 = nzc[4];
    n_or |= n4;
    mask |= (((n4 as u8 as u16 | rs[32] as u16) != 0) as u8) << 2;
    let n5 = nzc[5];
    n_or |= n5;
    mask |= (((n5 as u8 as u16 | rs[48] as u16) != 0) as u8) << 3;
    if mask == 0 {
        return;
    }
    if pred.stride() < 8 {
        idct_four_res_add_pred_narrow(pred, rs, nzc);
        return;
    }
    let all_nzc_zero = n_or == 0;
    if let Some(token) = Avx2Token::try_fast_enabled() {
        if all_nzc_zero {
            idct_four_dc_only_avx2_call(pred, rs, mask, token);
        } else {
            idct_four_active_avx2_call(pred, rs, mask, token);
        }
    } else {
        idct_four_res_add_pred_fallback(pred, rs, mask, all_nzc_zero);
    }
}

/// 8x8 inverse integer DCT of `rs`, added to `pred` and saturated to `[0, 255]` in place.
#[inline(always)]
pub fn idct_res_add_pred8x8(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 64]) {
    if let Some(token) = Avx2Token::try_fast_enabled() {
        idct_res_add_pred8x8_avx2_call(pred, rs, token);
    } else {
        idct_res_add_pred8x8_fallback(pred, rs);
    }
}

/// Two horizontally adjacent 8x8 inverse integer DCTs (`rs[..64]` at `pred`, `rs[64..]` at
/// `pred + 8`), added to `pred` and saturated to `[0, 255]` in place.
#[inline(always)]
pub fn idct_two_res_add_pred8x8(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 128]) {
    if pred.stride() >= 16 {
        if let Some(token) = Avx2Token::try_fast_enabled() {
            idct_two_res_add_pred8x8_avx2_call(pred, rs, token);
            return;
        }
    }
    idct_two_res_add_pred8x8_fallback(pred, rs);
}

/// 4x4 IDCT with separate source prediction cursor.
///
/// C++: `WelsIDctT4Rec_sse2`, `codec/common/x86/dct.asm`.
#[inline(always)]
pub fn idct_t4_rec(rec: &mut PlaneCursorMut<'_>, pred: &PlaneCursor<'_>, dct: &[i16; 16]) {
    idct_t4_rec_sse2(rec, pred, dct, sse2_token());
}

/// IDCT over four 4x4 blocks forming an 8x8 quadrant.
///
/// C++: `WelsIDctFourT4Rec_sse2`, `codec/common/x86/dct.asm`.
#[inline(always)]
pub fn idct_four_t4_rec(rec: &mut PlaneCursorMut<'_>, pred: &PlaneCursor<'_>, dct: &[i16; 64]) {
    idct_four_t4_rec_sse2(rec, pred, dct, sse2_token());
}

/// 4x4 inverse integer DCT added in place over four 4x4 blocks forming an 8x8 quadrant.
#[inline(always)]
pub fn idct_four_t4_rec_in_place(rec: &mut PlaneCursorMut<'_>, dct: &[i16; 64]) {
    idct_four_t4_rec_in_place_sse2(rec, dct, sse2_token());
}

/// [`idct_four_t4_rec_in_place`] over all four 8x8 quadrants of a 16x16 macroblock.
#[inline(always)]
pub fn idct_t4_rec_on_mb_in_place(rec: &mut PlaneCursorMut<'_>, dct: &[i16; 256]) {
    const QUADS: [(isize, isize); 4] = [(0, 0), (8, 0), (0, 8), (8, 8)];
    for (k, &(dx, dy)) in QUADS.iter().enumerate() {
        let sub: &[i16; 64] = (&dct[k << 6..][..64]).try_into().unwrap();
        idct_four_t4_rec_in_place(&mut rec.reborrow(dx, dy), sub);
    }
}

/// 16x16 macroblock DC luma reconstruction using SSE2.
///
/// C++: `WelsIDctRecI16x16Dc_sse2`, `codec/common/x86/dct.asm`.
#[inline]
pub fn idct_rec_i16x16_dc(rec: &mut PlaneCursorMut<'_>, pred: &PlaneCursor<'_>, dc: &[i16; 16]) {
    idct_rec_i16x16_dc_sse2_impl(rec, pred, dc, sse2_token());
}

// ============================================================================
// Unit Tests & Parity
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::encode_mb_aux::{dct_4x4 as dct_4x4_c, dct_four_4x4 as dct_four_4x4_c};
    // The `_c` scalar kernels, not the same-named dispatchers: a dispatcher routes to
    // the kernel under test, which would make every assertion below a tautology.
    use crate::decoder::decode_mb_aux::idct_res_add_pred_c;
    use crate::encoder::decode_mb_aux::{
        idct_rec_i16x16_dc_c, idct_t4_rec_c, idct_t4_rec_in_place_c,
    };
    use crate::safe::plane::PaddedPlane;

    fn lcg(seed: &mut u64) -> u8 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 32) & 0xFF) as u8
    }

    /// Coefficients over the full `i16` range, which is what the decoder hands the
    /// IDCT after dequantisation. A narrower cap keeps the vertical pass inside the
    /// range where 16- and 32-bit lanes agree, and would pass on a wrong kernel.
    fn lcg_i16(seed: &mut u64) -> i16 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 32) as u16 as i16
    }

    #[test]
    fn test_dct_4x4_parity() {
        let mut seed = 12345u64;
        let (w, h, pad, stride) = (16usize, 16usize, 16usize, 64usize);
        let mut p1 = PaddedPlane::new(w, h, pad, stride);
        let mut p2 = PaddedPlane::new(w, h, pad, stride);

        for _ in 0..100 {
            for y in 0..4isize {
                for x in 0..4isize {
                    p1.set(x, y, lcg(&mut seed));
                    p2.set(x, y, lcg(&mut seed));
                }
            }

            let mut dct_c = [0i16; 16];
            let mut dct_simd = [0i16; 16];

            dct_4x4_c(&mut dct_c, &p1.cursor(0, 0), &p2.cursor(0, 0));
            dct_4x4(&mut dct_simd, &p1.cursor(0, 0), &p2.cursor(0, 0));

            assert_eq!(dct_simd, dct_c);
        }
    }

    #[test]
    fn test_dct_four_4x4_parity() {
        let mut seed = 54321u64;
        let (w, h, pad, stride) = (16usize, 16usize, 16usize, 64usize);
        let mut p1 = PaddedPlane::new(w, h, pad, stride);
        let mut p2 = PaddedPlane::new(w, h, pad, stride);

        for _ in 0..50 {
            for y in 0..8isize {
                for x in 0..8isize {
                    p1.set(x, y, lcg(&mut seed));
                    p2.set(x, y, lcg(&mut seed));
                }
            }

            let mut dct_c = [0i16; 64];
            let mut dct_simd = [0i16; 64];

            dct_four_4x4_c(&mut dct_c, &p1.cursor(0, 0), &p2.cursor(0, 0));
            dct_four_4x4(&mut dct_simd, &p1.cursor(0, 0), &p2.cursor(0, 0));

            assert_eq!(dct_simd, dct_c);
        }
    }

    #[test]
    fn test_idct_res_add_pred_parity() {
        let mut seed = 98765u64;
        let (w, h, pad, stride) = (16usize, 16usize, 16usize, 64usize);
        let mut p_c = PaddedPlane::new(w, h, pad, stride);
        let mut p_simd = PaddedPlane::new(w, h, pad, stride);

        for _ in 0..100 {
            for y in 0..4isize {
                for x in 0..4isize {
                    let v = lcg(&mut seed);
                    p_c.set(x, y, v);
                    p_simd.set(x, y, v);
                }
            }

            let mut rs = [0i16; 16];
            for v in rs.iter_mut() {
                *v = lcg_i16(&mut seed);
            }

            idct_res_add_pred_c(&mut p_c.cursor_mut(0, 0), &rs);
            idct_res_add_pred(&mut p_simd.cursor_mut(0, 0), &rs);

            for y in 0..4isize {
                for x in 0..4isize {
                    assert_eq!(p_simd.at(x, y), p_c.at(x, y), "mismatch at ({x}, {y})");
                }
            }
        }
    }

    /// `rs[0] = rs[8] = 20000` with a zero prediction puts `t1 = s0 + s8 = 40000` into
    /// the vertical butterfly. In `i32` that is `(32 + 40000) >> 6 = 625`, clipped to
    /// 255; in 16-bit lanes it wraps to `-25536`, `>> 6 = -399`, which `packus`
    /// saturates to 0.
    #[test]
    fn idct_vertical_pass_does_not_wrap_at_16_bits() {
        let (w, h, pad, stride) = (16usize, 16usize, 16usize, 64usize);
        let mut p_c = PaddedPlane::new(w, h, pad, stride);
        let mut p_simd = PaddedPlane::new(w, h, pad, stride);
        for y in 0..4isize {
            for x in 0..4isize {
                p_c.set(x, y, 0);
                p_simd.set(x, y, 0);
            }
        }

        let mut rs = [0i16; 16];
        rs[0] = 20000;
        rs[8] = 20000;

        idct_res_add_pred_c(&mut p_c.cursor_mut(0, 0), &rs);
        idct_res_add_pred(&mut p_simd.cursor_mut(0, 0), &rs);

        assert_eq!(p_c.at(0, 0), 255, "the scalar reference itself moved");
        for y in 0..4isize {
            for x in 0..4isize {
                assert_eq!(p_simd.at(x, y), p_c.at(x, y), "mismatch at ({x}, {y})");
            }
        }
    }

    #[test]
    fn test_idct_t4_rec_parity() {
        let mut seed = 112233u64;
        let (w, h, pad, stride) = (16usize, 16usize, 16usize, 64usize);
        let pred = PaddedPlane::new(w, h, pad, stride);
        let mut rec_c = PaddedPlane::new(w, h, pad, stride);
        let mut rec_simd = PaddedPlane::new(w, h, pad, stride);

        for _ in 0..100 {
            let mut rs = [0i16; 16];
            for v in rs.iter_mut() {
                *v = lcg_i16(&mut seed);
            }

            idct_t4_rec_c(&mut rec_c.cursor_mut(0, 0), &pred.cursor(0, 0), &rs);
            idct_t4_rec(&mut rec_simd.cursor_mut(0, 0), &pred.cursor(0, 0), &rs);

            for y in 0..4isize {
                for x in 0..4isize {
                    assert_eq!(rec_simd.at(x, y), rec_c.at(x, y), "mismatch at ({x}, {y})");
                }
            }
        }
    }

    #[test]
    fn test_idct_rec_i16x16_dc_parity() {
        let mut seed = 445566u64;
        let (w, h, pad, stride) = (32usize, 32usize, 16usize, 64usize);
        let mut pred = PaddedPlane::new(w, h, pad, stride);
        let mut rec_c = PaddedPlane::new(w, h, pad, stride);
        let mut rec_simd = PaddedPlane::new(w, h, pad, stride);

        for y in 0..16isize {
            for x in 0..16isize {
                pred.set(x, y, lcg(&mut seed));
            }
        }

        for _ in 0..20 {
            let mut dc = [0i16; 16];
            for v in dc.iter_mut() {
                *v = lcg_i16(&mut seed);
            }

            idct_rec_i16x16_dc_c(&mut rec_c.cursor_mut(0, 0), &pred.cursor(0, 0), &dc);
            idct_rec_i16x16_dc(&mut rec_simd.cursor_mut(0, 0), &pred.cursor(0, 0), &dc);

            for y in 0..16isize {
                for x in 0..16isize {
                    assert_eq!(
                        rec_simd.at(x, y),
                        rec_c.at(x, y),
                        "dc mismatch at ({x}, {y})"
                    );
                }
            }
        }
    }

    // ========================================================================
    // The reconstruction-seam entry points.
    //
    // Each runs an `_sse2` kernel against `idct_t4_rec_c` / `idct_t4_rec_in_place_c` /
    // `idct_rec_i16x16_dc_c`, which cannot route back here.
    //
    // The multi-block forms are referenced against the scalar applied per block at the
    // sub-offsets, not against this file's own four-block loop, so a transposed
    // `(dx, dy)` in the `off`/`advance` arithmetic fails rather than being a shared
    // assumption. Whole allocations are compared, never just the block.
    // ========================================================================

    /// Two planes of identical geometry filled with the same noise, padding included,
    /// so an out-of-block write shows up as an allocation difference.
    fn twin_planes(seed: &mut u64) -> (PaddedPlane, PaddedPlane) {
        let (w, h, pad, stride) = (32usize, 32usize, 16usize, 64usize);
        let mut a = PaddedPlane::new(w, h, pad, stride);
        let mut b = PaddedPlane::new(w, h, pad, stride);
        for y in -(pad as isize)..(h + pad) as isize {
            for x in -(pad as isize)..(w + pad) as isize {
                let v = lcg(seed);
                a.set(x, y, v);
                b.set(x, y, v);
            }
        }
        (a, b)
    }

    /// A flat prediction arena at `stride` — the shape `sMemPredMb` has.
    fn noisy_pred(seed: &mut u64, stride: usize, rows: usize) -> Vec<u8> {
        (0..stride * rows).map(|_| lcg(seed)).collect()
    }

    /// The same bytes as a plane, for the `PlaneCursorMut` scalar reference.
    fn pred_as_plane(pred: &[u8], stride: usize, rows: usize) -> PaddedPlane {
        let mut pp = PaddedPlane::new(stride, rows, 0, stride);
        for y in 0..rows as isize {
            for x in 0..stride as isize {
                pp.set(x, y, pred[y as usize * stride + x as usize]);
            }
        }
        pp
    }

    fn coeffs<const N: usize>(seed: &mut u64) -> [i16; N] {
        core::array::from_fn(|_| lcg_i16(seed))
    }

    const SUBS: [(isize, isize); 4] = [(0, 0), (4, 0), (0, 4), (4, 4)];
    const QUADS: [(isize, isize); 4] = [(0, 0), (8, 0), (0, 8), (8, 8)];

    #[test]
    fn idct_four_t4_rec_matches_four_scalar_blocks() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let (mut pa, mut pb) = twin_planes(&mut seed);
        let dct: [i16; 64] = coeffs(&mut seed);
        let pred = noisy_pred(&mut seed, 16, 8);
        let pp = pred_as_plane(&pred, 16, 8);

        for (k, &(dx, dy)) in SUBS.iter().enumerate() {
            let sub: &[i16; 16] = (&dct[k << 4..][..16]).try_into().unwrap();
            idct_t4_rec_c(&mut pa.cursor_mut(6 + dx, 9 + dy), &pp.cursor(dx, dy), sub);
        }
        idct_four_t4_rec(&mut pb.cursor_mut(6, 9), &pp.cursor(0, 0), &dct);

        assert_eq!(pa.as_slice(), pb.as_slice());
    }

    #[test]
    fn idct_four_t4_rec_in_place_matches_four_scalar_blocks() {
        let mut seed = 0x8A5C_D789_635D_2DFFu64;
        let (mut pa, mut pb) = twin_planes(&mut seed);
        let dct: [i16; 64] = coeffs(&mut seed);

        for (k, &(dx, dy)) in SUBS.iter().enumerate() {
            let sub: &[i16; 16] = (&dct[k << 4..][..16]).try_into().unwrap();
            idct_t4_rec_in_place_c(&mut pa.cursor_mut(6 + dx, 9 + dy), sub);
        }
        idct_four_t4_rec_in_place(&mut pb.cursor_mut(6, 9), &dct);

        assert_eq!(pa.as_slice(), pb.as_slice());
    }

    /// The 16x16 form: four quadrants of four blocks, so a quadrant-level `(dx, dy)`
    /// swap and a block-level one are both visible.
    #[test]
    fn idct_t4_rec_on_mb_in_place_matches_sixteen_scalar_blocks() {
        let mut seed = 0x9E37_79B9_0000_0001u64;
        let (mut pa, mut pb) = twin_planes(&mut seed);
        let dct: [i16; 256] = coeffs(&mut seed);

        for (q, &(qx, qy)) in QUADS.iter().enumerate() {
            for (k, &(dx, dy)) in SUBS.iter().enumerate() {
                let off = (q << 6) + (k << 4);
                let sub: &[i16; 16] = (&dct[off..][..16]).try_into().unwrap();
                idct_t4_rec_in_place_c(&mut pa.cursor_mut(4 + qx + dx, 6 + qy + dy), sub);
            }
        }

        idct_t4_rec_on_mb_in_place(&mut pb.cursor_mut(4, 6), &dct);

        assert_eq!(pa.as_slice(), pb.as_slice());
    }

    #[test]
    fn test_idct_four_active_sse2_parity() {
        let mut seed = 0x55ee_2200_1234_5678u64;
        for mask in 1u8..16 {
            for &stride in &[8usize, 13, 64] {
                let mut rs = [0i16; 64];
                for c in &mut rs {
                    *c = lcg_i16(&mut seed);
                }
                let mut nzc = [0i8; 6];
                for (k, &idx) in [0usize, 1, 4, 5].iter().enumerate() {
                    if (mask & (1 << k)) != 0 {
                        nzc[idx] = 1;
                    } else {
                        rs[k << 4] = 0; // keep stale AC in rs[k*16+1..]
                    }
                }
                let mut want = vec![0u8; 64 * 16];
                for b in &mut want {
                    *b = lcg(&mut seed);
                }
                let mut got = want.clone();
                let center = 2 * stride + 3;
                crate::decoder::decode_mb_aux::idct_four_res_add_pred_c(
                    &mut PlaneCursorMut::new(&mut want, center, stride),
                    &rs,
                    &nzc,
                );
                idct_four_active_sse2(
                    &mut PlaneCursorMut::new(&mut got, center, stride),
                    &rs,
                    mask,
                    sse2_token(),
                );
                assert_eq!(want, got, "sse2 fallback mismatch mask={mask:#x} stride={stride}");
            }
        }
    }

    #[test]
    fn test_idct_four_active_avx2_range_guard_parity() {
        let Some(token) = Avx2Token::try_new_enabled() else {
            return;
        };
        let mut seed = 0x1234_5678_9abc_def0u64;
        let check_case = |rs: &[i16; 64], mask: u8, seed: &mut u64| {
            let mut nzc = [0i8; 6];
            for (k, &idx) in [0usize, 1, 4, 5].iter().enumerate() {
                if (mask & (1 << k)) != 0 {
                    nzc[idx] = 1;
                }
            }
            let stride = 32usize;
            let mut want = vec![0u8; stride * 12];
            for b in &mut want {
                *b = lcg(seed);
            }
            let mut got = want.clone();
            let center = stride + 5;
            crate::decoder::decode_mb_aux::idct_four_res_add_pred_c(
                &mut PlaneCursorMut::new(&mut want, center, stride),
                rs,
                &nzc,
            );
            idct_four_active_avx2(
                &mut PlaneCursorMut::new(&mut got, center, stride),
                rs,
                mask,
                token,
            );
            assert_eq!(want, got, "avx2 range-guard mismatch mask={mask:#x}");
        };
        // Exact boundary probes around `[-8191, 8192]` in horizontal-pass outputs (DC-only
        // rows propagate `dc` identically to all 4 columns).
        for &dc in &[-32768i16, -20000, -8193, -8192, -8191, 8191, 8192, 8193, 20000, 32767] {
            for blk in 0..4usize {
                for row in 0..4usize {
                    let mut rs = [0i16; 64];
                    rs[blk * 16 + row * 4] = dc;
                    check_case(&rs, 1 << blk, &mut seed);
                    check_case(&rs, 0x0f, &mut seed);
                }
            }
        }
        // Known 16-bit-wrap case: rs[0] = rs[8] = 20000 and cancelling rs[4] = -20000.
        for blk in 0..4usize {
            let mut rs = [0i16; 64];
            rs[blk * 16] = 20000;
            rs[blk * 16 + 8] = 20000;
            check_case(&rs, 1 << blk, &mut seed);
            rs[blk * 16 + 4] = -20000;
            check_case(&rs, 1 << blk, &mut seed);
        }
        // Worst-case extreme signs inside `[-8191, 8192]`.
        for &pat in &[
            [8192i16, 8192, 8192, 8192],
            [-8191, -8191, -8191, -8191],
            [8192, -8191, 8192, -8191],
            [-8191, 8192, -8191, 8192],
            [8192, 8192, -8191, -8191],
        ] {
            let mut rs = [0i16; 64];
            for r in 0..4 {
                rs[r * 4] = pat[r];
                rs[16 + r * 4] = pat[r];
                rs[32 + r * 4] = pat[r];
                rs[48 + r * 4] = pat[r];
            }
            check_case(&rs, 0x0f, &mut seed);
        }
        // Full-range and in-range random blocks.
        for _ in 0..200 {
            let mut rs = coeffs::<64>(&mut seed);
            let mask = (lcg(&mut seed) % 15) + 1;
            for k in 0..4 {
                if (mask & (1 << k)) == 0 {
                    rs[k << 4] = 0;
                }
            }
            check_case(&rs, mask, &mut seed);
            for c in &mut rs {
                *c >>= 3;
            }
            for k in 0..4 {
                if (mask & (1 << k)) == 0 {
                    rs[k << 4] = 0;
                }
            }
            check_case(&rs, mask, &mut seed);
        }
    }

    #[test]
    fn idct_two_res_add_pred8x8_matches_scalar() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s
        };
        let _ = Avx2Token::try_new();
        for &(stride, ox) in &[(16usize, 0usize), (20, 3), (32, 7), (64, 15)] {
            for case in 0..40 {
                let mut rs = [0i16; 128];
                match case {
                    0 => {}
                    1 => rs.fill(i16::MAX),
                    2 => rs.fill(i16::MIN),
                    3 => {
                        rs[0] = 1024;
                        rs[64] = -1024;
                    }
                    _ => {
                        let shift = if case % 2 == 0 { 48 } else { 54 };
                        for v in &mut rs {
                            *v = (next() as i64 >> shift) as i16;
                        }
                    }
                }
                let mut want = vec![0u8; stride * 8 + ox + 16];
                for b in &mut want {
                    *b = (next() >> 56) as u8;
                }
                let mut got = want.clone();
                crate::decoder::decode_mb_aux::idct_res_add_pred8x8_c(
                    &mut PlaneCursorMut::new(&mut want, ox, stride),
                    rs[..64].first_chunk::<64>().unwrap(),
                );
                crate::decoder::decode_mb_aux::idct_res_add_pred8x8_c(
                    &mut PlaneCursorMut::new(&mut want, ox + 8, stride),
                    rs[64..128].first_chunk::<64>().unwrap(),
                );
                idct_two_res_add_pred8x8(&mut PlaneCursorMut::new(&mut got, ox, stride), &rs);
                assert_eq!(got, want, "mismatch stride={stride} ox={ox} case={case}");
            }
        }
    }
}
