// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

//! x86_64 SSE2 Deblocking Filter Kernels.
//!
//! Accelerated implementations for Luma (Lt4 / Eq4) and Chroma (Lt4 / Eq4, on two
//! planes or on one) boundary filters for both horizontal and vertical edges.

#![deny(unsafe_code)]

use core::arch::x86_64::*;

use super::lanes::{ld8_i16, ld16, st16};
use super::{sse2_token, ssse3_token};
use crate::common::deblocking_common::{
    deblock_chroma_eq4_scalar, deblock_chroma_eq42_scalar, deblock_chroma_lt4_scalar,
    deblock_chroma_lt42_scalar, deblock_luma_eq4_scalar, deblock_luma_lt4_scalar,
};
use crate::encoder::encoder_context::SMVUnitXY;
use crate::safe::plane::{BlockRows, PlaneCursorMut, PlaneSpanMut};
use crate::simd::{
    simd_entry,
    tokens::{Avx2Token, Sse2Token, Ssse3Token},
};

// ============================================================================
// Core SSE2 Vectorized Edge Filters (Pure 8-bit, 16 lanes per pass)
// ============================================================================

/// Returns `true` if every `tc[k] < 0` (all four sign bits set).
#[inline(always)]
fn all_tc_neg_u32(w: u32) -> bool {
    (w & 0x8080_8080) == 0x8080_8080
}

/// Returns `true` if every `tc[k] <= 0` (no lane in `1..=127`).
#[inline(always)]
fn all_tc_non_pos_u32(w: u32) -> bool {
    let pos_bits = ((w & 0x7F7F_7F7F) + 0x7F7F_7F7F) & !w & 0x8080_8080;
    pos_bits == 0
}

#[inline(always)]
fn pack_tc(tc: &[i8; 4]) -> u32 {
    u32::from_ne_bytes(tc.map(|x| x as u8))
}

/// Returns `true` if every `tc[k] < 0` (all four sign bits set).
#[inline(always)]
#[cfg_attr(not(test), allow(dead_code))]
fn all_tc_neg(tc: &[i8; 4]) -> bool {
    all_tc_neg_u32(pack_tc(tc))
}

/// Returns `true` if every `tc[k] <= 0` (no lane in `1..=127`).
#[inline(always)]
#[cfg_attr(not(test), allow(dead_code))]
fn all_tc_non_pos(tc: &[i8; 4]) -> bool {
    all_tc_non_pos_u32(pack_tc(tc))
}

#[target_feature(enable = "sse2")]
#[inline]
fn abs_diff_u8(a: __m128i, b: __m128i) -> __m128i {
    _mm_or_si128(_mm_subs_epu8(a, b), _mm_subs_epu8(b, a))
}

/// Floor average `(a + b) >> 1` for unsigned bytes: `avg(a, b) - ((a ^ b) & 1)`.
#[target_feature(enable = "sse2")]
#[inline]
fn avg_down_u8(a: __m128i, b: __m128i, one: __m128i) -> __m128i {
    _mm_sub_epi8(_mm_avg_epu8(a, b), _mm_and_si128(_mm_xor_si128(a, b), one))
}

/// Rounded 4-input average `(a + b + c + d + 2) >> 2` given precomputed `ab = avg(a, b)`,
/// `cd = avg(c, d)`, `rab = (a ^ b) & 1`, `rcd = (c ^ d) & 1`.
#[target_feature(enable = "sse2")]
#[inline]
fn avg4_from_pairs(ab: __m128i, cd: __m128i, rab: __m128i, rcd: __m128i) -> __m128i {
    _mm_sub_epi8(
        _mm_avg_epu8(ab, cd),
        _mm_and_si128(_mm_xor_si128(ab, cd), _mm_or_si128(rab, rcd)),
    )
}

#[target_feature(enable = "sse2")]
#[inline]
fn select_u8(mask: __m128i, when_true: __m128i, when_false: __m128i) -> __m128i {
    _mm_or_si128(
        _mm_and_si128(mask, when_true),
        _mm_andnot_si128(mask, when_false),
    )
}

#[target_feature(enable = "sse2")]
#[inline]
fn edge_filter_mask_u8(
    p1: __m128i,
    p0: __m128i,
    q0: __m128i,
    q1: __m128i,
    a_thr: __m128i,
    b_thr: __m128i,
    zero: __m128i,
) -> __m128i {
    let abs_p0q0 = abs_diff_u8(p0, q0);
    let abs_p1p0 = abs_diff_u8(p1, p0);
    let abs_q1q0 = abs_diff_u8(q1, q0);
    let fail_a = _mm_subs_epu8(abs_p0q0, a_thr);
    let fail_b = _mm_subs_epu8(_mm_max_epu8(abs_p1p0, abs_q1q0), b_thr);
    _mm_cmpeq_epi8(_mm_or_si128(fail_a, fail_b), zero)
}

/// Applies the exact H.264 bS < 4 `(p0, q0)` update across all 16 lanes in pure 8-bit SSE2.
///
/// Exact identity for all `p1, p0, q0, q1 in [0, 255]` and `tc_i in [0, 255]`:
///   `c = avg(p1, ~q1) = 128 + ((p1 - q1) >> 1)`
///   `d = avg(q0, ~p0) = 128 + ((q0 - p0) >> 1)`
///   `k = (p0 ^ q0) & 1`
///   `f = avg(c >> 1, k) = (c + 2 + 2*k) >> 2`  (in `[0, 64]`)
///   `g = 160 - f`                              (in `[96, 160]`)
///   `t = (4*(q0 - p0) + (p1 - q1) + 4) >> 3 = d - g`
///   `pos = min(sat_sub(d, g), tc_i)`, `neg = min(sat_sub(g, d), tc_i)`
/// Since at least one of `pos`, `neg` is zero, saturated add/sub computes `clip1(p0 + deta)`
/// and `clip1(q0 - deta)` directly, and inactive lanes have `tc_i == 0` so no blend is needed.
#[target_feature(enable = "sse2")]
#[inline]
fn apply_p0q0_lt4_u8(
    p1: __m128i,
    p0: &mut __m128i,
    q0: &mut __m128i,
    q1: __m128i,
    tc_i: __m128i,
    one: __m128i,
    all_ones: __m128i,
) {
    let p0v = *p0;
    let q0v = *q0;
    let c = _mm_avg_epu8(p1, _mm_xor_si128(q1, all_ones));
    let d = _mm_avg_epu8(q0v, _mm_xor_si128(p0v, all_ones));
    let k = _mm_and_si128(_mm_xor_si128(p0v, q0v), one);
    let c_half = _mm_and_si128(_mm_srli_epi16(c, 1), _mm_set1_epi8(0x7F));
    let f = _mm_avg_epu8(c_half, k);
    let g = _mm_sub_epi8(_mm_set1_epi8(160u8 as i8), f);
    let pos = _mm_min_epu8(_mm_subs_epu8(d, g), tc_i);
    let neg = _mm_min_epu8(_mm_subs_epu8(g, d), tc_i);
    *p0 = _mm_subs_epu8(_mm_adds_epu8(p0v, pos), neg);
    *q0 = _mm_adds_epu8(_mm_subs_epu8(q0v, pos), neg);
}

macro_rules! is_all_zero_u8 {
    (sse2, $v:expr) => {
        _mm_movemask_epi8($v) == 0
    };
    (avx2, $v:expr) => {
        _mm_testz_si128($v, $v) != 0
    };
    (never, $_v:expr) => {
        false
    };
}

/// Applies the exact H.264 bS < 4 luma filter across 16 lanes in pure 8-bit SSE2.
/// Expanded inline so `p2`/`q2` loads stay deferred until `active_bits != 0`.
macro_rules! deblock_luma_lt4_vec {
    ($zmode:ident, $p2:expr, $p1:ident, $p0:ident, $q0:ident, $q1:ident, $q2:expr, $alpha:expr, $beta:expr, $tc_w:expr) => {{
        let (alpha, beta, tc_w) = ($alpha, $beta, $tc_w);
        let zero = _mm_setzero_si128();
        let tc_bytes = _mm_cvtsi32_si128(tc_w as i32);
        let tc_x2 = _mm_unpacklo_epi8(tc_bytes, tc_bytes);
        let tc_x4 = _mm_unpacklo_epi16(tc_x2, tc_x2);
        let tc_sign = _mm_cmpgt_epi8(zero, tc_x4);
        let a_thr = _mm_set1_epi8((alpha.min(256) - 1) as i8);
        let b_thr = _mm_set1_epi8((beta.min(256) - 1) as i8);
        let pass = edge_filter_mask_u8($p1, $p0, $q0, $q1, a_thr, b_thr, zero);
        let active = _mm_andnot_si128(tc_sign, pass);
        if is_all_zero_u8!($zmode, active) {
            false
        } else {
            let (p2, q2) = ($p2, $q2);
            let one = _mm_set1_epi8(1);
            let all_ones = _mm_cmpeq_epi32(zero, zero);
            let cond_p2 = _mm_and_si128(
                active,
                _mm_cmpeq_epi8(_mm_subs_epu8(abs_diff_u8(p2, $p0), b_thr), zero),
            );
            let cond_q2 = _mm_and_si128(
                active,
                _mm_cmpeq_epi8(_mm_subs_epu8(abs_diff_u8(q2, $q0), b_thr), zero),
            );
            let tc0_act = _mm_and_si128(tc_x4, active);
            let tc_i = _mm_sub_epi8(_mm_sub_epi8(tc0_act, cond_p2), cond_q2);

            let p1_orig = $p1;
            let q1_orig = $q1;
            let avg_p0q0 = _mm_avg_epu8($p0, $q0);

            // p1' = clip3(floor((p2 + avg_p0q0) / 2), p1 - tc_p1, p1 + tc_p1)
            let tc_p1 = _mm_and_si128(tc0_act, cond_p2);
            let p1_tgt = avg_down_u8(p2, avg_p0q0, one);
            let p1_new = _mm_min_epu8(
                _mm_max_epu8(p1_tgt, _mm_subs_epu8(p1_orig, tc_p1)),
                _mm_adds_epu8(p1_orig, tc_p1),
            );

            let tc_q1 = _mm_and_si128(tc0_act, cond_q2);
            let q1_tgt = avg_down_u8(q2, avg_p0q0, one);
            let q1_new = _mm_min_epu8(
                _mm_max_epu8(q1_tgt, _mm_subs_epu8(q1_orig, tc_q1)),
                _mm_adds_epu8(q1_orig, tc_q1),
            );

            apply_p0q0_lt4_u8(p1_orig, &mut $p0, &mut $q0, q1_orig, tc_i, one, all_ones);
            $p1 = p1_new;
            $q1 = q1_new;
            true
        }
    }};
}

/// Applies the exact H.264 bS == 4 luma filter across 16 lanes in pure 8-bit SSE2.
/// Expanded inline so `p3`/`q3` loads stay deferred until `pass != 0`.
macro_rules! deblock_luma_eq4_vec {
    ($zmode:ident, $p3:expr, $p2:ident, $p1:ident, $p0:ident, $q0:ident, $q1:ident, $q2:ident, $q3:expr, $alpha:expr, $beta:expr) => {{
        let (alpha, beta) = ($alpha, $beta);
        let zero = _mm_setzero_si128();
        let a_thr = _mm_set1_epi8((alpha.min(256) - 1) as i8);
        let b_thr = _mm_set1_epi8((beta.min(256) - 1) as i8);
        let abs_p0q0 = abs_diff_u8($p0, $q0);
        let fail_a = _mm_subs_epu8(abs_p0q0, a_thr);
        let fail_b = _mm_subs_epu8(
            _mm_max_epu8(abs_diff_u8($p1, $p0), abs_diff_u8($q1, $q0)),
            b_thr,
        );
        let pass = _mm_cmpeq_epi8(_mm_or_si128(fail_a, fail_b), zero);
        if is_all_zero_u8!($zmode, pass) {
            false
        } else {
            let (p3, q3) = ($p3, $q3);
            let one = _mm_set1_epi8(1);
            let small_thr = _mm_set1_epi8((((alpha >> 2) + 2).min(256) - 1) as i8);
            let cond_small = _mm_and_si128(
                pass,
                _mm_cmpeq_epi8(_mm_subs_epu8(abs_p0q0, small_thr), zero),
            );
            let cond_p2 = _mm_and_si128(
                cond_small,
                _mm_cmpeq_epi8(_mm_subs_epu8(abs_diff_u8($p2, $p0), b_thr), zero),
            );
            let cond_q2 = _mm_and_si128(
                cond_small,
                _mm_cmpeq_epi8(_mm_subs_epu8(abs_diff_u8($q2, $q0), b_thr), zero),
            );

            let (p2v, p1v, p0v, q0v, q1v, q2v) = ($p2, $p1, $p0, $q0, $q1, $q2);
            let apq = _mm_avg_epu8(p0v, q0v);
            let rpq = _mm_and_si128(_mm_xor_si128(p0v, q0v), one);
            let v_pq = _mm_sub_epi8(apq, rpq);

            // P side
            let ap21 = _mm_avg_epu8(p2v, p1v);
            let rp21 = _mm_and_si128(_mm_xor_si128(p2v, p1v), one);
            let p1_strong = avg4_from_pairs(ap21, apq, rp21, rpq);
            let mp = avg_down_u8(p2v, q1v, one);
            let amp = _mm_avg_epu8(mp, p1v);
            let rmp = _mm_and_si128(_mm_xor_si128(mp, p1v), one);
            let p0_strong = avg4_from_pairs(amp, apq, rmp, rpq);
            let p0_def = _mm_avg_epu8(p1v, avg_down_u8(p0v, q1v, one));
            let up = _mm_add_epi8(_mm_sub_epi8(ap21, rp21), _mm_and_si128(rp21, rpq));
            let p2_strong = avg4_from_pairs(
                _mm_avg_epu8(p3, p2v),
                _mm_avg_epu8(up, v_pq),
                _mm_and_si128(_mm_xor_si128(p3, p2v), one),
                _mm_and_si128(_mm_xor_si128(up, v_pq), one),
            );
            $p0 = select_u8(pass, select_u8(cond_p2, p0_strong, p0_def), p0v);
            $p1 = select_u8(cond_p2, p1_strong, p1v);
            $p2 = select_u8(cond_p2, p2_strong, p2v);

            // Q side
            let aq12 = _mm_avg_epu8(q1v, q2v);
            let rq12 = _mm_and_si128(_mm_xor_si128(q1v, q2v), one);
            let q1_strong = avg4_from_pairs(aq12, apq, rq12, rpq);
            let mq = avg_down_u8(q2v, p1v, one);
            let amq = _mm_avg_epu8(mq, q1v);
            let rmq = _mm_and_si128(_mm_xor_si128(mq, q1v), one);
            let q0_strong = avg4_from_pairs(amq, apq, rmq, rpq);
            let q0_def = _mm_avg_epu8(q1v, avg_down_u8(q0v, p1v, one));
            let uq = _mm_add_epi8(_mm_sub_epi8(aq12, rq12), _mm_and_si128(rq12, rpq));
            let q2_strong = avg4_from_pairs(
                _mm_avg_epu8(q3, q2v),
                _mm_avg_epu8(uq, v_pq),
                _mm_and_si128(_mm_xor_si128(q3, q2v), one),
                _mm_and_si128(_mm_xor_si128(uq, v_pq), one),
            );
            $q0 = select_u8(pass, select_u8(cond_q2, q0_strong, q0_def), q0v);
            $q1 = select_u8(cond_q2, q1_strong, q1v);
            $q2 = select_u8(cond_q2, q2_strong, q2v);
            true
        }
    }};
}

#[target_feature(enable = "sse2")]
#[inline]
fn deblock_chroma_lt4_vec<const TWO_PLANES: bool>(
    p1: __m128i,
    p0: &mut __m128i,
    q0: &mut __m128i,
    q1: __m128i,
    alpha: i32,
    beta: i32,
    tc_w: u32,
) {
    let zero = _mm_setzero_si128();
    let tc_bytes = _mm_cvtsi32_si128(tc_w as i32);
    let tc_x2 = _mm_unpacklo_epi8(tc_bytes, tc_bytes);
    let tc_x2_full = if TWO_PLANES {
        _mm_unpacklo_epi64(tc_x2, tc_x2)
    } else {
        tc_x2
    };
    let tc_gt_0 = _mm_cmpgt_epi8(tc_x2_full, zero);
    let a_thr = _mm_set1_epi8((alpha.min(256) - 1) as i8);
    let b_thr = _mm_set1_epi8((beta.min(256) - 1) as i8);
    let pass = edge_filter_mask_u8(p1, *p0, *q0, q1, a_thr, b_thr, zero);
    let active = _mm_and_si128(pass, tc_gt_0);
    let tc_i = _mm_and_si128(tc_x2_full, active);
    let one = _mm_set1_epi8(1);
    let all_ones = _mm_cmpeq_epi32(zero, zero);
    apply_p0q0_lt4_u8(p1, p0, q0, q1, tc_i, one, all_ones);
}


/// Applies the exact H.264 bS < 4 luma filter across 16 lanes, decoding
/// `ab_tbl = [tc0[0..4], alpha - 1, beta - 1, 0, 0]` and looking up per-4-line `tc0`
/// via `vpshufb`.
macro_rules! deblock_luma_lt4_vec_bs {
    ($zmode:ident, $p2:expr, $p1:ident, $p0:ident, $q0:ident, $q1:ident, $q2:expr, $ab_tbl:expr, $bs_w:expr) => {{
        let zero = _mm_setzero_si128();
        let tbl_ab = _mm_cvtsi64_si128(($ab_tbl) as i64);
        let bs_bytes = _mm_cvtsi32_si128((($bs_w) & 0x0303_0303) as i32);
        let bs_x2 = _mm_unpacklo_epi8(bs_bytes, bs_bytes);
        let bs_x4 = _mm_unpacklo_epi16(bs_x2, bs_x2);
        let tc_x4 = _mm_shuffle_epi8(tbl_ab, bs_x4);
        let tc_sign = _mm_cmpgt_epi8(zero, tc_x4);
        let a_thr = _mm_shuffle_epi8(tbl_ab, _mm_set1_epi8(4));
        let b_thr = _mm_shuffle_epi8(tbl_ab, _mm_set1_epi8(5));
        let pass = edge_filter_mask_u8($p1, $p0, $q0, $q1, a_thr, b_thr, zero);
        let active = _mm_andnot_si128(tc_sign, pass);
        if is_all_zero_u8!($zmode, active) {
            false
        } else {
            let (p2, q2) = ($p2, $q2);
            let one = _mm_set1_epi8(1);
            let all_ones = _mm_cmpeq_epi32(zero, zero);
            let cond_p2 = _mm_and_si128(
                active,
                _mm_cmpeq_epi8(_mm_subs_epu8(abs_diff_u8(p2, $p0), b_thr), zero),
            );
            let cond_q2 = _mm_and_si128(
                active,
                _mm_cmpeq_epi8(_mm_subs_epu8(abs_diff_u8(q2, $q0), b_thr), zero),
            );
            let tc0_act = _mm_and_si128(tc_x4, active);
            let tc_i = _mm_sub_epi8(_mm_sub_epi8(tc0_act, cond_p2), cond_q2);

            let p1_orig = $p1;
            let q1_orig = $q1;
            let avg_p0q0 = _mm_avg_epu8($p0, $q0);

            let tc_p1 = _mm_and_si128(tc0_act, cond_p2);
            let p1_tgt = avg_down_u8(p2, avg_p0q0, one);
            let p1_new = _mm_min_epu8(
                _mm_max_epu8(p1_tgt, _mm_subs_epu8(p1_orig, tc_p1)),
                _mm_adds_epu8(p1_orig, tc_p1),
            );

            let tc_q1 = _mm_and_si128(tc0_act, cond_q2);
            let q1_tgt = avg_down_u8(q2, avg_p0q0, one);
            let q1_new = _mm_min_epu8(
                _mm_max_epu8(q1_tgt, _mm_subs_epu8(q1_orig, tc_q1)),
                _mm_adds_epu8(q1_orig, tc_q1),
            );

            apply_p0q0_lt4_u8(p1_orig, &mut $p0, &mut $q0, q1_orig, tc_i, one, all_ones);
            $p1 = p1_new;
            $q1 = q1_new;
            true
        }
    }};
}

#[target_feature(enable = "ssse3")]
#[inline]
fn deblock_chroma_lt4_vec_bs(
    p1: __m128i,
    p0: &mut __m128i,
    q0: &mut __m128i,
    q1: __m128i,
    ab_tbl: u64,
    bs_w: u32,
) {
    let zero = _mm_setzero_si128();
    let tbl_ab = _mm_cvtsi64_si128(ab_tbl as i64);
    let bs_bytes = _mm_cvtsi32_si128((bs_w & 0x0303_0303) as i32);
    let bs_x2 = _mm_unpacklo_epi8(bs_bytes, bs_bytes);
    let bs_full = _mm_unpacklo_epi64(bs_x2, bs_x2);
    let tc_x2_full = _mm_shuffle_epi8(tbl_ab, bs_full);
    let tc_gt_0 = _mm_cmpgt_epi8(tc_x2_full, zero);
    let a_thr = _mm_shuffle_epi8(tbl_ab, _mm_set1_epi8(4));
    let b_thr = _mm_shuffle_epi8(tbl_ab, _mm_set1_epi8(5));
    let pass = edge_filter_mask_u8(p1, *p0, *q0, q1, a_thr, b_thr, zero);
    let active = _mm_and_si128(pass, tc_gt_0);
    let tc_i = _mm_and_si128(tc_x2_full, active);
    let one = _mm_set1_epi8(1);
    let all_ones = _mm_cmpeq_epi32(zero, zero);
    apply_p0q0_lt4_u8(p1, p0, q0, q1, tc_i, one, all_ones);
}

#[inline(always)]
fn pack_ab_tc(alpha: i32, beta: i32, tc_w: u32) -> u64 {
    let am1 = (alpha.min(256) - 1) as u8 as u64;
    let bm1 = (beta.min(256) - 1) as u8 as u64;
    (tc_w as u64) | (am1 << 32) | (bm1 << 40)
}

#[inline(always)]
fn unpack_ab_bs(ab_tbl: u64, bs_w: u32) -> (i32, i32, u32) {
    let b = ab_tbl.to_ne_bytes();
    let s = bs_w.to_ne_bytes();
    let tc = u32::from_ne_bytes([
        b[(s[0] & 3) as usize],
        b[(s[1] & 3) as usize],
        b[(s[2] & 3) as usize],
        b[(s[3] & 3) as usize],
    ]);
    (b[4] as i32 + 1, b[5] as i32 + 1, tc)
}

#[target_feature(enable = "sse2")]
#[inline]
fn deblock_chroma_eq4_vec(
    p1: __m128i,
    p0: &mut __m128i,
    q0: &mut __m128i,
    q1: __m128i,
    alpha: i32,
    beta: i32,
) {
    let zero = _mm_setzero_si128();
    let a_thr = _mm_set1_epi8((alpha.min(256) - 1) as i8);
    let b_thr = _mm_set1_epi8((beta.min(256) - 1) as i8);
    let pass = edge_filter_mask_u8(p1, *p0, *q0, q1, a_thr, b_thr, zero);
    let one = _mm_set1_epi8(1);
    let p0_cand = _mm_avg_epu8(p1, avg_down_u8(*p0, q1, one));
    let q0_cand = _mm_avg_epu8(q1, avg_down_u8(*q0, p1, one));
    *p0 = select_u8(pass, p0_cand, *p0);
    *q0 = select_u8(pass, q0_cand, *q0);
}

// ============================================================================
// SIMD Matrix Transpositions
// ============================================================================

macro_rules! transpose_16x8_u8 {
    ($r0:expr, $r1:expr, $r2:expr, $r3:expr, $r4:expr, $r5:expr, $r6:expr, $r7:expr) => {{
        let (r0, r1, r2, r3, r4, r5, r6, r7) = ($r0, $r1, $r2, $r3, $r4, $r5, $r6, $r7);
        let t0 = _mm_unpacklo_epi8(r0, r1);
        let t1 = _mm_unpacklo_epi8(r2, r3);
        let t2 = _mm_unpacklo_epi8(r4, r5);
        let t3 = _mm_unpacklo_epi8(r6, r7);

        let u0 = _mm_unpackhi_epi8(r0, r1);
        let u1 = _mm_unpackhi_epi8(r2, r3);
        let u2 = _mm_unpackhi_epi8(r4, r5);
        let u3 = _mm_unpackhi_epi8(r6, r7);

        let w0 = _mm_unpacklo_epi16(t0, t1);
        let w1 = _mm_unpackhi_epi16(t0, t1);
        let w2 = _mm_unpacklo_epi16(t2, t3);
        let w3 = _mm_unpackhi_epi16(t2, t3);

        let v0 = _mm_unpacklo_epi16(u0, u1);
        let v1 = _mm_unpackhi_epi16(u0, u1);
        let v2 = _mm_unpacklo_epi16(u2, u3);
        let v3 = _mm_unpackhi_epi16(u2, u3);

        let d0 = _mm_unpacklo_epi32(w0, w2);
        let d1 = _mm_unpackhi_epi32(w0, w2);
        let d2 = _mm_unpacklo_epi32(w1, w3);
        let d3 = _mm_unpackhi_epi32(w1, w3);

        let e0 = _mm_unpacklo_epi32(v0, v2);
        let e1 = _mm_unpackhi_epi32(v0, v2);
        let e2 = _mm_unpacklo_epi32(v1, v3);
        let e3 = _mm_unpackhi_epi32(v1, v3);

        (
            _mm_unpacklo_epi64(d0, e0),
            _mm_unpackhi_epi64(d0, e0),
            _mm_unpacklo_epi64(d1, e1),
            _mm_unpackhi_epi64(d1, e1),
            _mm_unpacklo_epi64(d2, e2),
            _mm_unpackhi_epi64(d2, e2),
            _mm_unpacklo_epi64(d3, e3),
            _mm_unpackhi_epi64(d3, e3),
        )
    }};
}

/// Transposes 8 lines of 4-sample Cb and Cr taps into 4 16-byte column vectors.
///
/// Input: `r0..r7`, where register `ri` holds Cb row `i` in dword 0 (bytes 0..3)
/// and Cr row `i` in dword 1 (bytes 4..7).
/// Output: `(t0, t1, t2, t3)`, where each register `tj` contains column `j` across all 8 rows
/// of Cb in the lower 8 bytes, and all 8 rows of Cr in the upper 8 bytes.
#[cfg(test)]
#[target_feature(enable = "sse2")]
#[inline]
fn transpose_chroma_4x8_u8(
    r0: __m128i,
    r1: __m128i,
    r2: __m128i,
    r3: __m128i,
    r4: __m128i,
    r5: __m128i,
    r6: __m128i,
    r7: __m128i,
) -> (__m128i, __m128i, __m128i, __m128i) {
    // Stage 1: byte unpack
    let a0 = _mm_unpacklo_epi8(r0, r1);
    let a1 = _mm_unpacklo_epi8(r2, r3);
    let a2 = _mm_unpacklo_epi8(r4, r5);
    let a3 = _mm_unpacklo_epi8(r6, r7);

    // Stage 2: word unpack
    let b0 = _mm_unpacklo_epi16(a0, a1);
    let b1 = _mm_unpackhi_epi16(a0, a1);
    let b2 = _mm_unpacklo_epi16(a2, a3);
    let b3 = _mm_unpackhi_epi16(a2, a3);

    // Stage 3: dword unpack
    let cb01 = _mm_unpacklo_epi32(b0, b2);
    let cb23 = _mm_unpackhi_epi32(b0, b2);
    let cr01 = _mm_unpacklo_epi32(b1, b3);
    let cr23 = _mm_unpackhi_epi32(b1, b3);

    // Stage 4: qword unpack combining Cb and Cr
    let t0 = _mm_unpacklo_epi64(cb01, cr01);
    let t1 = _mm_unpackhi_epi64(cb01, cr01);
    let t2 = _mm_unpacklo_epi64(cb23, cr23);
    let t3 = _mm_unpackhi_epi64(cb23, cr23);

    (t0, t1, t2, t3)
}

// ============================================================================
// Public Dispatch Functions
// ============================================================================

#[target_feature(enable = "sse2")]
#[inline]
fn pack_luma_quad_4x8(r0: [u8; 8], r1: [u8; 8], r2: [u8; 8], r3: [u8; 8]) -> (__m128i, __m128i) {
    let t0 = _mm_unpacklo_epi8(
        _mm_cvtsi64_si128(i64::from_ne_bytes(r0)),
        _mm_cvtsi64_si128(i64::from_ne_bytes(r1)),
    );
    let t1 = _mm_unpacklo_epi8(
        _mm_cvtsi64_si128(i64::from_ne_bytes(r2)),
        _mm_cvtsi64_si128(i64::from_ne_bytes(r3)),
    );
    (_mm_unpacklo_epi16(t0, t1), _mm_unpackhi_epi16(t0, t1))
}

#[target_feature(enable = "sse2")]
#[inline]
fn load_16x8_quads<R: BlockRows>(s: &R) -> [__m128i; 8] {
    let (raw, st_u32) = s.raw_parts();
    let st = st_u32 as usize;
    let q0 = R::slice_prefix(raw, 15 * st + 8);
    let (a0, a1, a2, a3) = R::read_quad::<8>(q0, st);
    let (w0, w1) = pack_luma_quad_4x8(a0, a1, a2, a3);
    let q1 = R::split_suffix(q0, 4 * st);
    let (a4, a5, a6, a7) = R::read_quad::<8>(q1, st);
    let (w2, w3) = pack_luma_quad_4x8(a4, a5, a6, a7);
    let q2 = R::split_suffix(q1, 4 * st);
    let (b0, b1, b2, b3) = R::read_quad::<8>(q2, st);
    let (v0, v1) = pack_luma_quad_4x8(b0, b1, b2, b3);
    let q3 = R::split_suffix(q2, 4 * st);
    let (b4, b5, b6, b7) = R::read_quad::<8>(q3, st);
    let (v2, v3) = pack_luma_quad_4x8(b4, b5, b6, b7);
    [w0, w1, w2, w3, v0, v1, v2, v3]
}


#[target_feature(enable = "sse2")]
#[inline]
fn store_luma_4x4(s: &mut PlaneSpanMut<'_>, y0: usize, v: __m128i) {
    let lo = _mm_cvtsi128_si64(v) as u64;
    let hi = _mm_cvtsi128_si64(_mm_srli_si128::<8>(v)) as u64;
    *s.row_mut::<4>(y0, 2) = (lo as u32).to_ne_bytes();
    *s.row_mut::<4>(y0 + 1, 2) = ((lo >> 32) as u32).to_ne_bytes();
    *s.row_mut::<4>(y0 + 2, 2) = (hi as u32).to_ne_bytes();
    *s.row_mut::<4>(y0 + 3, 2) = ((hi >> 32) as u32).to_ne_bytes();
}

#[inline(always)]
fn store_chroma_2x8(s: &mut PlaneSpanMut<'_>, lo: u64, hi: u64) {
    let mut w0 = s.window_mut::<4>(0, 4);
    *w0.row_mut::<2>(0, 1) = (lo as u16).to_ne_bytes();
    *w0.row_mut::<2>(1, 1) = ((lo >> 16) as u16).to_ne_bytes();
    *w0.row_mut::<2>(2, 1) = ((lo >> 32) as u16).to_ne_bytes();
    *w0.row_mut::<2>(3, 1) = ((lo >> 48) as u16).to_ne_bytes();
    let mut w1 = s.window_mut::<4>(4, 4);
    *w1.row_mut::<2>(0, 1) = (hi as u16).to_ne_bytes();
    *w1.row_mut::<2>(1, 1) = ((hi >> 16) as u16).to_ne_bytes();
    *w1.row_mut::<2>(2, 1) = ((hi >> 32) as u16).to_ne_bytes();
    *w1.row_mut::<2>(3, 1) = ((hi >> 48) as u16).to_ne_bytes();
}



#[target_feature(enable = "sse2")]
#[inline]
fn load_chroma_plane_4x8<R: BlockRows>(s: &R) -> (__m128i, __m128i) {
    let (raw, st_u32) = s.raw_parts();
    let st = st_u32 as usize;
    let q0 = R::slice_prefix(raw, 7 * st + 4);
    let (r0, r1, r2, r3) = R::read_quad::<4>(q0, st);
    let a0 = _mm_unpacklo_epi8(
        _mm_cvtsi32_si128(i32::from_ne_bytes(r0)),
        _mm_cvtsi32_si128(i32::from_ne_bytes(r1)),
    );
    let a1 = _mm_unpacklo_epi8(
        _mm_cvtsi32_si128(i32::from_ne_bytes(r2)),
        _mm_cvtsi32_si128(i32::from_ne_bytes(r3)),
    );
    let lo = _mm_unpacklo_epi16(a0, a1);
    let q1 = R::split_suffix(q0, 4 * st);
    let (r4, r5, r6, r7) = R::read_quad::<4>(q1, st);
    let a2 = _mm_unpacklo_epi8(
        _mm_cvtsi32_si128(i32::from_ne_bytes(r4)),
        _mm_cvtsi32_si128(i32::from_ne_bytes(r5)),
    );
    let a3 = _mm_unpacklo_epi8(
        _mm_cvtsi32_si128(i32::from_ne_bytes(r6)),
        _mm_cvtsi32_si128(i32::from_ne_bytes(r7)),
    );
    let hi = _mm_unpacklo_epi16(a2, a3);
    (_mm_unpacklo_epi32(lo, hi), _mm_unpackhi_epi32(lo, hi))
}

#[target_feature(enable = "sse2")]
#[inline]
fn load_chroma_4x8_transposed<R1: BlockRows, R2: BlockRows>(
    sb: &R1,
    sr: &R2,
) -> (__m128i, __m128i, __m128i, __m128i) {
    let (cb01, cb23) = load_chroma_plane_4x8(sb);
    let (cr01, cr23) = load_chroma_plane_4x8(sr);
    (
        _mm_unpacklo_epi64(cb01, cr01),
        _mm_unpackhi_epi64(cb01, cr01),
        _mm_unpacklo_epi64(cb23, cr23),
        _mm_unpackhi_epi64(cb23, cr23),
    )
}

#[target_feature(enable = "sse2")]
#[inline]
fn load_chroma42_4x8_transposed<R: BlockRows>(s: &R) -> (__m128i, __m128i, __m128i, __m128i) {
    let (c01, c23) = load_chroma_plane_4x8(s);
    let z = _mm_setzero_si128();
    (
        _mm_unpacklo_epi64(c01, z),
        _mm_unpackhi_epi64(c01, z),
        _mm_unpacklo_epi64(c23, z),
        _mm_unpackhi_epi64(c23, z),
    )
}

macro_rules! define_deblock_eq4_set {
    ($feat:tt, $zmode:ident, $tok:ty, $eh:ident, $ev:ident, $ceh:ident, $cev:ident) => {
        simd_entry! {
            #[target_feature(enable = $feat)]
            fn $eh(pix: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32, _token: $tok) {
                let mut s = pix.span_mut::<16, 8>(-4, 0);
                let sr = s.as_ref();
                let mut p2 = ld16(&sr.row::<16>(1, 0));
                let mut p1 = ld16(&sr.row::<16>(2, 0));
                let mut p0 = ld16(&sr.row::<16>(3, 0));
                let mut q0 = ld16(&sr.row::<16>(4, 0));
                let mut q1 = ld16(&sr.row::<16>(5, 0));
                let mut q2 = ld16(&sr.row::<16>(6, 0));
                if deblock_luma_eq4_vec!(
                    $zmode,
                    ld16(&sr.row::<16>(0, 0)),
                    p2,
                    p1,
                    p0,
                    q0,
                    q1,
                    q2,
                    ld16(&sr.row::<16>(7, 0)),
                    alpha,
                    beta
                ) {
                    st16(s.row_mut::<16>(1, 0), p2);
                    st16(s.row_mut::<16>(2, 0), p1);
                    st16(s.row_mut::<16>(3, 0), p0);
                    st16(s.row_mut::<16>(4, 0), q0);
                    st16(s.row_mut::<16>(5, 0), q1);
                    st16(s.row_mut::<16>(6, 0), q2);
                }
            }

            #[target_feature(enable = $feat)]
            fn $ev(pix: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32, _token: $tok) {
                let mut s = pix.span_mut::<8, 16>(0, -4);
                let [w0, w1, w2, w3, v0, v1, v2, v3] = load_16x8_quads(&s.as_ref());
                let d0 = _mm_unpacklo_epi32(w0, w2);
                let e0 = _mm_unpacklo_epi32(v0, v2);
                let d1 = _mm_unpackhi_epi32(w0, w2);
                let e1 = _mm_unpackhi_epi32(v0, v2);
                let d2 = _mm_unpacklo_epi32(w1, w3);
                let e2 = _mm_unpacklo_epi32(v1, v3);
                let d3 = _mm_unpackhi_epi32(w1, w3);
                let e3 = _mm_unpackhi_epi32(v1, v3);
                let c0 = _mm_unpacklo_epi64(d0, e0);
                let mut c1 = _mm_unpackhi_epi64(d0, e0);
                let mut c2 = _mm_unpacklo_epi64(d1, e1);
                let mut c3 = _mm_unpackhi_epi64(d1, e1);
                let mut c4 = _mm_unpacklo_epi64(d2, e2);
                let mut c5 = _mm_unpackhi_epi64(d2, e2);
                let mut c6 = _mm_unpacklo_epi64(d3, e3);
                let c7 = _mm_unpackhi_epi64(d3, e3);

                if deblock_luma_eq4_vec!($zmode, c0, c1, c2, c3, c4, c5, c6, c7, alpha, beta) {
                    let (r0_out, r1_out, r2_out, r3_out, r4_out, r5_out, r6_out, r7_out) =
                        transpose_16x8_u8!(c0, c1, c2, c3, c4, c5, c6, c7);

                    let r_outs = [
                        r0_out, r1_out, r2_out, r3_out, r4_out, r5_out, r6_out, r7_out,
                    ];
                    for (i, &rv) in r_outs.iter().enumerate() {
                        *s.row_mut::<8>(i, 0) = _mm_cvtsi128_si64(rv).to_ne_bytes();
                        *s.row_mut::<8>(i + 8, 0) =
                            _mm_cvtsi128_si64(_mm_srli_si128::<8>(rv)).to_ne_bytes();
                    }
                }
            }

            #[target_feature(enable = $feat)]
            fn $ceh(
                cb: &mut PlaneCursorMut<'_>,
                cr: &mut PlaneCursorMut<'_>,
                alpha: i32,
                beta: i32,
                _token: $tok,
            ) {
                if cb.stride() != cr.stride() {
                    deblock_chroma_eq4_h_unequal_cold(cb, cr, alpha, beta);
                    return;
                }
                let (mut sb, mut sr) = (cb.span_mut::<8, 4>(-2, 0), cr.span_mut::<8, 4>(-2, 0));
                let (b0, b1, b2, b3) = {
                    let r = sb.as_ref();
                    let (q, st) = r.all_1_quad::<8>();
                    crate::safe::plane::PlaneSpan::read_quad::<8>(q, st)
                };
                let (r0, r1, r2, r3) = {
                    let r = sr.as_ref();
                    let (q, st) = r.all_1_quad::<8>();
                    crate::safe::plane::PlaneSpan::read_quad::<8>(q, st)
                };
                let p1 = _mm_set_epi64x(i64::from_ne_bytes(r0), i64::from_ne_bytes(b0));
                let mut p0 = _mm_set_epi64x(i64::from_ne_bytes(r1), i64::from_ne_bytes(b1));
                let mut q0 = _mm_set_epi64x(i64::from_ne_bytes(r2), i64::from_ne_bytes(b2));
                let q1 = _mm_set_epi64x(i64::from_ne_bytes(r3), i64::from_ne_bytes(b3));

                deblock_chroma_eq4_vec(p1, &mut p0, &mut q0, q1, alpha, beta);
                *sb.row_mut::<8>(1, 0) = _mm_cvtsi128_si64(p0).to_ne_bytes();
                *sb.row_mut::<8>(2, 0) = _mm_cvtsi128_si64(q0).to_ne_bytes();
                *sr.row_mut::<8>(1, 0) =
                    _mm_cvtsi128_si64(_mm_srli_si128::<8>(p0)).to_ne_bytes();
                *sr.row_mut::<8>(2, 0) =
                    _mm_cvtsi128_si64(_mm_srli_si128::<8>(q0)).to_ne_bytes();
            }

            #[target_feature(enable = $feat)]
            fn $cev(
                cb: &mut PlaneCursorMut<'_>,
                cr: &mut PlaneCursorMut<'_>,
                alpha: i32,
                beta: i32,
                _token: $tok,
            ) {
                if cb.stride() != cr.stride() {
                    deblock_chroma_eq4_v_unequal_cold(cb, cr, alpha, beta);
                    return;
                }
                let (mut sb, mut sr) = (cb.span_mut::<4, 8>(0, -2), cr.span_mut::<4, 8>(0, -2));
                let (t0, mut t1, mut t2, t3) =
                    load_chroma_4x8_transposed(&sb.as_ref(), &sr.as_ref());

                deblock_chroma_eq4_vec(t0, &mut t1, &mut t2, t3, alpha, beta);
                let vb = _mm_unpacklo_epi8(t1, t2);
                store_chroma_2x8(
                    &mut sb,
                    _mm_cvtsi128_si64(vb) as u64,
                    _mm_cvtsi128_si64(_mm_srli_si128::<8>(vb)) as u64,
                );
                let vr = _mm_unpackhi_epi8(t1, t2);
                store_chroma_2x8(
                    &mut sr,
                    _mm_cvtsi128_si64(vr) as u64,
                    _mm_cvtsi128_si64(_mm_srli_si128::<8>(vr)) as u64,
                );
            }
        }
    };
}

macro_rules! define_deblock_dir_set {
    (
        $feat:tt, $zmode:ident, $tok:ty,
        $lh:ident, $lv:ident,
        $eh:ident, $ev:ident,
        $clh:ident, $clv:ident,
        $ceh:ident, $cev:ident
    ) => {
        simd_entry! {
            #[target_feature(enable = $feat)]
            fn $lh(
                pix: &mut PlaneCursorMut<'_>,
                alpha: i32,
                beta: i32,
                tc_w: u32,
                _token: $tok,
            ) {
                let mut s = pix.span_mut::<16, 6>(-3, 0);
                let sr = s.as_ref();
                let mut p1 = ld16(&sr.row::<16>(1, 0));
                let mut p0 = ld16(&sr.row::<16>(2, 0));
                let mut q0 = ld16(&sr.row::<16>(3, 0));
                let mut q1 = ld16(&sr.row::<16>(4, 0));
                deblock_luma_lt4_vec!(
                    never,
                    ld16(&sr.row::<16>(0, 0)),
                    p1,
                    p0,
                    q0,
                    q1,
                    ld16(&sr.row::<16>(5, 0)),
                    alpha,
                    beta,
                    tc_w
                );
                st16(s.row_mut::<16>(1, 0), p1);
                st16(s.row_mut::<16>(2, 0), p0);
                st16(s.row_mut::<16>(3, 0), q0);
                st16(s.row_mut::<16>(4, 0), q1);
            }

            #[target_feature(enable = $feat)]
            fn $lv(
                pix: &mut PlaneCursorMut<'_>,
                alpha: i32,
                beta: i32,
                tc_w: u32,
                _token: $tok,
            ) {
                let mut s = pix.span_mut::<8, 16>(0, -4);
                let [w0, w1, w2, w3, v0, v1, v2, v3] = load_16x8_quads(&s.as_ref());
                let d1 = _mm_unpackhi_epi32(w0, w2);
                let e1 = _mm_unpackhi_epi32(v0, v2);
                let d2 = _mm_unpacklo_epi32(w1, w3);
                let e2 = _mm_unpacklo_epi32(v1, v3);
                let mut c2 = _mm_unpacklo_epi64(d1, e1);
                let mut c3 = _mm_unpackhi_epi64(d1, e1);
                let mut c4 = _mm_unpacklo_epi64(d2, e2);
                let mut c5 = _mm_unpackhi_epi64(d2, e2);

                if deblock_luma_lt4_vec!(
                    $zmode,
                    _mm_unpackhi_epi64(_mm_unpacklo_epi32(w0, w2), _mm_unpacklo_epi32(v0, v2)),
                    c2,
                    c3,
                    c4,
                    c5,
                    _mm_unpacklo_epi64(_mm_unpackhi_epi32(w1, w3), _mm_unpackhi_epi32(v1, v3)),
                    alpha,
                    beta,
                    tc_w
                ) {
                    let a0 = _mm_unpacklo_epi8(c2, c3);
                    let a1 = _mm_unpackhi_epi8(c2, c3);
                    let b0 = _mm_unpacklo_epi8(c4, c5);
                    let b1 = _mm_unpackhi_epi8(c4, c5);

                    store_luma_4x4(&mut s, 0, _mm_unpacklo_epi16(a0, b0));
                    store_luma_4x4(&mut s, 4, _mm_unpackhi_epi16(a0, b0));
                    store_luma_4x4(&mut s, 8, _mm_unpacklo_epi16(a1, b1));
                    store_luma_4x4(&mut s, 12, _mm_unpackhi_epi16(a1, b1));
                }
            }


            #[target_feature(enable = $feat)]
            fn $clh(
                cb: &mut PlaneCursorMut<'_>,
                cr: &mut PlaneCursorMut<'_>,
                alpha: i32,
                beta: i32,
                tc_w: u32,
                _token: $tok,
            ) {
                if cb.stride() != cr.stride() {
                    deblock_chroma_lt4_h_unequal_cold(cb, cr, alpha, beta, tc_w);
                    return;
                }
                let (mut sb, mut sr) = (cb.span_mut::<8, 4>(-2, 0), cr.span_mut::<8, 4>(-2, 0));
                let (b0, b1, b2, b3) = {
                    let r = sb.as_ref();
                    let (q, st) = r.all_1_quad::<8>();
                    crate::safe::plane::PlaneSpan::read_quad::<8>(q, st)
                };
                let (r0, r1, r2, r3) = {
                    let r = sr.as_ref();
                    let (q, st) = r.all_1_quad::<8>();
                    crate::safe::plane::PlaneSpan::read_quad::<8>(q, st)
                };
                let p1 = _mm_set_epi64x(i64::from_ne_bytes(r0), i64::from_ne_bytes(b0));
                let mut p0 = _mm_set_epi64x(i64::from_ne_bytes(r1), i64::from_ne_bytes(b1));
                let mut q0 = _mm_set_epi64x(i64::from_ne_bytes(r2), i64::from_ne_bytes(b2));
                let q1 = _mm_set_epi64x(i64::from_ne_bytes(r3), i64::from_ne_bytes(b3));

                deblock_chroma_lt4_vec::<true>(p1, &mut p0, &mut q0, q1, alpha, beta, tc_w);
                *sb.row_mut::<8>(1, 0) = _mm_cvtsi128_si64(p0).to_ne_bytes();
                *sb.row_mut::<8>(2, 0) = _mm_cvtsi128_si64(q0).to_ne_bytes();
                *sr.row_mut::<8>(1, 0) =
                    _mm_cvtsi128_si64(_mm_srli_si128::<8>(p0)).to_ne_bytes();
                *sr.row_mut::<8>(2, 0) =
                    _mm_cvtsi128_si64(_mm_srli_si128::<8>(q0)).to_ne_bytes();
            }

            #[target_feature(enable = $feat)]
            fn $clv(
                cb: &mut PlaneCursorMut<'_>,
                cr: &mut PlaneCursorMut<'_>,
                alpha: i32,
                beta: i32,
                tc_w: u32,
                _token: $tok,
            ) {
                if cb.stride() != cr.stride() {
                    deblock_chroma_lt4_v_unequal_cold(cb, cr, alpha, beta, tc_w);
                    return;
                }
                let (mut sb, mut sr) = (cb.span_mut::<4, 8>(0, -2), cr.span_mut::<4, 8>(0, -2));
                let (t0, mut t1, mut t2, t3) =
                    load_chroma_4x8_transposed(&sb.as_ref(), &sr.as_ref());

                deblock_chroma_lt4_vec::<true>(t0, &mut t1, &mut t2, t3, alpha, beta, tc_w);
                let vb = _mm_unpacklo_epi8(t1, t2);
                store_chroma_2x8(
                    &mut sb,
                    _mm_cvtsi128_si64(vb) as u64,
                    _mm_cvtsi128_si64(_mm_srli_si128::<8>(vb)) as u64,
                );
                let vr = _mm_unpackhi_epi8(t1, t2);
                store_chroma_2x8(
                    &mut sr,
                    _mm_cvtsi128_si64(vr) as u64,
                    _mm_cvtsi128_si64(_mm_srli_si128::<8>(vr)) as u64,
                );
            }

        }
        define_deblock_eq4_set!($feat, $zmode, $tok, $eh, $ev, $ceh, $cev);
    };
}

define_deblock_dir_set!(
    "sse2",
    sse2,
    Sse2Token,
    deblock_luma_lt4_h,
    deblock_luma_lt4_v,
    deblock_luma_eq4_h,
    deblock_luma_eq4_v,
    deblock_chroma_lt4_h,
    deblock_chroma_lt4_v,
    deblock_chroma_eq4_h,
    deblock_chroma_eq4_v
);

define_deblock_eq4_set!(
    "avx2",
    avx2,
    Avx2Token,
    deblock_luma_eq4_h_avx2,
    deblock_luma_eq4_v_avx2,
    deblock_chroma_eq4_h_avx2,
    deblock_chroma_eq4_v_avx2
);

simd_entry! {
    #[target_feature(enable = "avx2")]
    fn deblock_luma_lt4_h_avx2(
        pix: &mut PlaneCursorMut<'_>,
        ab_tbl: u64,
        bs_w: u32,
        _token: Avx2Token,
    ) {
        let mut s = pix.span_mut::<16, 6>(-3, 0);
        let sr = s.as_ref();
        let mut p1 = ld16(&sr.row::<16>(1, 0));
        let mut p0 = ld16(&sr.row::<16>(2, 0));
        let mut q0 = ld16(&sr.row::<16>(3, 0));
        let mut q1 = ld16(&sr.row::<16>(4, 0));
        deblock_luma_lt4_vec_bs!(
            never,
            ld16(&sr.row::<16>(0, 0)),
            p1,
            p0,
            q0,
            q1,
            ld16(&sr.row::<16>(5, 0)),
            ab_tbl,
            bs_w
        );
        st16(s.row_mut::<16>(1, 0), p1);
        st16(s.row_mut::<16>(2, 0), p0);
        st16(s.row_mut::<16>(3, 0), q0);
        st16(s.row_mut::<16>(4, 0), q1);
    }

    #[target_feature(enable = "avx2")]
    fn deblock_luma_lt4_v_avx2(
        pix: &mut PlaneCursorMut<'_>,
        ab_tbl: u64,
        bs_w: u32,
        _token: Avx2Token,
    ) {
        let mut s = pix.span_mut::<8, 16>(0, -4);
        let [w0, w1, w2, w3, v0, v1, v2, v3] = load_16x8_quads(&s.as_ref());
        let d1 = _mm_unpackhi_epi32(w0, w2);
        let e1 = _mm_unpackhi_epi32(v0, v2);
        let d2 = _mm_unpacklo_epi32(w1, w3);
        let e2 = _mm_unpacklo_epi32(v1, v3);
        let mut c2 = _mm_unpacklo_epi64(d1, e1);
        let mut c3 = _mm_unpackhi_epi64(d1, e1);
        let mut c4 = _mm_unpacklo_epi64(d2, e2);
        let mut c5 = _mm_unpackhi_epi64(d2, e2);

        if deblock_luma_lt4_vec_bs!(
            avx2,
            _mm_unpackhi_epi64(_mm_unpacklo_epi32(w0, w2), _mm_unpacklo_epi32(v0, v2)),
            c2,
            c3,
            c4,
            c5,
            _mm_unpacklo_epi64(_mm_unpackhi_epi32(w1, w3), _mm_unpackhi_epi32(v1, v3)),
            ab_tbl,
            bs_w
        ) {
            let a0 = _mm_unpacklo_epi8(c2, c3);
            let a1 = _mm_unpackhi_epi8(c2, c3);
            let b0 = _mm_unpacklo_epi8(c4, c5);
            let b1 = _mm_unpackhi_epi8(c4, c5);

            store_luma_4x4(&mut s, 0, _mm_unpacklo_epi16(a0, b0));
            store_luma_4x4(&mut s, 4, _mm_unpackhi_epi16(a0, b0));
            store_luma_4x4(&mut s, 8, _mm_unpacklo_epi16(a1, b1));
            store_luma_4x4(&mut s, 12, _mm_unpackhi_epi16(a1, b1));
        }
    }

    #[target_feature(enable = "avx2")]
    fn deblock_chroma_lt4_h_avx2(
        cb: &mut PlaneCursorMut<'_>,
        cr: &mut PlaneCursorMut<'_>,
        ab_tbl: u64,
        bs_w: u32,
        _token: Avx2Token,
    ) {
        if cb.stride() != cr.stride() {
            deblock_chroma_lt4_h_unequal_bs_cold(cb, cr, ab_tbl, bs_w);
            return;
        }
        let (mut sb, mut sr) = (cb.span_mut::<8, 4>(-2, 0), cr.span_mut::<8, 4>(-2, 0));
        let (b0, b1, b2, b3) = {
            let r = sb.as_ref();
            let (q, st) = r.all_1_quad::<8>();
            crate::safe::plane::PlaneSpan::read_quad::<8>(q, st)
        };
        let (r0, r1, r2, r3) = {
            let r = sr.as_ref();
            let (q, st) = r.all_1_quad::<8>();
            crate::safe::plane::PlaneSpan::read_quad::<8>(q, st)
        };
        let p1 = _mm_set_epi64x(i64::from_ne_bytes(r0), i64::from_ne_bytes(b0));
        let mut p0 = _mm_set_epi64x(i64::from_ne_bytes(r1), i64::from_ne_bytes(b1));
        let mut q0 = _mm_set_epi64x(i64::from_ne_bytes(r2), i64::from_ne_bytes(b2));
        let q1 = _mm_set_epi64x(i64::from_ne_bytes(r3), i64::from_ne_bytes(b3));

        deblock_chroma_lt4_vec_bs(p1, &mut p0, &mut q0, q1, ab_tbl, bs_w);
        *sb.row_mut::<8>(1, 0) = _mm_cvtsi128_si64(p0).to_ne_bytes();
        *sb.row_mut::<8>(2, 0) = _mm_cvtsi128_si64(q0).to_ne_bytes();
        *sr.row_mut::<8>(1, 0) = _mm_cvtsi128_si64(_mm_srli_si128::<8>(p0)).to_ne_bytes();
        *sr.row_mut::<8>(2, 0) = _mm_cvtsi128_si64(_mm_srli_si128::<8>(q0)).to_ne_bytes();
    }

    #[target_feature(enable = "avx2")]
    fn deblock_chroma_lt4_v_avx2(
        cb: &mut PlaneCursorMut<'_>,
        cr: &mut PlaneCursorMut<'_>,
        ab_tbl: u64,
        bs_w: u32,
        _token: Avx2Token,
    ) {
        if cb.stride() != cr.stride() {
            deblock_chroma_lt4_v_unequal_bs_cold(cb, cr, ab_tbl, bs_w);
            return;
        }
        let (mut sb, mut sr) = (cb.span_mut::<4, 8>(0, -2), cr.span_mut::<4, 8>(0, -2));
        let (t0, mut t1, mut t2, t3) = load_chroma_4x8_transposed(&sb.as_ref(), &sr.as_ref());

        deblock_chroma_lt4_vec_bs(t0, &mut t1, &mut t2, t3, ab_tbl, bs_w);
        let vb = _mm_unpacklo_epi8(t1, t2);
        store_chroma_2x8(
            &mut sb,
            _mm_cvtsi128_si64(vb) as u64,
            _mm_cvtsi128_si64(_mm_srli_si128::<8>(vb)) as u64,
        );
        let vr = _mm_unpackhi_epi8(t1, t2);
        store_chroma_2x8(
            &mut sr,
            _mm_cvtsi128_si64(vr) as u64,
            _mm_cvtsi128_si64(_mm_srli_si128::<8>(vr)) as u64,
        );
    }
}


simd_entry! {

    #[target_feature(enable = "sse2")]
    fn deblock_chroma_lt42_h(
        cbcr: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        tc_w: u32,
        _token: Sse2Token,
    ) {
        let mut s = cbcr.span_mut::<8, 4>(-2, 0);
        let (r0, r1, r2, r3) = {
            let r = s.as_ref();
            let (q, st) = r.all_1_quad::<8>();
            crate::safe::plane::PlaneSpan::read_quad::<8>(q, st)
        };
        let p1 = _mm_cvtsi64_si128(i64::from_ne_bytes(r0));
        let mut p0 = _mm_cvtsi64_si128(i64::from_ne_bytes(r1));
        let mut q0 = _mm_cvtsi64_si128(i64::from_ne_bytes(r2));
        let q1 = _mm_cvtsi64_si128(i64::from_ne_bytes(r3));
        deblock_chroma_lt4_vec::<false>(p1, &mut p0, &mut q0, q1, alpha, beta, tc_w);
        *s.row_mut::<8>(1, 0) = _mm_cvtsi128_si64(p0).to_ne_bytes();
        *s.row_mut::<8>(2, 0) = _mm_cvtsi128_si64(q0).to_ne_bytes();
    }

    #[target_feature(enable = "sse2")]
    fn deblock_chroma_lt42_v(
        cbcr: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        tc_w: u32,
        _token: Sse2Token,
    ) {
        let mut s = cbcr.span_mut::<4, 8>(0, -2);
        let (t0, mut t1, mut t2, t3) = load_chroma42_4x8_transposed(&s.as_ref());
        deblock_chroma_lt4_vec::<false>(t0, &mut t1, &mut t2, t3, alpha, beta, tc_w);
        let v = _mm_unpacklo_epi8(t1, t2);
        store_chroma_2x8(
            &mut s,
            _mm_cvtsi128_si64(v) as u64,
            _mm_cvtsi128_si64(_mm_srli_si128::<8>(v)) as u64,
        );
    }

    #[target_feature(enable = "sse2")]
    fn deblock_chroma_eq42_h(
        cbcr: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        _token: Sse2Token,
    ) {
        let mut s = cbcr.span_mut::<8, 4>(-2, 0);
        let (r0, r1, r2, r3) = {
            let r = s.as_ref();
            let (q, st) = r.all_1_quad::<8>();
            crate::safe::plane::PlaneSpan::read_quad::<8>(q, st)
        };
        let p1 = _mm_cvtsi64_si128(i64::from_ne_bytes(r0));
        let mut p0 = _mm_cvtsi64_si128(i64::from_ne_bytes(r1));
        let mut q0 = _mm_cvtsi64_si128(i64::from_ne_bytes(r2));
        let q1 = _mm_cvtsi64_si128(i64::from_ne_bytes(r3));
        deblock_chroma_eq4_vec(p1, &mut p0, &mut q0, q1, alpha, beta);
        *s.row_mut::<8>(1, 0) = _mm_cvtsi128_si64(p0).to_ne_bytes();
        *s.row_mut::<8>(2, 0) = _mm_cvtsi128_si64(q0).to_ne_bytes();
    }

    #[target_feature(enable = "sse2")]
    fn deblock_chroma_eq42_v(
        cbcr: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        _token: Sse2Token,
    ) {
        let mut s = cbcr.span_mut::<4, 8>(0, -2);
        let (t0, mut t1, mut t2, t3) = load_chroma42_4x8_transposed(&s.as_ref());
        deblock_chroma_eq4_vec(t0, &mut t1, &mut t2, t3, alpha, beta);
        let v = _mm_unpacklo_epi8(t1, t2);
        store_chroma_2x8(
            &mut s,
            _mm_cvtsi128_si64(v) as u64,
            _mm_cvtsi128_si64(_mm_srli_si128::<8>(v)) as u64,
        );
    }
}

/// Out-of-line directional entry points taking `tc_w` packed as a `u32` (4 little-endian `i8`
/// lanes on x86_64) in a register, avoiding `[i8; 4]` stack store-to-load forwarding stalls,
/// direction branches, and scalar-fallback register spills on the fast path.
/// Caller must ensure `alpha > 0 && beta > 0` and at least one active lane in `tc_w`.
#[cold]
#[inline(never)]
fn deblock_luma_lt4_h_sse2_cold(pix: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32, tc_w: u32) {
    deblock_luma_lt4_h(pix, alpha, beta, tc_w, sse2_token());
}
#[cold]
#[inline(never)]
fn deblock_luma_lt4_v_sse2_cold(pix: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32, tc_w: u32) {
    deblock_luma_lt4_v(pix, alpha, beta, tc_w, sse2_token());
}
#[cold]
#[inline(never)]
fn deblock_luma_eq4_h_sse2_cold(pix: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32) {
    deblock_luma_eq4_h(pix, alpha, beta, sse2_token());
}
#[cold]
#[inline(never)]
fn deblock_luma_eq4_v_sse2_cold(pix: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32) {
    deblock_luma_eq4_v(pix, alpha, beta, sse2_token());
}
#[cold]
#[inline(never)]
fn deblock_chroma_lt4_h_sse2_cold(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
    tc_w: u32,
) {
    deblock_chroma_lt4_h(cb, cr, alpha, beta, tc_w, sse2_token());
}
#[cold]
#[inline(never)]
fn deblock_chroma_lt4_v_sse2_cold(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
    tc_w: u32,
) {
    deblock_chroma_lt4_v(cb, cr, alpha, beta, tc_w, sse2_token());
}
#[cold]
#[inline(never)]
fn deblock_chroma_eq4_h_sse2_cold(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
) {
    deblock_chroma_eq4_h(cb, cr, alpha, beta, sse2_token());
}
#[cold]
#[inline(never)]
fn deblock_chroma_eq4_v_sse2_cold(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
) {
    deblock_chroma_eq4_v(cb, cr, alpha, beta, sse2_token());
}

#[cold]
#[inline(never)]
fn deblock_chroma_lt4_h_unequal_bs_cold(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    ab_tbl: u64,
    bs_w: u32,
) {
    let (a, b, tc_w) = unpack_ab_bs(ab_tbl, bs_w);
    deblock_chroma_lt4_h_unequal_cold(cb, cr, a, b, tc_w);
}

#[cold]
#[inline(never)]
fn deblock_chroma_lt4_v_unequal_bs_cold(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    ab_tbl: u64,
    bs_w: u32,
) {
    let (a, b, tc_w) = unpack_ab_bs(ab_tbl, bs_w);
    deblock_chroma_lt4_v_unequal_cold(cb, cr, a, b, tc_w);
}

#[cold]
#[inline(never)]
fn deblock_luma_lt4_h_bs_sse2_cold(pix: &mut PlaneCursorMut<'_>, ab_tbl: u64, bs_w: u32) {
    let (a, b, tc_w) = unpack_ab_bs(ab_tbl, bs_w);
    deblock_luma_lt4_h(pix, a, b, tc_w, sse2_token());
}

#[cold]
#[inline(never)]
fn deblock_luma_lt4_v_bs_sse2_cold(pix: &mut PlaneCursorMut<'_>, ab_tbl: u64, bs_w: u32) {
    let (a, b, tc_w) = unpack_ab_bs(ab_tbl, bs_w);
    deblock_luma_lt4_v(pix, a, b, tc_w, sse2_token());
}

#[cold]
#[inline(never)]
fn deblock_chroma_lt4_h_bs_sse2_cold(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    ab_tbl: u64,
    bs_w: u32,
) {
    let (a, b, tc_w) = unpack_ab_bs(ab_tbl, bs_w);
    deblock_chroma_lt4_h(cb, cr, a, b, tc_w, sse2_token());
}

#[cold]
#[inline(never)]
fn deblock_chroma_lt4_v_bs_sse2_cold(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    ab_tbl: u64,
    bs_w: u32,
) {
    let (a, b, tc_w) = unpack_ab_bs(ab_tbl, bs_w);
    deblock_chroma_lt4_v(cb, cr, a, b, tc_w, sse2_token());
}

#[inline(never)]
pub fn deblock_luma_lt4_h_bs(pix: &mut PlaneCursorMut<'_>, ab_tbl: u64, bs_w: u32) {
    if let Some(tok) = Avx2Token::try_fast_enabled() {
        deblock_luma_lt4_h_avx2(pix, ab_tbl, bs_w, tok);
    } else {
        deblock_luma_lt4_h_bs_sse2_cold(pix, ab_tbl, bs_w);
    }
}

#[inline(never)]
pub fn deblock_luma_lt4_v_bs(pix: &mut PlaneCursorMut<'_>, ab_tbl: u64, bs_w: u32) {
    if let Some(tok) = Avx2Token::try_fast_enabled() {
        deblock_luma_lt4_v_avx2(pix, ab_tbl, bs_w, tok);
    } else {
        deblock_luma_lt4_v_bs_sse2_cold(pix, ab_tbl, bs_w);
    }
}

#[inline(never)]
pub fn deblock_chroma_lt4_h_bs(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    ab_tbl: u64,
    bs_w: u32,
) {
    if let Some(tok) = Avx2Token::try_fast_enabled() {
        deblock_chroma_lt4_h_avx2(cb, cr, ab_tbl, bs_w, tok);
    } else {
        deblock_chroma_lt4_h_bs_sse2_cold(cb, cr, ab_tbl, bs_w);
    }
}

#[inline(never)]
pub fn deblock_chroma_lt4_v_bs(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    ab_tbl: u64,
    bs_w: u32,
) {
    if let Some(tok) = Avx2Token::try_fast_enabled() {
        deblock_chroma_lt4_v_avx2(cb, cr, ab_tbl, bs_w, tok);
    } else {
        deblock_chroma_lt4_v_bs_sse2_cold(cb, cr, ab_tbl, bs_w);
    }
}

#[inline(never)]
pub fn deblock_luma_lt4_h_u32(pix: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32, tc_w: u32) {
    if let Some(tok) = Avx2Token::try_fast_enabled() {
        deblock_luma_lt4_h_avx2(pix, pack_ab_tc(alpha, beta, tc_w), 0x0302_0100, tok);
    } else {
        deblock_luma_lt4_h_sse2_cold(pix, alpha, beta, tc_w);
    }
}

#[inline(never)]
pub fn deblock_luma_lt4_v_u32(pix: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32, tc_w: u32) {
    if let Some(tok) = Avx2Token::try_fast_enabled() {
        deblock_luma_lt4_v_avx2(pix, pack_ab_tc(alpha, beta, tc_w), 0x0302_0100, tok);
    } else {
        deblock_luma_lt4_v_sse2_cold(pix, alpha, beta, tc_w);
    }
}

#[inline(never)]
pub fn deblock_luma_eq4_h_fast(pix: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32) {
    if let Some(tok) = Avx2Token::try_fast_enabled() {
        deblock_luma_eq4_h_avx2(pix, alpha, beta, tok);
    } else {
        deblock_luma_eq4_h_sse2_cold(pix, alpha, beta);
    }
}

#[inline(never)]
pub fn deblock_luma_eq4_v_fast(pix: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32) {
    if let Some(tok) = Avx2Token::try_fast_enabled() {
        deblock_luma_eq4_v_avx2(pix, alpha, beta, tok);
    } else {
        deblock_luma_eq4_v_sse2_cold(pix, alpha, beta);
    }
}

#[inline(never)]
pub fn deblock_chroma_lt4_h_u32(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
    tc_w: u32,
) {
    if let Some(tok) = Avx2Token::try_fast_enabled() {
        deblock_chroma_lt4_h_avx2(cb, cr, pack_ab_tc(alpha, beta, tc_w), 0x0302_0100, tok);
    } else {
        deblock_chroma_lt4_h_sse2_cold(cb, cr, alpha, beta, tc_w);
    }
}

#[inline(never)]
pub fn deblock_chroma_lt4_v_u32(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
    tc_w: u32,
) {
    if let Some(tok) = Avx2Token::try_fast_enabled() {
        deblock_chroma_lt4_v_avx2(cb, cr, pack_ab_tc(alpha, beta, tc_w), 0x0302_0100, tok);
    } else {
        deblock_chroma_lt4_v_sse2_cold(cb, cr, alpha, beta, tc_w);
    }
}

#[inline(never)]
pub fn deblock_chroma_eq4_h_fast(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
) {
    if let Some(tok) = Avx2Token::try_fast_enabled() {
        deblock_chroma_eq4_h_avx2(cb, cr, alpha, beta, tok);
    } else {
        deblock_chroma_eq4_h_sse2_cold(cb, cr, alpha, beta);
    }
}

#[inline(never)]
pub fn deblock_chroma_eq4_v_fast(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
) {
    if let Some(tok) = Avx2Token::try_fast_enabled() {
        deblock_chroma_eq4_v_avx2(cb, cr, alpha, beta, tok);
    } else {
        deblock_chroma_eq4_v_sse2_cold(cb, cr, alpha, beta);
    }
}

#[cold]
#[inline(never)]
fn deblock_luma_lt4_scalar_cold(
    pix: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
    tc: &[i8; 4],
) {
    deblock_luma_lt4_scalar(pix, step_x, step_y, alpha, beta, tc);
}

#[cold]
#[inline(never)]
fn deblock_luma_eq4_scalar_cold(
    pix: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
) {
    deblock_luma_eq4_scalar(pix, step_x, step_y, alpha, beta);
}

#[cold]
#[inline(never)]
fn deblock_chroma_lt4_scalar_cold(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
    tc: &[i8; 4],
) {
    deblock_chroma_lt4_scalar(cb, cr, step_x, step_y, alpha, beta, tc);
}

#[cold]
#[inline(never)]
fn deblock_chroma_eq4_scalar_cold(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
) {
    deblock_chroma_eq4_scalar(cb, cr, step_x, step_y, alpha, beta);
}

#[cold]
#[inline(never)]
fn deblock_chroma_lt4_h_unequal_cold(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
    tc_w: u32,
) {
    let tc = tc_w.to_ne_bytes().map(|b| b as i8);
    let sb = cb.stride() as isize;
    let sr = cr.stride() as isize;
    deblock_chroma_lt42_scalar(cb, sb, 1, alpha, beta, &tc);
    deblock_chroma_lt42_scalar(cr, sr, 1, alpha, beta, &tc);
}

#[cold]
#[inline(never)]
fn deblock_chroma_eq4_h_unequal_cold(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
) {
    let sb = cb.stride() as isize;
    let sr = cr.stride() as isize;
    deblock_chroma_eq42_scalar(cb, sb, 1, alpha, beta);
    deblock_chroma_eq42_scalar(cr, sr, 1, alpha, beta);
}

#[cold]
#[inline(never)]
fn deblock_chroma_lt4_v_unequal_cold(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
    tc_w: u32,
) {
    let tc = tc_w.to_ne_bytes().map(|b| b as i8);
    let sb = cb.stride() as isize;
    let sr = cr.stride() as isize;
    deblock_chroma_lt42_scalar(cb, 1, sb, alpha, beta, &tc);
    deblock_chroma_lt42_scalar(cr, 1, sr, alpha, beta, &tc);
}

#[cold]
#[inline(never)]
fn deblock_chroma_eq4_v_unequal_cold(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
) {
    let sb = cb.stride() as isize;
    let sr = cr.stride() as isize;
    deblock_chroma_eq42_scalar(cb, 1, sb, alpha, beta);
    deblock_chroma_eq42_scalar(cr, 1, sr, alpha, beta);
}

/// Accelerated Luma Lt4 filter (bS < 4).
/// # Preconditions
///
/// The direction guard below (`step_y == 1` / `step_x == 1`) is only half the
/// contract: this kernel addresses in 2D through the cursor, so the other step must
/// also be the cursor's own stride. A caller that satisfies the guard with a
/// different pitch reads and writes the wrong samples; the `debug_assert!` checks it.
pub fn deblock_luma_lt4(
    pix: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
    tc: &[i8; 4],
) {
    let tc_w = pack_tc(tc);
    if alpha <= 0 || beta <= 0 || all_tc_neg_u32(tc_w) {
        return;
    }
    if step_y == 1 && pix.stride() >= 16 {
        debug_assert_eq!(step_x, pix.stride() as isize);
        deblock_luma_lt4_h_u32(pix, alpha, beta, tc_w);
    } else if step_x == 1 && pix.stride() >= 8 {
        debug_assert_eq!(step_y, pix.stride() as isize);
        deblock_luma_lt4_v_u32(pix, alpha, beta, tc_w);
    } else {
        deblock_luma_lt4_scalar_cold(pix, step_x, step_y, alpha, beta, tc);
    }
}

/// Accelerated Luma Eq4 filter (bS == 4).
pub fn deblock_luma_eq4(
    pix: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
) {
    if alpha <= 0 || beta <= 0 {
        return;
    }
    if step_y == 1 && pix.stride() >= 16 {
        debug_assert_eq!(step_x, pix.stride() as isize);
        deblock_luma_eq4_h_fast(pix, alpha, beta);
    } else if step_x == 1 && pix.stride() >= 8 {
        debug_assert_eq!(step_y, pix.stride() as isize);
        deblock_luma_eq4_v_fast(pix, alpha, beta);
    } else {
        deblock_luma_eq4_scalar_cold(pix, step_x, step_y, alpha, beta);
    }
}

/// Accelerated Chroma Lt4 filter (bS < 4).
pub fn deblock_chroma_lt4(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
    tc: &[i8; 4],
) {
    let tc_w = pack_tc(tc);
    if alpha <= 0 || beta <= 0 || all_tc_non_pos_u32(tc_w) {
        return;
    }
    if step_y == 1 && cb.stride() >= 8 && cr.stride() >= 8 {
        debug_assert_eq!(step_x, cb.stride() as isize);
        debug_assert_eq!(step_x, cr.stride() as isize);
        deblock_chroma_lt4_h_u32(cb, cr, alpha, beta, tc_w);
    } else if step_x == 1 && cb.stride() >= 4 && cr.stride() >= 4 {
        debug_assert_eq!(step_y, cb.stride() as isize);
        debug_assert_eq!(step_y, cr.stride() as isize);
        deblock_chroma_lt4_v_u32(cb, cr, alpha, beta, tc_w);
    } else {
        deblock_chroma_lt4_scalar_cold(cb, cr, step_x, step_y, alpha, beta, tc);
    }
}

/// Accelerated Chroma Eq4 filter (bS == 4).
pub fn deblock_chroma_eq4(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
) {
    if alpha <= 0 || beta <= 0 {
        return;
    }
    if step_y == 1 && cb.stride() >= 8 && cr.stride() >= 8 {
        debug_assert_eq!(step_x, cb.stride() as isize);
        debug_assert_eq!(step_x, cr.stride() as isize);
        deblock_chroma_eq4_h_fast(cb, cr, alpha, beta);
    } else if step_x == 1 && cb.stride() >= 4 && cr.stride() >= 4 {
        debug_assert_eq!(step_y, cb.stride() as isize);
        debug_assert_eq!(step_y, cr.stride() as isize);
        deblock_chroma_eq4_v_fast(cb, cr, alpha, beta);
    } else {
        deblock_chroma_eq4_scalar_cold(cb, cr, step_x, step_y, alpha, beta);
    }
}

/// Accelerated single-plane Chroma Lt4 filter (bS < 4) — `DeblockChromaLt4V2_c` /
/// `DeblockChromaLt4H2_c`.
///
/// # Preconditions
///
/// As [`deblock_chroma_lt4`]: the direction guard is only half the contract, and the
/// other step must be the cursor's own stride.
pub fn deblock_chroma_lt42(
    cbcr: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
    tc: &[i8; 4],
) {
    let tc_w = pack_tc(tc);
    if alpha <= 0 || beta <= 0 || all_tc_non_pos_u32(tc_w) {
        return;
    }
    let token = sse2_token();
    if step_y == 1 && cbcr.stride() >= 8 {
        debug_assert_eq!(step_x, cbcr.stride() as isize);
        deblock_chroma_lt42_h(cbcr, alpha, beta, tc_w, token);
    } else if step_x == 1 && cbcr.stride() >= 4 {
        debug_assert_eq!(step_y, cbcr.stride() as isize);
        deblock_chroma_lt42_v(cbcr, alpha, beta, tc_w, token);
    } else {
        deblock_chroma_lt42_scalar(cbcr, step_x, step_y, alpha, beta, tc);
    }
}

/// Accelerated single-plane Chroma Eq4 filter (bS == 4) — `DeblockChromaEq4V2_c` /
/// `DeblockChromaEq4H2_c`. Reach and preconditions as [`deblock_chroma_lt42`].
pub fn deblock_chroma_eq42(
    cbcr: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
) {
    if alpha <= 0 || beta <= 0 {
        return;
    }
    let token = sse2_token();
    if step_y == 1 && cbcr.stride() >= 8 {
        debug_assert_eq!(step_x, cbcr.stride() as isize);
        deblock_chroma_eq42_h(cbcr, alpha, beta, token);
    } else if step_x == 1 && cbcr.stride() >= 4 {
        debug_assert_eq!(step_y, cbcr.stride() as isize);
        deblock_chroma_eq42_v(cbcr, alpha, beta, token);
    } else {
        deblock_chroma_eq42_scalar(cbcr, step_x, step_y, alpha, beta);
    }
}

// ============================================================================
// Boundary Strength Calculation (bs_calc)
// ============================================================================

const COLUMN_MAJOR: [u8; 16] = [
    0, 4, 8, 12, // col 0
    1, 5, 9, 13, // col 1
    2, 6, 10, 14, // col 2
    3, 7, 11, 15, // col 3
];

const PACK_EVEN_BYTES_LO: [u8; 16] = [
    0, 2, 4, 6, 8, 10, 12, 14, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
];

const PACK_EVEN_BYTES_HI: [u8; 16] = [
    0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0, 2, 4, 6, 8, 10, 12, 14,
];

/// The four counts at `idx` of a neighbour's table, as one word.
#[inline]
fn nzc_word(nzc: &[i8; 24], idx: [usize; 4]) -> u32 {
    u32::from_ne_bytes(idx.map(|i| nzc[i] as u8))
}

/// A macroblock's sixteen luma counts as bytes. Only their non-zero-ness is read, so
/// the sign does not matter.
#[inline]
fn nzc_word_bytes(nzc: &[i8; 24]) -> [u8; 16] {
    std::array::from_fn(|i| nzc[i] as u8)
}

/// `BS_NZC_CHECK`'s tail: `2` wherever either of the two blocks has a coefficient.
#[inline]
#[target_feature(enable = "sse2")]
fn nzc_term(cur: __m128i, prev: __m128i) -> __m128i {
    let both = _mm_or_si128(cur, prev);
    let is_zero = _mm_cmpeq_epi8(both, _mm_setzero_si128());
    _mm_andnot_si128(is_zero, _mm_set1_epi8(2))
}

/// The `k`-th group of four motion vectors, as eight halfword lanes.
#[inline]
#[target_feature(enable = "sse2")]
fn ld_mv4<const K: usize>(mv: &[SMVUnitXY; 16]) -> __m128i {
    const { assert!(K < 4, "a macroblock holds four groups of four vectors") };
    let b = 4 * K;
    ld8_i16(&[
        mv[b].iMvX,
        mv[b].iMvY,
        mv[b + 1].iMvX,
        mv[b + 1].iMvY,
        mv[b + 2].iMvX,
        mv[b + 2].iMvY,
        mv[b + 3].iMvX,
        mv[b + 3].iMvY,
    ])
}

/// Four motion vectors gathered from scattered indices — the left neighbour's last
/// column, which is the one place contiguous load cannot serve.
#[inline]
#[target_feature(enable = "sse2")]
fn gather_mv4(mv: &[SMVUnitXY; 16], idx: [usize; 4]) -> __m128i {
    let mut w = [0i16; 8];
    for (j, &i) in idx.iter().enumerate() {
        w[2 * j] = mv[i].iMvX;
        w[2 * j + 1] = mv[i].iMvY;
    }
    ld8_i16(&w)
}

/// `BS_COMPARE_MV`: for four vector pairs, a set mask where either component differs
/// by four or more — the whole-sample threshold `MB_BS_MV`/`SMB_EDGE_MV` test.
///
/// `|a - b| >= 4` is spelled as saturating subtraction each way and the larger of the two,
/// clamping differences past `i16::MAX` to `i16::MAX` (>= 4).
#[inline]
#[target_feature(enable = "sse2")]
fn mv_ge4(a: __m128i, b: __m128i) -> __m128i {
    let d = _mm_max_epi16(_mm_subs_epi16(a, b), _mm_subs_epi16(b, a));
    _mm_cmpgt_epi16(d, _mm_set1_epi16(3))
}

/// The four groups' comparisons folded to sixteen `1`/`0` bytes.
#[inline]
#[target_feature(enable = "ssse3")]
fn mv_term(m: [__m128i; 4]) -> __m128i {
    let b01 = _mm_packs_epi16(m[0], m[1]);
    let b23 = _mm_packs_epi16(m[2], m[3]);

    let or01 = _mm_or_si128(b01, _mm_srli_si128(b01, 1));
    let or23 = _mm_or_si128(b23, _mm_srli_si128(b23, 1));

    let lo = _mm_shuffle_epi8(or01, ld16(&PACK_EVEN_BYTES_LO));
    let hi = _mm_shuffle_epi8(or23, ld16(&PACK_EVEN_BYTES_HI));

    _mm_and_si128(_mm_or_si128(lo, hi), _mm_set1_epi8(1))
}

/// The per-direction mask: the macroblock edge kept or cleared, the three interior
/// edges reduced to what this macroblock kind's rule allows.
#[inline]
#[target_feature(enable = "sse2")]
fn bs_mask(edge_present: bool, inside: u8) -> __m128i {
    let mut m = [inside; 16];
    m[..4].fill(if edge_present { 0xFF } else { 0 });
    ld16(&m)
}

simd_entry! {
    /// Vectorized deblocking boundary strength calculation for one macroblock.
    ///
    /// Accelerated using SSE2/SSSE3 intrinsics:
    /// - `pshufb` for NZC column transpose and MV byte packing
    /// - `pslldq` and `por` for boundary neighbor alignment
    /// - `psubsw`, `pmaxsw`, `pcmpgtw` for MV threshold testing
    /// - `pmaxub` and `pand` for composite strength and edge masking
    #[target_feature(enable = "ssse3")]
    fn bs_calc_ssse3(
        cur_nzc: &[i8; 24],
        cur_mv: &[SMVUnitXY; 16],
        left: Option<(&[i8; 24], &[SMVUnitXY; 16])>,
        top: Option<(&[i8; 24], &[SMVUnitXY; 16])>,
        inside: u8,
        bs: &mut [[[u8; 4]; 4]; 2],
        _token: Ssse3Token,
    ) {
        let rows = ld16(&nzc_word_bytes(cur_nzc));
        let cols = _mm_shuffle_epi8(rows, ld16(&COLUMN_MAJOR));

        let top_word = top.map_or(0, |(n, _)| nzc_word(n, [12, 13, 14, 15]));
        let left_word = left.map_or(0, |(n, _)| nzc_word(n, [3, 7, 11, 15]));

        let prev_rows = _mm_or_si128(_mm_slli_si128(rows, 4), _mm_cvtsi32_si128(top_word as i32));
        let prev_cols = _mm_or_si128(_mm_slli_si128(cols, 4), _mm_cvtsi32_si128(left_word as i32));

        let (r0, r1, r2, r3) = (
            ld_mv4::<0>(cur_mv),
            ld_mv4::<1>(cur_mv),
            ld_mv4::<2>(cur_mv),
            ld_mv4::<3>(cur_mv),
        );

        let t0 = _mm_unpacklo_epi32(r0, r1);
        let t1 = _mm_unpackhi_epi32(r0, r1);
        let t2 = _mm_unpacklo_epi32(r2, r3);
        let t3 = _mm_unpackhi_epi32(r2, r3);

        let c0 = _mm_unpacklo_epi64(t0, t2);
        let c1 = _mm_unpackhi_epi64(t0, t2);
        let c2 = _mm_unpacklo_epi64(t1, t3);
        let c3 = _mm_unpackhi_epi64(t1, t3);

        let zero_mv = _mm_setzero_si128();
        let prev_r = top.map_or(zero_mv, |(_, m)| ld_mv4::<3>(m));
        let prev_c = left.map_or(zero_mv, |(_, m)| gather_mv4(m, [3, 7, 11, 15]));

        let mv_rows = mv_term([
            mv_ge4(prev_r, r0),
            mv_ge4(r0, r1),
            mv_ge4(r1, r2),
            mv_ge4(r2, r3),
        ]);
        let mv_cols = mv_term([
            mv_ge4(prev_c, c0),
            mv_ge4(c0, c1),
            mv_ge4(c1, c2),
            mv_ge4(c2, c3),
        ]);

        let vertical = _mm_and_si128(
            _mm_max_epu8(nzc_term(cols, prev_cols), mv_cols),
            bs_mask(left.is_some(), inside),
        );
        let horizontal = _mm_and_si128(
            _mm_max_epu8(nzc_term(rows, prev_rows), mv_rows),
            bs_mask(top.is_some(), inside),
        );

        let (v, h) = bs.split_at_mut(1);
        st16(v[0].as_flattened_mut(), vertical);
        st16(h[0].as_flattened_mut(), horizontal);
    }
}


/// The boundary strengths of one macroblock.
///
/// Accelerated implementation using SSE2/SSSE3 intrinsics; see
/// [`bs_calc_scalar`](crate::encoder::deblocking::bs_calc_scalar) for the contract.
#[inline]
pub fn bs_calc(
    cur_nzc: &[i8; 24],
    cur_mv: &[SMVUnitXY; 16],
    left: Option<(&[i8; 24], &[SMVUnitXY; 16])>,
    top: Option<(&[i8; 24], &[SMVUnitXY; 16])>,
    inside: u8,
    bs: &mut [[[u8; 4]; 4]; 2],
) {
    bs_calc_ssse3(cur_nzc, cur_mv, left, top, inside, bs, ssse3_token());
}

#[target_feature(enable = "sse2")]
#[inline]
fn ld_mv4_pair(mv: &[[i16; 2]; 4]) -> __m128i {
    let p = |m: [i16; 2]| {
        let lo = m[0].to_ne_bytes();
        let hi = m[1].to_ne_bytes();
        i32::from_ne_bytes([lo[0], lo[1], hi[0], hi[1]])
    };
    let v0 = _mm_cvtsi32_si128(p(mv[0]));
    let v1 = _mm_cvtsi32_si128(p(mv[1]));
    let v2 = _mm_cvtsi32_si128(p(mv[2]));
    let v3 = _mm_cvtsi32_si128(p(mv[3]));
    _mm_unpacklo_epi64(_mm_unpacklo_epi32(v0, v1), _mm_unpacklo_epi32(v2, v3))
}

/// 32-bit lane mask: `0xFFFF_FFFF` iff both `|dx| <= 3 && |dy| <= 3`, `0` otherwise.
#[target_feature(enable = "sse2")]
#[inline]
fn mv_eq4(a: __m128i, b: __m128i) -> __m128i {
    _mm_cmpeq_epi32(mv_ge4(a, b), _mm_setzero_si128())
}

#[target_feature(enable = "sse2")]
#[inline]
fn mv_eq4_b(a0: __m128i, b0: __m128i, a1: __m128i, b1: __m128i) -> __m128i {
    _mm_and_si128(mv_eq4(a0, b0), mv_eq4(a1, b1))
}

#[target_feature(enable = "sse2")]
#[inline]
fn transpose_nzc_4x4_sse2(rows: __m128i) -> __m128i {
    let t0 = _mm_unpacklo_epi8(rows, _mm_srli_si128::<8>(rows));
    _mm_unpacklo_epi8(t0, _mm_srli_si128::<8>(t0))
}

#[target_feature(enable = "sse2")]
#[inline]
fn pack_eq4_to_diff01(e0: __m128i, e1: __m128i, e2: __m128i, e3: __m128i) -> __m128i {
    let same = _mm_packs_epi16(_mm_packs_epi32(e0, e1), _mm_packs_epi32(e2, e3));
    _mm_andnot_si128(same, _mm_set1_epi8(1))
}

#[target_feature(enable = "sse2")]
#[inline]
fn pack_eq1_to_diff01_u32(eq: __m128i) -> u32 {
    let p16 = _mm_packs_epi32(eq, eq);
    let p8 = _mm_packs_epi16(p16, p16);
    (!(_mm_cvtsi128_si32(p8) as u32)) & 0x0101_0101
}

#[target_feature(enable = "sse2")]
#[inline]
fn mv_eq4_b_crossed(
    m_lo: u8,
    m_hi: u8,
    a0: __m128i,
    b0: __m128i,
    a1: __m128i,
    b1: __m128i,
) -> __m128i {
    let same_s = mv_eq4_b(a0, b0, a1, b1);
    let same_x = mv_eq4_b(a0, b1, a1, b0);
    let ls = -((m_lo & 1) as i32);
    let hs = -((m_hi & 1) as i32);
    let lx = -(((m_lo >> 1) & 1) as i32);
    let hx = -(((m_hi >> 1) & 1) as i32);
    _mm_or_si128(
        _mm_and_si128(same_s, _mm_setr_epi32(ls, ls, hs, hs)),
        _mm_and_si128(same_x, _mm_setr_epi32(lx, lx, hx, hx)),
    )
}

#[target_feature(enable = "sse2")]
#[inline]
fn ld_mv_rows_and_cols(mv: &[[i16; 2]; 16]) -> ([__m128i; 4], [__m128i; 4]) {
    let flat = mv.as_flattened();
    let r0 = ld8_i16(&flat[0..8]);
    let r1 = ld8_i16(&flat[8..16]);
    let r2 = ld8_i16(&flat[16..24]);
    let r3 = ld8_i16(&flat[24..32]);
    let t0 = _mm_unpacklo_epi32(r0, r1);
    let t1 = _mm_unpackhi_epi32(r0, r1);
    let t2 = _mm_unpacklo_epi32(r2, r3);
    let t3 = _mm_unpackhi_epi32(r2, r3);
    let c0 = _mm_unpacklo_epi64(t0, t2);
    let c1 = _mm_unpackhi_epi64(t0, t2);
    let c2 = _mm_unpacklo_epi64(t1, t3);
    let c3 = _mm_unpackhi_epi64(t1, t3);
    ([r0, r1, r2, r3], [c0, c1, c2, c3])
}

#[target_feature(enable = "sse2")]
#[inline]
fn finalize_inside_4x4(
    nzc: &[i8; 24],
    mv_v_eq: [__m128i; 3],
    mv_h_eq: [__m128i; 3],
    ref_diff_mask: u8,
    bs: &mut [u32; 8],
) -> u32 {
    let rows = ld16(&nzc_word_bytes(nzc));
    let cols = transpose_nzc_4x4_sse2(rows);
    let nh = nzc_term(_mm_srli_si128::<4>(rows), rows);
    let nv = nzc_term(_mm_srli_si128::<4>(cols), cols);
    let rv2 = (if (ref_diff_mask & 1) != 0 { 0x0000_0101u32 } else { 0 })
        | (if (ref_diff_mask & 2) != 0 { 0x0101_0000u32 } else { 0 });
    let rh2 = (if (ref_diff_mask & 4) != 0 { 0x0000_0101u32 } else { 0 })
        | (if (ref_diff_mask & 8) != 0 { 0x0101_0000u32 } else { 0 });
    let zero = _mm_setzero_si128();
    let dv = _mm_or_si128(
        pack_eq4_to_diff01(mv_v_eq[0], mv_v_eq[1], mv_v_eq[2], zero),
        _mm_cvtsi64_si128((rv2 as i64) << 32),
    );
    let dh = _mm_or_si128(
        pack_eq4_to_diff01(mv_h_eq[0], mv_h_eq[1], mv_h_eq[2], zero),
        _mm_cvtsi64_si128((rh2 as i64) << 32),
    );
    let bv = _mm_max_epu8(nv, dv);
    let bh = _mm_max_epu8(nh, dh);
    let vlo = _mm_cvtsi128_si64(bv) as u64;
    let v1 = vlo as u32;
    let v2 = (vlo >> 32) as u32;
    let v3 = _mm_cvtsi128_si32(_mm_srli_si128::<8>(bv)) as u32;
    let hlo = _mm_cvtsi128_si64(bh) as u64;
    let h1 = hlo as u32;
    let h2 = (hlo >> 32) as u32;
    let h3 = _mm_cvtsi128_si32(_mm_srli_si128::<8>(bh)) as u32;
    bs[1] = v1;
    bs[2] = v2;
    bs[3] = v3;
    bs[5] = h1;
    bs[6] = h2;
    bs[7] = h3;
    v1 | v2 | v3 | h1 | h2 | h3
}

#[target_feature(enable = "sse2")]
#[cold]
#[inline(never)]
fn bs_inside_b_4x4_crossed(
    nzc: &[i8; 24],
    mv0: &[[i16; 2]; 16],
    mv1: &[[i16; 2]; 16],
    modes_q: [u8; 4],
    modes_e: [u8; 4],
    bs: &mut [u32; 8],
) -> u32 {
    let (r0, c0) = ld_mv_rows_and_cols(mv0);
    let (r1, c1) = ld_mv_rows_and_cols(mv1);
    let [s0, s1, s2, s3] = modes_q;
    let [m10, m32, m20, m31] = modes_e;
    finalize_inside_4x4(
        nzc,
        [
            mv_eq4_b_crossed(s0, s2, c0[1], c0[0], c1[1], c1[0]),
            mv_eq4_b_crossed(m10, m32, c0[2], c0[1], c1[2], c1[1]),
            mv_eq4_b_crossed(s1, s3, c0[3], c0[2], c1[3], c1[2]),
        ],
        [
            mv_eq4_b_crossed(s0, s1, r0[1], r0[0], r1[1], r1[0]),
            mv_eq4_b_crossed(m20, m31, r0[2], r0[1], r1[2], r1[1]),
            mv_eq4_b_crossed(s2, s3, r0[3], r0[2], r1[3], r1[2]),
        ],
        0,
        bs,
    )
}

simd_entry! {
    #[target_feature(enable = "sse2")]
    fn bs_inside_p_4x4_sse2(
        nzc: &[i8; 24],
        mv: &[[i16; 2]; 16],
        ref_diff_mask: u8,
        bs: &mut [u32; 8],
        _token: Sse2Token,
    ) -> u32 {
        let ([r0, r1, r2, r3], [c0, c1, c2, c3]) = ld_mv_rows_and_cols(mv);
        finalize_inside_4x4(
            nzc,
            [mv_eq4(c1, c0), mv_eq4(c2, c1), mv_eq4(c3, c2)],
            [mv_eq4(r1, r0), mv_eq4(r2, r1), mv_eq4(r3, r2)],
            ref_diff_mask,
            bs,
        )
    }

    #[target_feature(enable = "sse2")]
    fn bs_inside_b_4x4_sse2(
        nzc: &[i8; 24],
        mv0: &[[i16; 2]; 16],
        mv1: &[[i16; 2]; 16],
        modes_q: [u8; 4],
        modes_e: [u8; 4],
        bs: &mut [u32; 8],
        _token: Sse2Token,
    ) -> u32 {
        let any_m = modes_q[0]
            | modes_q[1]
            | modes_q[2]
            | modes_q[3]
            | modes_e[0]
            | modes_e[1]
            | modes_e[2]
            | modes_e[3];
        if (any_m & 2) != 0 {
            return bs_inside_b_4x4_crossed(nzc, mv0, mv1, modes_q, modes_e, bs);
        }
        let (r0, c0) = ld_mv_rows_and_cols(mv0);
        let (r1, c1) = ld_mv_rows_and_cols(mv1);
        let [m10, m32, m20, m31] = modes_e;
        let ref_diff = ((m10 == 0) as u8)
            | (((m32 == 0) as u8) << 1)
            | (((m20 == 0) as u8) << 2)
            | (((m31 == 0) as u8) << 3);
        finalize_inside_4x4(
            nzc,
            [
                mv_eq4_b(c0[1], c0[0], c1[1], c1[0]),
                mv_eq4_b(c0[2], c0[1], c1[2], c1[1]),
                mv_eq4_b(c0[3], c0[2], c1[3], c1[2]),
            ],
            [
                mv_eq4_b(r0[1], r0[0], r1[1], r1[0]),
                mv_eq4_b(r0[2], r0[1], r1[2], r1[1]),
                mv_eq4_b(r0[3], r0[2], r1[3], r1[2]),
            ],
            ref_diff,
            bs,
        )
    }
}

#[inline(always)]
pub(crate) fn bs_inside_p_4x4(
    nzc: &[i8; 24],
    mv: &[[i16; 2]; 16],
    ref_diff_mask: u8,
    bs: &mut [u32; 8],
) -> u32 {
    bs_inside_p_4x4_sse2(nzc, mv, ref_diff_mask, bs, sse2_token())
}

#[inline(always)]
pub(crate) fn bs_inside_b_4x4(
    nzc: &[i8; 24],
    mv0: &[[i16; 2]; 16],
    mv1: &[[i16; 2]; 16],
    modes_q: [u8; 4],
    modes_e: [u8; 4],
    bs: &mut [u32; 8],
) -> u32 {
    bs_inside_b_4x4_sse2(nzc, mv0, mv1, modes_q, modes_e, bs, sse2_token())
}

#[target_feature(enable = "sse2")]
#[cold]
#[inline(never)]
fn bs_mv4_diff_b_crossed(
    m_lo: u8,
    m_hi: u8,
    a0: [[i16; 2]; 4],
    b0: [[i16; 2]; 4],
    a1: [[i16; 2]; 4],
    b1: [[i16; 2]; 4],
) -> u32 {
    pack_eq1_to_diff01_u32(mv_eq4_b_crossed(
        m_lo,
        m_hi,
        ld_mv4_pair(&a0),
        ld_mv4_pair(&b0),
        ld_mv4_pair(&a1),
        ld_mv4_pair(&b1),
    ))
}

simd_entry! {
    #[target_feature(enable = "sse2")]
    fn bs_mv4_diff_p_sse2(a: [[i16; 2]; 4], b: [[i16; 2]; 4], _token: Sse2Token) -> u32 {
        pack_eq1_to_diff01_u32(mv_eq4(ld_mv4_pair(&a), ld_mv4_pair(&b)))
    }

    #[target_feature(enable = "sse2")]
    fn bs_mv4_diff_b_sse2(
        m_lo: u8,
        m_hi: u8,
        a0: [[i16; 2]; 4],
        b0: [[i16; 2]; 4],
        a1: [[i16; 2]; 4],
        b1: [[i16; 2]; 4],
        _token: Sse2Token,
    ) -> u32 {
        if ((m_lo | m_hi) & 2) != 0 {
            return bs_mv4_diff_b_crossed(m_lo, m_hi, a0, b0, a1, b1);
        }
        let eq = mv_eq4_b(
            ld_mv4_pair(&a0),
            ld_mv4_pair(&b0),
            ld_mv4_pair(&a1),
            ld_mv4_pair(&b1),
        );
        let mut diff = pack_eq1_to_diff01_u32(eq);
        if m_lo == 0 {
            diff |= 0x0000_0101;
        }
        if m_hi == 0 {
            diff |= 0x0101_0000;
        }
        diff
    }
}

#[inline(always)]
pub(crate) fn bs_mv4_diff_p(a: [[i16; 2]; 4], b: [[i16; 2]; 4]) -> u32 {
    bs_mv4_diff_p_sse2(a, b, sse2_token())
}

#[inline(always)]
pub(crate) fn bs_mv4_diff_b(
    m_lo: u8,
    m_hi: u8,
    a0: [[i16; 2]; 4],
    b0: [[i16; 2]; 4],
    a1: [[i16; 2]; 4],
    b1: [[i16; 2]; 4],
) -> u32 {
    bs_mv4_diff_b_sse2(m_lo, m_hi, a0, b0, a1, b1, sse2_token())
}

simd_entry! {
    #[target_feature(enable = "sse2")]
    fn bs_inside_nzc_4x4_sse2(
        nzc: &[i8; 24],
        bs_v0: u32,
        bs_h0: u32,
        bs: &mut [u32; 8],
        _token: Sse2Token,
    ) -> u32 {
        let rows = ld16(&nzc_word_bytes(nzc));
        let is_zero = _mm_cmpeq_epi8(rows, _mm_setzero_si128());
        if _mm_movemask_epi8(is_zero) == 0xFFFF {
            if (bs_v0 | bs_h0) != 0 {
                *bs = [bs_v0, 0, 0, 0, bs_h0, 0, 0, 0];
            }
            return 0;
        }
        let cols = transpose_nzc_4x4_sse2(rows);
        let nh = _mm_andnot_si128(
            _mm_and_si128(is_zero, _mm_srli_si128::<4>(is_zero)),
            _mm_set1_epi8(2),
        );
        let nv = nzc_term(_mm_srli_si128::<4>(cols), cols);
        let vlo = _mm_cvtsi128_si64(nv) as u64;
        let hlo = _mm_cvtsi128_si64(nh) as u64;
        let h1 = hlo as u32;
        let h3 = _mm_cvtsi128_si32(_mm_srli_si128::<8>(nh)) as u32;
        *bs = [
            bs_v0,
            vlo as u32,
            (vlo >> 32) as u32,
            _mm_cvtsi128_si32(_mm_srli_si128::<8>(nv)) as u32,
            bs_h0,
            h1,
            (hlo >> 32) as u32,
            h3,
        ];
        h1 | h3
    }
}

#[inline(always)]
pub(crate) fn bs_inside_nzc_4x4(
    nzc: &[i8; 24],
    bs_v0: u32,
    bs_h0: u32,
    bs: &mut [u32; 8],
) -> u32 {
    bs_inside_nzc_4x4_sse2(nzc, bs_v0, bs_h0, bs, sse2_token())
}

// ============================================================================
// Unit Tests & Parity Verification
// ============================================================================

#[cfg(test)]
mod tests {
    use super::super::lanes::{to8, to16};
    use super::*;
    use crate::safe::plane::PaddedPlane;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum EdgeProfile {
        /// Every lane has a smooth step (`p ~ 124 +/- 1`, `q ~ 132 +/- 1`): guarantees
        /// `|p0 - q0| in 6..=10`, `|p1 - p0| <= 2`, `|p2 - p0| <= 2`, so every lane trips
        /// when `alpha >= 12` and `beta >= 4`, while `alpha == 24` (`(alpha >> 2) + 2 == 8`)
        /// exercises both strong (`< 8`) and weak (`>= 8`) `eq4` filtering within one edge.
        SmoothStep,
        /// Only the low half of the edge (`t < half_lanes`) is smooth; the high half has
        /// `|p1 - p0| == 60` so `beta <= 18` gates `mod_hi` off.
        LowHalfOnly,
        /// Symmetric twin of `LowHalfOnly`: gates `mod_lo` off at `beta <= 18`.
        HighHalfOnly,
        /// Steep sawtooth across every lane (`|p1 - p0| == 60`), for gating a whole plane
        /// off at `beta <= 18` in two-plane chroma tests.
        SteepAll,
        /// Per-lane mix of `[0, 255]` clamping extremes, asymmetric `p2`/`q2` inner-gate
        /// failures, and `|p0 - q0| in {254, 255}` boundary values at `alpha == 255`.
        MixedAndExtremes,
    }

    fn sample_hash(x: isize, y: isize, seed: u64) -> u64 {
        let mut z = seed
            ^ (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (y as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[allow(clippy::too_many_arguments)]
    fn make_edge_plane(
        w: usize,
        h: usize,
        pad: usize,
        stride: usize,
        anchor_x: isize,
        anchor_y: isize,
        edge_len: isize,
        is_horiz: bool,
        profile: EdgeProfile,
        seed: u64,
    ) -> PaddedPlane {
        let mut p = PaddedPlane::new(w, h, pad, stride);
        let half = edge_len / 2;
        for y in -(pad as isize)..(h + pad) as isize {
            for x in -(pad as isize)..(w + pad) as isize {
                let (t, d) = if is_horiz {
                    (x - anchor_x, y - anchor_y)
                } else {
                    (y - anchor_y, x - anchor_x)
                };
                let jitter = (sample_hash(x, y, seed) % 3) as i32 - 1;
                let smooth = (if d < 0 { 124 } else { 132 } + jitter) as u8;
                let steep = if (d & 1) == 0 { 40u8 } else { 100u8 };
                let val = match profile {
                    EdgeProfile::SmoothStep => smooth,
                    EdgeProfile::LowHalfOnly => {
                        if t >= 0 && t < half {
                            smooth
                        } else {
                            steep
                        }
                    }
                    EdgeProfile::HighHalfOnly => {
                        if t >= half && t < edge_len {
                            smooth
                        } else {
                            steep
                        }
                    }
                    EdgeProfile::SteepAll => steep,
                    EdgeProfile::MixedAndExtremes => match t.rem_euclid(8) {
                        // Near-0 negative delta (`q0 < p0`).
                        0 => {
                            if d < 0 {
                                2
                            } else {
                                0
                            }
                        }
                        // Near-0 positive step.
                        1 => match d {
                            ..-1 => 0,
                            -1 => 1,
                            0 => 9,
                            _ => 10,
                        },
                        // Near-255 positive step.
                        2 => match d {
                            ..-1 => 254,
                            -1 => 253,
                            _ => 255,
                        },
                        // Near-255 negative step.
                        3 => match d {
                            ..-1 => 255,
                            -1 => 254,
                            0 => 244,
                            _ => 243,
                        },
                        // Outer gate passes, `|p2 - p0| == 25` fails `cond_p2p0` at beta <= 18.
                        4 => match d {
                            -3 => 99,
                            ..-1 => 124,
                            -1 => 124,
                            _ => 132,
                        },
                        // Outer gate passes, `|q2 - q0| == 25` fails `cond_q2q0` at beta <= 18.
                        5 => match d {
                            ..0 => 124,
                            0 | 1 => 132,
                            2 => 157,
                            _ => 132,
                        },
                        // `|p0 - q0| == 254`: passes `< 255`, fails `< 254`.
                        6 => {
                            if d < 0 {
                                1
                            } else {
                                255
                            }
                        }
                        // `|p0 - q0| == 255`: fails even `< 255`.
                        _ => {
                            if d < 0 {
                                0
                            } else {
                                255
                            }
                        }
                    },
                };
                p.set(x, y, val);
            }
        }
        p
    }

    #[test]
    fn test_deblock_luma_lt4_parity() {
        let stride = 64;
        for is_horiz in [true, false] {
            let (step_x, step_y) = if is_horiz {
                (stride as isize, 1)
            } else {
                (1, stride as isize)
            };
            let base = make_edge_plane(
                32,
                32,
                16,
                stride,
                8,
                8,
                16,
                is_horiz,
                EdgeProfile::SmoothStep,
                0x1111,
            );
            let mut plane_scalar = base.clone();
            let mut plane_simd = base.clone();

            let alpha = 20;
            let beta = 12;
            let tc = [2i8, 3, 1, 4];

            deblock_luma_lt4_scalar(
                &mut plane_scalar.cursor_mut(8, 8),
                step_x,
                step_y,
                alpha,
                beta,
                &tc,
            );

            deblock_luma_lt4(
                &mut plane_simd.cursor_mut(8, 8),
                step_x,
                step_y,
                alpha,
                beta,
                &tc,
            );

            assert_ne!(
                plane_scalar.as_slice(),
                base.as_slice(),
                "luma lt4 never fired horiz={is_horiz}"
            );
            assert_eq!(
                plane_scalar.as_slice(),
                plane_simd.as_slice(),
                "luma lt4 mismatch horiz={is_horiz}"
            );
        }
    }

    #[test]
    fn test_deblock_luma_eq4_parity() {
        let stride = 64;
        for is_horiz in [true, false] {
            let (step_x, step_y) = if is_horiz {
                (stride as isize, 1)
            } else {
                (1, stride as isize)
            };
            let base = make_edge_plane(
                32,
                32,
                16,
                stride,
                8,
                8,
                16,
                is_horiz,
                EdgeProfile::SmoothStep,
                0x2222,
            );
            let mut plane_scalar = base.clone();
            let mut plane_simd = base.clone();

            let alpha = 24;
            let beta = 15;

            deblock_luma_eq4_scalar(
                &mut plane_scalar.cursor_mut(8, 8),
                step_x,
                step_y,
                alpha,
                beta,
            );
            deblock_luma_eq4(
                &mut plane_simd.cursor_mut(8, 8),
                step_x,
                step_y,
                alpha,
                beta,
            );

            assert_ne!(
                plane_scalar.as_slice(),
                base.as_slice(),
                "luma eq4 never fired horiz={is_horiz}"
            );
            assert_eq!(
                plane_scalar.as_slice(),
                plane_simd.as_slice(),
                "luma eq4 mismatch horiz={is_horiz}"
            );
        }
    }

    #[test]
    fn test_deblock_chroma_lt4_parity() {
        let stride = 32;
        for is_horiz in [true, false] {
            let (step_x, step_y) = if is_horiz {
                (stride as isize, 1)
            } else {
                (1, stride as isize)
            };
            let cb_base = make_edge_plane(
                16,
                16,
                8,
                stride,
                4,
                4,
                8,
                is_horiz,
                EdgeProfile::SmoothStep,
                0x3333,
            );
            let cr_base = make_edge_plane(
                16,
                16,
                8,
                stride,
                4,
                4,
                8,
                is_horiz,
                EdgeProfile::SmoothStep,
                0x4444,
            );
            let mut cb_scalar = cb_base.clone();
            let mut cr_scalar = cr_base.clone();
            let mut cb_simd = cb_base.clone();
            let mut cr_simd = cr_base.clone();

            let alpha = 18;
            let beta = 10;
            let tc = [1i8, 2, 0, 3];

            deblock_chroma_lt4_scalar(
                &mut cb_scalar.cursor_mut(4, 4),
                &mut cr_scalar.cursor_mut(4, 4),
                step_x,
                step_y,
                alpha,
                beta,
                &tc,
            );

            deblock_chroma_lt4(
                &mut cb_simd.cursor_mut(4, 4),
                &mut cr_simd.cursor_mut(4, 4),
                step_x,
                step_y,
                alpha,
                beta,
                &tc,
            );

            assert_ne!(
                cb_scalar.as_slice(),
                cb_base.as_slice(),
                "cb lt4 never fired horiz={is_horiz}"
            );
            assert_ne!(
                cr_scalar.as_slice(),
                cr_base.as_slice(),
                "cr lt4 never fired horiz={is_horiz}"
            );
            assert_eq!(
                cb_scalar.as_slice(),
                cb_simd.as_slice(),
                "cb lt4 mismatch horiz={is_horiz}"
            );
            assert_eq!(
                cr_scalar.as_slice(),
                cr_simd.as_slice(),
                "cr lt4 mismatch horiz={is_horiz}"
            );
        }
    }

    #[test]
    fn test_deblock_chroma_eq4_parity() {
        let stride = 32;
        for is_horiz in [true, false] {
            let (step_x, step_y) = if is_horiz {
                (stride as isize, 1)
            } else {
                (1, stride as isize)
            };
            let cb_base = make_edge_plane(
                16,
                16,
                8,
                stride,
                4,
                4,
                8,
                is_horiz,
                EdgeProfile::SmoothStep,
                0x5555,
            );
            let cr_base = make_edge_plane(
                16,
                16,
                8,
                stride,
                4,
                4,
                8,
                is_horiz,
                EdgeProfile::SmoothStep,
                0x6666,
            );
            let mut cb_scalar = cb_base.clone();
            let mut cr_scalar = cr_base.clone();
            let mut cb_simd = cb_base.clone();
            let mut cr_simd = cr_base.clone();

            let alpha = 22;
            let beta = 14;

            deblock_chroma_eq4_scalar(
                &mut cb_scalar.cursor_mut(4, 4),
                &mut cr_scalar.cursor_mut(4, 4),
                step_x,
                step_y,
                alpha,
                beta,
            );

            deblock_chroma_eq4(
                &mut cb_simd.cursor_mut(4, 4),
                &mut cr_simd.cursor_mut(4, 4),
                step_x,
                step_y,
                alpha,
                beta,
            );

            assert_ne!(
                cb_scalar.as_slice(),
                cb_base.as_slice(),
                "cb eq4 never fired horiz={is_horiz}"
            );
            assert_ne!(
                cr_scalar.as_slice(),
                cr_base.as_slice(),
                "cr eq4 never fired horiz={is_horiz}"
            );
            assert_eq!(
                cb_scalar.as_slice(),
                cb_simd.as_slice(),
                "cb eq4 mismatch horiz={is_horiz}"
            );
            assert_eq!(
                cr_scalar.as_slice(),
                cr_simd.as_slice(),
                "cr eq4 mismatch horiz={is_horiz}"
            );
        }
    }

    /// The single-plane pair the decoder takes when Cb and Cr have different QPs, over
    /// a small grid that includes the zero and negative `tc` gating whole lines off.
    #[test]
    fn test_deblock_chroma_42_parity() {
        let stride = 32;
        let tcs: [[i8; 4]; 5] = [
            [-1, -1, -1, -1],
            [0, 0, 0, 0],
            [-1, 0, 1, 2],
            [1, 2, 0, 3],
            [25, 25, 25, 25],
        ];
        for is_horiz in [true, false] {
            let (step_x, step_y) = if is_horiz {
                (stride as isize, 1)
            } else {
                (1, stride as isize)
            };
            let base = make_edge_plane(
                16,
                16,
                8,
                stride,
                4,
                4,
                8,
                is_horiz,
                EdgeProfile::SmoothStep,
                0x7777,
            );
            for &alpha in &[0i32, 18, 90, 255] {
                for &beta in &[0i32, 10, 18] {
                    for tc in &tcs {
                        let mut a = base.clone();
                        let mut b = base.clone();
                        deblock_chroma_lt42_scalar(
                            &mut a.cursor_mut(4, 4),
                            step_x,
                            step_y,
                            alpha,
                            beta,
                            tc,
                        );
                        deblock_chroma_lt42(
                            &mut b.cursor_mut(4, 4),
                            step_x,
                            step_y,
                            alpha,
                            beta,
                            tc,
                        );
                        if alpha >= 12 && beta >= 4 && tc.iter().any(|&t| t > 0) {
                            assert_ne!(
                                a.as_slice(),
                                base.as_slice(),
                                "chroma lt42 never fired alpha={alpha} beta={beta} tc={tc:?} horiz={is_horiz}"
                            );
                        } else if alpha == 0 || beta == 0 || tc.iter().all(|&t| t <= 0) {
                            assert_eq!(
                                a.as_slice(),
                                base.as_slice(),
                                "chroma lt42 unexpectedly fired alpha={alpha} beta={beta} tc={tc:?} horiz={is_horiz}"
                            );
                        }
                        assert_eq!(
                            a.as_slice(),
                            b.as_slice(),
                            "chroma lt42 alpha={alpha} beta={beta} tc={tc:?} horiz={is_horiz}"
                        );
                    }

                    let mut a = base.clone();
                    let mut b = base.clone();
                    deblock_chroma_eq42_scalar(
                        &mut a.cursor_mut(4, 4),
                        step_x,
                        step_y,
                        alpha,
                        beta,
                    );
                    deblock_chroma_eq42(&mut b.cursor_mut(4, 4), step_x, step_y, alpha, beta);
                    if alpha >= 12 && beta >= 4 {
                        assert_ne!(
                            a.as_slice(),
                            base.as_slice(),
                            "chroma eq42 never fired alpha={alpha} beta={beta} horiz={is_horiz}"
                        );
                    } else if alpha == 0 || beta == 0 {
                        assert_eq!(
                            a.as_slice(),
                            base.as_slice(),
                            "chroma eq42 unexpectedly fired alpha={alpha} beta={beta} horiz={is_horiz}"
                        );
                    }
                    assert_eq!(
                        a.as_slice(),
                        b.as_slice(),
                        "chroma eq42 alpha={alpha} beta={beta} horiz={is_horiz}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_bs_calc_parity() {
        use crate::encoder::deblocking::bs_calc_scalar;

        let mut seed = 0x123456789abcdef0u64;
        let mut rng = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };

        for _ in 0..1000 {
            let mut cur_nzc = [0i8; 24];
            for x in cur_nzc.iter_mut() {
                *x = if (rng() % 3) == 0 {
                    (rng() % 16) as i8
                } else {
                    0
                };
            }
            let mut cur_mv = [SMVUnitXY { iMvX: 0, iMvY: 0 }; 16];
            for m in cur_mv.iter_mut() {
                m.iMvX = (rng() as i16) % 100;
                m.iMvY = (rng() as i16) % 100;
            }

            let has_left = (rng() % 2) != 0;
            let mut left_nzc = [0i8; 24];
            let mut left_mv = [SMVUnitXY { iMvX: 0, iMvY: 0 }; 16];
            let left = if has_left {
                for x in left_nzc.iter_mut() {
                    *x = if (rng() % 3) == 0 {
                        (rng() % 16) as i8
                    } else {
                        0
                    };
                }
                for m in left_mv.iter_mut() {
                    m.iMvX = (rng() as i16) % 100;
                    m.iMvY = (rng() as i16) % 100;
                }
                Some((&left_nzc, &left_mv))
            } else {
                None
            };

            let has_top = (rng() % 2) != 0;
            let mut top_nzc = [0i8; 24];
            let mut top_mv = [SMVUnitXY { iMvX: 0, iMvY: 0 }; 16];
            let top = if has_top {
                for x in top_nzc.iter_mut() {
                    *x = if (rng() % 3) == 0 {
                        (rng() % 16) as i8
                    } else {
                        0
                    };
                }
                for m in top_mv.iter_mut() {
                    m.iMvX = (rng() as i16) % 100;
                    m.iMvY = (rng() as i16) % 100;
                }
                Some((&top_nzc, &top_mv))
            } else {
                None
            };

            let inside_masks = [0x00, 0x02, 0xFF];
            let inside = inside_masks[(rng() % 3) as usize];

            let mut bs_expected = [[[0u8; 4]; 4]; 2];
            let mut bs_actual = [[[0u8; 4]; 4]; 2];

            bs_calc_scalar(&cur_nzc, &cur_mv, left, top, inside, &mut bs_expected);
            bs_calc(&cur_nzc, &cur_mv, left, top, inside, &mut bs_actual);

            assert_eq!(bs_actual, bs_expected, "bs_calc mismatch");
        }
    }

    simd_entry! {
        #[target_feature(enable = "sse2")]
        fn check_transpose_16x8_roundtrip(rows: &[[u8; 8]; 16], _token: Sse2Token) {
            let r0 = _mm_set_epi64x(i64::from_ne_bytes(rows[8]), i64::from_ne_bytes(rows[0]));
            let r1 = _mm_set_epi64x(i64::from_ne_bytes(rows[9]), i64::from_ne_bytes(rows[1]));
            let r2 = _mm_set_epi64x(i64::from_ne_bytes(rows[10]), i64::from_ne_bytes(rows[2]));
            let r3 = _mm_set_epi64x(i64::from_ne_bytes(rows[11]), i64::from_ne_bytes(rows[3]));
            let r4 = _mm_set_epi64x(i64::from_ne_bytes(rows[12]), i64::from_ne_bytes(rows[4]));
            let r5 = _mm_set_epi64x(i64::from_ne_bytes(rows[13]), i64::from_ne_bytes(rows[5]));
            let r6 = _mm_set_epi64x(i64::from_ne_bytes(rows[14]), i64::from_ne_bytes(rows[6]));
            let r7 = _mm_set_epi64x(i64::from_ne_bytes(rows[15]), i64::from_ne_bytes(rows[7]));

            let (c0, c1, c2, c3, c4, c5, c6, c7) =
                transpose_16x8_u8!(r0, r1, r2, r3, r4, r5, r6, r7);

            let cols = [c0, c1, c2, c3, c4, c5, c6, c7];
            for x in 0..8 {
                let col_arr = to16(cols[x]);
                for y in 0..16 {
                    assert_eq!(col_arr[y], rows[y][x], "mismatch at col {x}, row {y}");
                }
            }

            let (r0_out, r1_out, r2_out, r3_out, r4_out, r5_out, r6_out, r7_out) =
                transpose_16x8_u8!(c0, c1, c2, c3, c4, c5, c6, c7);

            let r_outs = [
                r0_out, r1_out, r2_out, r3_out, r4_out, r5_out, r6_out, r7_out,
            ];
            for i in 0..8 {
                let b_lo = to8(r_outs[i]);
                let b_hi = to8(_mm_srli_si128(r_outs[i], 8));
                assert_eq!(b_lo, rows[i], "roundtrip mismatch at row {i}");
                assert_eq!(b_hi, rows[i + 8], "roundtrip mismatch at row {}", i + 8);
            }
        }

        #[target_feature(enable = "sse2")]
        fn check_transpose_chroma_4x8(
            cb_rows: &[[u8; 4]; 8],
            cr_rows: &[[u8; 4]; 8],
            _token: Sse2Token,
        ) {
            let r0 = _mm_setr_epi32(
                u32::from_ne_bytes(cb_rows[0]) as i32,
                u32::from_ne_bytes(cr_rows[0]) as i32,
                0,
                0,
            );
            let r1 = _mm_setr_epi32(
                u32::from_ne_bytes(cb_rows[1]) as i32,
                u32::from_ne_bytes(cr_rows[1]) as i32,
                0,
                0,
            );
            let r2 = _mm_setr_epi32(
                u32::from_ne_bytes(cb_rows[2]) as i32,
                u32::from_ne_bytes(cr_rows[2]) as i32,
                0,
                0,
            );
            let r3 = _mm_setr_epi32(
                u32::from_ne_bytes(cb_rows[3]) as i32,
                u32::from_ne_bytes(cr_rows[3]) as i32,
                0,
                0,
            );
            let r4 = _mm_setr_epi32(
                u32::from_ne_bytes(cb_rows[4]) as i32,
                u32::from_ne_bytes(cr_rows[4]) as i32,
                0,
                0,
            );
            let r5 = _mm_setr_epi32(
                u32::from_ne_bytes(cb_rows[5]) as i32,
                u32::from_ne_bytes(cr_rows[5]) as i32,
                0,
                0,
            );
            let r6 = _mm_setr_epi32(
                u32::from_ne_bytes(cb_rows[6]) as i32,
                u32::from_ne_bytes(cr_rows[6]) as i32,
                0,
                0,
            );
            let r7 = _mm_setr_epi32(
                u32::from_ne_bytes(cb_rows[7]) as i32,
                u32::from_ne_bytes(cr_rows[7]) as i32,
                0,
                0,
            );

            let (t0, t1, t2, t3) = transpose_chroma_4x8_u8(r0, r1, r2, r3, r4, r5, r6, r7);

            let cols = [t0, t1, t2, t3];
            for x in 0..4 {
                let col_arr = to16(cols[x]);
                for y in 0..8 {
                    assert_eq!(col_arr[y], cb_rows[y][x], "cb mismatch at col {x}, row {y}");
                    assert_eq!(
                        col_arr[y + 8],
                        cr_rows[y][x],
                        "cr mismatch at col {x}, row {y}"
                    );
                }
            }

            let cb_pairs = _mm_unpacklo_epi8(t1, t2);
            let cr_pairs = _mm_unpackhi_epi8(t1, t2);
            let mut out_cb = [[0u8; 2]; 8];
            let mut out_cr = [[0u8; 2]; 8];
            st16(out_cb.as_flattened_mut(), cb_pairs);
            st16(out_cr.as_flattened_mut(), cr_pairs);
            for y in 0..8 {
                assert_eq!(
                    out_cb[y],
                    [cb_rows[y][1], cb_rows[y][2]],
                    "out_cb mismatch at row {y}"
                );
                assert_eq!(
                    out_cr[y],
                    [cr_rows[y][1], cr_rows[y][2]],
                    "out_cr mismatch at row {y}"
                );
            }
        }
    }

    #[test]
    fn test_transpose_16x8_roundtrip() {
        let mut rows = [[0u8; 8]; 16];
        for y in 0..16 {
            for x in 0..8 {
                rows[y][x] = (y * 13 + x * 7 + 42) as u8;
            }
        }
        check_transpose_16x8_roundtrip(&rows, sse2_token());
    }

    #[test]
    fn test_transpose_chroma_4x8() {
        let mut cb_rows = [[0u8; 4]; 8];
        let mut cr_rows = [[0u8; 4]; 8];
        for y in 0..8 {
            for x in 0..4 {
                cb_rows[y][x] = (y * 5 + x * 3 + 10) as u8;
                cr_rows[y][x] = (y * 9 + x * 11 + 50) as u8;
            }
        }
        check_transpose_chroma_4x8(&cb_rows, &cr_rows, sse2_token());
    }

    #[test]
    fn test_deblock_edge_masks_parity() {
        let luma_stride = 64usize;
        let luma_center = 20 * luma_stride + 16; // anchor (0, 4) with pad = 16
        let chroma_stride = 32usize;
        let chroma_center = 12 * chroma_stride + 12; // anchor (4, 4) with pad = 8

        let tcs: [[i8; 4]; 7] = [
            [-1, -1, -1, -1],
            [0, 0, 0, 0],
            [-1, 2, -1, 0],
            [0, 0, -1, 3],
            [3, -1, 0, 4],
            [2, 3, 1, 4],
            [25, 25, 25, 25],
        ];
        let profiles = [
            EdgeProfile::SmoothStep,
            EdgeProfile::LowHalfOnly,
            EdgeProfile::HighHalfOnly,
            EdgeProfile::MixedAndExtremes,
        ];
        let alphas = [0i32, 4, 18, 24, 128, 255];
        let betas = [0i32, 3, 6, 12, 18, 255];

        for is_horiz in [true, false] {
            let (l_step_x, l_step_y) = if is_horiz {
                (luma_stride as isize, 1)
            } else {
                (1, luma_stride as isize)
            };
            let (c_step_x, c_step_y) = if is_horiz {
                (chroma_stride as isize, 1)
            } else {
                (1, chroma_stride as isize)
            };

            for profile in profiles {
                let luma_base =
                    make_edge_plane(32, 32, 16, luma_stride, 0, 4, 16, is_horiz, profile, 0x8888)
                        .as_slice()
                        .to_vec();

                let (cb_prof, cr_prof) = match profile {
                    EdgeProfile::LowHalfOnly => (EdgeProfile::SmoothStep, EdgeProfile::SteepAll),
                    EdgeProfile::HighHalfOnly => (EdgeProfile::SteepAll, EdgeProfile::SmoothStep),
                    other => (other, other),
                };
                let cb_base =
                    make_edge_plane(16, 16, 8, chroma_stride, 4, 4, 8, is_horiz, cb_prof, 0x9999)
                        .as_slice()
                        .to_vec();
                let cr_base =
                    make_edge_plane(16, 16, 8, chroma_stride, 4, 4, 8, is_horiz, cr_prof, 0xaaaa)
                        .as_slice()
                        .to_vec();
                let c42_base =
                    make_edge_plane(16, 16, 8, chroma_stride, 4, 4, 8, is_horiz, profile, 0xbbbb)
                        .as_slice()
                        .to_vec();

                for &alpha in &alphas {
                    for &beta in &betas {
                        let smooth_live =
                            profile == EdgeProfile::SmoothStep && alpha >= 12 && beta >= 4;

                        for tc in &tcs {
                            // 1. Luma lt4
                            let mut a = luma_base.clone();
                            let mut b = luma_base.clone();
                            deblock_luma_lt4_scalar(
                                &mut PlaneCursorMut::new(&mut a, luma_center, luma_stride),
                                l_step_x,
                                l_step_y,
                                alpha,
                                beta,
                                tc,
                            );
                            deblock_luma_lt4(
                                &mut PlaneCursorMut::new(&mut b, luma_center, luma_stride),
                                l_step_x,
                                l_step_y,
                                alpha,
                                beta,
                                tc,
                            );
                            if smooth_live && tc.iter().any(|&t| t >= 0) {
                                assert_ne!(
                                    a, luma_base,
                                    "luma lt4 never fired alpha={alpha} beta={beta} tc={tc:?} horiz={is_horiz}"
                                );
                            } else if alpha == 0 || beta == 0 || tc.iter().all(|&t| t < 0) {
                                assert_eq!(a, luma_base, "luma lt4 unexpectedly fired");
                            }
                            assert_eq!(a, b, "luma lt4 span_mut mismatch ({profile:?})");

                            // 2. Two-plane chroma lt4
                            let (mut cba, mut cra) = (cb_base.clone(), cr_base.clone());
                            let (mut cbb, mut crb) = (cb_base.clone(), cr_base.clone());
                            deblock_chroma_lt4_scalar(
                                &mut PlaneCursorMut::new(&mut cba, chroma_center, chroma_stride),
                                &mut PlaneCursorMut::new(&mut cra, chroma_center, chroma_stride),
                                c_step_x,
                                c_step_y,
                                alpha,
                                beta,
                                tc,
                            );
                            deblock_chroma_lt4(
                                &mut PlaneCursorMut::new(&mut cbb, chroma_center, chroma_stride),
                                &mut PlaneCursorMut::new(&mut crb, chroma_center, chroma_stride),
                                c_step_x,
                                c_step_y,
                                alpha,
                                beta,
                                tc,
                            );
                            if alpha >= 12 && beta >= 4 && beta <= 18 && tc.iter().any(|&t| t > 0) {
                                match profile {
                                    EdgeProfile::SmoothStep => {
                                        assert_ne!(cba, cb_base, "cb lt4 never fired");
                                        assert_ne!(cra, cr_base, "cr lt4 never fired");
                                    }
                                    EdgeProfile::LowHalfOnly => {
                                        assert_ne!(cba, cb_base, "cb lt4 low-half never fired");
                                        assert_eq!(cra, cr_base, "cr lt4 should stay gated off");
                                    }
                                    EdgeProfile::HighHalfOnly => {
                                        assert_eq!(cba, cb_base, "cb lt4 should stay gated off");
                                        assert_ne!(cra, cr_base, "cr lt4 high-half never fired");
                                    }
                                    _ => {}
                                }
                            } else if alpha == 0 || beta == 0 || tc.iter().all(|&t| t <= 0) {
                                assert_eq!(cba, cb_base);
                                assert_eq!(cra, cr_base);
                            }
                            assert_eq!(cba, cbb, "cb lt4 span_mut mismatch ({profile:?})");
                            assert_eq!(cra, crb, "cr lt4 span_mut mismatch ({profile:?})");

                            // 3. Single-plane chroma lt42
                            let mut a = c42_base.clone();
                            let mut b = c42_base.clone();
                            deblock_chroma_lt42_scalar(
                                &mut PlaneCursorMut::new(&mut a, chroma_center, chroma_stride),
                                c_step_x,
                                c_step_y,
                                alpha,
                                beta,
                                tc,
                            );
                            deblock_chroma_lt42(
                                &mut PlaneCursorMut::new(&mut b, chroma_center, chroma_stride),
                                c_step_x,
                                c_step_y,
                                alpha,
                                beta,
                                tc,
                            );
                            if smooth_live && tc.iter().any(|&t| t > 0) {
                                assert_ne!(a, c42_base, "chroma lt42 never fired");
                            } else if alpha == 0 || beta == 0 || tc.iter().all(|&t| t <= 0) {
                                assert_eq!(a, c42_base, "chroma lt42 unexpectedly fired");
                            }
                            assert_eq!(a, b, "chroma lt42 span_mut mismatch ({profile:?})");
                        }

                        // 4. Luma eq4
                        let mut a = luma_base.clone();
                        let mut b = luma_base.clone();
                        deblock_luma_eq4_scalar(
                            &mut PlaneCursorMut::new(&mut a, luma_center, luma_stride),
                            l_step_x,
                            l_step_y,
                            alpha,
                            beta,
                        );
                        deblock_luma_eq4(
                            &mut PlaneCursorMut::new(&mut b, luma_center, luma_stride),
                            l_step_x,
                            l_step_y,
                            alpha,
                            beta,
                        );
                        if smooth_live {
                            assert_ne!(a, luma_base, "luma eq4 never fired");
                        } else if alpha == 0 || beta == 0 {
                            assert_eq!(a, luma_base, "luma eq4 unexpectedly fired");
                        }
                        assert_eq!(a, b, "luma eq4 span_mut mismatch ({profile:?})");

                        // 5. Two-plane chroma eq4
                        let (mut cba, mut cra) = (cb_base.clone(), cr_base.clone());
                        let (mut cbb, mut crb) = (cb_base.clone(), cr_base.clone());
                        deblock_chroma_eq4_scalar(
                            &mut PlaneCursorMut::new(&mut cba, chroma_center, chroma_stride),
                            &mut PlaneCursorMut::new(&mut cra, chroma_center, chroma_stride),
                            c_step_x,
                            c_step_y,
                            alpha,
                            beta,
                        );
                        deblock_chroma_eq4(
                            &mut PlaneCursorMut::new(&mut cbb, chroma_center, chroma_stride),
                            &mut PlaneCursorMut::new(&mut crb, chroma_center, chroma_stride),
                            c_step_x,
                            c_step_y,
                            alpha,
                            beta,
                        );
                        if alpha >= 12 && beta >= 4 && beta <= 18 {
                            match profile {
                                EdgeProfile::SmoothStep => {
                                    assert_ne!(cba, cb_base, "cb eq4 never fired");
                                    assert_ne!(cra, cr_base, "cr eq4 never fired");
                                }
                                EdgeProfile::LowHalfOnly => {
                                    assert_ne!(cba, cb_base, "cb eq4 low-half never fired");
                                    assert_eq!(cra, cr_base, "cr eq4 should stay gated off");
                                }
                                EdgeProfile::HighHalfOnly => {
                                    assert_eq!(cba, cb_base, "cb eq4 should stay gated off");
                                    assert_ne!(cra, cr_base, "cr eq4 high-half never fired");
                                }
                                _ => {}
                            }
                        } else if alpha == 0 || beta == 0 {
                            assert_eq!(cba, cb_base);
                            assert_eq!(cra, cr_base);
                        }
                        assert_eq!(cba, cbb, "cb eq4 span_mut mismatch ({profile:?})");
                        assert_eq!(cra, crb, "cr eq4 span_mut mismatch ({profile:?})");

                        // 6. Single-plane chroma eq42
                        let mut a = c42_base.clone();
                        let mut b = c42_base.clone();
                        deblock_chroma_eq42_scalar(
                            &mut PlaneCursorMut::new(&mut a, chroma_center, chroma_stride),
                            c_step_x,
                            c_step_y,
                            alpha,
                            beta,
                        );
                        deblock_chroma_eq42(
                            &mut PlaneCursorMut::new(&mut b, chroma_center, chroma_stride),
                            c_step_x,
                            c_step_y,
                            alpha,
                            beta,
                        );
                        if smooth_live {
                            assert_ne!(a, c42_base, "chroma eq42 never fired");
                        } else if alpha == 0 || beta == 0 {
                            assert_eq!(a, c42_base, "chroma eq42 unexpectedly fired");
                        }
                        assert_eq!(a, b, "chroma eq42 span_mut mismatch ({profile:?})");
                    }
                }
            }
        }
    }

    #[test]
    fn test_tc_early_out_predicates() {
        for slot in 0..4 {
            for v in i8::MIN..=i8::MAX {
                for &bg in &[i8::MIN, -1, 0, 1, i8::MAX] {
                    let mut tc = [bg; 4];
                    tc[slot] = v;
                    assert_eq!(
                        all_tc_neg(&tc),
                        tc.iter().all(|&x| x < 0),
                        "all_tc_neg mismatch for {tc:?}"
                    );
                    assert_eq!(
                        all_tc_non_pos(&tc),
                        tc.iter().all(|&x| x <= 0),
                        "all_tc_non_pos mismatch for {tc:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_deblock_avx2_matches_sse2() {
        let Some(avx2) = Avx2Token::try_new() else {
            return;
        };
        let sse2 = sse2_token();
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as u8
        };
        let stride = 32usize;
        let center = 8 * stride + 8;
        for trial in 0..64 {
            let mut base = vec![0u8; stride * 32];
            for b in &mut base {
                *b = if trial < 4 {
                    if (next_u8() & 1) == 0 { 0 } else { 255 }
                } else {
                    next_u8()
                };
            }
            let alpha = (next_u8() as i32) + 1;
            let beta = (next_u8() as i32 % 18) + 1;
            let tc = [
                (next_u8() % 28) as i8 - 2,
                (next_u8() % 28) as i8 - 2,
                (next_u8() % 28) as i8 - 2,
                (next_u8() % 28) as i8 - 2,
            ];
            let tc_w = pack_tc(&tc);
            let mut base2 = base.clone();
            for x in &mut base2 {
                *x = x.wrapping_add(17);
            }
            for is_v in [false, true] {
                let (mut a, mut b) = (base.clone(), base.clone());
                if is_v {
                    deblock_luma_lt4_v(&mut PlaneCursorMut::new(&mut a, center, stride), alpha, beta, tc_w, sse2);
                    deblock_luma_lt4_v_avx2(&mut PlaneCursorMut::new(&mut b, center, stride), pack_ab_tc(alpha, beta, tc_w), 0x0302_0100, avx2);
                } else {
                    deblock_luma_lt4_h(&mut PlaneCursorMut::new(&mut a, center, stride), alpha, beta, tc_w, sse2);
                    deblock_luma_lt4_h_avx2(&mut PlaneCursorMut::new(&mut b, center, stride), pack_ab_tc(alpha, beta, tc_w), 0x0302_0100, avx2);
                }
                assert_eq!(a, b);

                let (mut a, mut b) = (base.clone(), base.clone());
                if is_v {
                    deblock_luma_eq4_v(&mut PlaneCursorMut::new(&mut a, center, stride), alpha, beta, sse2);
                    deblock_luma_eq4_v_avx2(&mut PlaneCursorMut::new(&mut b, center, stride), alpha, beta, avx2);
                } else {
                    deblock_luma_eq4_h(&mut PlaneCursorMut::new(&mut a, center, stride), alpha, beta, sse2);
                    deblock_luma_eq4_h_avx2(&mut PlaneCursorMut::new(&mut b, center, stride), alpha, beta, avx2);
                }
                assert_eq!(a, b);

                let (mut cba, mut cra, mut cbb, mut crb) =
                    (base.clone(), base2.clone(), base.clone(), base2.clone());
                if is_v {
                    deblock_chroma_lt4_v(&mut PlaneCursorMut::new(&mut cba, center, stride), &mut PlaneCursorMut::new(&mut cra, center, stride), alpha, beta, tc_w, sse2);
                    deblock_chroma_lt4_v_avx2(&mut PlaneCursorMut::new(&mut cbb, center, stride), &mut PlaneCursorMut::new(&mut crb, center, stride), pack_ab_tc(alpha, beta, tc_w), 0x0302_0100, avx2);
                } else {
                    deblock_chroma_lt4_h(&mut PlaneCursorMut::new(&mut cba, center, stride), &mut PlaneCursorMut::new(&mut cra, center, stride), alpha, beta, tc_w, sse2);
                    deblock_chroma_lt4_h_avx2(&mut PlaneCursorMut::new(&mut cbb, center, stride), &mut PlaneCursorMut::new(&mut crb, center, stride), pack_ab_tc(alpha, beta, tc_w), 0x0302_0100, avx2);
                }
                assert_eq!(cba, cbb);
                assert_eq!(cra, crb);

                let (mut cba, mut cra, mut cbb, mut crb) =
                    (base.clone(), base2.clone(), base.clone(), base2.clone());
                if is_v {
                    deblock_chroma_eq4_v(&mut PlaneCursorMut::new(&mut cba, center, stride), &mut PlaneCursorMut::new(&mut cra, center, stride), alpha, beta, sse2);
                    deblock_chroma_eq4_v_avx2(&mut PlaneCursorMut::new(&mut cbb, center, stride), &mut PlaneCursorMut::new(&mut crb, center, stride), alpha, beta, avx2);
                } else {
                    deblock_chroma_eq4_h(&mut PlaneCursorMut::new(&mut cba, center, stride), &mut PlaneCursorMut::new(&mut cra, center, stride), alpha, beta, sse2);
                    deblock_chroma_eq4_h_avx2(&mut PlaneCursorMut::new(&mut cbb, center, stride), &mut PlaneCursorMut::new(&mut crb, center, stride), alpha, beta, avx2);
                }
                assert_eq!(cba, cbb);
                assert_eq!(cra, crb);
            }
        }
    }

    #[test]
    fn deblock_vertical_u32_and_branchless_match_scalar() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as u8
        };
        let stride = 32usize;
        let center = 4 * stride + 8;
        let vals: [i8; 4] = [-1, 0, 1, 7];
        for &t0 in &vals {
            for &t1 in &vals {
                for &t2 in &vals {
                    for &t3 in &vals {
                        let tc = [t0, t1, t2, t3];
                        let tc_w = pack_tc(&tc);
                        let base: Vec<u8> = (0..stride * 24).map(|_| next_u8()).collect();
                        let base2: Vec<u8> = (0..stride * 24).map(|_| next_u8()).collect();
                        let alpha = match next_u8() & 3 {
                            0 => 1,
                            1 => 255,
                            2 => 256,
                            _ => (next_u8() as i32) + 1,
                        };
                        let beta = (next_u8() % 20) as i32 + 1;

                        let (mut a, mut b) = (base.clone(), base.clone());
                        deblock_luma_lt4_scalar(&mut PlaneCursorMut::new(&mut a, center, stride), 1, stride as isize, alpha, beta, &tc);
                        deblock_luma_lt4_v_u32(&mut PlaneCursorMut::new(&mut b, center, stride), alpha, beta, tc_w);
                        assert_eq!(a, b, "luma_v tc={tc:?} a={alpha} b={beta}");

                        let (mut a, mut b) = (base.clone(), base.clone());
                        deblock_luma_lt4_scalar(&mut PlaneCursorMut::new(&mut a, center, stride), stride as isize, 1, alpha, beta, &tc);
                        deblock_luma_lt4_h_u32(&mut PlaneCursorMut::new(&mut b, center, stride), alpha, beta, tc_w);
                        assert_eq!(a, b, "luma_h tc={tc:?} a={alpha} b={beta}");

                        let (mut cba, mut cra, mut cbb, mut crb) =
                            (base.clone(), base2.clone(), base.clone(), base2.clone());
                        deblock_chroma_lt4_scalar(&mut PlaneCursorMut::new(&mut cba, center, stride), &mut PlaneCursorMut::new(&mut cra, center, stride), 1, stride as isize, alpha, beta, &tc);
                        deblock_chroma_lt4_v_u32(&mut PlaneCursorMut::new(&mut cbb, center, stride), &mut PlaneCursorMut::new(&mut crb, center, stride), alpha, beta, tc_w);
                        assert_eq!(cba, cbb, "chroma_v cb tc={tc:?}");
                        assert_eq!(cra, crb, "chroma_v cr tc={tc:?}");

                        let (mut cba, mut cra, mut cbb, mut crb) =
                            (base.clone(), base2.clone(), base.clone(), base2.clone());
                        deblock_chroma_lt4_scalar(&mut PlaneCursorMut::new(&mut cba, center, stride), &mut PlaneCursorMut::new(&mut cra, center, stride), stride as isize, 1, alpha, beta, &tc);
                        deblock_chroma_lt4_h_u32(&mut PlaneCursorMut::new(&mut cbb, center, stride), &mut PlaneCursorMut::new(&mut crb, center, stride), alpha, beta, tc_w);
                        assert_eq!(cba, cbb, "chroma_h cb tc={tc:?}");
                        assert_eq!(cra, crb, "chroma_h cr tc={tc:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn deblock_chroma_h_unequal_stride_matches_scalar() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as u8
        };
        let (sb, sr) = (24usize, 40usize);
        let (cb_c, cr_c) = (4 * sb + 4, 4 * sr + 4);
        for _ in 0..32 {
            let cb0: Vec<u8> = (0..sb * 12).map(|_| next_u8()).collect();
            let cr0: Vec<u8> = (0..sr * 12).map(|_| next_u8()).collect();
            let alpha = (next_u8() as i32) + 1;
            let beta = (next_u8() as i32 % 18) + 1;
            let tc = [
                (next_u8() % 10) as i8,
                (next_u8() % 10) as i8,
                (next_u8() % 10) as i8,
                (next_u8() % 10) as i8,
            ];
            let tc_w = pack_tc(&tc);
            let (mut cba, mut cra, mut cbb, mut crb) =
                (cb0.clone(), cr0.clone(), cb0.clone(), cr0.clone());
            deblock_chroma_lt42_scalar(&mut PlaneCursorMut::new(&mut cba, cb_c, sb), sb as isize, 1, alpha, beta, &tc);
            deblock_chroma_lt42_scalar(&mut PlaneCursorMut::new(&mut cra, cr_c, sr), sr as isize, 1, alpha, beta, &tc);
            deblock_chroma_lt4_h_u32(&mut PlaneCursorMut::new(&mut cbb, cb_c, sb), &mut PlaneCursorMut::new(&mut crb, cr_c, sr), alpha, beta, tc_w);
            assert_eq!(cba, cbb);
            assert_eq!(cra, crb);

            let (mut cba, mut cra, mut cbb, mut crb) = (cb0.clone(), cr0.clone(), cb0, cr0);
            deblock_chroma_eq42_scalar(&mut PlaneCursorMut::new(&mut cba, cb_c, sb), sb as isize, 1, alpha, beta);
            deblock_chroma_eq42_scalar(&mut PlaneCursorMut::new(&mut cra, cr_c, sr), sr as isize, 1, alpha, beta);
            deblock_chroma_eq4_h_fast(&mut PlaneCursorMut::new(&mut cbb, cb_c, sb), &mut PlaneCursorMut::new(&mut crb, cr_c, sr), alpha, beta);
            assert_eq!(cba, cbb);
            assert_eq!(cra, crb);
        }
    }

    #[test]
    fn deblock_lt4_bs_matches_u32_and_scalar() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as u8
        };
        let stride = 32usize;
        let center = 4 * stride + 8;
        let alphas = [1, 2, 17, 128, 255, 256];
        let betas = [1, 2, 5, 18];
        for i in 0..256usize {
            let alpha = alphas[i % alphas.len()];
            let beta = betas[(i / alphas.len()) % betas.len()];
            let luma_tbl = [-1i8, (next_u8() % 12) as i8, (next_u8() % 18) as i8, (next_u8() % 25) as i8];
            let chroma_tbl = [0i8, luma_tbl[1] + 1, luma_tbl[2] + 1, luma_tbl[3] + 1];
            let bs = [(i & 3) as u8, ((i >> 2) & 3) as u8, ((i >> 4) & 3) as u8, ((i >> 6) & 3) as u8];
            // Include high bits on alternate iterations to verify `& 3` lane masking.
            let mask = if (i & 1) == 0 { 0u8 } else { 0xFCu8 };
            let bs_w = u32::from_ne_bytes(bs.map(|b| b | mask));
            let luma_tc = bs.map(|b| luma_tbl[b as usize]);
            let chroma_tc = bs.map(|b| chroma_tbl[b as usize]);
            let luma_ab = u64::from_ne_bytes([
                luma_tbl[0] as u8, luma_tbl[1] as u8, luma_tbl[2] as u8, luma_tbl[3] as u8,
                (alpha - 1) as u8, (beta - 1) as u8, 0, 0,
            ]);
            let chroma_ab = u64::from_ne_bytes([
                chroma_tbl[0] as u8, chroma_tbl[1] as u8, chroma_tbl[2] as u8, chroma_tbl[3] as u8,
                (alpha - 1) as u8, (beta - 1) as u8, 0, 0,
            ]);

            let base: Vec<u8> = (0..stride * 24).map(|_| next_u8()).collect();
            let base2: Vec<u8> = (0..stride * 24).map(|_| next_u8()).collect();

            let (mut a, mut b) = (base.clone(), base.clone());
            deblock_luma_lt4_h_u32(&mut PlaneCursorMut::new(&mut a, center, stride), alpha, beta, pack_tc(&luma_tc));
            deblock_luma_lt4_h_bs(&mut PlaneCursorMut::new(&mut b, center, stride), luma_ab, bs_w);
            assert_eq!(a, b, "luma_h_bs i={i}");

            let (mut a, mut b) = (base.clone(), base.clone());
            deblock_luma_lt4_v_u32(&mut PlaneCursorMut::new(&mut a, center, stride), alpha, beta, pack_tc(&luma_tc));
            deblock_luma_lt4_v_bs(&mut PlaneCursorMut::new(&mut b, center, stride), luma_ab, bs_w);
            assert_eq!(a, b, "luma_v_bs i={i}");

            let (mut cba, mut cra, mut cbb, mut crb) = (base.clone(), base2.clone(), base.clone(), base2.clone());
            deblock_chroma_lt4_h_u32(&mut PlaneCursorMut::new(&mut cba, center, stride), &mut PlaneCursorMut::new(&mut cra, center, stride), alpha, beta, pack_tc(&chroma_tc));
            deblock_chroma_lt4_h_bs(&mut PlaneCursorMut::new(&mut cbb, center, stride), &mut PlaneCursorMut::new(&mut crb, center, stride), chroma_ab, bs_w);
            assert_eq!((cba, cra), (cbb, crb), "chroma_h_bs i={i}");

            let (mut cba, mut cra, mut cbb, mut crb) = (base.clone(), base2.clone(), base.clone(), base2.clone());
            deblock_chroma_lt4_v_u32(&mut PlaneCursorMut::new(&mut cba, center, stride), &mut PlaneCursorMut::new(&mut cra, center, stride), alpha, beta, pack_tc(&chroma_tc));
            deblock_chroma_lt4_v_bs(&mut PlaneCursorMut::new(&mut cbb, center, stride), &mut PlaneCursorMut::new(&mut crb, center, stride), chroma_ab, bs_w);
            assert_eq!((cba, cra), (cbb, crb), "chroma_v_bs i={i}");
        }

        // Exercise cold unequal-stride chroma `_bs` paths (both H and V) against scalar.
        let (sb, sr) = (24usize, 40usize);
        let (cb_c, cr_c) = (4 * sb + 4, 4 * sr + 4);
        for i in 0..32usize {
            let alpha = alphas[i % alphas.len()];
            let beta = betas[i % betas.len()];
            let chroma_tbl = [0i8, 1, 4, 9];
            let bs = [(i & 3) as u8, ((i + 1) & 3) as u8, ((i + 2) & 3) as u8, ((i + 3) & 3) as u8];
            let bs_w = u32::from_ne_bytes(bs);
            let chroma_tc = bs.map(|b| chroma_tbl[b as usize]);
            let chroma_ab = u64::from_ne_bytes([0, 1, 4, 9, (alpha - 1) as u8, (beta - 1) as u8, 0, 0]);
            let cb0: Vec<u8> = (0..sb * 12).map(|_| next_u8()).collect();
            let cr0: Vec<u8> = (0..sr * 12).map(|_| next_u8()).collect();

            let (mut cba, mut cra, mut cbb, mut crb) = (cb0.clone(), cr0.clone(), cb0.clone(), cr0.clone());
            deblock_chroma_lt42_scalar(&mut PlaneCursorMut::new(&mut cba, cb_c, sb), sb as isize, 1, alpha, beta, &chroma_tc);
            deblock_chroma_lt42_scalar(&mut PlaneCursorMut::new(&mut cra, cr_c, sr), sr as isize, 1, alpha, beta, &chroma_tc);
            deblock_chroma_lt4_h_bs(&mut PlaneCursorMut::new(&mut cbb, cb_c, sb), &mut PlaneCursorMut::new(&mut crb, cr_c, sr), chroma_ab, bs_w);
            assert_eq!((cba, cra), (cbb, crb), "unequal chroma_h_bs i={i}");

            let (mut cba, mut cra, mut cbb, mut crb) = (cb0.clone(), cr0.clone(), cb0, cr0);
            deblock_chroma_lt42_scalar(&mut PlaneCursorMut::new(&mut cba, cb_c, sb), 1, sb as isize, alpha, beta, &chroma_tc);
            deblock_chroma_lt42_scalar(&mut PlaneCursorMut::new(&mut cra, cr_c, sr), 1, sr as isize, alpha, beta, &chroma_tc);
            deblock_chroma_lt4_v_bs(&mut PlaneCursorMut::new(&mut cbb, cb_c, sb), &mut PlaneCursorMut::new(&mut crb, cr_c, sr), chroma_ab, bs_w);
            assert_eq!((cba, cra), (cbb, crb), "unequal chroma_v_bs i={i}");
        }
    }
}
