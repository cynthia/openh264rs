// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

//! SSE2 / SSSE3 implementations of Motion Compensation (MC) kernels:
//! - Pixel averaging (`pixel_avg`)
//! - Chroma motion compensation (`mc_chroma`)
//! - Horizontal 6-tap Wiener filter (`mc_hor_ver20`)
//! - Vertical 6-tap Wiener filter (`mc_hor_ver02`)
//! - 2D center 6x6-tap Wiener filter (`mc_hor_ver22`)
//! - Luma quarter-pel motion compensation (`mc_luma`)
#![deny(unsafe_code)]

use super::lanes::{ld4, ld8, ld16, st4, st8, st8_i16, st16};
use super::{sse2_token, ssse3_token};
use crate::common::mc::{luma_frac_shaped, mc_luma_with};
use crate::common::mc::{
    McLeaves, WelsClip1, avg_shaped, cen_shaped, chroma_shaped, filter_input_8bit, g_kuiABCD,
    hor_filter_input_16bit, hor_shaped, mc_copy, ver_shaped,
};
use crate::safe::plane::{BlockRows, PlaneCursorMut, RefSamples, RowSampleView};
use crate::simd::{
    simd_entry,
    tokens::{Avx2Token, Sse2Token, Ssse3Token},
};
use core::arch::x86_64::*;

// ============================================================================
// Block shapes and lane moves
// ============================================================================

// ============================================================================
// Pixel Averaging (SSE2)
// ============================================================================

/// Rounded pixel average of two rows: `((a + b + 1) >> 1) as u8`, `pavgb`.
///
/// `W` is a const parameter so the width dispatch below resolves at compile time.
#[target_feature(enable = "sse2")]
#[inline]
fn avg_row<const W: usize>(out: &mut [u8; W], a: &[u8; W], b: &[u8; W]) {
    if W == 16 {
        st16(out, _mm_avg_epu8(ld16(a), ld16(b)));
    } else if W == 8 {
        st8(out, _mm_avg_epu8(ld8(a), ld8(b)));
    } else if W == 4 {
        st4(out, _mm_avg_epu8(ld4(a), ld4(b)));
    } else {
        for j in 0..W {
            out[j] = (((a[j] as u32) + (b[j] as u32) + 1) >> 1) as u8;
        }
    }
}

/// Walks `H` destination rows of a `W`-wide [`PlaneSpanMut`], using a binary 4-row
/// window split for `H == 8` / `H == 16` so every `row_mut` index is in `0..4`.
macro_rules! walk_dst_rows {
    ($d:expr, $W:expr, $H:expr, |$y:ident, $out:ident| $body:block) => {{
        let mut d = $d;
        if $H == 16 {
            {
                let mut h0 = d.window_mut::<$W>(0, 8);
                {
                    let mut q = h0.window_mut::<$W>(0, 4);
                    for i in 0..4 {
                        let $y: usize = i;
                        let $out: &mut [u8; $W] = q.row_mut::<$W>(i, 0);
                        $body
                    }
                }
                {
                    let mut q = h0.window_mut::<$W>(4, 4);
                    for i in 0..4 {
                        let $y: usize = 4 + i;
                        let $out: &mut [u8; $W] = q.row_mut::<$W>(i, 0);
                        $body
                    }
                }
            }
            {
                let mut h1 = d.window_mut::<$W>(8, 8);
                {
                    let mut q = h1.window_mut::<$W>(0, 4);
                    for i in 0..4 {
                        let $y: usize = 8 + i;
                        let $out: &mut [u8; $W] = q.row_mut::<$W>(i, 0);
                        $body
                    }
                }
                {
                    let mut q = h1.window_mut::<$W>(4, 4);
                    for i in 0..4 {
                        let $y: usize = 12 + i;
                        let $out: &mut [u8; $W] = q.row_mut::<$W>(i, 0);
                        $body
                    }
                }
            }
        } else if $H == 8 {
            {
                let mut q = d.window_mut::<$W>(0, 4);
                for i in 0..4 {
                    let $y: usize = i;
                    let $out: &mut [u8; $W] = q.row_mut::<$W>(i, 0);
                    $body
                }
            }
            {
                let mut q = d.window_mut::<$W>(4, 4);
                for i in 0..4 {
                    let $y: usize = 4 + i;
                    let $out: &mut [u8; $W] = q.row_mut::<$W>(i, 0);
                    $body
                }
            }
        } else {
            for $y in 0..$H {
                let $out: &mut [u8; $W] = d.row_mut::<$W>($y, 0);
                $body
            }
        }
    }};
}

/// Walks `H` (`<= 8`) paired destination rows of two `W`-wide [`PlaneSpanMut`] blocks
/// via binary 4-row `window_mut` splits so LLVM folds away every per-row bounds check.
macro_rules! walk_dst_uv_rows {
    ($du:expr, $dv:expr, $W:expr, $H:expr, |$y:ident, $out_u:ident, $out_v:ident| $body:block) => {{
        let mut du = $du;
        let mut dv = $dv;
        if $H == 8 {
            {
                let mut qu = du.window_mut::<$W>(0, 4);
                let mut qv = dv.window_mut::<$W>(0, 4);
                for i in 0..4 {
                    let $y: usize = i;
                    let $out_u: &mut [u8; $W] = qu.row_mut::<$W>(i, 0);
                    let $out_v: &mut [u8; $W] = qv.row_mut::<$W>(i, 0);
                    $body
                }
            }
            {
                let mut qu = du.window_mut::<$W>(4, 4);
                let mut qv = dv.window_mut::<$W>(4, 4);
                for i in 0..4 {
                    let $y: usize = 4 + i;
                    let $out_u: &mut [u8; $W] = qu.row_mut::<$W>(i, 0);
                    let $out_v: &mut [u8; $W] = qv.row_mut::<$W>(i, 0);
                    $body
                }
            }
        } else {
            for $y in 0..$H {
                let $out_u: &mut [u8; $W] = du.row_mut::<$W>($y, 0);
                let $out_v: &mut [u8; $W] = dv.row_mut::<$W>($y, 0);
                $body
            }
        }
    }};
}

simd_entry! {
    #[target_feature(enable = "sse2")]
    fn avg_block_sse2<A: RefSamples, B: RefSamples, const W: usize, const H: usize>(
        dst: &mut PlaneCursorMut<'_>,
        a: &A,
        b: &B,
        _token: Sse2Token,
    ) {
        if H == 0 {
            return;
        }
        let sa = a.span::<W, H>(0, 0);
        let sb = b.span::<W, H>(0, 0);
        let (ra_raw, sa_st) = sa.raw_parts();
        let (rb_raw, sb_st) = sb.raw_parts();
        let ssa = sa_st as usize;
        let ssb = sb_st as usize;
        let mut ra_s = A::Span::slice_prefix(ra_raw, (H - 1) * ssa + W);
        let mut rb_s = B::Span::slice_prefix(rb_raw, (H - 1) * ssb + W);
        let d = dst.span_mut::<W, H>(0, 0);
        walk_dst_rows!(d, W, H, |y, out| {
            let ra = A::Span::read_head::<W>(ra_s);
            let rb = B::Span::read_head::<W>(rb_s);
            avg_row::<W>(out, &ra, &rb);
            if y + 1 < H {
                ra_s = A::Span::split_suffix(ra_s, ssa);
                rb_s = B::Span::split_suffix(rb_s, ssb);
            }
        });
    }
}

#[inline(always)]
fn avg_block<A: RefSamples, B: RefSamples, const W: usize, const H: usize>(
    dst: &mut PlaneCursorMut<'_>,
    a: &A,
    b: &B,
) {
    avg_block_sse2::<A, B, W, H>(dst, a, b, sse2_token());
}

/// The run-time-shape twin — cold; see [`McLeaves`].
#[cold]
#[inline(never)]
fn avg_any<A: RefSamples, B: RefSamples>(
    dst: &mut PlaneCursorMut<'_>,
    a: &A,
    b: &B,
    width: usize,
    height: usize,
) {
    for dy in 0..height as isize {
        let out = dst.row_mut(dy, 0, width);
        for (j, o) in out.iter_mut().enumerate() {
            *o = (((a.at(j as isize, dy) as u32) + (b.at(j as isize, dy) as u32) + 1) >> 1) as u8;
        }
    }
}

/// Public safe entry point for SSE2 pixel averaging.
#[inline(always)]
pub fn pixel_avg<A: RefSamples, B: RefSamples>(
    dst: &mut PlaneCursorMut<'_>,
    a: &A,
    b: &B,
    width: usize,
    height: usize,
) {
    avg_shaped::<Sse2Leaves, A, B>(dst, a, b, width, height)
}

// ============================================================================
// Chroma MC (SSE2 / SSSE3)
// ============================================================================

simd_entry! {
    /// The bilinear chroma filter over one const-shape block (`H <= 8`).
    ///
    /// Uses `span::<SW, SH>` + `span_mut::<W, H>` with a constant-trip `0..H` row walk so
    /// LLVM eliminates all per-row bounds checks, skips the `split_views`/`split_rows_mut`
    /// prologue, and handles overlapping narrow strides without a separate fallback.
    #[target_feature(enable = "ssse3")]
    fn chroma_block<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const SH: usize,
    >(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        w: &[u8; 4],
        _token: Ssse3Token,
    ) {
        const { assert!(SH == H + 1 && SW == W + 1, "chroma shape invariant violated") };
        let s = src.span::<SW, SH>(0, 0);
        let (s_raw, s_st) = s.raw_parts();
        let ss = s_st as usize;
        let mut sr = S::Span::slice_prefix(s_raw, H * ss + SW);
        let d = dst.span_mut::<W, H>(0, 0);
        if W == 8 {
            let coeff_ab = _mm_set1_epi16(i16::from_ne_bytes([w[0], w[1]]));
            let coeff_cd = _mm_set1_epi16(i16::from_ne_bytes([w[2], w[3]]));
            let round_32 = _mm_set1_epi16(32);

            let interleave8 = |row: <S::Span<'_> as BlockRows>::RawSlice<'_>| -> __m128i {
                let r0 = S::Span::read_head::<8>(row);
                let r1 = S::Span::read_head::<8>(S::Span::split_suffix(row, 1));
                _mm_unpacklo_epi8(ld8(&r0), ld8(&r1))
            };

            let mut curr = interleave8(sr);
            walk_dst_rows!(d, W, H, |_y, out| {
                sr = S::Span::split_suffix(sr, ss);
                let next = interleave8(sr);
                let sum = _mm_add_epi16(
                    _mm_maddubs_epi16(curr, coeff_ab),
                    _mm_maddubs_epi16(next, coeff_cd),
                );
                let shifted = _mm_srli_epi16::<6>(_mm_add_epi16(sum, round_32));
                st8(out, _mm_packus_epi16(shifted, shifted));
                curr = next;
            });
        } else if W == 4 {
            let coeff_ab = _mm_set1_epi16(i16::from_ne_bytes([w[0], w[1]]));
            let coeff_cd = _mm_set1_epi16(i16::from_ne_bytes([w[2], w[3]]));
            let round_32 = _mm_set1_epi16(32);

            let interleave4 = |row: <S::Span<'_> as BlockRows>::RawSlice<'_>| -> __m128i {
                let r0 = S::Span::read_head::<4>(row);
                let r1 = S::Span::read_head::<4>(S::Span::split_suffix(row, 1));
                _mm_unpacklo_epi8(ld4(&r0), ld4(&r1))
            };

            let mut curr = interleave4(sr);
            walk_dst_rows!(d, W, H, |_y, out| {
                sr = S::Span::split_suffix(sr, ss);
                let next = interleave4(sr);
                let sum = _mm_add_epi16(
                    _mm_maddubs_epi16(curr, coeff_ab),
                    _mm_maddubs_epi16(next, coeff_cd),
                );
                let shifted = _mm_srli_epi16::<6>(_mm_add_epi16(sum, round_32));
                st4(out, _mm_packus_epi16(shifted, shifted));
                curr = next;
            });
        } else if W == 2 {
            let coeff_ab = _mm_set1_epi16(i16::from_ne_bytes([w[0], w[1]]));
            let coeff_cd = _mm_set1_epi16(i16::from_ne_bytes([w[2], w[3]]));
            let round_32 = _mm_set1_epi16(32);

            let interleave2 = |row: <S::Span<'_> as BlockRows>::RawSlice<'_>| -> __m128i {
                let r0 = _mm_cvtsi32_si128(u16::from_ne_bytes(S::Span::read_head::<2>(row)) as i32);
                let r1 = _mm_cvtsi32_si128(u16::from_ne_bytes(S::Span::read_head::<2>(
                    S::Span::split_suffix(row, 1),
                )) as i32);
                _mm_unpacklo_epi8(r0, r1)
            };

            let mut curr = interleave2(sr);
            walk_dst_rows!(d, W, H, |_y, out| {
                sr = S::Span::split_suffix(sr, ss);
                let next = interleave2(sr);
                let sum = _mm_add_epi16(
                    _mm_maddubs_epi16(curr, coeff_ab),
                    _mm_maddubs_epi16(next, coeff_cd),
                );
                let shifted = _mm_srli_epi16::<6>(_mm_add_epi16(sum, round_32));
                let packed = _mm_packus_epi16(shifted, shifted);
                *out.first_chunk_mut::<2>().expect("2 bytes") =
                    (_mm_cvtsi128_si32(packed) as u16).to_ne_bytes();
                curr = next;
            });
        } else {
            let (iA, iB, iC, iD) = (w[0] as i32, w[1] as i32, w[2] as i32, w[3] as i32);
            let mut r0 = S::Span::read_head::<SW>(sr);
            walk_dst_rows!(d, W, H, |_y, out| {
                sr = S::Span::split_suffix(sr, ss);
                let r1 = S::Span::read_head::<SW>(sr);
                for (j, o) in out.iter_mut().enumerate() {
                    *o = ((iA * (r0[j] as i32)
                        + iB * (r0[j + 1] as i32)
                        + iC * (r1[j] as i32)
                        + iD * (r1[j + 1] as i32)
                        + 32)
                        >> 6) as u8;
                }
                r0 = r1;
            });
        }
    }
}

/// The run-time-shape twin — cold; see [`McLeaves`].
#[cold]
#[inline(never)]
fn chroma_any<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    w: &[u8; 4],
    width: usize,
    height: usize,
) {
    let (iA, iB, iC, iD) = (w[0] as i32, w[1] as i32, w[2] as i32, w[3] as i32);
    for dy in 0..height as isize {
        let out = dst.row_mut(dy, 0, width);
        for (j, o) in out.iter_mut().enumerate() {
            let x = j as isize;
            *o = ((iA * (src.at(x, dy) as i32)
                + iB * (src.at(x + 1, dy) as i32)
                + iC * (src.at(x, dy + 1) as i32)
                + iD * (src.at(x + 1, dy + 1) as i32)
                + 32)
                >> 6) as u8;
        }
    }
}

/// SIMD block copy for whole-pixel motion vectors.
#[inline(always)]
fn copy_block_simd<const W: usize, const H: usize, S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    if H == 0 {
        return;
    }
    let s = src.span::<W, H>(0, 0);
    let (s_raw, s_st) = s.raw_parts();
    let ss = s_st as usize;
    let mut sr = S::Span::slice_prefix(s_raw, (H - 1) * ss + W);
    let d = dst.span_mut::<W, H>(0, 0);
    walk_dst_rows!(d, W, H, |y, out| {
        *out = S::Span::read_head::<W>(sr);
        if y + 1 < H {
            sr = S::Span::split_suffix(sr, ss);
        }
    });
}

simd_entry! {
    /// Fused Cb/Cr bilinear chroma filter for `W = 8` using AVX2: Cb runs in the low
    /// 128-bit lane and Cr in the high 128-bit lane so weight setup, dispatch, and SIMD
    /// arithmetic are shared while Cb and Cr reference-plane loads overlap.
    #[target_feature(enable = "avx2")]
    fn chroma_block_uv_avx2_8x<S: RefSamples + Copy, const H: usize, const SH: usize>(
        src_u: &S,
        src_v: &S,
        dst_u: &mut PlaneCursorMut<'_>,
        dst_v: &mut PlaneCursorMut<'_>,
        w: &[u8; 4],
        _token: Avx2Token,
    ) {
        const { assert!(SH == H + 1 && (H == 4 || H == 8), "invalid chroma_uv_8x shape") };
        let su = src_u.span::<9, SH>(0, 0);
        let sv = src_v.span::<9, SH>(0, 0);
        let (su_raw, su_st) = su.raw_parts();
        let (sv_raw, sv_st) = sv.raw_parts();
        let ssu = su_st as usize;
        let ssv = sv_st as usize;
        let mut sru = S::Span::slice_prefix(su_raw, H * ssu + 9);
        let mut srv = S::Span::slice_prefix(sv_raw, H * ssv + 9);
        let du = dst_u.span_mut::<8, H>(0, 0);
        let dv = dst_v.span_mut::<8, H>(0, 0);

        let coeff_ab = _mm256_set1_epi16(i16::from_ne_bytes([w[0], w[1]]));
        let coeff_cd = _mm256_set1_epi16(i16::from_ne_bytes([w[2], w[3]]));
        let round_32 = _mm256_set1_epi16(32);

        let interleave_uv8 = |ru: <S::Span<'_> as BlockRows>::RawSlice<'_>,
                              rv: <S::Span<'_> as BlockRows>::RawSlice<'_>|
         -> __m256i {
            let u0 = ld8(&S::Span::read_head::<8>(ru));
            let u1 = ld8(&S::Span::read_head::<8>(S::Span::split_suffix(ru, 1)));
            let v0 = ld8(&S::Span::read_head::<8>(rv));
            let v1 = ld8(&S::Span::read_head::<8>(S::Span::split_suffix(rv, 1)));
            _mm256_set_m128i(_mm_unpacklo_epi8(v0, v1), _mm_unpacklo_epi8(u0, u1))
        };

        let mut curr = interleave_uv8(sru, srv);
        walk_dst_uv_rows!(du, dv, 8, H, |_y, out_u, out_v| {
            sru = S::Span::split_suffix(sru, ssu);
            srv = S::Span::split_suffix(srv, ssv);
            let next = interleave_uv8(sru, srv);
            let sum = _mm256_add_epi16(
                _mm256_maddubs_epi16(curr, coeff_ab),
                _mm256_maddubs_epi16(next, coeff_cd),
            );
            let shifted = _mm256_srli_epi16::<6>(_mm256_add_epi16(sum, round_32));
            let packed = _mm256_packus_epi16(shifted, shifted);
            st8(out_u, _mm256_castsi256_si128(packed));
            st8(out_v, _mm256_extracti128_si256::<1>(packed));
            curr = next;
        });
    }

    /// Fused Cb/Cr bilinear chroma filter for `W = 4` using SSSE3: packs 4 Cb pairs in
    /// the low 64 bits and 4 Cr pairs in the high 64 bits of one 128-bit vector.
    #[target_feature(enable = "ssse3")]
    fn chroma_block_uv_ssse3_4x<S: RefSamples + Copy, const H: usize, const SH: usize>(
        src_u: &S,
        src_v: &S,
        dst_u: &mut PlaneCursorMut<'_>,
        dst_v: &mut PlaneCursorMut<'_>,
        w: &[u8; 4],
        _token: Ssse3Token,
    ) {
        const { assert!(SH == H + 1 && H >= 1 && H <= 8, "invalid chroma_uv_4x shape") };
        let su = src_u.span::<5, SH>(0, 0);
        let sv = src_v.span::<5, SH>(0, 0);
        let (su_raw, su_st) = su.raw_parts();
        let (sv_raw, sv_st) = sv.raw_parts();
        let ssu = su_st as usize;
        let ssv = sv_st as usize;
        let mut sru = S::Span::slice_prefix(su_raw, H * ssu + 5);
        let mut srv = S::Span::slice_prefix(sv_raw, H * ssv + 5);
        let du = dst_u.span_mut::<4, H>(0, 0);
        let dv = dst_v.span_mut::<4, H>(0, 0);

        let coeff_ab = _mm_set1_epi16(i16::from_ne_bytes([w[0], w[1]]));
        let coeff_cd = _mm_set1_epi16(i16::from_ne_bytes([w[2], w[3]]));
        let round_32 = _mm_set1_epi16(32);

        let interleave_uv4 = |ru: <S::Span<'_> as BlockRows>::RawSlice<'_>,
                              rv: <S::Span<'_> as BlockRows>::RawSlice<'_>|
         -> __m128i {
            let u0 = ld4(&S::Span::read_head::<4>(ru));
            let u1 = ld4(&S::Span::read_head::<4>(S::Span::split_suffix(ru, 1)));
            let v0 = ld4(&S::Span::read_head::<4>(rv));
            let v1 = ld4(&S::Span::read_head::<4>(S::Span::split_suffix(rv, 1)));
            _mm_unpacklo_epi64(_mm_unpacklo_epi8(u0, u1), _mm_unpacklo_epi8(v0, v1))
        };

        let mut curr = interleave_uv4(sru, srv);
        walk_dst_uv_rows!(du, dv, 4, H, |_y, out_u, out_v| {
            sru = S::Span::split_suffix(sru, ssu);
            srv = S::Span::split_suffix(srv, ssv);
            let next = interleave_uv4(sru, srv);
            let sum = _mm_add_epi16(
                _mm_maddubs_epi16(curr, coeff_ab),
                _mm_maddubs_epi16(next, coeff_cd),
            );
            let shifted = _mm_srli_epi16::<6>(_mm_add_epi16(sum, round_32));
            let packed = _mm_packus_epi16(shifted, shifted);
            st4(out_u, packed);
            st4(out_v, _mm_srli_si128::<4>(packed));
            curr = next;
        });
    }
}

#[cold]
#[inline(never)]
fn chroma_block_uv_8x_fallback<S: RefSamples + Copy, const H: usize, const SH: usize>(
    src_u: &S,
    src_v: &S,
    dst_u: &mut PlaneCursorMut<'_>,
    dst_v: &mut PlaneCursorMut<'_>,
    w: &[u8; 4],
) {
    if let Some(token) = Avx2Token::try_new_enabled() {
        chroma_block_uv_avx2_8x::<S, H, SH>(src_u, src_v, dst_u, dst_v, w, token);
    } else {
        let tok = ssse3_token();
        chroma_block::<S, 8, 9, H, SH>(src_u, dst_u, w, tok);
        chroma_block::<S, 8, 9, H, SH>(src_v, dst_v, w, tok);
    }
}

#[inline(always)]
fn chroma_block_uv_8x_dispatch<S: RefSamples + Copy, const H: usize, const SH: usize>(
    src_u: &S,
    src_v: &S,
    dst_u: &mut PlaneCursorMut<'_>,
    dst_v: &mut PlaneCursorMut<'_>,
    w: &[u8; 4],
) {
    if let Some(token) = Avx2Token::try_fast_enabled() {
        chroma_block_uv_avx2_8x::<S, H, SH>(src_u, src_v, dst_u, dst_v, w, token);
    } else {
        chroma_block_uv_8x_fallback::<S, H, SH>(src_u, src_v, dst_u, dst_v, w);
    }
}

/// Interleaved whole-pixel Cb/Cr block copy so Cb and Cr reference-plane loads overlap.
#[inline(always)]
fn copy_block_uv_simd<const W: usize, const H: usize, S: RefSamples + Copy>(
    src_u: &S,
    src_v: &S,
    dst_u: &mut PlaneCursorMut<'_>,
    dst_v: &mut PlaneCursorMut<'_>,
) {
    let su = src_u.span::<W, H>(0, 0);
    let sv = src_v.span::<W, H>(0, 0);
    let (su_raw, su_st) = su.raw_parts();
    let (sv_raw, sv_st) = sv.raw_parts();
    let ssu = su_st as usize;
    let ssv = sv_st as usize;
    let mut sru = S::Span::slice_prefix(su_raw, (H - 1) * ssu + W);
    let mut srv = S::Span::slice_prefix(sv_raw, (H - 1) * ssv + W);
    let du = dst_u.span_mut::<W, H>(0, 0);
    let dv = dst_v.span_mut::<W, H>(0, 0);
    walk_dst_uv_rows!(du, dv, W, H, |y, out_u, out_v| {
        *out_u = S::Span::read_head::<W>(sru);
        *out_v = S::Span::read_head::<W>(srv);
        if y + 1 < H {
            sru = S::Span::split_suffix(sru, ssu);
            srv = S::Span::split_suffix(srv, ssv);
        }
    });
}

/// Public safe entry point for fused dual-plane (Cb/Cr) chroma MC sharing `(mv_x, mv_y)`.
#[inline(always)]
pub fn mc_chroma_uv<S: RefSamples + Copy>(
    src_u: &S,
    src_v: &S,
    dst_u: &mut PlaneCursorMut<'_>,
    dst_v: &mut PlaneCursorMut<'_>,
    mv_x: i16,
    mv_y: i16,
    width: usize,
    height: usize,
) {
    if ((mv_x | mv_y) & 0x07) == 0 {
        match (width, height) {
            (8, 8) => copy_block_uv_simd::<8, 8, S>(src_u, src_v, dst_u, dst_v),
            (8, 4) => copy_block_uv_simd::<8, 4, S>(src_u, src_v, dst_u, dst_v),
            (4, 8) => copy_block_uv_simd::<4, 8, S>(src_u, src_v, dst_u, dst_v),
            (4, 4) => copy_block_uv_simd::<4, 4, S>(src_u, src_v, dst_u, dst_v),
            (4, 2) => copy_block_uv_simd::<4, 2, S>(src_u, src_v, dst_u, dst_v),
            (2, 4) => copy_block_uv_simd::<2, 4, S>(src_u, src_v, dst_u, dst_v),
            (2, 2) => copy_block_uv_simd::<2, 2, S>(src_u, src_v, dst_u, dst_v),
            _ => {
                mc_copy(src_u, dst_u, width, height);
                mc_copy(src_v, dst_v, width, height);
            }
        }
        return;
    }
    if width == 0 {
        return;
    }
    let w = &g_kuiABCD[(mv_y & 0x07) as usize][(mv_x & 0x07) as usize];
    match (width, height) {
        (8, 8) => chroma_block_uv_8x_dispatch::<S, 8, 9>(src_u, src_v, dst_u, dst_v, w),
        (8, 4) => chroma_block_uv_8x_dispatch::<S, 4, 5>(src_u, src_v, dst_u, dst_v, w),
        (4, 8) => chroma_block_uv_ssse3_4x::<S, 8, 9>(src_u, src_v, dst_u, dst_v, w, ssse3_token()),
        (4, 4) => chroma_block_uv_ssse3_4x::<S, 4, 5>(src_u, src_v, dst_u, dst_v, w, ssse3_token()),
        (4, 2) => chroma_block_uv_ssse3_4x::<S, 2, 3>(src_u, src_v, dst_u, dst_v, w, ssse3_token()),
        _ => {
            chroma_shaped::<Sse2Leaves, S>(src_u, dst_u, w, width, height);
            chroma_shaped::<Sse2Leaves, S>(src_v, dst_v, w, width, height);
        }
    }
}

/// Public safe entry point for SSE2 chroma MC.
#[inline(always)]
pub fn mc_chroma<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    mv_x: i16,
    mv_y: i16,
    width: usize,
    height: usize,
) {
    if (mv_x & 0x07) == 0 && (mv_y & 0x07) == 0 {
        match (width, height) {
            (8, 8) => copy_block_simd::<8, 8, S>(src, dst),
            (8, 4) => copy_block_simd::<8, 4, S>(src, dst),
            (4, 8) => copy_block_simd::<4, 8, S>(src, dst),
            (4, 4) => copy_block_simd::<4, 4, S>(src, dst),
            (4, 2) => copy_block_simd::<4, 2, S>(src, dst),
            (2, 4) => copy_block_simd::<2, 4, S>(src, dst),
            (2, 2) => copy_block_simd::<2, 2, S>(src, dst),
            _ => mc_copy(src, dst, width, height),
        }
        return;
    }
    mc_chroma_frac(src, dst, mv_x, mv_y, width, height)
}

/// The fractional half of [`mc_chroma`], out of line so the entry point stays small
/// enough to inline. The whole-sample vector is the common chroma case and a block copy;
/// with the bilinear dispatch in the same body, `mc_copy` lost its constant width and
/// height at that call site.
#[inline(always)]
fn mc_chroma_frac<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    mv_x: i16,
    mv_y: i16,
    width: usize,
    height: usize,
) {
    if width == 0 {
        return;
    }
    let w = &g_kuiABCD[(mv_y & 0x07) as usize][(mv_x & 0x07) as usize];
    chroma_shaped::<Sse2Leaves, S>(src, dst, w, width, height)
}

// ============================================================================
// 6-Tap Filter Helpers (SSE2)
// ============================================================================

/// Computes the unclipped 16-bit intermediate for 2D filter:
/// `val = (p0 + p5) - 5 * (p1 + p4) + 20 * (p2 + p3)`
#[target_feature(enable = "sse2")]
#[inline]
fn filter_6tap_intermediate_8_samples(
    p0: __m128i,
    p1: __m128i,
    p2: __m128i,
    p3: __m128i,
    p4: __m128i,
    p5: __m128i,
) -> __m128i {
    let p14 = _mm_add_epi16(p1, p4);
    let p23 = _mm_add_epi16(p2, p3);
    let x = _mm_sub_epi16(_mm_slli_epi16(p23, 2), p14);
    let p05 = _mm_add_epi16(p0, p5);
    _mm_add_epi16(p05, _mm_add_epi16(x, _mm_slli_epi16(x, 2)))
}

/// Computes the unclipped 16-bit intermediate for 16 parallel samples using AVX2.
#[target_feature(enable = "avx2")]
#[inline]
fn filter_6tap_intermediate_avx2(
    p0: __m256i,
    p1: __m256i,
    p2: __m256i,
    p3: __m256i,
    p4: __m256i,
    p5: __m256i,
) -> __m256i {
    let p14 = _mm256_add_epi16(p1, p4);
    let p23 = _mm256_add_epi16(p2, p3);
    let x = _mm256_sub_epi16(_mm256_slli_epi16::<2>(p23), p14);
    let p05 = _mm256_add_epi16(p0, p5);
    _mm256_add_epi16(p05, _mm256_add_epi16(x, _mm256_slli_epi16::<2>(x)))
}

#[target_feature(enable = "avx2")]
#[inline]
fn filter_6tap_16px_avx2_i16_raw(r0: __m128i, r_hi: __m128i) -> __m256i {
    let raw = _mm256_set_m128i(r_hi, r0);

    let mask_01 =
        _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8));
    let mask_23 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10,
    ));
    let mask_45 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12,
    ));

    let coeff_01 = _mm256_set1_epi16(i16::from_ne_bytes([1, -5i8 as u8]));
    let coeff_23 = _mm256_set1_epi8(20);
    let coeff_45 = _mm256_set1_epi16(i16::from_ne_bytes([-5i8 as u8, 1]));

    let m01 = _mm256_maddubs_epi16(_mm256_shuffle_epi8(raw, mask_01), coeff_01);
    let m23 = _mm256_maddubs_epi16(_mm256_shuffle_epi8(raw, mask_23), coeff_23);
    let m45 = _mm256_maddubs_epi16(_mm256_shuffle_epi8(raw, mask_45), coeff_45);

    _mm256_add_epi16(_mm256_add_epi16(m01, m45), m23)
}

/// Vectorized horizontal 6-tap Wiener filter on 16 samples (`sr[0..21]`) using AVX2,
/// returning 16 exact unclipped `i16` sums in `[-2550, 10710]` (zero overflow).
#[target_feature(enable = "avx2")]
#[inline]
fn filter_6tap_16px_avx2_i16<V: RowSampleView<21>>(sr: V) -> __m256i {
    let r0 = ld16(&sr.sub::<16>(0));
    let r_hi = _mm_srli_si128::<3>(ld16(&sr.sub::<16>(5)));
    filter_6tap_16px_avx2_i16_raw(r0, r_hi)
}

/// Vectorized horizontal 6-tap Wiener filter on 16 samples (`sr[0..21]`) using AVX2,
/// optionally averaging with `sr[AVG..AVG+16]` (`AVG` in `{2, 3}`) directly from the
/// already-loaded `r0`/`r_hi` vectors via `vpalignr` with no third memory load.
#[target_feature(enable = "avx2")]
#[inline]
fn filter_6tap_16px_avx2_u8_avg<const AVG: usize, V: RowSampleView<21>>(sr: V) -> __m128i {
    const { assert!(AVG == 0 || AVG == 2 || AVG == 3, "AVG must be 0, 2, or 3") };
    let r0 = ld16(&sr.sub::<16>(0));
    let r_hi = _mm_srli_si128::<3>(ld16(&sr.sub::<16>(5)));
    let sum = filter_6tap_16px_avx2_i16_raw(r0, r_hi);
    let shifted = _mm256_srai_epi16::<5>(_mm256_add_epi16(sum, _mm256_set1_epi16(16)));
    let res16 = _mm_packus_epi16(
        _mm256_castsi256_si128(shifted),
        _mm256_extracti128_si256::<1>(shifted),
    );
    if AVG == 2 {
        _mm_avg_epu8(res16, _mm_alignr_epi8::<2>(_mm_srli_si128::<8>(r_hi), r0))
    } else if AVG == 3 {
        _mm_avg_epu8(res16, _mm_alignr_epi8::<3>(_mm_srli_si128::<8>(r_hi), r0))
    } else {
        res16
    }
}

/// Vectorized horizontal 6-tap Wiener filter on 16 samples (`sr[0..21]`) using AVX2,
/// returning 16 rounded and clipped `u8` samples in one `xmm` register.
#[target_feature(enable = "avx2")]
#[inline]
fn filter_6tap_16px_avx2_u8<V: RowSampleView<21>>(sr: V) -> __m128i {
    filter_6tap_16px_avx2_u8_avg::<0, V>(sr)
}

/// Vertical 6-tap filter on six rows of 16 unclipped `i16` horizontal intermediates
/// (each in `[-2550, 10710]`, so symmetric pair sums stay in `[-5100, 21420]`), fusing
/// the `+512` rounding bias into `vpmaddwd` and packing to 16 `u8`s in linear order `0..15`.
#[target_feature(enable = "avx2")]
#[inline]
fn ver_6tap_16px_i16_avx2(
    t0: __m256i,
    t1: __m256i,
    t2: __m256i,
    t3: __m256i,
    t4: __m256i,
    t5: __m256i,
) -> __m128i {
    let t05 = _mm256_add_epi16(t0, t5);
    let t14 = _mm256_add_epi16(t1, t4);
    let t23 = _mm256_add_epi16(t2, t3);

    let c_1_m5 = _mm256_broadcastsi128_si256(_mm_setr_epi16(1, -5, 1, -5, 1, -5, 1, -5));
    let c_10 = _mm256_set1_epi16(10);
    let bias = _mm256_set1_epi32(512);

    let lo = _mm256_srai_epi32::<10>(_mm256_add_epi32(
        _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_unpacklo_epi16(t05, t14), c_1_m5),
            _mm256_madd_epi16(_mm256_unpacklo_epi16(t23, t23), c_10),
        ),
        bias,
    ));
    let hi = _mm256_srai_epi32::<10>(_mm256_add_epi32(
        _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_unpackhi_epi16(t05, t14), c_1_m5),
            _mm256_madd_epi16(_mm256_unpackhi_epi16(t23, t23), c_10),
        ),
        bias,
    ));
    let p16 = _mm256_packs_epi32(lo, hi);
    _mm_packus_epi16(
        _mm256_castsi256_si128(p16),
        _mm256_extracti128_si256::<1>(p16),
    )
}

/// 128-bit VEX/AVX2 vertical 6-tap filter on six rows of 8 unclipped `i16` horizontal
/// intermediates (no `ymm` usage, so no `vzeroupper` is emitted).
#[target_feature(enable = "avx2")]
#[inline]
fn ver_6tap_8px_i16_avx2(
    t0: __m128i,
    t1: __m128i,
    t2: __m128i,
    t3: __m128i,
    t4: __m128i,
    t5: __m128i,
) -> __m128i {
    let t05 = _mm_add_epi16(t0, t5);
    let t14 = _mm_add_epi16(t1, t4);
    let t23 = _mm_add_epi16(t2, t3);

    let c_1_m5 = _mm_setr_epi16(1, -5, 1, -5, 1, -5, 1, -5);
    let c_20_512 = _mm_setr_epi16(20, 512, 20, 512, 20, 512, 20, 512);
    let ones = _mm_set1_epi16(1);

    let lo = _mm_srai_epi32::<10>(_mm_add_epi32(
        _mm_madd_epi16(_mm_unpacklo_epi16(t05, t14), c_1_m5),
        _mm_madd_epi16(_mm_unpacklo_epi16(t23, ones), c_20_512),
    ));
    let hi = _mm_srai_epi32::<10>(_mm_add_epi32(
        _mm_madd_epi16(_mm_unpackhi_epi16(t05, t14), c_1_m5),
        _mm_madd_epi16(_mm_unpackhi_epi16(t23, ones), c_20_512),
    ));
    let p16 = _mm_packs_epi32(lo, hi);
    _mm_packus_epi16(p16, p16)
}

/// Vectorized horizontal 6-tap filter on 8 `i16` intermediates using AVX2 `vpmaddwd`.
/// `x0` holds `[t[k..k+8] | t[k+4..k+12]]`, `x4` holds `[t[k+4..k+12] | t[k+8..k+16]]`.
#[target_feature(enable = "avx2")]
#[inline]
fn hor_filter_8px_16bit_avx2(x0: __m256i, x4: __m256i) -> __m256i {
    let mask_01 =
        _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7, 8, 9));
    let mask_23 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        4, 5, 6, 7, 6, 7, 8, 9, 8, 9, 10, 11, 10, 11, 12, 13,
    ));

    let coeff_01 = _mm256_broadcastsi128_si256(_mm_setr_epi16(1, -5, 1, -5, 1, -5, 1, -5));
    let coeff_23 = _mm256_set1_epi16(20);
    let coeff_45 = _mm256_broadcastsi128_si256(_mm_setr_epi16(-5, 1, -5, 1, -5, 1, -5, 1));

    let m01 = _mm256_madd_epi16(_mm256_shuffle_epi8(x0, mask_01), coeff_01);
    let m23 = _mm256_madd_epi16(_mm256_shuffle_epi8(x0, mask_23), coeff_23);
    let m45 = _mm256_madd_epi16(_mm256_shuffle_epi8(x4, mask_01), coeff_45);

    let sum = _mm256_add_epi32(_mm256_add_epi32(m01, m45), m23);
    _mm256_srai_epi32::<10>(_mm256_add_epi32(sum, _mm256_set1_epi32(512)))
}

// ============================================================================
// Horizontal 6-Tap Filter: McHorVer20 (SSSE3)
// ============================================================================

/// Vectorized 6-tap Wiener filter on 8 samples using SSSE3 pmaddubsw and pshufb.
#[target_feature(enable = "ssse3")]
#[inline]
fn filter_6tap_8px(raw: __m128i) -> __m128i {
    let mask_01 = _mm_setr_epi8(0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8);
    let mask_23 = _mm_setr_epi8(2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10);
    let mask_45 = _mm_setr_epi8(4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12);

    let coeff_01 = _mm_setr_epi8(1, -5, 1, -5, 1, -5, 1, -5, 1, -5, 1, -5, 1, -5, 1, -5);
    let coeff_23 = _mm_set1_epi8(20);
    let coeff_45 = _mm_setr_epi8(-5, 1, -5, 1, -5, 1, -5, 1, -5, 1, -5, 1, -5, 1, -5, 1);

    let p01 = _mm_shuffle_epi8(raw, mask_01);
    let p23 = _mm_shuffle_epi8(raw, mask_23);
    let p45 = _mm_shuffle_epi8(raw, mask_45);

    let m01 = _mm_maddubs_epi16(p01, coeff_01);
    let m23 = _mm_maddubs_epi16(p23, coeff_23);
    let m45 = _mm_maddubs_epi16(p45, coeff_45);

    _mm_add_epi16(_mm_add_epi16(m01, m45), m23)
}

macro_rules! hor_row_view {
    ($out:expr, $sr:expr, $W:expr, $SW:expr, $AVG:expr) => {{
        let out: &mut [u8; $W] = $out;
        let sr = $sr;
        if $W >= 16 {
            let r0 = ld16(&sr.sub::<16>(0));
            let rt = ld8(&sr.sub::<8>($SW - 8));
            let r1 = if $SW == 22 {
                _mm_srli_si128::<2>(rt)
            } else {
                _mm_srli_si128::<3>(rt)
            };
            let r_hi = _mm_alignr_epi8(r1, r0, 8);
            let sum_lo = filter_6tap_8px(r0);
            let sum_hi = filter_6tap_8px(r_hi);
            let shifted_lo = _mm_srai_epi16(_mm_add_epi16(sum_lo, _mm_set1_epi16(16)), 5);
            let shifted_hi = _mm_srai_epi16(_mm_add_epi16(sum_hi, _mm_set1_epi16(16)), 5);
            let mut res16 = _mm_packus_epi16(shifted_lo, shifted_hi);
            if $AVG != 0 {
                let tap16 = ld16(&sr.sub::<16>($AVG));
                res16 = _mm_avg_epu8(res16, tap16);
            }
            st16(out, res16);
            if $W > 16 {
                let c = $W - 8;
                let raw_t = _mm_alignr_epi8(r1, r0, 9);
                let sum_t = filter_6tap_8px(raw_t);
                let shifted_t = _mm_srai_epi16(_mm_add_epi16(sum_t, _mm_set1_epi16(16)), 5);
                let mut res_t = _mm_packus_epi16(shifted_t, shifted_t);
                if $AVG != 0 {
                    let tap8 = ld8(&sr.sub::<8>(c + $AVG));
                    res_t = _mm_avg_epu8(res_t, tap8);
                }
                st8(&mut out[c..], res_t);
            }
        } else if $W >= 8 {
            let r0 = ld8(&sr.sub::<8>(0));
            let rt = ld8(&sr.sub::<8>($SW - 8));
            let r1 = if $SW == 14 {
                _mm_srli_si128::<2>(rt)
            } else {
                _mm_srli_si128::<3>(rt)
            };
            let raw0 = _mm_unpacklo_epi64(r0, r1);
            let sum0 = filter_6tap_8px(raw0);
            let shifted0 = _mm_srai_epi16(_mm_add_epi16(sum0, _mm_set1_epi16(16)), 5);
            let mut res8 = _mm_packus_epi16(shifted0, shifted0);
            if $AVG != 0 {
                let tap8 = ld8(&sr.sub::<8>($AVG));
                res8 = _mm_avg_epu8(res8, tap8);
            }
            st8(out, res8);
            if $W > 8 {
                let c = $W - 8;
                let raw_t = _mm_srli_si128::<1>(raw0);
                let sum_t = filter_6tap_8px(raw_t);
                let shifted_t = _mm_srai_epi16(_mm_add_epi16(sum_t, _mm_set1_epi16(16)), 5);
                let mut res_t = _mm_packus_epi16(shifted_t, shifted_t);
                if $AVG != 0 {
                    let tap8 = ld8(&sr.sub::<8>(c + $AVG));
                    res_t = _mm_avg_epu8(res_t, tap8);
                }
                st8(&mut out[c..], res_t);
            }
        } else if $W >= 4 {
            let r0 = ld8(&sr.sub::<8>(0));
            let rt = ld4(&sr.sub::<4>($SW - 4));
            let r1 = if $SW == 10 {
                _mm_srli_si128::<2>(rt)
            } else {
                _mm_srli_si128::<3>(rt)
            };
            let raw0 = _mm_unpacklo_epi64(r0, r1);
            let sum0 = filter_6tap_8px(raw0);
            let shifted0 = _mm_srai_epi16(_mm_add_epi16(sum0, _mm_set1_epi16(16)), 5);
            let mut res4 = _mm_packus_epi16(shifted0, shifted0);
            if $AVG != 0 {
                let tap4 = ld4(&sr.sub::<4>($AVG));
                res4 = _mm_avg_epu8(res4, tap4);
            }
            st4(out, res4);
            if $W > 4 {
                let c = $W - 4;
                let raw_t = _mm_srli_si128::<1>(raw0);
                let sum_t = filter_6tap_8px(raw_t);
                let shifted_t = _mm_srai_epi16(_mm_add_epi16(sum_t, _mm_set1_epi16(16)), 5);
                let mut res_t = _mm_packus_epi16(shifted_t, shifted_t);
                if $AVG != 0 {
                    let tap4 = ld4(&sr.sub::<4>(c + $AVG));
                    res_t = _mm_avg_epu8(res_t, tap4);
                }
                st4(&mut out[c..], res_t);
            }
        } else {
            for col in 0..$W {
                let t = sr.sub::<6>(col);
                let mut v = WelsClip1((filter_input_8bit(&t) + 16) >> 5);
                if $AVG != 0 {
                    v = ((v as u32 + sr.sample(col + $AVG) as u32 + 1) >> 1) as u8;
                }
                out[col] = v;
            }
        }
    }};
}

#[cold]
#[inline(never)]
fn hor_narrow<
    S: RefSamples + Copy,
    const W: usize,
    const SW: usize,
    const H: usize,
    const AVG: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    let s = src.span::<SW, H>(0, -2);
    let mut d = dst.span_mut::<W, H>(0, 0);
    for y in 0..H {
        let sr = s.row::<SW>(y, 0);
        let out = d.row_mut::<W>(y, 0);
        for col in 0..W {
            let t: [u8; 6] = sr[col..col + 6].try_into().unwrap();
            let mut v = WelsClip1((filter_input_8bit(&t) + 16) >> 5);
            if AVG != 0 {
                v = ((v as u32 + sr[col + AVG] as u32 + 1) >> 1) as u8;
            }
            out[col] = v;
        }
    }
}

simd_entry! {
    #[target_feature(enable = "avx2")]
    fn hor_block_avx2_16x<S: RefSamples + Copy, const H: usize, const AVG: usize>(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        _token: Avx2Token,
    ) {
        const { assert!(AVG == 0 || AVG == 2 || AVG == 3, "AVG must be 0, 2, or 3") };
        let s = src.span::<21, H>(0, -2);
        let mut d = dst.span_mut::<16, H>(0, 0);
        if let (Some((mut sh, st)), Some((dh, dt))) =
            (s.split_views::<21, H>(), d.split_rows_mut::<16, H>())
        {
            for out in dh {
                let sr = sh.next().expect("hor_avx2 head row");
                st16(out, filter_6tap_16px_avx2_u8_avg::<AVG, _>(sr));
            }
            st16(dt, filter_6tap_16px_avx2_u8_avg::<AVG, _>(st));
        } else {
            hor_narrow::<S, 16, 21, H, AVG>(src, dst);
        }
    }

    /// 128-bit VEX/AVX2 horizontal 6-tap filter for `W = 8, SW = 13` (no `ymm`, zero
    /// `vzeroupper`), reusing `raw` via `vpsrldq` for quarter-pel `AVG` without reloading.
    #[target_feature(enable = "avx2")]
    fn hor_block_avx2_8x<S: RefSamples + Copy, const H: usize, const AVG: usize>(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        _token: Avx2Token,
    ) {
        const { assert!(AVG == 0 || AVG == 2 || AVG == 3, "AVG must be 0, 2, or 3") };
        let s = src.span::<13, H>(0, -2);
        let mut d = dst.span_mut::<8, H>(0, 0);
        if let (Some((mut sh, st)), Some((dh, dt))) =
            (s.split_views::<13, H>(), d.split_rows_mut::<8, H>())
        {
            let round16 = _mm_set1_epi16(16);
            let run = |out: &mut [u8; 8], sr: <S::Span<'_> as BlockRows>::View<'_, 13>| {
                let raw = _mm_unpacklo_epi64(
                    ld8(&sr.sub::<8>(0)),
                    _mm_srli_si128::<3>(ld8(&sr.sub::<8>(5))),
                );
                let sh16 = _mm_srai_epi16::<5>(_mm_add_epi16(filter_6tap_8px(raw), round16));
                let mut res8 = _mm_packus_epi16(sh16, sh16);
                if AVG == 2 {
                    res8 = _mm_avg_epu8(res8, _mm_srli_si128::<2>(raw));
                } else if AVG == 3 {
                    res8 = _mm_avg_epu8(res8, _mm_srli_si128::<3>(raw));
                }
                st8(out, res8);
            };
            for out in dh {
                run(out, sh.next().expect("hor_avx2_8 head row"));
            }
            run(dt, st);
        } else {
            hor_narrow::<S, 8, 13, H, AVG>(src, dst);
        }
    }

    /// `McHorVer20` over one const-shape block: one span for the source, one for the
    /// destination, walked via `split_views` / `split_rows_mut` with zero per-row checks.
    #[target_feature(enable = "ssse3")]
    fn hor_block<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const AVG: usize,
    >(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        _token: Ssse3Token,
    ) {
        let s = src.span::<SW, H>(0, -2);
        let mut d = dst.span_mut::<W, H>(0, 0);
        if let (Some((mut sh, st)), Some((dh, dt))) =
            (s.split_views::<SW, H>(), d.split_rows_mut::<W, H>())
        {
            for out in dh {
                let sr = sh.next().expect("hor head row");
                hor_row_view!(out, sr, W, SW, AVG);
            }
            hor_row_view!(dt, st, W, SW, AVG);
        } else {
            hor_narrow::<S, W, SW, H, AVG>(src, dst);
        }
    }
}

#[cold]
#[inline(never)]
fn hor_block_fallback<
    S: RefSamples + Copy,
    const W: usize,
    const SW: usize,
    const H: usize,
    const AVG: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    if W == 16
        && SW == 21
        && let Some(token) = Avx2Token::try_new_enabled()
    {
        hor_block_avx2_16x::<S, H, AVG>(src, dst, token)
    } else if W == 8
        && SW == 13
        && let Some(token) = Avx2Token::try_new_enabled()
    {
        hor_block_avx2_8x::<S, H, AVG>(src, dst, token)
    } else {
        hor_block::<S, W, SW, H, AVG>(src, dst, ssse3_token())
    }
}

#[inline(always)]
fn hor_block_dispatch<
    S: RefSamples + Copy,
    const W: usize,
    const SW: usize,
    const H: usize,
    const AVG: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    if W == 16 && SW == 21 {
        if let Some(token) = Avx2Token::try_fast_enabled() {
            hor_block_avx2_16x::<S, H, AVG>(src, dst, token)
        } else {
            hor_block_fallback::<S, W, SW, H, AVG>(src, dst)
        }
    } else if W == 8 && SW == 13 {
        if let Some(token) = Avx2Token::try_fast_enabled() {
            hor_block_avx2_8x::<S, H, AVG>(src, dst, token)
        } else {
            hor_block_fallback::<S, W, SW, H, AVG>(src, dst)
        }
    } else {
        hor_block::<S, W, SW, H, AVG>(src, dst, ssse3_token())
    }
}

/// The run-time-shape twin — cold, and scalar; see [`McLeaves`].
#[cold]
#[inline(never)]
fn hor_any<S: RefSamples + Copy, const AVG: usize>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    width: usize,
    height: usize,
) {
    for dy in 0..height as isize {
        let out = dst.row_mut(dy, 0, width);
        for (x, o) in out.iter_mut().enumerate() {
            let t: [u8; 6] = std::array::from_fn(|k| src.at(x as isize + k as isize - 2, dy));
            let mut v = WelsClip1((filter_input_8bit(&t) + 16) >> 5);
            if AVG != 0 {
                v = ((v as u32 + t[AVG] as u32 + 1) >> 1) as u8;
            }
            *o = v;
        }
    }
}

/// Public safe entry point for SSE2 horizontal half-pel filter.
pub fn mc_hor_ver20<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    width: usize,
    height: usize,
) {
    hor_shaped::<Sse2Leaves, S, 0>(src, dst, width, height)
}

// ============================================================================
// Vertical 6-Tap Filter: McHorVer02 (SSE2 / AVX2)
// ============================================================================

#[target_feature(enable = "sse2")]
#[inline]
fn filter_6tap_vertical_words(
    p0: __m128i,
    p1: __m128i,
    p2: __m128i,
    p3: __m128i,
    p4: __m128i,
    p5: __m128i,
) -> __m128i {
    let p14 = _mm_add_epi16(p1, p4);
    let p23 = _mm_add_epi16(p2, p3);
    let x = _mm_sub_epi16(_mm_slli_epi16(p23, 2), p14);
    let p05 = _mm_add_epi16(p0, p5);
    let sum = _mm_add_epi16(p05, _mm_add_epi16(x, _mm_slli_epi16(x, 2)));
    let rounded = _mm_add_epi16(sum, _mm_set1_epi16(16));
    _mm_srai_epi16(rounded, 5)
}

#[target_feature(enable = "avx2")]
#[inline]
fn filter_6tap_vertical_avx2(
    p0: __m256i,
    p1: __m256i,
    p2: __m256i,
    p3: __m256i,
    p4: __m256i,
    p5: __m256i,
) -> __m256i {
    let p14 = _mm256_add_epi16(p1, p4);
    let p23 = _mm256_add_epi16(p2, p3);
    let x = _mm256_sub_epi16(_mm256_slli_epi16(p23, 2), p14);
    let p05 = _mm256_add_epi16(p0, p5);
    let sum = _mm256_add_epi16(p05, _mm256_add_epi16(x, _mm256_slli_epi16(x, 2)));
    let rounded = _mm256_add_epi16(sum, _mm256_set1_epi16(16));
    _mm256_srai_epi16(rounded, 5)
}

#[cold]
#[inline(never)]
fn ver_narrow<
    S: RefSamples + Copy,
    const W: usize,
    const H: usize,
    const SH: usize,
    const AVG: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    let s = src.span::<W, SH>(-2, 0);
    let mut d = dst.span_mut::<W, H>(0, 0);
    for y in 0..H {
        let out = d.row_mut::<W>(y, 0);
        for (x, o) in out.iter_mut().enumerate() {
            let t: [u8; 6] = std::array::from_fn(|k| s.row::<1>(y + k, x)[0]);
            let mut v = WelsClip1((filter_input_8bit(&t) + 16) >> 5);
            if AVG != 0 {
                v = ((v as u32 + t[AVG] as u32 + 1) >> 1) as u8;
            }
            *o = v;
        }
    }
}

simd_entry! {
    #[target_feature(enable = "avx2")]
    fn ver_lanes_avx2_16x<
        S: RefSamples + Copy,
        const H: usize,
        const SH: usize,
        const AVG: usize,
    >(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        _token: Avx2Token,
    ) {
        const { assert!(AVG == 0 || AVG == 2 || AVG == 3, "AVG must be 0, 2, or 3") };
        let s = src.span::<16, SH>(-2, 0);
        let mut d = dst.span_mut::<16, H>(0, 0);
        let (Some((mut sh, st)), Some((dh, dt))) =
            (s.split_rows::<16, SH>(), d.split_rows_mut::<16, H>())
        else {
            ver_narrow::<S, 16, H, SH, AVG>(src, dst);
            return;
        };

        let mut next_raw = || ld16(&sh.next().expect("ver_avx2 src row"));
        let (raw0, raw1, mut raw2, mut raw3, mut raw4) =
            (next_raw(), next_raw(), next_raw(), next_raw(), next_raw());
        let (mut r0, mut r1, mut r2, mut r3, mut r4) = (
            _mm256_cvtepu8_epi16(raw0),
            _mm256_cvtepu8_epi16(raw1),
            _mm256_cvtepu8_epi16(raw2),
            _mm256_cvtepu8_epi16(raw3),
            _mm256_cvtepu8_epi16(raw4),
        );

        for out in dh {
            let raw5 = next_raw();
            let r5 = _mm256_cvtepu8_epi16(raw5);
            let w = filter_6tap_vertical_avx2(r0, r1, r2, r3, r4, r5);
            let lo = _mm256_castsi256_si128(w);
            let hi = _mm256_extracti128_si256(w, 1);
            let mut both = _mm_packus_epi16(lo, hi);
            if AVG == 2 {
                both = _mm_avg_epu8(both, raw2);
            } else if AVG == 3 {
                both = _mm_avg_epu8(both, raw3);
            }
            st16(out, both);
            (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
            if AVG != 0 {
                (raw2, raw3, raw4) = (raw3, raw4, raw5);
            }
        }
        {
            let raw5 = ld16(&st());
            let r5 = _mm256_cvtepu8_epi16(raw5);
            let w = filter_6tap_vertical_avx2(r0, r1, r2, r3, r4, r5);
            let lo = _mm256_castsi256_si128(w);
            let hi = _mm256_extracti128_si256(w, 1);
            let mut both = _mm_packus_epi16(lo, hi);
            if AVG == 2 {
                both = _mm_avg_epu8(both, raw2);
            } else if AVG == 3 {
                both = _mm_avg_epu8(both, raw3);
            }
            st16(dt, both);
        }
    }

    /// 128-bit VEX/AVX2 vertical 6-tap filter for `W = 8` (no `ymm`, zero `vzeroupper`).
    #[target_feature(enable = "avx2")]
    fn ver_lanes_avx2_8x<
        S: RefSamples + Copy,
        const H: usize,
        const SH: usize,
        const AVG: usize,
    >(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        _token: Avx2Token,
    ) {
        const { assert!(AVG == 0 || AVG == 2 || AVG == 3, "AVG must be 0, 2, or 3") };
        let s = src.span::<8, SH>(-2, 0);
        let mut d = dst.span_mut::<8, H>(0, 0);
        let (Some((mut sh, st)), Some((dh, dt))) =
            (s.split_rows::<8, SH>(), d.split_rows_mut::<8, H>())
        else {
            ver_narrow::<S, 8, H, SH, AVG>(src, dst);
            return;
        };
        let mut next_raw = || ld8(&sh.next().expect("ver_avx2_8 src row"));
        let (raw0, raw1, mut raw2, mut raw3, mut raw4) =
            (next_raw(), next_raw(), next_raw(), next_raw(), next_raw());
        let (mut r0, mut r1, mut r2, mut r3, mut r4) = (
            _mm_cvtepu8_epi16(raw0),
            _mm_cvtepu8_epi16(raw1),
            _mm_cvtepu8_epi16(raw2),
            _mm_cvtepu8_epi16(raw3),
            _mm_cvtepu8_epi16(raw4),
        );
        for out in dh {
            let raw5 = next_raw();
            let r5 = _mm_cvtepu8_epi16(raw5);
            let w = filter_6tap_vertical_words(r0, r1, r2, r3, r4, r5);
            let mut res8 = _mm_packus_epi16(w, w);
            if AVG == 2 {
                res8 = _mm_avg_epu8(res8, raw2);
            } else if AVG == 3 {
                res8 = _mm_avg_epu8(res8, raw3);
            }
            st8(out, res8);
            (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
            if AVG != 0 {
                (raw2, raw3, raw4) = (raw3, raw4, raw5);
            }
        }
        let r5 = _mm_cvtepu8_epi16(ld8(&st()));
        let w = filter_6tap_vertical_words(r0, r1, r2, r3, r4, r5);
        let mut res8 = _mm_packus_epi16(w, w);
        if AVG == 2 {
            res8 = _mm_avg_epu8(res8, raw2);
        } else if AVG == 3 {
            res8 = _mm_avg_epu8(res8, raw3);
        }
        st8(dt, res8);
    }
}

#[target_feature(enable = "sse2")]
#[inline]
fn ver_load_row_view<const W: usize, V: RowSampleView<W>>(sr: V) -> [__m128i; 3] {
    let zero = _mm_setzero_si128();
    if W >= 16 {
        let raw0 = ld16(&sr.sub::<16>(0));
        let tail = if W > 16 {
            _mm_unpacklo_epi8(ld8(&sr.sub::<8>(W - 8)), zero)
        } else {
            zero
        };
        [
            _mm_unpacklo_epi8(raw0, zero),
            _mm_unpackhi_epi8(raw0, zero),
            tail,
        ]
    } else if W >= 8 {
        let raw0 = ld8(&sr.sub::<8>(0));
        let tail = if W > 8 {
            _mm_unpacklo_epi8(ld8(&sr.sub::<8>(W - 8)), zero)
        } else {
            zero
        };
        [_mm_unpacklo_epi8(raw0, zero), tail, zero]
    } else {
        let raw0 = ld4(&sr.sub::<4>(0));
        let tail = if W > 4 {
            _mm_unpacklo_epi8(ld4(&sr.sub::<4>(W - 4)), zero)
        } else {
            zero
        };
        [_mm_unpacklo_epi8(raw0, zero), tail, zero]
    }
}

#[target_feature(enable = "sse2")]
#[inline]
fn ver_store_row<const W: usize, const AVG: usize>(
    out: &mut [u8; W],
    r0: &[__m128i; 3],
    r1: &[__m128i; 3],
    r2: &[__m128i; 3],
    r3: &[__m128i; 3],
    r4: &[__m128i; 3],
    r5: &[__m128i; 3],
) {
    const { assert!(AVG == 0 || AVG == 2 || AVG == 3, "AVG must be 0, 2, or 3") };
    let r_avg = if AVG == 2 { r2 } else { r3 };
    if W >= 16 {
        let w_lo = filter_6tap_vertical_words(r0[0], r1[0], r2[0], r3[0], r4[0], r5[0]);
        let w_hi = filter_6tap_vertical_words(r0[1], r1[1], r2[1], r3[1], r4[1], r5[1]);
        let mut both = _mm_packus_epi16(w_lo, w_hi);
        if AVG != 0 {
            both = _mm_avg_epu8(both, _mm_packus_epi16(r_avg[0], r_avg[1]));
        }
        st16(out, both);
        if W > 16 {
            let w_t = filter_6tap_vertical_words(r0[2], r1[2], r2[2], r3[2], r4[2], r5[2]);
            let mut res_t = _mm_packus_epi16(w_t, w_t);
            if AVG != 0 {
                res_t = _mm_avg_epu8(res_t, _mm_packus_epi16(r_avg[2], r_avg[2]));
            }
            st8(&mut out[W - 8..], res_t);
        }
    } else if W >= 8 {
        let w_lo = filter_6tap_vertical_words(r0[0], r1[0], r2[0], r3[0], r4[0], r5[0]);
        let mut res = _mm_packus_epi16(w_lo, w_lo);
        if AVG != 0 {
            res = _mm_avg_epu8(res, _mm_packus_epi16(r_avg[0], r_avg[0]));
        }
        st8(out, res);
        if W > 8 {
            let w_t = filter_6tap_vertical_words(r0[1], r1[1], r2[1], r3[1], r4[1], r5[1]);
            let mut res_t = _mm_packus_epi16(w_t, w_t);
            if AVG != 0 {
                res_t = _mm_avg_epu8(res_t, _mm_packus_epi16(r_avg[1], r_avg[1]));
            }
            st8(&mut out[W - 8..], res_t);
        }
    } else {
        let w_lo = filter_6tap_vertical_words(r0[0], r1[0], r2[0], r3[0], r4[0], r5[0]);
        let mut res = _mm_packus_epi16(w_lo, w_lo);
        if AVG != 0 {
            res = _mm_avg_epu8(res, _mm_packus_epi16(r_avg[0], r_avg[0]));
        }
        st4(out, res);
        if W > 4 {
            let w_t = filter_6tap_vertical_words(r0[1], r1[1], r2[1], r3[1], r4[1], r5[1]);
            let mut res_t = _mm_packus_epi16(w_t, w_t);
            if AVG != 0 {
                res_t = _mm_avg_epu8(res_t, _mm_packus_epi16(r_avg[1], r_avg[1]));
            }
            st4(&mut out[W - 4..], res_t);
        }
    }
}

/// The vertical filter at width 16, 17, 8, 9, 4 or 5: the five-row window carried in
/// widened registers and one new row read per output row via `split_views`.
#[target_feature(enable = "sse2")]
#[inline]
fn ver_lanes<
    S: RefSamples + Copy,
    const W: usize,
    const H: usize,
    const SH: usize,
    const AVG: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    let s = src.span::<W, SH>(-2, 0);
    let mut d = dst.span_mut::<W, H>(0, 0);
    let (Some((mut sh, st)), Some((dh, dt))) =
        (s.split_views::<W, SH>(), d.split_rows_mut::<W, H>())
    else {
        ver_narrow::<S, W, H, SH, AVG>(src, dst);
        return;
    };

    let mut next_r = || ver_load_row_view::<W, _>(sh.next().expect("ver_sse2 src row"));
    let (mut r0, mut r1, mut r2, mut r3, mut r4) =
        (next_r(), next_r(), next_r(), next_r(), next_r());

    for out in dh {
        let r5 = next_r();
        ver_store_row::<W, AVG>(out, &r0, &r1, &r2, &r3, &r4, &r5);
        (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
    }
    let r5 = ver_load_row_view::<W, _>(st);
    ver_store_row::<W, AVG>(dt, &r0, &r1, &r2, &r3, &r4, &r5);
}

/// The widths the lane path has no form for: the scalar over the same span.
#[target_feature(enable = "sse2")]
#[inline]
fn ver_odd<
    S: RefSamples + Copy,
    const W: usize,
    const H: usize,
    const SH: usize,
    const AVG: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    ver_narrow::<S, W, H, SH, AVG>(src, dst);
}

simd_entry! {
    #[target_feature(enable = "sse2")]
    fn ver_block_sse2<
        S: RefSamples + Copy,
        const W: usize,
        const H: usize,
        const SH: usize,
        const AVG: usize,
    >(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        _token: Sse2Token,
    ) {
        match W {
            17 | 16 | 9 | 8 | 5 | 4 => ver_lanes::<S, W, H, SH, AVG>(src, dst),
            _ => ver_odd::<S, W, H, SH, AVG>(src, dst),
        }
    }
}

#[cold]
#[inline(never)]
fn ver_block_fallback<
    S: RefSamples + Copy,
    const W: usize,
    const H: usize,
    const SH: usize,
    const AVG: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    if W == 16
        && let Some(token) = Avx2Token::try_new_enabled()
    {
        ver_lanes_avx2_16x::<S, H, SH, AVG>(src, dst, token)
    } else if W == 8
        && let Some(token) = Avx2Token::try_new_enabled()
    {
        ver_lanes_avx2_8x::<S, H, SH, AVG>(src, dst, token)
    } else {
        ver_block_sse2::<S, W, H, SH, AVG>(src, dst, sse2_token())
    }
}

/// `McHorVer02` over one const-shape block: the width picks the path, and the
/// `match` folds because `W` is a constant.
#[inline(always)]
fn ver_block<
    S: RefSamples + Copy,
    const W: usize,
    const H: usize,
    const SH: usize,
    const AVG: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    if W == 16 {
        if let Some(token) = Avx2Token::try_fast_enabled() {
            ver_lanes_avx2_16x::<S, H, SH, AVG>(src, dst, token)
        } else {
            ver_block_fallback::<S, W, H, SH, AVG>(src, dst)
        }
    } else if W == 8 {
        if let Some(token) = Avx2Token::try_fast_enabled() {
            ver_lanes_avx2_8x::<S, H, SH, AVG>(src, dst, token)
        } else {
            ver_block_fallback::<S, W, H, SH, AVG>(src, dst)
        }
    } else {
        ver_block_sse2::<S, W, H, SH, AVG>(src, dst, sse2_token())
    }
}

/// The run-time-shape twin — cold, and scalar; see [`McLeaves`].
#[cold]
#[inline(never)]
fn ver_any<S: RefSamples + Copy, const AVG: usize>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    width: usize,
    height: usize,
) {
    for dy in 0..height as isize {
        let out = dst.row_mut(dy, 0, width);
        for (x, o) in out.iter_mut().enumerate() {
            let t: [u8; 6] = std::array::from_fn(|k| src.at(x as isize, dy + k as isize - 2));
            let mut v = WelsClip1((filter_input_8bit(&t) + 16) >> 5);
            if AVG != 0 {
                v = ((v as u32 + t[AVG] as u32 + 1) >> 1) as u8;
            }
            *o = v;
        }
    }
}

/// Public safe entry point for SSE2 vertical half-pel filter.
pub fn mc_hor_ver02<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    width: usize,
    height: usize,
) {
    ver_shaped::<Sse2Leaves, S, 0>(src, dst, width, height)
}

// ============================================================================
// 2D Center 6x6-Tap Filter: McHorVer22 (SSSE3)
// ============================================================================

#[target_feature(enable = "ssse3")]
#[inline]
fn hor_filter_4px_16bit(v0: __m128i, v1: __m128i) -> __m128i {
    let mask_01 = _mm_setr_epi8(0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7, 8, 9);
    let mask_23 = _mm_setr_epi8(4, 5, 6, 7, 6, 7, 8, 9, 8, 9, 10, 11, 10, 11, 12, 13);

    let coeff_01 = _mm_setr_epi16(1, -5, 1, -5, 1, -5, 1, -5);
    let coeff_23 = _mm_set1_epi16(20);
    let coeff_45 = _mm_setr_epi16(-5, 1, -5, 1, -5, 1, -5, 1);

    let p01 = _mm_shuffle_epi8(v0, mask_01);
    let p23 = _mm_shuffle_epi8(v0, mask_23);
    let v_align4 = _mm_alignr_epi8(v1, v0, 8);
    let p45 = _mm_shuffle_epi8(v_align4, mask_01);

    let m01 = _mm_madd_epi16(p01, coeff_01);
    let m23 = _mm_madd_epi16(p23, coeff_23);
    let m45 = _mm_madd_epi16(p45, coeff_45);

    let sum = _mm_add_epi32(_mm_add_epi32(m01, m45), m23);
    let rounded = _mm_add_epi32(sum, _mm_set1_epi32(512));
    _mm_srai_epi32(rounded, 10)
}

#[target_feature(enable = "ssse3")]
#[inline]
fn hor_filter_8px_from_regs(v0: __m128i, v1: __m128i, v2: __m128i) -> __m128i {
    let s0 = hor_filter_4px_16bit(v0, v1);
    let v0_hi = _mm_alignr_epi8(v1, v0, 8);
    let v1_hi = _mm_alignr_epi8(v2, v1, 8);
    let s1 = hor_filter_4px_16bit(v0_hi, v1_hi);
    _mm_packs_epi32(s0, s1)
}

/// Loads one row view of `SW` bytes (`SW <= 22`) into three 8-word `i16` vectors
/// (`[__m128i; 3]`) using only 16-byte and 8-byte register loads.
#[target_feature(enable = "ssse3")]
#[inline]
fn cen_load_row_view<const SW: usize, V: RowSampleView<SW>>(sr: V) -> [__m128i; 3] {
    let zero = _mm_setzero_si128();
    if SW >= 16 {
        let v01 = ld16(&sr.sub::<16>(0));
        let v2 = ld8(&sr.sub::<8>(SW - 8));
        [
            _mm_unpacklo_epi8(v01, zero),
            _mm_unpackhi_epi8(v01, zero),
            _mm_unpacklo_epi8(v2, zero),
        ]
    } else if SW >= 8 {
        let v0 = ld8(&sr.sub::<8>(0));
        let v1 = ld8(&sr.sub::<8>(SW - 8));
        [
            _mm_unpacklo_epi8(v0, zero),
            _mm_unpacklo_epi8(v1, zero),
            zero,
        ]
    } else {
        let mut buf = [0u8; 8];
        buf[..SW].copy_from_slice(&sr.sub::<SW>(0));
        let v0 = ld8(&buf);
        [_mm_unpacklo_epi8(v0, zero), zero, zero]
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
fn cen_load_row<R: BlockRows, const SW: usize>(r: &R, y: usize) -> [__m128i; 3] {
    let row = r.row::<SW>(y, 0);
    cen_load_row_view::<SW, &[u8; SW]>(&row)
}

macro_rules! cen_filter_row {
    ($out:expr, $W:expr, $SW:expr, $MODE:expr, $w0:expr, $w1:expr, $w2:expr, $w3:expr, $w4:expr, $w5:expr) => {{
        let out = $out;
        let t0 = filter_6tap_intermediate_8_samples($w0[0], $w1[0], $w2[0], $w3[0], $w4[0], $w5[0]);
        if $W >= 16 {
            let t1 =
                filter_6tap_intermediate_8_samples($w0[1], $w1[1], $w2[1], $w3[1], $w4[1], $w5[1]);
            let t2_overlap =
                filter_6tap_intermediate_8_samples($w0[2], $w1[2], $w2[2], $w3[2], $w4[2], $w5[2]);
            let t2 = if $SW == 22 {
                _mm_srli_si128::<4>(t2_overlap)
            } else {
                _mm_srli_si128::<6>(t2_overlap)
            };
            let w_lo = hor_filter_8px_from_regs(t0, t1, t2);
            let w_hi = hor_filter_8px_from_regs(t1, t2, _mm_setzero_si128());
            let mut res16 = _mm_packus_epi16(w_lo, w_hi);
            if $MODE == 1 || $MODE == 3 {
                let (v_lo, v_hi) = if $MODE == 1 {
                    (_mm_alignr_epi8(t1, t0, 4), _mm_alignr_epi8(t2, t1, 4))
                } else {
                    (_mm_alignr_epi8(t1, t0, 6), _mm_alignr_epi8(t2, t1, 6))
                };
                let round16 = _mm_set1_epi16(16);
                let s_lo = _mm_srai_epi16(_mm_add_epi16(v_lo, round16), 5);
                let s_hi = _mm_srai_epi16(_mm_add_epi16(v_hi, round16), 5);
                res16 = _mm_avg_epu8(res16, _mm_packus_epi16(s_lo, s_hi));
            } else if $MODE == 2 || $MODE == 4 {
                let wh = if $MODE == 2 { &$w2 } else { &$w3 };
                let r0 = _mm_packus_epi16(wh[0], wh[1]);
                let rt = _mm_packus_epi16(wh[2], wh[2]);
                let r1 = _mm_srli_si128::<3>(rt);
                let r_hi = _mm_alignr_epi8(r1, r0, 8);
                let sum_lo = filter_6tap_8px(r0);
                let sum_hi = filter_6tap_8px(r_hi);
                let round16 = _mm_set1_epi16(16);
                let s_lo = _mm_srai_epi16(_mm_add_epi16(sum_lo, round16), 5);
                let s_hi = _mm_srai_epi16(_mm_add_epi16(sum_hi, round16), 5);
                res16 = _mm_avg_epu8(res16, _mm_packus_epi16(s_lo, s_hi));
            }
            st16(out, res16);
            if $W > 16 {
                let v0 = _mm_alignr_epi8(t2, t1, 10);
                let v1 = _mm_srli_si128::<10>(t2);
                let s0 = hor_filter_4px_16bit(v0, v1);
                let w4 = _mm_packs_epi32(s0, s0);
                st4(&mut out[$W - 4..], _mm_packus_epi16(w4, w4));
            }
        } else if $W >= 8 {
            let t1_overlap =
                filter_6tap_intermediate_8_samples($w0[1], $w1[1], $w2[1], $w3[1], $w4[1], $w5[1]);
            let t1 = if $SW == 14 {
                _mm_srli_si128::<4>(t1_overlap)
            } else {
                _mm_srli_si128::<6>(t1_overlap)
            };
            let w_lo = hor_filter_8px_from_regs(t0, t1, _mm_setzero_si128());
            let mut res8 = _mm_packus_epi16(w_lo, w_lo);
            if $MODE == 1 || $MODE == 3 {
                let v_lo = if $MODE == 1 {
                    _mm_alignr_epi8(t1, t0, 4)
                } else {
                    _mm_alignr_epi8(t1, t0, 6)
                };
                let s_lo = _mm_srai_epi16(_mm_add_epi16(v_lo, _mm_set1_epi16(16)), 5);
                res8 = _mm_avg_epu8(res8, _mm_packus_epi16(s_lo, s_lo));
            } else if $MODE == 2 || $MODE == 4 {
                let wh = if $MODE == 2 { &$w2 } else { &$w3 };
                let r0 = _mm_packus_epi16(wh[0], wh[0]);
                let rt = _mm_packus_epi16(wh[1], wh[1]);
                let r1 = _mm_srli_si128::<3>(rt);
                let raw0 = _mm_unpacklo_epi64(r0, r1);
                let sum0 = filter_6tap_8px(raw0);
                let s_lo = _mm_srai_epi16(_mm_add_epi16(sum0, _mm_set1_epi16(16)), 5);
                res8 = _mm_avg_epu8(res8, _mm_packus_epi16(s_lo, s_lo));
            }
            st8(out, res8);
            if $W > 8 {
                let v0 = _mm_alignr_epi8(t1, t0, 10);
                let v1 = _mm_srli_si128::<10>(t1);
                let s0 = hor_filter_4px_16bit(v0, v1);
                let w4 = _mm_packs_epi32(s0, s0);
                st4(&mut out[$W - 4..], _mm_packus_epi16(w4, w4));
            }
        } else if $W >= 4 {
            let t1_overlap =
                filter_6tap_intermediate_8_samples($w0[1], $w1[1], $w2[1], $w3[1], $w4[1], $w5[1]);
            let t1 = if $SW == 10 {
                _mm_srli_si128::<12>(t1_overlap)
            } else {
                _mm_srli_si128::<14>(t1_overlap)
            };
            let s0 = hor_filter_4px_16bit(t0, t1);
            let w4 = _mm_packs_epi32(s0, s0);
            let mut res4 = _mm_packus_epi16(w4, w4);
            if $MODE == 1 || $MODE == 3 {
                let v_lo = if $MODE == 1 {
                    _mm_srli_si128::<4>(t0)
                } else {
                    _mm_srli_si128::<6>(t0)
                };
                let s_lo = _mm_srai_epi16(_mm_add_epi16(v_lo, _mm_set1_epi16(16)), 5);
                res4 = _mm_avg_epu8(res4, _mm_packus_epi16(s_lo, s_lo));
            } else if $MODE == 2 || $MODE == 4 {
                let wh = if $MODE == 2 { &$w2 } else { &$w3 };
                let r0 = _mm_packus_epi16(wh[0], wh[0]);
                let rt = _mm_packus_epi16(wh[1], wh[1]);
                let r1 = _mm_srli_si128::<7>(rt);
                let raw0 = _mm_unpacklo_epi64(r0, r1);
                let sum0 = filter_6tap_8px(raw0);
                let s_lo = _mm_srai_epi16(_mm_add_epi16(sum0, _mm_set1_epi16(16)), 5);
                res4 = _mm_avg_epu8(res4, _mm_packus_epi16(s_lo, s_lo));
            }
            st4(out, res4);
            if $W > 4 {
                let v0 = _mm_alignr_epi8(t1, t0, 2);
                let v1 = _mm_srli_si128::<2>(t1);
                let s1 = hor_filter_4px_16bit(v0, v1);
                let w4_t = _mm_packs_epi32(s1, s1);
                st4(&mut out[$W - 4..], _mm_packus_epi16(w4_t, w4_t));
            }
        } else {
            let mut tmp = [0i16; 8];
            st8_i16(&mut tmp, t0);
            for col in 0..$W {
                let t: &[i16; 6] = tmp[col..col + 6].try_into().unwrap();
                out[col] = WelsClip1((hor_filter_input_16bit(t) + 512) >> 10);
            }
        }
    }};
}

macro_rules! diag_filter_row {
    ($out:expr, $W:expr, $SW:expr, $r0:expr, $r1:expr, $r2:expr, $r3:expr, $r4:expr, $r5:expr, $sh_row:expr, $round16:expr) => {{
        let out: &mut [u8; $W] = $out;
        let sh_row = $sh_row;
        if $W == 16 {
            let v_lo = filter_6tap_vertical_words($r0.0, $r1.0, $r2.0, $r3.0, $r4.0, $r5.0);
            let v_hi = filter_6tap_vertical_words($r0.1, $r1.1, $r2.1, $r3.1, $r4.1, $r5.1);
            let ver16 = _mm_packus_epi16(v_lo, v_hi);

            let h0 = ld16(&sh_row.sub::<16>(0));
            let ht = ld8(&sh_row.sub::<8>($SW - 8));
            let h1 = _mm_srli_si128::<3>(ht);
            let h_hi = _mm_alignr_epi8(h1, h0, 8);
            let sum_lo = filter_6tap_8px(h0);
            let sum_hi = filter_6tap_8px(h_hi);
            let s_lo = _mm_srai_epi16(_mm_add_epi16(sum_lo, $round16), 5);
            let s_hi = _mm_srai_epi16(_mm_add_epi16(sum_hi, $round16), 5);
            let hor16 = _mm_packus_epi16(s_lo, s_hi);

            st16(out, _mm_avg_epu8(hor16, ver16));
        } else if $W == 8 {
            let v_lo = filter_6tap_vertical_words($r0.0, $r1.0, $r2.0, $r3.0, $r4.0, $r5.0);
            let ver8 = _mm_packus_epi16(v_lo, v_lo);

            let h0 = ld8(&sh_row.sub::<8>(0));
            let ht = ld8(&sh_row.sub::<8>($SW - 8));
            let h1 = _mm_srli_si128::<3>(ht);
            let raw0 = _mm_unpacklo_epi64(h0, h1);
            let sum0 = filter_6tap_8px(raw0);
            let s_lo = _mm_srai_epi16(_mm_add_epi16(sum0, $round16), 5);
            let hor8 = _mm_packus_epi16(s_lo, s_lo);

            st8(out, _mm_avg_epu8(hor8, ver8));
        } else {
            let v_lo = filter_6tap_vertical_words($r0.0, $r1.0, $r2.0, $r3.0, $r4.0, $r5.0);
            let ver4 = _mm_packus_epi16(v_lo, v_lo);

            let h0 = ld8(&sh_row.sub::<8>(0));
            let ht = ld4(&sh_row.sub::<4>($SW - 4));
            let h1 = _mm_srli_si128::<3>(ht);
            let raw0 = _mm_unpacklo_epi64(h0, h1);
            let sum0 = filter_6tap_8px(raw0);
            let s_lo = _mm_srai_epi16(_mm_add_epi16(sum0, $round16), 5);
            let hor4 = _mm_packus_epi16(s_lo, s_lo);

            st4(out, _mm_avg_epu8(hor4, ver4));
        }
    }};
}

#[cold]
#[inline(never)]
#[target_feature(enable = "ssse3")]
fn cen_narrow<
    S: RefSamples + Copy,
    const W: usize,
    const SW: usize,
    const H: usize,
    const SH: usize,
    const MODE: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    const {
        assert!(
            SW == W + 5
                && SH == H + 5
                && H >= 1
                && (W == 17 || W == 16 || W == 9 || W == 8 || W == 5 || W <= 4),
            "mc_hor_ver22 shape invariant violated"
        );
        assert!(
            MODE == 0 || (MODE <= 4 && (W == 16 || W == 8 || W == 4)),
            "cen_qpel only supports luma partition widths 4, 8, and 16"
        );
    };
    let s = src.span::<SW, SH>(-2, -2);
    let mut d = dst.span_mut::<W, H>(0, 0);
    let (mut w0, mut w1, mut w2, mut w3, mut w4) = (
        cen_load_row::<_, SW>(&s, 0),
        cen_load_row::<_, SW>(&s, 1),
        cen_load_row::<_, SW>(&s, 2),
        cen_load_row::<_, SW>(&s, 3),
        cen_load_row::<_, SW>(&s, 4),
    );
    for y in 0..H {
        let w5 = cen_load_row::<_, SW>(&s, y + 5);
        let out = d.row_mut::<W>(y, 0);
        cen_filter_row!(out, W, SW, MODE, w0, w1, w2, w3, w4, w5);
        (w0, w1, w2, w3, w4) = (w1, w2, w3, w4, w5);
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "ssse3")]
fn diag_narrow<
    S: RefSamples + Copy,
    const W: usize,
    const SW: usize,
    const H: usize,
    const SH: usize,
    const VX: isize,
    const HY: isize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    const {
        assert!(
            (W == 16 || W == 8 || W == 4)
                && SW == W + 5
                && SH == H + 5
                && H >= 1
                && (VX == 0 || VX == 1)
                && (HY == 0 || HY == 1),
            "diag_block only supports luma partition widths 4, 8, and 16"
        );
    };
    let sh = src.span::<SW, H>(HY, -2);
    let sv = src.span::<W, SH>(-2, VX);
    let mut d = dst.span_mut::<W, H>(0, 0);
    let zero = _mm_setzero_si128();
    let round16 = _mm_set1_epi16(16);

    let load_ver = |y: usize| -> (__m128i, __m128i) {
        if W == 16 {
            let raw = ld16(&sv.row::<16>(y, 0));
            (_mm_unpacklo_epi8(raw, zero), _mm_unpackhi_epi8(raw, zero))
        } else if W == 8 {
            let raw = ld8(&sv.row::<8>(y, 0));
            (_mm_unpacklo_epi8(raw, zero), zero)
        } else {
            let raw = ld4(&sv.row::<4>(y, 0));
            (_mm_unpacklo_epi8(raw, zero), zero)
        }
    };

    let (mut r0, mut r1, mut r2, mut r3, mut r4) = (
        load_ver(0),
        load_ver(1),
        load_ver(2),
        load_ver(3),
        load_ver(4),
    );

    for y in 0..H {
        let r5 = load_ver(y + 5);
        let out = d.row_mut::<W>(y, 0);
        let sh_row = sh.row::<SW>(y, 0);
        let sh_view: &[u8; SW] = &sh_row;
        diag_filter_row!(out, W, SW, r0, r1, r2, r3, r4, r5, sh_view, round16);
        (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
    }
}

simd_entry! {
    /// AVX2 `McHorVer22` (and fused `McHorVer12/21/32/23`) for `W = 16, SW = 21`.
    /// Holds only 5 widened `ymm` rows (reloading the 8-byte right overlap `13..21` from
    /// L1d via sliding row views instead of keeping 5 extra `xmm` registers live),
    /// eliminating the SSSE3 `0x160`-byte stack frame and register spills. `MODE = 2`
    /// handles both `McHorVer21` (`hy = false`) and `McHorVer23` (`hy = true`).
    #[target_feature(enable = "avx2")]
    fn cen_block_avx2_16x<S: RefSamples + Copy, const H: usize, const SH: usize, const MODE: usize>(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        hy: bool,
        _token: Avx2Token,
    ) {
        const {
            assert!(SH == H + 5 && H >= 1 && (MODE <= 3), "invalid cen_block_avx2_16x params");
        };
        let s = src.span::<21, SH>(-2, -2);
        let mut d = dst.span_mut::<16, H>(0, 0);
        let (Some((mut sh, st)), Some((dh, dt))) =
            (s.split_views::<21, SH>(), d.split_rows_mut::<16, H>())
        else {
            if MODE == 2 && hy {
                cen_narrow::<S, 16, 21, H, SH, 4>(src, dst);
            } else {
                cen_narrow::<S, 16, 21, H, SH, MODE>(src, dst);
            }
            return;
        };

        if MODE == 0 || MODE == 2 {
            // Horizontal-first 6-tap: collapses each 21-byte row into one 16x`i16` `ymm`
            // (eliminating the 6x/row upper-overlap reload and `t_hi_ov`), fuses `+512` into
            // `vpmaddwd`, and for `MODE == 2` reuses `t2`/`t3` directly as the horizontal half-pel.
            let mut t0 = filter_6tap_16px_avx2_i16(sh.next().expect("cen_avx2_16 row"));
            let mut t1 = filter_6tap_16px_avx2_i16(sh.next().expect("cen_avx2_16 row"));
            let mut t2 = filter_6tap_16px_avx2_i16(sh.next().expect("cen_avx2_16 row"));
            let mut t3 = filter_6tap_16px_avx2_i16(sh.next().expect("cen_avx2_16 row"));
            let mut t4 = filter_6tap_16px_avx2_i16(sh.next().expect("cen_avx2_16 row"));

            let emit = |out: &mut [u8; 16],
                        a0: __m256i,
                        a1: __m256i,
                        a2: __m256i,
                        a3: __m256i,
                        a4: __m256i,
                        a5: __m256i| {
                let mut res16 = ver_6tap_16px_i16_avx2(a0, a1, a2, a3, a4, a5);
                if MODE == 2 {
                    let th = if hy { a3 } else { a2 };
                    let sh16 = _mm256_srai_epi16::<5>(_mm256_add_epi16(th, _mm256_set1_epi16(16)));
                    let hor16 = _mm_packus_epi16(
                        _mm256_castsi256_si128(sh16),
                        _mm256_extracti128_si256::<1>(sh16),
                    );
                    res16 = _mm_avg_epu8(res16, hor16);
                }
                st16(out, res16);
            };

            for out in dh {
                let t5 = filter_6tap_16px_avx2_i16(sh.next().expect("cen_avx2_16 row"));
                emit(out, t0, t1, t2, t3, t4, t5);
                (t0, t1, t2, t3, t4) = (t1, t2, t3, t4, t5);
            }
            let t5 = filter_6tap_16px_avx2_i16(st);
            emit(dt, t0, t1, t2, t3, t4, t5);
            return;
        }

        // Horizontal-first for `MODE == 1` (`ver` at `sr[2..18]`) and `MODE == 3` (`sr[3..19]`):
        // keep only the 5 `t0..t4` `ymm` intermediates live (zero vector spills) and reload the
        // L1d-hot `sr[2..18]` / `sr[3..19]` rows via `raw0..raw4` views instead of running two
        // `hor_filter_8px_16bit_avx2` passes + `vpshufd`.
        let load_ver = |sr: <S::Span<'_> as BlockRows>::View<'_, 21>| -> __m256i {
            let off = const { if MODE == 1 { 2 } else { 3 } };
            _mm256_cvtepu8_epi16(ld16(&sr.sub::<16>(off)))
        };

        let mut raw0 = sh.next().expect("cen_avx2_16 row");
        let mut raw1 = sh.next().expect("cen_avx2_16 row");
        let mut raw2 = sh.next().expect("cen_avx2_16 row");
        let mut raw3 = sh.next().expect("cen_avx2_16 row");
        let mut raw4 = sh.next().expect("cen_avx2_16 row");
        let mut t0 = filter_6tap_16px_avx2_i16(raw0);
        let mut t1 = filter_6tap_16px_avx2_i16(raw1);
        let mut t2 = filter_6tap_16px_avx2_i16(raw2);
        let mut t3 = filter_6tap_16px_avx2_i16(raw3);
        let mut t4 = filter_6tap_16px_avx2_i16(raw4);

        let emit = |out: &mut [u8; 16],
                    a0: __m256i,
                    a1: __m256i,
                    a2: __m256i,
                    a3: __m256i,
                    a4: __m256i,
                    a5: __m256i,
                    s0: <S::Span<'_> as BlockRows>::View<'_, 21>,
                    s1: <S::Span<'_> as BlockRows>::View<'_, 21>,
                    s2: <S::Span<'_> as BlockRows>::View<'_, 21>,
                    s3: <S::Span<'_> as BlockRows>::View<'_, 21>,
                    s4: <S::Span<'_> as BlockRows>::View<'_, 21>,
                    s5: <S::Span<'_> as BlockRows>::View<'_, 21>| {
            let cen16 = ver_6tap_16px_i16_avx2(a0, a1, a2, a3, a4, a5);
            let vw = filter_6tap_vertical_avx2(
                load_ver(s0),
                load_ver(s1),
                load_ver(s2),
                load_ver(s3),
                load_ver(s4),
                load_ver(s5),
            );
            let ver16 = _mm_packus_epi16(
                _mm256_castsi256_si128(vw),
                _mm256_extracti128_si256::<1>(vw),
            );
            st16(out, _mm_avg_epu8(cen16, ver16));
        };

        for out in dh {
            let raw5 = sh.next().expect("cen_avx2_16 row");
            let t5 = filter_6tap_16px_avx2_i16(raw5);
            emit(
                out, t0, t1, t2, t3, t4, t5, raw0, raw1, raw2, raw3, raw4, raw5,
            );
            (t0, t1, t2, t3, t4) = (t1, t2, t3, t4, t5);
            (raw0, raw1, raw2, raw3, raw4) = (raw1, raw2, raw3, raw4, raw5);
        }
        let t5 = filter_6tap_16px_avx2_i16(st);
        emit(dt, t0, t1, t2, t3, t4, t5, raw0, raw1, raw2, raw3, raw4, st);
    }

    /// AVX2 `McHorVer22` (and fused `McHorVer12/21/32/23`) for `W = 8, SW = 13`.
    /// Each 13-byte row fits in a single `ymm` register (5 live window registers total).
    #[target_feature(enable = "avx2")]
    fn cen_block_avx2_8x<S: RefSamples + Copy, const H: usize, const SH: usize, const MODE: usize>(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        hy: bool,
        _token: Avx2Token,
    ) {
        const {
            assert!(SH == H + 5 && H >= 1 && (MODE <= 3), "invalid cen_block_avx2_8x params");
        };
        let s = src.span::<13, SH>(-2, -2);
        let mut d = dst.span_mut::<8, H>(0, 0);
        let (Some((mut sh, st)), Some((dh, dt))) =
            (s.split_views::<13, SH>(), d.split_rows_mut::<8, H>())
        else {
            if MODE == 2 && hy {
                cen_narrow::<S, 8, 13, H, SH, 4>(src, dst);
            } else {
                cen_narrow::<S, 8, 13, H, SH, MODE>(src, dst);
            }
            return;
        };

        let load_raw13 = |sr: <S::Span<'_> as BlockRows>::View<'_, 13>| -> __m128i {
            let b0 = ld8(&sr.sub::<8>(0));
            let bt = ld8(&sr.sub::<8>(5));
            _mm_unpacklo_epi64(b0, _mm_srli_si128::<3>(bt))
        };

        if MODE == 0 || MODE == 2 {
            let mut t0 = filter_6tap_8px(load_raw13(sh.next().expect("cen_avx2_8 row")));
            let mut t1 = filter_6tap_8px(load_raw13(sh.next().expect("cen_avx2_8 row")));
            let mut t2 = filter_6tap_8px(load_raw13(sh.next().expect("cen_avx2_8 row")));
            let mut t3 = filter_6tap_8px(load_raw13(sh.next().expect("cen_avx2_8 row")));
            let mut t4 = filter_6tap_8px(load_raw13(sh.next().expect("cen_avx2_8 row")));

            let emit = |out: &mut [u8; 8],
                        a0: __m128i,
                        a1: __m128i,
                        a2: __m128i,
                        a3: __m128i,
                        a4: __m128i,
                        a5: __m128i| {
                let mut res8 = ver_6tap_8px_i16_avx2(a0, a1, a2, a3, a4, a5);
                if MODE == 2 {
                    let th = if hy { a3 } else { a2 };
                    let sh16 = _mm_srai_epi16::<5>(_mm_add_epi16(th, _mm_set1_epi16(16)));
                    res8 = _mm_avg_epu8(res8, _mm_packus_epi16(sh16, sh16));
                }
                st8(out, res8);
            };

            for out in dh {
                let t5 = filter_6tap_8px(load_raw13(sh.next().expect("cen_avx2_8 row")));
                emit(out, t0, t1, t2, t3, t4, t5);
                (t0, t1, t2, t3, t4) = (t1, t2, t3, t4, t5);
            }
            let t5 = filter_6tap_8px(load_raw13(st));
            emit(dt, t0, t1, t2, t3, t4, t5);
            return;
        }

        let mut raw0 = load_raw13(sh.next().expect("cen_avx2_8 row"));
        let mut raw1 = load_raw13(sh.next().expect("cen_avx2_8 row"));
        let mut raw2 = load_raw13(sh.next().expect("cen_avx2_8 row"));
        let mut raw3 = load_raw13(sh.next().expect("cen_avx2_8 row"));
        let mut raw4 = load_raw13(sh.next().expect("cen_avx2_8 row"));
        let (mut r0, mut r1, mut r2, mut r3, mut r4) = (
            _mm256_cvtepu8_epi16(raw0),
            _mm256_cvtepu8_epi16(raw1),
            _mm256_cvtepu8_epi16(raw2),
            _mm256_cvtepu8_epi16(raw3),
            _mm256_cvtepu8_epi16(raw4),
        );
        let _ = (&mut raw0, &mut raw1);

        let filter_and_store = |out: &mut [u8; 8], t: __m256i, raw_h: __m128i| {
            let t0 = _mm256_castsi256_si128(t);
            let t1 = _mm256_extracti128_si256::<1>(t);
            let t04 = _mm_alignr_epi8::<8>(t1, t0);
            let s_lo =
                hor_filter_8px_16bit_avx2(_mm256_set_m128i(t04, t0), _mm256_set_m128i(t1, t04));
            let w_lo = _mm_packs_epi32(
                _mm256_castsi256_si128(s_lo),
                _mm256_extracti128_si256::<1>(s_lo),
            );
            let mut res8 = _mm_packus_epi16(w_lo, w_lo);
            if MODE == 1 || MODE == 3 {
                let v_lo = if MODE == 1 {
                    _mm_alignr_epi8::<4>(t1, t0)
                } else {
                    _mm_alignr_epi8::<6>(t1, t0)
                };
                let s0 = _mm_srai_epi16::<5>(_mm_add_epi16(v_lo, _mm_set1_epi16(16)));
                res8 = _mm_avg_epu8(res8, _mm_packus_epi16(s0, s0));
            } else if MODE == 2 {
                let sum0 = filter_6tap_8px(raw_h);
                let s0 = _mm_srai_epi16::<5>(_mm_add_epi16(sum0, _mm_set1_epi16(16)));
                res8 = _mm_avg_epu8(res8, _mm_packus_epi16(s0, s0));
            }
            st8(out, res8);
        };

        for out in dh {
            let raw5 = load_raw13(sh.next().expect("cen_avx2_8 row"));
            let r5 = _mm256_cvtepu8_epi16(raw5);
            let t = filter_6tap_intermediate_avx2(r0, r1, r2, r3, r4, r5);
            let raw_h = if hy { raw3 } else { raw2 };
            filter_and_store(out, t, raw_h);
            (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
            if MODE == 2 {
                (raw2, raw3, raw4) = (raw3, raw4, raw5);
            }
        }
        let raw5 = load_raw13(st);
        let r5 = _mm256_cvtepu8_epi16(raw5);
        let t = filter_6tap_intermediate_avx2(r0, r1, r2, r3, r4, r5);
        let raw_h = if hy { raw3 } else { raw2 };
        filter_and_store(dt, t, raw_h);
    }

    /// AVX2 fused `McHorVer11/13/31/33` for `W = 16, SW = 21`, unifying vertical and
    /// horizontal taps onto a single `(-2, -2)` span with a 5-`ymm` vertical window.
    #[target_feature(enable = "avx2")]
    fn diag_block_avx2_16x<S: RefSamples + Copy, const H: usize, const SH: usize>(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        vx: bool,
        hy: bool,
        _token: Avx2Token,
    ) {
        const { assert!(SH == H + 5 && H >= 1, "invalid diag_block_avx2_16x params") };
        let s = src.span::<21, SH>(-2, -2);
        let mut d = dst.span_mut::<16, H>(0, 0);
        let (Some((mut sh, st)), Some((dh, dt))) =
            (s.split_views::<21, SH>(), d.split_rows_mut::<16, H>())
        else {
            match (vx, hy) {
                (false, false) => diag_narrow::<S, 16, 21, H, SH, 0, 0>(src, dst),
                (false, true) => diag_narrow::<S, 16, 21, H, SH, 0, 1>(src, dst),
                (true, false) => diag_narrow::<S, 16, 21, H, SH, 1, 0>(src, dst),
                (true, true) => diag_narrow::<S, 16, 21, H, SH, 1, 1>(src, dst),
            }
            return;
        };

        let load_ver = |row: <S::Span<'_> as BlockRows>::View<'_, 21>| -> __m256i {
            let raw = if vx {
                ld16(&row.sub::<16>(3))
            } else {
                ld16(&row.sub::<16>(2))
            };
            _mm256_cvtepu8_epi16(raw)
        };

        let v0 = sh.next().expect("diag_avx2_16 row");
        let v1 = sh.next().expect("diag_avx2_16 row");
        let mut v2 = sh.next().expect("diag_avx2_16 row");
        let mut v3 = sh.next().expect("diag_avx2_16 row");
        let mut v4 = sh.next().expect("diag_avx2_16 row");
        let (mut r0, mut r1, mut r2, mut r3, mut r4) = (
            load_ver(v0),
            load_ver(v1),
            load_ver(v2),
            load_ver(v3),
            load_ver(v4),
        );

        for out in dh {
            let v5 = sh.next().expect("diag_avx2_16 row");
            let r5 = load_ver(v5);
            let w = filter_6tap_vertical_avx2(r0, r1, r2, r3, r4, r5);
            let ver16 = _mm_packus_epi16(
                _mm256_castsi256_si128(w),
                _mm256_extracti128_si256::<1>(w),
            );
            let hor16 = filter_6tap_16px_avx2_u8(if hy { v3 } else { v2 });
            st16(out, _mm_avg_epu8(hor16, ver16));
            (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
            (v2, v3, v4) = (v3, v4, v5);
        }
        let r5 = load_ver(st);
        let w = filter_6tap_vertical_avx2(r0, r1, r2, r3, r4, r5);
        let ver16 = _mm_packus_epi16(
            _mm256_castsi256_si128(w),
            _mm256_extracti128_si256::<1>(w),
        );
        let hor16 = filter_6tap_16px_avx2_u8(if hy { v3 } else { v2 });
        st16(dt, _mm_avg_epu8(hor16, ver16));
    }

    /// 128-bit VEX/AVX2 fused `McHorVer11/13/31/33` for `W = 8, SW = 13` (no `ymm`, zero
    /// `vzeroupper`). Replaces four `(VX, HY)` SSSE3 instantiations with a single `(-2, -2)`
    /// span and loads each 13-byte row once, sharing it between the vertical and horizontal taps.
    #[target_feature(enable = "avx2")]
    fn diag_block_avx2_8x<S: RefSamples + Copy, const H: usize, const SH: usize>(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        vx: bool,
        hy: bool,
        _token: Avx2Token,
    ) {
        const { assert!(SH == H + 5 && H >= 1, "invalid diag_block_avx2_8x params") };
        let s = src.span::<13, SH>(-2, -2);
        let mut d = dst.span_mut::<8, H>(0, 0);
        let (Some((mut sh, st)), Some((dh, dt))) =
            (s.split_views::<13, SH>(), d.split_rows_mut::<8, H>())
        else {
            match (vx, hy) {
                (false, false) => diag_narrow::<S, 8, 13, H, SH, 0, 0>(src, dst),
                (false, true) => diag_narrow::<S, 8, 13, H, SH, 0, 1>(src, dst),
                (true, false) => diag_narrow::<S, 8, 13, H, SH, 1, 0>(src, dst),
                (true, true) => diag_narrow::<S, 8, 13, H, SH, 1, 1>(src, dst),
            }
            return;
        };

        let load_raw13 = |sr: <S::Span<'_> as BlockRows>::View<'_, 13>| -> __m128i {
            _mm_unpacklo_epi64(
                ld8(&sr.sub::<8>(0)),
                _mm_srli_si128::<3>(ld8(&sr.sub::<8>(5))),
            )
        };
        let to_ver = |raw: __m128i| -> __m128i {
            _mm_cvtepu8_epi16(if vx {
                _mm_srli_si128::<3>(raw)
            } else {
                _mm_srli_si128::<2>(raw)
            })
        };

        let raw0 = load_raw13(sh.next().expect("diag_avx2_8 row"));
        let raw1 = load_raw13(sh.next().expect("diag_avx2_8 row"));
        let mut raw2 = load_raw13(sh.next().expect("diag_avx2_8 row"));
        let mut raw3 = load_raw13(sh.next().expect("diag_avx2_8 row"));
        let mut raw4 = load_raw13(sh.next().expect("diag_avx2_8 row"));
        let (mut r0, mut r1, mut r2, mut r3, mut r4) = (
            to_ver(raw0),
            to_ver(raw1),
            to_ver(raw2),
            to_ver(raw3),
            to_ver(raw4),
        );
        let round16 = _mm_set1_epi16(16);

        let emit = |out: &mut [u8; 8],
                    a0: __m128i,
                    a1: __m128i,
                    a2: __m128i,
                    a3: __m128i,
                    a4: __m128i,
                    a5: __m128i,
                    raw_h: __m128i| {
            let vw = filter_6tap_vertical_words(a0, a1, a2, a3, a4, a5);
            let ver8 = _mm_packus_epi16(vw, vw);
            let hw = _mm_srai_epi16::<5>(_mm_add_epi16(filter_6tap_8px(raw_h), round16));
            let hor8 = _mm_packus_epi16(hw, hw);
            st8(out, _mm_avg_epu8(hor8, ver8));
        };

        for out in dh {
            let raw5 = load_raw13(sh.next().expect("diag_avx2_8 row"));
            let r5 = to_ver(raw5);
            emit(out, r0, r1, r2, r3, r4, r5, if hy { raw3 } else { raw2 });
            (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
            (raw2, raw3, raw4) = (raw3, raw4, raw5);
        }
        let r5 = to_ver(load_raw13(st));
        emit(dt, r0, r1, r2, r3, r4, r5, if hy { raw3 } else { raw2 });
    }

    /// `McHorVer22` (and fused `McHorVer12/21/32/23` when `MODE != 0`) over one const-shape
    /// block: the vertical 6-tap and horizontal 6-tap executed entirely in XMM registers
    /// over a sliding 6-row window.
    #[target_feature(enable = "ssse3")]
    fn cen_block<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const SH: usize,
        const MODE: usize,
    >(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        _token: Ssse3Token,
    ) {
        const {
            assert!(
                SW == W + 5
                    && SH == H + 5
                    && H >= 1
                    && (W == 17 || W == 16 || W == 9 || W == 8 || W == 5 || W <= 4),
                "mc_hor_ver22 shape invariant violated"
            );
            assert!(
                MODE == 0 || (MODE <= 4 && (W == 16 || W == 8 || W == 4)),
                "cen_qpel only supports luma partition widths 4, 8, and 16"
            );
        };
        let s = src.span::<SW, SH>(-2, -2);
        let mut d = dst.span_mut::<W, H>(0, 0);
        let (Some((mut sh, st)), Some((dh, dt))) =
            (s.split_views::<SW, SH>(), d.split_rows_mut::<W, H>())
        else {
            cen_narrow::<S, W, SW, H, SH, MODE>(src, dst);
            return;
        };

        let mut next_w = || cen_load_row_view::<SW, _>(sh.next().expect("cen_block row"));
        let (mut w0, mut w1, mut w2, mut w3, mut w4) =
            (next_w(), next_w(), next_w(), next_w(), next_w());

        for out in dh {
            let w5 = next_w();
            cen_filter_row!(out, W, SW, MODE, w0, w1, w2, w3, w4, w5);
            (w0, w1, w2, w3, w4) = (w1, w2, w3, w4, w5);
        }
        let w5 = cen_load_row_view::<SW, _>(st);
        cen_filter_row!(dt, W, SW, MODE, w0, w1, w2, w3, w4, w5);
    }

    /// Fused `McHorVer11/13/31/33` over one const-shape block: slides the 6-row vertical
    /// window down `sv` while filtering each row of `sh` horizontally and averaging in XMM
    /// registers with no intermediate scratch surface.
    #[target_feature(enable = "ssse3")]
    fn diag_block<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const SH: usize,
        const VX: isize,
        const HY: isize,
    >(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        _token: Ssse3Token,
    ) {
        const {
            assert!(
                (W == 16 || W == 8 || W == 4)
                    && SW == W + 5
                    && SH == H + 5
                    && H >= 1
                    && (VX == 0 || VX == 1)
                    && (HY == 0 || HY == 1),
                "diag_block only supports luma partition widths 4, 8, and 16"
            );
        };
        let sh = src.span::<SW, H>(HY, -2);
        let sv = src.span::<W, SH>(-2, VX);
        let mut d = dst.span_mut::<W, H>(0, 0);
        let (Some((mut sh_h, sh_t)), Some((mut sv_h, sv_t)), Some((dh, dt))) = (
            sh.split_views::<SW, H>(),
            sv.split_views::<W, SH>(),
            d.split_rows_mut::<W, H>(),
        ) else {
            diag_narrow::<S, W, SW, H, SH, VX, HY>(src, dst);
            return;
        };

        let zero = _mm_setzero_si128();
        let round16 = _mm_set1_epi16(16);

        let load_ver_view = |row: <S::Span<'_> as BlockRows>::View<'_, W>| -> (__m128i, __m128i) {
            if W == 16 {
                let raw = ld16(&row.sub::<16>(0));
                (_mm_unpacklo_epi8(raw, zero), _mm_unpackhi_epi8(raw, zero))
            } else if W == 8 {
                let raw = ld8(&row.sub::<8>(0));
                (_mm_unpacklo_epi8(raw, zero), zero)
            } else {
                let raw = ld4(&row.sub::<4>(0));
                (_mm_unpacklo_epi8(raw, zero), zero)
            }
        };

        let mut next_ver = || load_ver_view(sv_h.next().expect("diag_block ver row"));
        let (mut r0, mut r1, mut r2, mut r3, mut r4) =
            (next_ver(), next_ver(), next_ver(), next_ver(), next_ver());

        for out in dh {
            let r5 = next_ver();
            let sh_row = sh_h.next().expect("diag_block hor row");
            diag_filter_row!(out, W, SW, r0, r1, r2, r3, r4, r5, sh_row, round16);
            (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
        }
        let r5 = load_ver_view(sv_t);
        diag_filter_row!(dt, W, SW, r0, r1, r2, r3, r4, r5, sh_t, round16);
    }
}

#[cold]
#[inline(never)]
fn cen_block_fallback<
    S: RefSamples + Copy,
    const W: usize,
    const SW: usize,
    const H: usize,
    const SH: usize,
    const MODE: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    if W == 16
        && SW == 21
        && let Some(token) = Avx2Token::try_new_enabled()
    {
        match MODE {
            0 => cen_block_avx2_16x::<S, H, SH, 0>(src, dst, false, token),
            1 => cen_block_avx2_16x::<S, H, SH, 1>(src, dst, false, token),
            2 => cen_block_avx2_16x::<S, H, SH, 2>(src, dst, false, token),
            3 => cen_block_avx2_16x::<S, H, SH, 3>(src, dst, false, token),
            _ => cen_block_avx2_16x::<S, H, SH, 2>(src, dst, true, token),
        }
    } else if W == 8
        && SW == 13
        && let Some(token) = Avx2Token::try_new_enabled()
    {
        match MODE {
            0 => cen_block_avx2_8x::<S, H, SH, 0>(src, dst, false, token),
            1 => cen_block_avx2_8x::<S, H, SH, 1>(src, dst, false, token),
            2 => cen_block_avx2_8x::<S, H, SH, 2>(src, dst, false, token),
            3 => cen_block_avx2_8x::<S, H, SH, 3>(src, dst, false, token),
            _ => cen_block_avx2_8x::<S, H, SH, 2>(src, dst, true, token),
        }
    } else {
        cen_block::<S, W, SW, H, SH, MODE>(src, dst, ssse3_token())
    }
}

#[inline(always)]
fn cen_block_dispatch<
    S: RefSamples + Copy,
    const W: usize,
    const SW: usize,
    const H: usize,
    const SH: usize,
    const MODE: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    if (W == 16 && SW == 21) || (W == 8 && SW == 13) {
        if let Some(token) = Avx2Token::try_fast_enabled() {
            if W == 16 {
                match MODE {
                    0 => cen_block_avx2_16x::<S, H, SH, 0>(src, dst, false, token),
                    1 => cen_block_avx2_16x::<S, H, SH, 1>(src, dst, false, token),
                    2 => cen_block_avx2_16x::<S, H, SH, 2>(src, dst, false, token),
                    3 => cen_block_avx2_16x::<S, H, SH, 3>(src, dst, false, token),
                    _ => cen_block_avx2_16x::<S, H, SH, 2>(src, dst, true, token),
                }
            } else {
                match MODE {
                    0 => cen_block_avx2_8x::<S, H, SH, 0>(src, dst, false, token),
                    1 => cen_block_avx2_8x::<S, H, SH, 1>(src, dst, false, token),
                    2 => cen_block_avx2_8x::<S, H, SH, 2>(src, dst, false, token),
                    3 => cen_block_avx2_8x::<S, H, SH, 3>(src, dst, false, token),
                    _ => cen_block_avx2_8x::<S, H, SH, 2>(src, dst, true, token),
                }
            }
        } else {
            cen_block_fallback::<S, W, SW, H, SH, MODE>(src, dst)
        }
    } else {
        cen_block::<S, W, SW, H, SH, MODE>(src, dst, ssse3_token())
    }
}

#[cold]
#[inline(never)]
fn diag_block_fallback<
    S: RefSamples + Copy,
    const W: usize,
    const SW: usize,
    const H: usize,
    const SH: usize,
    const VX: isize,
    const HY: isize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    if W == 16
        && SW == 21
        && let Some(token) = Avx2Token::try_new_enabled()
    {
        diag_block_avx2_16x::<S, H, SH>(src, dst, VX != 0, HY != 0, token)
    } else if W == 8
        && SW == 13
        && let Some(token) = Avx2Token::try_new_enabled()
    {
        diag_block_avx2_8x::<S, H, SH>(src, dst, VX != 0, HY != 0, token)
    } else {
        diag_block::<S, W, SW, H, SH, VX, HY>(src, dst, ssse3_token())
    }
}

#[inline(always)]
fn diag_block_dispatch<
    S: RefSamples + Copy,
    const W: usize,
    const SW: usize,
    const H: usize,
    const SH: usize,
    const VX: isize,
    const HY: isize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    if W == 16 && SW == 21 {
        if let Some(token) = Avx2Token::try_fast_enabled() {
            diag_block_avx2_16x::<S, H, SH>(src, dst, VX != 0, HY != 0, token)
        } else {
            diag_block_fallback::<S, W, SW, H, SH, VX, HY>(src, dst)
        }
    } else if W == 8 && SW == 13 {
        if let Some(token) = Avx2Token::try_fast_enabled() {
            diag_block_avx2_8x::<S, H, SH>(src, dst, VX != 0, HY != 0, token)
        } else {
            diag_block_fallback::<S, W, SW, H, SH, VX, HY>(src, dst)
        }
    } else {
        diag_block::<S, W, SW, H, SH, VX, HY>(src, dst, ssse3_token())
    }
}

/// The run-time-shape twin — cold; see [`McLeaves`]. The `width <= 17` contract is what
/// sizes `iTmp`.
#[cold]
#[inline(never)]
fn cen_any<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    width: usize,
    height: usize,
) {
    assert!(
        width <= 17,
        "mc_hor_ver22 width {width} exceeds the 17 iTmp is sized for"
    );
    let n = width + 5;
    let mut iTmp = [0i16; 17 + 5];
    for dy in 0..height as isize {
        for (j, t) in iTmp[..n].iter_mut().enumerate() {
            let x = j as isize - 2;
            let p: [u8; 6] = std::array::from_fn(|k| src.at(x, dy + k as isize - 2));
            *t = filter_input_8bit(&p) as i16;
        }
        let out = dst.row_mut(dy, 0, width);
        for (o, t) in out.iter_mut().zip(iTmp[..n].windows(6)) {
            *o = WelsClip1((hor_filter_input_16bit(t.try_into().expect("six taps")) + 512) >> 10);
        }
    }
}

/// Public safe entry point for SSE2 center half-pel filter.
pub fn mc_hor_ver22<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    width: usize,
    height: usize,
) {
    cen_shaped::<Sse2Leaves, S>(src, dst, width, height)
}

// ============================================================================
// Luma Quarter-Pel MC (SSE2 / SSSE3)
// ============================================================================

/// The x86_64 SIMD leaf set (SSSE3 baseline with runtime AVX2 dispatch for `ver_block`) —
/// `McLeaves` with the four kernels in this file. The twelve quarter-pel composites live
/// once, in [`crate::common::mc::McLeaves`].
pub struct Sse2Leaves;

impl McLeaves for Sse2Leaves {
    const FUSED_QPEL: bool = true;
    #[inline(always)]
    fn hor<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const AVG: usize,
    >(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
    ) {
        hor_block_dispatch::<S, W, SW, H, AVG>(src, dst)
    }
    #[inline(always)]
    fn hor_any<S: RefSamples + Copy, const AVG: usize>(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        width: usize,
        height: usize,
    ) {
        hor_any::<S, AVG>(src, dst, width, height)
    }
    #[inline(always)]
    fn ver<
        S: RefSamples + Copy,
        const W: usize,
        const H: usize,
        const SH: usize,
        const AVG: usize,
    >(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
    ) {
        ver_block::<S, W, H, SH, AVG>(src, dst)
    }
    #[inline(always)]
    fn ver_any<S: RefSamples + Copy, const AVG: usize>(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        width: usize,
        height: usize,
    ) {
        ver_any::<S, AVG>(src, dst, width, height)
    }
    #[inline(always)]
    fn cen<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const SH: usize,
    >(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
    ) {
        cen_block_dispatch::<S, W, SW, H, SH, 0>(src, dst)
    }
    #[inline(always)]
    fn cen_any<S: RefSamples + Copy>(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        width: usize,
        height: usize,
    ) {
        cen_any::<S>(src, dst, width, height)
    }
    #[inline(always)]
    fn cen_qpel<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const SH: usize,
        const MODE: usize,
    >(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
    ) {
        cen_block_dispatch::<S, W, SW, H, SH, MODE>(src, dst)
    }
    #[inline(always)]
    fn diag_qpel<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const SH: usize,
        const VX: isize,
        const HY: isize,
    >(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
    ) {
        diag_block_dispatch::<S, W, SW, H, SH, VX, HY>(src, dst)
    }
    #[inline(always)]
    fn avg<A: RefSamples, B: RefSamples, const W: usize, const H: usize>(
        dst: &mut PlaneCursorMut<'_>,
        a: &A,
        b: &B,
    ) {
        avg_block::<A, B, W, H>(dst, a, b);
    }
    #[inline(always)]
    fn avg_any<A: RefSamples, B: RefSamples>(
        dst: &mut PlaneCursorMut<'_>,
        a: &A,
        b: &B,
        width: usize,
        height: usize,
    ) {
        avg_any::<A, B>(dst, a, b, width, height)
    }
    #[inline(always)]
    fn chroma<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const SH: usize,
    >(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        w: &[u8; 4],
    ) {
        chroma_block::<S, W, SW, H, SH>(src, dst, w, ssse3_token())
    }
    #[inline(always)]
    fn chroma_any<S: RefSamples + Copy>(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        w: &[u8; 4],
        width: usize,
        height: usize,
    ) {
        chroma_any::<S>(src, dst, w, width, height)
    }
}

/// Public safe entry point for SSE2/AVX2 luma quarter-pel MC.
#[inline(always)]
pub fn mc_luma<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    mv_x: i16,
    mv_y: i16,
    width: usize,
    height: usize,
) {
    let q = (((mv_x & 0x03) << 2) | (mv_y & 0x03)) as usize;
    if q == 0 {
        match (width, height) {
            (16, 16) => copy_block_simd::<16, 16, S>(src, dst),
            (16, 8) => copy_block_simd::<16, 8, S>(src, dst),
            (8, 16) => copy_block_simd::<8, 16, S>(src, dst),
            (8, 8) => copy_block_simd::<8, 8, S>(src, dst),
            (8, 4) => copy_block_simd::<8, 4, S>(src, dst),
            (4, 8) => copy_block_simd::<4, 8, S>(src, dst),
            (4, 4) => copy_block_simd::<4, 4, S>(src, dst),
            _ => mc_copy(src, dst, width, height),
        }
        return;
    }
    match (width, height) {
        (16, 16) => mc_luma_frac_16x::<S, 16, 21>(src, dst, q),
        (16, 8) => mc_luma_frac_16x::<S, 8, 13>(src, dst, q),
        (8, 16) => mc_luma_frac_8x::<S, 16, 21>(src, dst, q),
        (8, 8) => mc_luma_frac_8x::<S, 8, 13>(src, dst, q),
        (8, 4) => mc_luma_frac_8x::<S, 4, 9>(src, dst, q),
        (4, 8) => mc_luma_frac_4x::<S, 8, 13>(src, dst, q),
        (4, 4) => mc_luma_frac_4x::<S, 4, 9>(src, dst, q),
        _ => mc_luma_with::<Sse2Leaves, S>(src, dst, mv_x, mv_y, width, height),
    }
}

#[cold]
#[inline(never)]
fn mc_luma_frac_fallback<
    S: RefSamples + Copy,
    const W: usize,
    const SW: usize,
    const H: usize,
    const SH: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    q: usize,
) {
    luma_frac_shaped::<Sse2Leaves, S, W, SW, H, SH>(src, dst, q);
}

#[inline(never)]
fn mc_luma_frac_16x<S: RefSamples + Copy, const H: usize, const SH: usize>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    q: usize,
) {
    let Some(token) = Avx2Token::try_fast_enabled() else {
        mc_luma_frac_fallback::<S, 16, 21, H, SH>(src, dst, q);
        return;
    };
    match q {
        1 => ver_lanes_avx2_16x::<S, H, SH, 2>(src, dst, token),
        2 => ver_lanes_avx2_16x::<S, H, SH, 0>(src, dst, token),
        3 => ver_lanes_avx2_16x::<S, H, SH, 3>(src, dst, token),
        4 => hor_block_avx2_16x::<S, H, 2>(src, dst, token),
        5 => diag_block_avx2_16x::<S, H, SH>(src, dst, false, false, token),
        6 => cen_block_avx2_16x::<S, H, SH, 1>(src, dst, false, token),
        7 => diag_block_avx2_16x::<S, H, SH>(src, dst, false, true, token),
        8 => hor_block_avx2_16x::<S, H, 0>(src, dst, token),
        9 => cen_block_avx2_16x::<S, H, SH, 2>(src, dst, false, token),
        10 => cen_block_avx2_16x::<S, H, SH, 0>(src, dst, false, token),
        11 => cen_block_avx2_16x::<S, H, SH, 2>(src, dst, true, token),
        12 => hor_block_avx2_16x::<S, H, 3>(src, dst, token),
        13 => diag_block_avx2_16x::<S, H, SH>(src, dst, true, false, token),
        14 => cen_block_avx2_16x::<S, H, SH, 3>(src, dst, false, token),
        15 => diag_block_avx2_16x::<S, H, SH>(src, dst, true, true, token),
        _ => {}
    }
}

#[inline(never)]
fn mc_luma_frac_8x<S: RefSamples + Copy, const H: usize, const SH: usize>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    q: usize,
) {
    let Some(token) = Avx2Token::try_fast_enabled() else {
        mc_luma_frac_fallback::<S, 8, 13, H, SH>(src, dst, q);
        return;
    };
    match q {
        1 => ver_lanes_avx2_8x::<S, H, SH, 2>(src, dst, token),
        2 => ver_lanes_avx2_8x::<S, H, SH, 0>(src, dst, token),
        3 => ver_lanes_avx2_8x::<S, H, SH, 3>(src, dst, token),
        4 => hor_block_avx2_8x::<S, H, 2>(src, dst, token),
        5 => diag_block_avx2_8x::<S, H, SH>(src, dst, false, false, token),
        6 => cen_block_avx2_8x::<S, H, SH, 1>(src, dst, false, token),
        7 => diag_block_avx2_8x::<S, H, SH>(src, dst, false, true, token),
        8 => hor_block_avx2_8x::<S, H, 0>(src, dst, token),
        9 => cen_block_avx2_8x::<S, H, SH, 2>(src, dst, false, token),
        10 => cen_block_avx2_8x::<S, H, SH, 0>(src, dst, false, token),
        11 => cen_block_avx2_8x::<S, H, SH, 2>(src, dst, true, token),
        12 => hor_block_avx2_8x::<S, H, 3>(src, dst, token),
        13 => diag_block_avx2_8x::<S, H, SH>(src, dst, true, false, token),
        14 => cen_block_avx2_8x::<S, H, SH, 3>(src, dst, false, token),
        15 => diag_block_avx2_8x::<S, H, SH>(src, dst, true, true, token),
        _ => {}
    }
}

#[inline(never)]
fn mc_luma_frac_4x<S: RefSamples + Copy, const H: usize, const SH: usize>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    q: usize,
) {
    luma_frac_shaped::<Sse2Leaves, S, 4, 9, H, SH>(src, dst, q);
}

// ============================================================================
// Unit Tests: Differential Parity Against Scalar Kernels
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safe::plane::PlaneCursor;
    // These MUST be the `_c` scalar kernels, not the same-named dispatchers, which
    // route to the very SSE2 kernels under test.
    use crate::common::mc::McLeaves;
    use crate::common::mc::{
        mc_chroma_with_frag_mv, mc_hor_ver02_c as scalar_hor_ver02,
        mc_hor_ver20_c as scalar_hor_ver20, mc_hor_ver22_c as scalar_hor_ver22,
        mc_luma_c as scalar_luma, pixel_avg_c as scalar_pixel_avg,
    };

    const STRIDE: usize = 64;
    const ROWS: usize = 64;

    fn filled_plane() -> Vec<u8> {
        let mut v = vec![0u8; STRIDE * ROWS];
        let mut s: u32 = 0xdead_beef;
        for b in v.iter_mut() {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            *b = (s >> 16) as u8;
        }
        v
    }

    #[test]
    fn test_pixel_avg_parity() {
        let a = filled_plane();
        let mut b = a.clone();
        for x in b.iter_mut() {
            *x = x.wrapping_add(42);
        }

        let ca = PlaneCursor::new(&a, 10 * STRIDE + 8, STRIDE);
        let cb = PlaneCursor::new(&b, 12 * STRIDE + 8, STRIDE);

        for (w, h) in [
            (16, 16),
            (16, 8),
            (8, 16),
            (8, 8),
            (8, 4),
            (4, 8),
            (4, 4),
            (17, 16),
            (9, 8),
            (5, 4),
            (2, 2),
        ] {
            let mut dst_scalar = vec![0u8; STRIDE * ROWS];
            let mut dst_simd = vec![0u8; STRIDE * ROWS];

            let mut cur_scalar = PlaneCursorMut::new(&mut dst_scalar, 10 * STRIDE + 8, STRIDE);
            scalar_pixel_avg(&mut cur_scalar, &ca, &cb, w, h);

            let mut cur_simd = PlaneCursorMut::new(&mut dst_simd, 10 * STRIDE + 8, STRIDE);
            pixel_avg(&mut cur_simd, &ca, &cb, w, h);

            assert_eq!(dst_scalar, dst_simd, "pixel_avg mismatch at {w}x{h}");
        }
    }

    #[test]
    fn test_mc_chroma_parity() {
        let base = filled_plane();
        let src_c = 10 * STRIDE + 10;
        let dst_c = 20 * STRIDE + 10;
        let src = PlaneCursor::new(&base, src_c, STRIDE);

        let shapes = [(8, 8), (8, 4), (4, 8), (4, 4), (4, 2), (2, 4), (2, 2)];

        for &(w, h) in &shapes {
            for dy in 0..8i16 {
                for dx in 0..8i16 {
                    let mut dst_scalar = vec![0u8; STRIDE * ROWS];
                    let mut dst_simd = vec![0u8; STRIDE * ROWS];

                    let mut cur_scalar = PlaneCursorMut::new(&mut dst_scalar, dst_c, STRIDE);
                    if (dx & 7) == 0 && (dy & 7) == 0 {
                        mc_copy(&src, &mut cur_scalar, w, h);
                    } else {
                        mc_chroma_with_frag_mv(&src, &mut cur_scalar, dx, dy, w, h);
                    }

                    let mut cur_simd = PlaneCursorMut::new(&mut dst_simd, dst_c, STRIDE);
                    mc_chroma(&src, &mut cur_simd, dx, dy, w, h);

                    assert_eq!(
                        dst_scalar, dst_simd,
                        "mc_chroma mismatch at {w}x{h} with mv=({dx}, {dy})"
                    );
                }
            }
        }
    }

    #[test]
    fn test_mc_hor_ver20_parity() {
        let base = filled_plane();
        let src_c = 10 * STRIDE + 10;
        let dst_c = 20 * STRIDE + 10;
        let src = PlaneCursor::new(&base, src_c, STRIDE);

        let shapes = [
            (16, 16),
            (16, 8),
            (8, 16),
            (8, 8),
            (8, 4),
            (4, 8),
            (4, 4),
            (17, 16),
            (17, 8),
            (9, 16),
            (9, 8),
            // Outside the const tables, so these drive the run-time fallback.
            (5, 8),
            (5, 4),
            (17, 17),
        ];

        for &(w, h) in &shapes {
            let mut dst_scalar = vec![0u8; STRIDE * ROWS];
            let mut dst_simd = vec![0u8; STRIDE * ROWS];

            let mut cur_scalar = PlaneCursorMut::new(&mut dst_scalar, dst_c, STRIDE);
            scalar_hor_ver20(&src, &mut cur_scalar, w, h);

            let mut cur_simd = PlaneCursorMut::new(&mut dst_simd, dst_c, STRIDE);
            mc_hor_ver20(&src, &mut cur_simd, w, h);

            assert_eq!(dst_scalar, dst_simd, "mc_hor_ver20 mismatch at {w}x{h}");
        }
    }

    #[test]
    fn test_mc_hor_ver02_parity() {
        let base = filled_plane();
        let src_c = 10 * STRIDE + 10;
        let dst_c = 20 * STRIDE + 10;
        let src = PlaneCursor::new(&base, src_c, STRIDE);

        let shapes = [
            (16, 16),
            (16, 8),
            (8, 16),
            (8, 8),
            (8, 4),
            (4, 8),
            (4, 4),
            (16, 17),
            (16, 9),
            (8, 17),
            (8, 9),
            // Outside the const tables, so these drive the run-time fallback.
            (8, 5),
            (4, 5),
            (17, 17),
        ];

        for &(w, h) in &shapes {
            let mut dst_scalar = vec![0u8; STRIDE * ROWS];
            let mut dst_simd = vec![0u8; STRIDE * ROWS];

            let mut cur_scalar = PlaneCursorMut::new(&mut dst_scalar, dst_c, STRIDE);
            scalar_hor_ver02(&src, &mut cur_scalar, w, h);

            let mut cur_simd = PlaneCursorMut::new(&mut dst_simd, dst_c, STRIDE);
            mc_hor_ver02(&src, &mut cur_simd, w, h);

            assert_eq!(dst_scalar, dst_simd, "mc_hor_ver02 mismatch at {w}x{h}");
        }
    }

    #[test]
    fn test_mc_hor_ver22_parity() {
        let base = filled_plane();
        let src_c = 10 * STRIDE + 10;
        let dst_c = 20 * STRIDE + 10;
        let src = PlaneCursor::new(&base, src_c, STRIDE);

        let shapes = [
            (16, 16),
            (16, 8),
            (8, 16),
            (8, 8),
            (8, 4),
            (4, 8),
            (4, 4),
            (17, 17),
            (17, 9),
            (9, 17),
            (9, 9),
            // Outside the const tables, so these drive the run-time fallback.
            (9, 5),
            (5, 5),
            (17, 16),
        ];

        for &(w, h) in &shapes {
            let mut dst_scalar = vec![0u8; STRIDE * ROWS];
            let mut dst_simd = vec![0u8; STRIDE * ROWS];

            let mut cur_scalar = PlaneCursorMut::new(&mut dst_scalar, dst_c, STRIDE);
            scalar_hor_ver22(&src, &mut cur_scalar, w, h);

            let mut cur_simd = PlaneCursorMut::new(&mut dst_simd, dst_c, STRIDE);
            mc_hor_ver22(&src, &mut cur_simd, w, h);

            assert_eq!(dst_scalar, dst_simd, "mc_hor_ver22 mismatch at {w}x{h}");
        }
    }

    #[test]
    fn test_mc_luma_parity() {
        let base = filled_plane();
        let src_c = 10 * STRIDE + 10;
        let dst_c = 20 * STRIDE + 10;
        let src = PlaneCursor::new(&base, src_c, STRIDE);

        let shapes = [(16, 16), (16, 8), (8, 16), (8, 8), (8, 4), (4, 8), (4, 4)];

        for &(w, h) in &shapes {
            for qy in 0..4i16 {
                for qx in 0..4i16 {
                    let mut dst_scalar = vec![0u8; STRIDE * ROWS];
                    let mut dst_simd = vec![0u8; STRIDE * ROWS];

                    let mut cur_scalar = PlaneCursorMut::new(&mut dst_scalar, dst_c, STRIDE);
                    scalar_luma(&src, &mut cur_scalar, qx, qy, w, h);

                    let mut cur_simd = PlaneCursorMut::new(&mut dst_simd, dst_c, STRIDE);
                    mc_luma(&src, &mut cur_simd, qx, qy, w, h);

                    assert_eq!(
                        dst_scalar, dst_simd,
                        "mc_luma mismatch at {w}x{h} with qpos=({qx}, {qy})"
                    );
                }
            }
        }
    }
    /// Parity over all motion-compensation, half-pel refinement (`kiW + 1` by
    /// `kiH + 1`), and quarter-pel `pixel_avg` shapes.
    #[test]
    fn mc_parity_for_refinement_and_avg_shapes() {
        let base = filled_plane();
        let src_c = 10 * STRIDE + 10;
        let dst_c = 20 * STRIDE + 10;
        let mut want = vec![0u8; STRIDE * ROWS];
        let mut got = vec![0u8; STRIDE * ROWS];
        macro_rules! pair {
            ($scalar:expr, $simd:expr) => {{
                want.iter_mut().for_each(|b| *b = 0);
                got.iter_mut().for_each(|b| *b = 0);
                {
                    let src = PlaneCursor::new(&base, src_c, STRIDE);
                    let mut d = PlaneCursorMut::new(&mut want, dst_c, STRIDE);
                    #[allow(clippy::redundant_closure_call)]
                    ($scalar)(&src, &mut d);
                }
                {
                    let src = PlaneCursor::new(&base, src_c, STRIDE);
                    let mut d = PlaneCursorMut::new(&mut got, dst_c, STRIDE);
                    #[allow(clippy::redundant_closure_call)]
                    ($simd)(&src, &mut d);
                }
                assert_eq!(want, got);
            }};
        }
        for (qx, qy) in [
            (0i16, 0i16),
            (1, 0),
            (2, 0),
            (3, 0),
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 1),
            (2, 2),
            (3, 3),
        ] {
            for (w, h) in [(16, 16), (16, 8), (8, 16), (8, 8), (8, 4), (4, 8), (4, 4)] {
                pair!(
                    |s: &PlaneCursor<'_>, d: &mut PlaneCursorMut<'_>| scalar_luma(
                        s, d, qx, qy, w, h
                    ),
                    |s: &PlaneCursor<'_>, d: &mut PlaneCursorMut<'_>| mc_luma(s, d, qx, qy, w, h)
                );
            }
        }
        for (w, h) in [(17, 16), (17, 8), (9, 16), (9, 8)] {
            pair!(
                |s: &PlaneCursor<'_>, d: &mut PlaneCursorMut<'_>| scalar_hor_ver20(s, d, w, h),
                |s: &PlaneCursor<'_>, d: &mut PlaneCursorMut<'_>| mc_hor_ver20(s, d, w, h)
            );
        }
        for (w, h) in [(16, 17), (16, 9), (8, 17), (8, 9)] {
            pair!(
                |s: &PlaneCursor<'_>, d: &mut PlaneCursorMut<'_>| scalar_hor_ver02(s, d, w, h),
                |s: &PlaneCursor<'_>, d: &mut PlaneCursorMut<'_>| mc_hor_ver02(s, d, w, h)
            );
        }
        for (w, h) in [(17, 17), (17, 9), (9, 17), (9, 9)] {
            pair!(
                |s: &PlaneCursor<'_>, d: &mut PlaneCursorMut<'_>| scalar_hor_ver22(s, d, w, h),
                |s: &PlaneCursor<'_>, d: &mut PlaneCursorMut<'_>| mc_hor_ver22(s, d, w, h)
            );
        }
        for (w, h) in [(8, 8), (8, 4), (4, 8), (4, 4), (4, 2), (2, 4), (2, 2)] {
            for (mx, my) in [(0i16, 0i16), (3, 5), (1, 0), (0, 7)] {
                pair!(
                    |s: &PlaneCursor<'_>, d: &mut PlaneCursorMut<'_>| {
                        if (mx & 7) == 0 && (my & 7) == 0 {
                            mc_copy(s, d, w, h)
                        } else {
                            mc_chroma_with_frag_mv(s, d, mx, my, w, h)
                        }
                    },
                    |s: &PlaneCursor<'_>, d: &mut PlaneCursorMut<'_>| mc_chroma(s, d, mx, my, w, h)
                );
            }
        }
        for (w, h) in [(16, 16), (16, 8), (8, 16), (8, 8)] {
            let a = filled_plane();
            want.iter_mut().for_each(|b| *b = 0);
            got.iter_mut().for_each(|b| *b = 0);
            {
                let ca = PlaneCursor::new(&a, src_c, STRIDE);
                let cb = PlaneCursor::new(&base, src_c, STRIDE);
                scalar_pixel_avg(
                    &mut PlaneCursorMut::new(&mut want, dst_c, STRIDE),
                    &ca,
                    &cb,
                    w,
                    h,
                );
            }
            {
                let ca = PlaneCursor::new(&a, src_c, STRIDE);
                let cb = PlaneCursor::new(&base, src_c, STRIDE);
                pixel_avg(
                    &mut PlaneCursorMut::new(&mut got, dst_c, STRIDE),
                    &ca,
                    &cb,
                    w,
                    h,
                );
            }
            assert_eq!(want, got, "pixel_avg at {w}x{h}");
        }
    }

    /// The `_AVERAGE_WITH_` forms of the two direct filters agree with the composites
    /// they would replace at quarter-pel `(1, 0)`, `(3, 0)`, `(0, 1)` and `(0, 3)`: the
    /// fused form is a rounded average against one of the filter's own taps, which is
    /// what the composite computes with an averaging pass.
    #[test]
    fn the_fused_quarter_pel_arms_agree_with_the_composites() {
        let base = filled_plane();
        let src = PlaneCursor::new(&base, 10 * STRIDE + 10, STRIDE);
        let dst_c = 20 * STRIDE + 10;
        for (qx, qy, avg) in [(1i16, 0i16, 2usize), (3, 0, 3), (0, 1, 2), (0, 3, 3)] {
            let mut want = vec![0u8; STRIDE * ROWS];
            let mut got = vec![0u8; STRIDE * ROWS];
            mc_luma(
                &src,
                &mut PlaneCursorMut::new(&mut want, dst_c, STRIDE),
                qx,
                qy,
                16,
                16,
            );
            {
                let mut d = PlaneCursorMut::new(&mut got, dst_c, STRIDE);
                match avg {
                    2 if qy == 0 => Sse2Leaves::hor::<_, 16, 21, 16, 2>(&src, &mut d),
                    3 if qy == 0 => Sse2Leaves::hor::<_, 16, 21, 16, 3>(&src, &mut d),
                    2 => Sse2Leaves::ver::<_, 16, 16, 21, 2>(&src, &mut d),
                    _ => Sse2Leaves::ver::<_, 16, 16, 21, 3>(&src, &mut d),
                }
            }
            assert_eq!(
                want, got,
                "fused quarter-pel ({qx}, {qy}) differs from the composite"
            );
        }
    }

    simd_entry! {
        #[target_feature(enable = "ssse3")]
        fn call_cen_narrow<
            S: RefSamples + Copy,
            const W: usize,
            const SW: usize,
            const H: usize,
            const SH: usize,
            const MODE: usize,
        >(
            src: &S,
            dst: &mut PlaneCursorMut<'_>,
            _token: Ssse3Token,
        ) {
            cen_narrow::<S, W, SW, H, SH, MODE>(src, dst);
        }

        #[target_feature(enable = "ssse3")]
        fn call_diag_narrow<
            S: RefSamples + Copy,
            const W: usize,
            const SW: usize,
            const H: usize,
            const SH: usize,
            const VX: isize,
            const HY: isize,
        >(
            src: &S,
            dst: &mut PlaneCursorMut<'_>,
            _token: Ssse3Token,
        ) {
            diag_narrow::<S, W, SW, H, SH, VX, HY>(src, dst);
        }
    }

    /// Exercises `cen_narrow` and `diag_narrow` both directly (at normal destination
    /// stride so no output row overlaps another) and through the `split_views == None`
    /// fallback arms when the source cursor stride is narrower than `SW`.
    #[test]
    fn test_cen_and_diag_narrow_parity() {
        let base = filled_plane();
        let src_c = 10 * STRIDE + 10;
        let dst_c = 20 * STRIDE + 10;
        let tok = ssse3_token();

        macro_rules! check_cen0 {
            ($W:literal, $SW:literal, $H:literal, $SH:literal) => {{
                let src = PlaneCursor::new(&base, src_c, STRIDE);
                let mut want = vec![0u8; STRIDE * ROWS];
                let mut got = vec![0u8; STRIDE * ROWS];
                scalar_hor_ver22(
                    &src,
                    &mut PlaneCursorMut::new(&mut want, dst_c, STRIDE),
                    $W,
                    $H,
                );
                call_cen_narrow::<_, $W, $SW, $H, $SH, 0>(
                    &src,
                    &mut PlaneCursorMut::new(&mut got, dst_c, STRIDE),
                    tok,
                );
                assert_eq!(want, got, "cen_narrow MODE=0 mismatch at {}x{}", $W, $H);
            }};
        }
        check_cen0!(16, 21, 16, 21);
        check_cen0!(17, 22, 9, 14);
        check_cen0!(9, 14, 17, 22);
        check_cen0!(8, 13, 8, 13);
        check_cen0!(5, 10, 4, 9);
        check_cen0!(4, 9, 4, 9);
        check_cen0!(2, 7, 4, 9);

        macro_rules! check_cen_qpel {
            ($W:literal, $SW:literal, $H:literal, $SH:literal, $MODE:literal, $qx:expr, $qy:expr) => {{
                let src = PlaneCursor::new(&base, src_c, STRIDE);
                let mut want = vec![0u8; STRIDE * ROWS];
                let mut got = vec![0u8; STRIDE * ROWS];
                scalar_luma(
                    &src,
                    &mut PlaneCursorMut::new(&mut want, dst_c, STRIDE),
                    $qx,
                    $qy,
                    $W,
                    $H,
                );
                call_cen_narrow::<_, $W, $SW, $H, $SH, $MODE>(
                    &src,
                    &mut PlaneCursorMut::new(&mut got, dst_c, STRIDE),
                    tok,
                );
                assert_eq!(
                    want, got,
                    "cen_narrow MODE={} mismatch at {}x{}",
                    $MODE, $W, $H
                );
            }};
        }
        macro_rules! check_diag_qpel {
            ($W:literal, $SW:literal, $H:literal, $SH:literal, $VX:literal, $HY:literal, $qx:expr, $qy:expr) => {{
                let src = PlaneCursor::new(&base, src_c, STRIDE);
                let mut want = vec![0u8; STRIDE * ROWS];
                let mut got = vec![0u8; STRIDE * ROWS];
                scalar_luma(
                    &src,
                    &mut PlaneCursorMut::new(&mut want, dst_c, STRIDE),
                    $qx,
                    $qy,
                    $W,
                    $H,
                );
                call_diag_narrow::<_, $W, $SW, $H, $SH, $VX, $HY>(
                    &src,
                    &mut PlaneCursorMut::new(&mut got, dst_c, STRIDE),
                    tok,
                );
                assert_eq!(
                    want, got,
                    "diag_narrow VX={} HY={} mismatch at {}x{}",
                    $VX, $HY, $W, $H
                );
            }};
        }
        macro_rules! check_all_qpel_modes {
            ($W:literal, $SW:literal, $H:literal, $SH:literal) => {{
                check_cen_qpel!($W, $SW, $H, $SH, 1, 1, 2);
                check_cen_qpel!($W, $SW, $H, $SH, 2, 2, 1);
                check_cen_qpel!($W, $SW, $H, $SH, 3, 3, 2);
                check_cen_qpel!($W, $SW, $H, $SH, 4, 2, 3);
                check_diag_qpel!($W, $SW, $H, $SH, 0, 0, 1, 1);
                check_diag_qpel!($W, $SW, $H, $SH, 0, 1, 1, 3);
                check_diag_qpel!($W, $SW, $H, $SH, 1, 0, 3, 1);
                check_diag_qpel!($W, $SW, $H, $SH, 1, 1, 3, 3);
            }};
        }
        check_all_qpel_modes!(16, 21, 8, 13);
        check_all_qpel_modes!(8, 13, 8, 13);
        check_all_qpel_modes!(4, 9, 8, 13);

        // Drive the `split_views == None` branches through the public entry points:
        // `src_stride = 3` forces every `split_views` (`W >= 4`, `SW >= 9`) to `None`;
        // `src_stride = 16` splits `sv` (`W = 16`) as `Some` while `sh` (`SW = 21`) is `None`.
        for src_stride in [3usize, 16] {
            for &(w, h) in &[(16, 16), (16, 8), (8, 8), (4, 4)] {
                for qy in 0..4i16 {
                    for qx in 0..4i16 {
                        let mut want = vec![0u8; STRIDE * ROWS];
                        let mut got_plane = vec![0u8; STRIDE * ROWS];
                        {
                            let src = PlaneCursor::new(&base, src_c, src_stride);
                            scalar_luma(
                                &src,
                                &mut PlaneCursorMut::new(&mut want, dst_c, STRIDE),
                                qx,
                                qy,
                                w,
                                h,
                            );
                            mc_luma(
                                &src,
                                &mut PlaneCursorMut::new(&mut got_plane, dst_c, STRIDE),
                                qx,
                                qy,
                                w,
                                h,
                            );
                        }
                        assert_eq!(
                            want, got_plane,
                            "narrow-stride mc_luma mismatch at {w}x{h} q=({qx},{qy}) stride={src_stride}"
                        );
                    }
                }
            }
            for &(w, h) in &[(17, 17), (17, 9), (9, 17), (9, 9)] {
                let src = PlaneCursor::new(&base, src_c, src_stride);
                let mut want = vec![0u8; STRIDE * ROWS];
                let mut got = vec![0u8; STRIDE * ROWS];
                scalar_hor_ver22(
                    &src,
                    &mut PlaneCursorMut::new(&mut want, dst_c, STRIDE),
                    w,
                    h,
                );
                mc_hor_ver22(
                    &src,
                    &mut PlaneCursorMut::new(&mut got, dst_c, STRIDE),
                    w,
                    h,
                );
                assert_eq!(
                    want, got,
                    "narrow-stride mc_hor_ver22 mismatch at {w}x{h} stride={src_stride}"
                );
            }
        }
    }

    #[test]
    fn test_mc_chroma_uv_parity() {
        let base_u = filled_plane();
        let base_v: Vec<u8> = base_u.iter().map(|&b| b.wrapping_mul(3).wrapping_add(71)).collect();
        let shapes = [(8, 8), (8, 4), (4, 8), (4, 4), (4, 2), (2, 4), (2, 2)];
        for &(su_st, sv_st, du_st, dv_st) in &[(STRIDE, STRIDE, STRIDE, STRIDE), (STRIDE, 29, 25, 31), (3, 3, 5, 4)] {
            let su = PlaneCursor::new(&base_u, 10 * su_st + 5, su_st);
            let sv = PlaneCursor::new(&base_v, 10 * sv_st + 7, sv_st);
            for &(w, h) in &shapes {
                for dy in 0..8i16 {
                    for dx in 0..8i16 {
                        let mut wu = vec![0xA5u8; STRIDE * ROWS];
                        let mut wv = vec![0x5Au8; STRIDE * ROWS];
                        let mut gu = wu.clone();
                        let mut gv = wv.clone();
                        let off_u = 8 * du_st + 3;
                        let off_v = 9 * dv_st + 2;
                        mc_chroma(&su, &mut PlaneCursorMut::new(&mut wu, off_u, du_st), dx, dy, w, h);
                        mc_chroma(&sv, &mut PlaneCursorMut::new(&mut wv, off_v, dv_st), dx, dy, w, h);
                        mc_chroma_uv(
                            &su,
                            &sv,
                            &mut PlaneCursorMut::new(&mut gu, off_u, du_st),
                            &mut PlaneCursorMut::new(&mut gv, off_v, dv_st),
                            dx,
                            dy,
                            w,
                            h,
                        );
                        assert_eq!(wu, gu, "mc_chroma_uv U mismatch {w}x{h} ({dx},{dy}) st=({su_st},{du_st})");
                        assert_eq!(wv, gv, "mc_chroma_uv V mismatch {w}x{h} ({dx},{dy}) st=({sv_st},{dv_st})");
                    }
                }
            }
        }
    }
}
