// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

// Copyright (c) 2013, Cisco Systems
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
// * Redistributions of source code must retain the above copyright notice, this
//   list of conditions and the following disclaimer.
//
// * Redistributions in binary form must reproduce the above copyright notice, this
//   list of conditions and the following disclaimer in the documentation and/or
//   other materials provided with the distribution.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
// ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
// WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
// ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
// ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#![deny(unsafe_code)]
#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![forbid(unsafe_code)]

/*!
 * OpenH264 Decoder: Spatial Intra Prediction Module
 *
 * Implements 4x4 Luma, 8x8 Luma (High Profile), 8x8 Chroma, and 16x16 Luma
 * intra prediction algorithms according to ITU-T H.264 / ISO/IEC 14496-10.
 */

use crate::safe::plane::{BlockRows, PlaneCursorMut, RefSamples};

pub use crate::common::macros::WelsClip1;

// ============================================================================
// Kernels
// ============================================================================
//
// Every kernel here reads outside its own block — the row above at
// `dy == -1` and the column to the left at `dx == -1`, and for the diagonal
// modes the row above extends up to 8 (4x4) or 16 (8x8, 16x16) samples to the
// right of the block's left edge. That is legal because the block always sits
// inside a `PADDING_LENGTH`-padded picture plane.

/// The four samples of the row above a 4x4 block, `dx` in `0..4`.
#[inline]
fn top4(pred: &PlaneCursorMut<'_>) -> [u8; 4] {
    pred.row_n(-1, 0)
}

/// The eight samples of the row above a 4x4 block, `dx` in `0..8` — the diagonal
/// modes read four samples past the block's right edge.
#[inline]
fn top8(pred: &PlaneCursorMut<'_>) -> [u8; 8] {
    pred.row_n(-1, 0)
}

/// Walks `H` destination rows (`4`, `8`, or `16`) of a `W`-wide block via one
/// `span_mut` cut and binary 4-row `window_mut` splits so LLVM folds away every
/// per-row bounds check.
macro_rules! walk_dst {
    ($pred:expr, $W:expr, $H:expr, |$y:ident, $out:ident| $body:block) => {{
        let mut d = $pred.span_mut::<$W, $H>(0, 0);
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
            for i in 0..$H {
                let $y: usize = i;
                let $out: &mut [u8; $W] = d.row_mut::<$W>(i, 0);
                $body
            }
        }
    }};
}

/// Reads `H` single-sample rows at `(dx0, dy0)` using one span check and binary
/// 4-row `window` splits so LLVM emits zero `panic_fmt` stack frames.
#[inline(always)]
fn read_col1<const H: usize>(pred: &PlaneCursorMut<'_>, dy0: isize, dx0: isize) -> [u8; H] {
    let span = pred.span::<1, H>(dy0, dx0);
    let mut out = [0u8; H];
    if H == 16 {
        let h0 = span.window::<1>(0, 8);
        let q0 = h0.window::<1>(0, 4);
        let q1 = h0.window::<1>(4, 4);
        let h1 = span.window::<1>(8, 8);
        let q2 = h1.window::<1>(0, 4);
        let q3 = h1.window::<1>(4, 4);
        for i in 0..4 {
            out[i] = q0.row::<1>(i, 0)[0];
            out[4 + i] = q1.row::<1>(i, 0)[0];
            out[8 + i] = q2.row::<1>(i, 0)[0];
            out[12 + i] = q3.row::<1>(i, 0)[0];
        }
    } else if H == 8 {
        let q0 = span.window::<1>(0, 4);
        let q1 = span.window::<1>(4, 4);
        for i in 0..4 {
            out[i] = q0.row::<1>(i, 0)[0];
            out[4 + i] = q1.row::<1>(i, 0)[0];
        }
    } else {
        for (y, dst) in out.iter_mut().enumerate() {
            *dst = span.row::<1>(y, 0)[0];
        }
    }
    out
}

/// The four samples of the column left of a 4x4 block, `dy` in `0..4`.
#[inline(always)]
fn left4(pred: &PlaneCursorMut<'_>) -> [u8; 4] {
    read_col1::<4>(pred, 0, -1)
}

/// Writes `rows[k]` of a 4x4 block from `list[off[k] .. off[k] + 4]`.
#[inline(always)]
fn write4x4_windows(pred: &mut PlaneCursorMut<'_>, list: &[u8], off: [usize; 4]) {
    let mut d = pred.span_mut::<4, 4>(0, 0);
    for (dy, &o) in off.iter().enumerate() {
        d.row_mut::<4>(dy, 0).copy_from_slice(&list[o..o + 4]);
    }
}

/// Fills all four rows of a 4x4 block with `v`.
#[inline(always)]
fn fill4x4(pred: &mut PlaneCursorMut<'_>, v: u8) {
    walk_dst!(pred, 4, 4, |_y, out| {
        *out = [v; 4];
    });
}

/// C++: `WelsI4x4LumaPredV_c`, `codec/decoder/core/src/get_intra_predictor.cpp`.
pub fn i4x4_luma_pred_v(pred: &mut PlaneCursorMut<'_>) {
    let top = top4(pred);
    walk_dst!(pred, 4, 4, |_y, out| {
        *out = top;
    });
}

/// C++: `WelsI4x4LumaPredH_c`.
pub fn i4x4_luma_pred_h(pred: &mut PlaneCursorMut<'_>) {
    let left = left4(pred);
    walk_dst!(pred, 4, 4, |y, out| {
        *out = [left[y]; 4];
    });
}

/// C++: `WelsI4x4LumaPredDc_c`.
pub fn i4x4_luma_pred_dc(pred: &mut PlaneCursorMut<'_>) {
    let left = left4(pred);
    let top = top4(pred);
    let sum: u32 = left
        .iter()
        .chain(top.iter())
        .map(|&v| v as u32)
        .sum::<u32>()
        + 4;
    fill4x4(pred, (sum >> 3) as u8);
}

/// C++: `WelsI4x4LumaPredDcLeft_c`.
pub fn i4x4_luma_pred_dc_left(pred: &mut PlaneCursorMut<'_>) {
    let left = left4(pred);
    let sum: u32 = left.iter().map(|&v| v as u32).sum::<u32>() + 2;
    fill4x4(pred, (sum >> 2) as u8);
}

/// C++: `WelsI4x4LumaPredDcTop_c`.
pub fn i4x4_luma_pred_dc_top(pred: &mut PlaneCursorMut<'_>) {
    let top = top4(pred);
    let sum: u32 = top.iter().map(|&v| v as u32).sum::<u32>() + 2;
    fill4x4(pred, (sum >> 2) as u8);
}

/// C++: `WelsI4x4LumaPredDcNA_c` — no neighbours available, so the mid-grey 128.
pub fn i4x4_luma_pred_dc_na(pred: &mut PlaneCursorMut<'_>) {
    fill4x4(pred, 0x80);
}

/// C++: `WelsI4x4LumaPredDDL_c`.
pub fn i4x4_luma_pred_ddl(pred: &mut PlaneCursorMut<'_>) {
    let t = top8(pred).map(|v| v as u32);

    let mut list = [0u8; 8];
    for k in 0..6 {
        list[k] = ((2 + t[k] + t[k + 2] + (t[k + 1] << 1)) >> 2) as u8;
    }
    list[6] = ((2 + t[6] + t[7] + (t[7] << 1)) >> 2) as u8;

    write4x4_windows(pred, &list, [0, 1, 2, 3]);
}

/// C++: `WelsI4x4LumaPredDDLTop_c` — the top-right block is unavailable, so `T3`
/// stands in for `T4..T7`.
pub fn i4x4_luma_pred_ddl_top(pred: &mut PlaneCursorMut<'_>) {
    let t = top4(pred).map(|v| v as u32);

    let t01 = 1 + t[0] + t[1];
    let t12 = 1 + t[1] + t[2];
    let t23 = 1 + t[2] + t[3];
    let t33 = 1 + (t[3] << 1);

    let d3 = (t33 >> 1) as u8;
    let list = [
        ((t01 + t12) >> 2) as u8,
        ((t12 + t23) >> 2) as u8,
        ((t23 + t33) >> 2) as u8,
        d3,
        d3,
        d3,
        d3,
        d3,
    ];

    write4x4_windows(pred, &list, [0, 1, 2, 3]);
}

/// C++: `WelsI4x4LumaPredDDR_c`.
pub fn i4x4_luma_pred_ddr(pred: &mut PlaneCursorMut<'_>) {
    let lt = pred.at(-1, -1) as u32;
    let l = left4(pred).map(|v| v as u32);
    let t = top4(pred).map(|v| v as u32);

    let tl0 = 1 + lt + l[0];
    let lt0 = 1 + lt + t[0];
    let t01 = 1 + t[0] + t[1];
    let t12 = 1 + t[1] + t[2];
    let t23 = 1 + t[2] + t[3];
    let l01 = 1 + l[0] + l[1];
    let l12 = 1 + l[1] + l[2];
    let l23 = 1 + l[2] + l[3];

    let list = [
        ((l12 + l23) >> 2) as u8,
        ((l01 + l12) >> 2) as u8,
        ((tl0 + l01) >> 2) as u8,
        ((tl0 + lt0) >> 2) as u8,
        ((lt0 + t01) >> 2) as u8,
        ((t01 + t12) >> 2) as u8,
        ((t12 + t23) >> 2) as u8,
        0,
    ];

    write4x4_windows(pred, &list, [3, 2, 1, 0]);
}

/// C++: `WelsI4x4LumaPredVL_c`.
pub fn i4x4_luma_pred_vl(pred: &mut PlaneCursorMut<'_>) {
    let t7: [u8; 7] = pred.row_n(-1, 0);
    let t = t7.map(|v| v as u32);

    let p = [
        1 + t[0] + t[1],
        1 + t[1] + t[2],
        1 + t[2] + t[3],
        1 + t[3] + t[4],
        1 + t[4] + t[5],
        1 + t[5] + t[6],
    ];

    let list = [
        (p[0] >> 1) as u8,
        (p[1] >> 1) as u8,
        (p[2] >> 1) as u8,
        (p[3] >> 1) as u8,
        (p[4] >> 1) as u8,
        ((p[0] + p[1]) >> 2) as u8,
        ((p[1] + p[2]) >> 2) as u8,
        ((p[2] + p[3]) >> 2) as u8,
        ((p[3] + p[4]) >> 2) as u8,
        ((p[4] + p[5]) >> 2) as u8,
    ];

    write4x4_windows(pred, &list, [0, 5, 1, 6]);
}

/// C++: `WelsI4x4LumaPredVLTop_c`.
pub fn i4x4_luma_pred_vl_top(pred: &mut PlaneCursorMut<'_>) {
    let t = top4(pred).map(|v| v as u32);

    let t01 = 1 + t[0] + t[1];
    let t12 = 1 + t[1] + t[2];
    let t23 = 1 + t[2] + t[3];
    let t33 = 1 + (t[3] << 1);

    let v3 = (t33 >> 1) as u8;
    let v7 = v3;
    let list = [
        (t01 >> 1) as u8,
        (t12 >> 1) as u8,
        (t23 >> 1) as u8,
        v3,
        v3,
        ((t01 + t12) >> 2) as u8,
        ((t12 + t23) >> 2) as u8,
        ((t23 + t33) >> 2) as u8,
        v7,
        v7,
    ];

    write4x4_windows(pred, &list, [0, 5, 1, 6]);
}

/// C++: `WelsI4x4LumaPredVR_c`.
pub fn i4x4_luma_pred_vr(pred: &mut PlaneCursorMut<'_>) {
    let lt = pred.at(-1, -1) as u32;
    let l = left4(pred).map(|v| v as u32);
    let t = top4(pred).map(|v| v as u32);

    let list = [
        ((2 + lt + (l[0] << 1) + l[1]) >> 2) as u8,
        ((1 + lt + t[0]) >> 1) as u8,
        ((1 + t[0] + t[1]) >> 1) as u8,
        ((1 + t[1] + t[2]) >> 1) as u8,
        ((1 + t[2] + t[3]) >> 1) as u8,
        ((2 + l[0] + (l[1] << 1) + l[2]) >> 2) as u8,
        ((2 + l[0] + (lt << 1) + t[0]) >> 2) as u8,
        ((2 + lt + (t[0] << 1) + t[1]) >> 2) as u8,
        ((2 + t[0] + (t[1] << 1) + t[2]) >> 2) as u8,
        ((2 + t[1] + (t[2] << 1) + t[3]) >> 2) as u8,
    ];

    write4x4_windows(pred, &list, [1, 6, 0, 5]);
}

/// C++: `WelsI4x4LumaPredHU_c`.
pub fn i4x4_luma_pred_hu(pred: &mut PlaneCursorMut<'_>) {
    let l = left4(pred).map(|v| v as u32);

    let l01 = 1 + l[0] + l[1];
    let l12 = 1 + l[1] + l[2];
    let l23 = 1 + l[2] + l[3];
    let l3 = l[3] as u8;

    let list = [
        (l01 >> 1) as u8,
        ((l01 + l12) >> 2) as u8,
        (l12 >> 1) as u8,
        ((l12 + l23) >> 2) as u8,
        (l23 >> 1) as u8,
        ((1 + l23 + (l[3] << 1)) >> 2) as u8,
        l3,
        l3,
        l3,
        l3,
    ];

    write4x4_windows(pred, &list, [0, 2, 4, 6]);
}

/// C++: `WelsI4x4LumaPredHD_c`.
pub fn i4x4_luma_pred_hd(pred: &mut PlaneCursorMut<'_>) {
    let lt = pred.at(-1, -1) as u32;
    let l = left4(pred).map(|v| v as u32);
    let t = top4(pred).map(|v| v as u32);

    let tl0 = 1 + lt + l[0];
    let lt0 = 1 + lt + t[0];
    let t01 = 1 + t[0] + t[1];
    let t12 = 1 + t[1] + t[2];
    let l01 = 1 + l[0] + l[1];
    let l12 = 1 + l[1] + l[2];
    let l23 = 1 + l[2] + l[3];

    let list = [
        (l23 >> 1) as u8,
        ((l12 + l23) >> 2) as u8,
        (l12 >> 1) as u8,
        ((l01 + l12) >> 2) as u8,
        (l01 >> 1) as u8,
        ((tl0 + l01) >> 2) as u8,
        (tl0 >> 1) as u8,
        ((tl0 + lt0) >> 2) as u8,
        ((lt0 + t01) >> 2) as u8,
        ((t01 + t12) >> 2) as u8,
    ];

    write4x4_windows(pred, &list, [6, 4, 2, 0]);
}

// --- 8x8 luma (High Profile) ------------------------------------------------
//
// Every 8x8 mode opens with the same prologue: low-pass the neighbours with a
// 3-tap `(a + 2b + c + 2) >> 2` before predicting from them, with the two ends
// special-cased on `bTLAvail`/`bTRAvail`.

/// `(a + 2b + c + 2) >> 2` — the 3-tap low-pass applied to every neighbour sample.
#[inline]
fn tap3(a: u8, b: u8, c: u8) -> u8 {
    ((a as u32 + ((b as u32) << 1) + c as u32 + 2) >> 2) as u8
}

/// `(3a + b + 2) >> 2` — the edge form, where the third sample does not exist and
/// `a` is weighted three times instead.
#[inline]
fn tap3_edge(a: u8, b: u8) -> u8 {
    ((a as u32 * 3 + b as u32 + 2) >> 2) as u8
}

/// `(a + b + 1) >> 1` — the 2-tap average the VL/HU/VR/HD modes use on half-pel
/// positions.
#[inline]
fn tap2(a: u8, b: u8) -> u8 {
    ((a as u32 + b as u32 + 1) >> 1) as u8
}

/// Filters an 8-sample row `t` with optional top-left and top-right neighbours.
#[inline(always)]
fn filter_line8(s: &[u8; 8], prev: Option<u8>, next: Option<u8>) -> [u8; 8] {
    [
        match prev {
            Some(p) => tap3(p, s[0], s[1]),
            None => tap3_edge(s[0], s[1]),
        },
        tap3(s[0], s[1], s[2]),
        tap3(s[1], s[2], s[3]),
        tap3(s[2], s[3], s[4]),
        tap3(s[3], s[4], s[5]),
        tap3(s[4], s[5], s[6]),
        tap3(s[5], s[6], s[7]),
        match next {
            Some(n) => tap3(s[6], s[7], n),
            None => tap3_edge(s[7], s[6]),
        },
    ]
}

/// The eight filtered samples of the row above an 8x8 block.
///
/// `tl_avail` decides whether the first sample may use the top-left corner;
/// `tr_avail` whether the last may use `T8`, which is read only when `tr_avail`.
#[inline]
fn i8x8_filter_top8(pred: &PlaneCursorMut<'_>, tl_avail: bool, tr_avail: bool) -> [u8; 8] {
    let t: [u8; 8] = pred.row_n(-1, 0);
    let prev = tl_avail.then(|| pred.at(-1, -1));
    let next = tr_avail.then(|| pred.at(8, -1));
    filter_line8(&t, prev, next)
}

/// The eight filtered samples of the column left of an 8x8 block.
#[inline]
fn i8x8_filter_left8(pred: &PlaneCursorMut<'_>, tl_avail: bool) -> [u8; 8] {
    let l = read_col1::<8>(pred, 0, -1);
    let prev = tl_avail.then(|| pred.at(-1, -1));
    filter_line8(&l, prev, None)
}

/// Filtered `(tl, left8, top8)` when `tl` is available (DDR, VR, HD), avoiding
/// redundant neighbour reads.
#[inline]
fn i8x8_filter_tl_left_top(pred: &PlaneCursorMut<'_>, tr_avail: bool) -> (u8, [u8; 8], [u8; 8]) {
    let top9: [u8; 9] = pred.row_n(-1, -1);
    let tl = top9[0];
    let t: [u8; 8] = [
        top9[1], top9[2], top9[3], top9[4], top9[5], top9[6], top9[7], top9[8],
    ];
    let l = read_col1::<8>(pred, 0, -1);
    let next = tr_avail.then(|| pred.at(8, -1));
    (
        tap3(l[0], tl, t[0]),
        filter_line8(&l, Some(tl), None),
        filter_line8(&t, Some(tl), next),
    )
}

/// Sixteen filtered samples of the row above an 8x8 block — DDL and VL predict from
/// samples up to eight columns past the block's right edge.
#[inline]
fn i8x8_filter_top16(pred: &PlaneCursorMut<'_>, tl_avail: bool) -> [u8; 16] {
    let t: [u8; 16] = pred.row_n(-1, 0);
    let mut f = [0u8; 16];
    f[0] = if tl_avail {
        tap3(pred.at(-1, -1), t[0], t[1])
    } else {
        tap3_edge(t[0], t[1])
    };
    for i in 1..15 {
        f[i] = tap3(t[i - 1], t[i], t[i + 1]);
    }
    f[15] = tap3_edge(t[15], t[14]);
    f
}

/// Sixteen filtered samples for the `*Top` variants, where the block to the top-right
/// is unavailable: only eight real samples exist and `T7`, unfiltered, stands in for
/// the other eight.
#[inline]
fn i8x8_filter_top16_edge(pred: &PlaneCursorMut<'_>, tl_avail: bool) -> [u8; 16] {
    let t: [u8; 8] = pred.row_n(-1, 0);
    let head = filter_line8(&t, tl_avail.then(|| pred.at(-1, -1)), None);
    let mut f = [t[7]; 16];
    f[..8].copy_from_slice(&head);
    f
}

/// Fills all eight rows of an 8x8 block with `v`.
#[inline(always)]
fn fill8x8(pred: &mut PlaneCursorMut<'_>, v: u8) {
    walk_dst!(pred, 8, 8, |_y, out| {
        *out = [v; 8];
    });
}

/// C++: `WelsI8x8LumaPredV_c`.
pub fn i8x8_luma_pred_v(pred: &mut PlaneCursorMut<'_>, tl_avail: bool, tr_avail: bool) {
    let f = i8x8_filter_top8(pred, tl_avail, tr_avail);
    walk_dst!(pred, 8, 8, |_y, out| {
        *out = f;
    });
}

/// C++: `WelsI8x8LumaPredH_c`.
pub fn i8x8_luma_pred_h(pred: &mut PlaneCursorMut<'_>, tl_avail: bool, _tr_avail: bool) {
    let f = i8x8_filter_left8(pred, tl_avail);
    walk_dst!(pred, 8, 8, |y, out| {
        *out = [f[y]; 8];
    });
}

/// C++: `WelsI8x8LumaPredDc_c`.
pub fn i8x8_luma_pred_dc(pred: &mut PlaneCursorMut<'_>, tl_avail: bool, tr_avail: bool) {
    let l = read_col1::<8>(pred, 0, -1);
    let t: [u8; 8] = pred.row_n(-1, 0);
    let prev = tl_avail.then(|| pred.at(-1, -1));
    let next = tr_avail.then(|| pred.at(8, -1));
    let fl = filter_line8(&l, prev, None);
    let ft = filter_line8(&t, prev, next);
    let total: u32 = fl.iter().chain(ft.iter()).map(|&v| v as u32).sum();
    fill8x8(pred, ((total + 8) >> 4) as u8);
}

/// C++: `WelsI8x8LumaPredDcLeft_c`.
pub fn i8x8_luma_pred_dc_left(pred: &mut PlaneCursorMut<'_>, tl_avail: bool, _tr_avail: bool) {
    let fl = i8x8_filter_left8(pred, tl_avail);
    let total: u32 = fl.iter().map(|&v| v as u32).sum();
    fill8x8(pred, ((total + 4) >> 3) as u8);
}

/// C++: `WelsI8x8LumaPredDcTop_c`.
pub fn i8x8_luma_pred_dc_top(pred: &mut PlaneCursorMut<'_>, tl_avail: bool, tr_avail: bool) {
    let ft = i8x8_filter_top8(pred, tl_avail, tr_avail);
    let total: u32 = ft.iter().map(|&v| v as u32).sum();
    fill8x8(pred, ((total + 4) >> 3) as u8);
}

/// C++: `WelsI8x8LumaPredDcNA_c`.
pub fn i8x8_luma_pred_dc_na(pred: &mut PlaneCursorMut<'_>, _tl_avail: bool, _tr_avail: bool) {
    fill8x8(pred, 0x80);
}

/// The shared body of `DDL` and `DDLTop`: both differ only in how their 16 filtered
/// top samples were produced.
#[inline]
fn i8x8_pred_ddl_body(pred: &mut PlaneCursorMut<'_>, f: &[u8; 16]) {
    let buf: [u8; 15] = [
        tap3(f[0], f[1], f[2]),
        tap3(f[1], f[2], f[3]),
        tap3(f[2], f[3], f[4]),
        tap3(f[3], f[4], f[5]),
        tap3(f[4], f[5], f[6]),
        tap3(f[5], f[6], f[7]),
        tap3(f[6], f[7], f[8]),
        tap3(f[7], f[8], f[9]),
        tap3(f[8], f[9], f[10]),
        tap3(f[9], f[10], f[11]),
        tap3(f[10], f[11], f[12]),
        tap3(f[11], f[12], f[13]),
        tap3(f[12], f[13], f[14]),
        tap3(f[13], f[14], f[15]),
        tap3_edge(f[15], f[14]),
    ];
    walk_dst!(pred, 8, 8, |y, out| {
        out.copy_from_slice(&buf[y..y + 8]);
    });
}

/// C++: `WelsI8x8LumaPredDDL_c`.
pub fn i8x8_luma_pred_ddl(pred: &mut PlaneCursorMut<'_>, tl_avail: bool, _tr_avail: bool) {
    let f = i8x8_filter_top16(pred, tl_avail);
    i8x8_pred_ddl_body(pred, &f);
}

/// C++: `WelsI8x8LumaPredDDLTop_c`.
pub fn i8x8_luma_pred_ddl_top(pred: &mut PlaneCursorMut<'_>, tl_avail: bool, _tr_avail: bool) {
    let f = i8x8_filter_top16_edge(pred, tl_avail);
    i8x8_pred_ddl_body(pred, &f);
}

/// C++: `WelsI8x8LumaPredDDR_c`. `bTLAvail` is unused — the corner is filtered
/// unconditionally — and the parameter is the function table's signature.
pub fn i8x8_luma_pred_ddr(pred: &mut PlaneCursorMut<'_>, _tl_avail: bool, tr_avail: bool) {
    let (ftl, fl, ft) = i8x8_filter_tl_left_top(pred, tr_avail);
    let buf: [u8; 15] = [
        tap3(fl[7], fl[6], fl[5]),
        tap3(fl[6], fl[5], fl[4]),
        tap3(fl[5], fl[4], fl[3]),
        tap3(fl[4], fl[3], fl[2]),
        tap3(fl[3], fl[2], fl[1]),
        tap3(fl[2], fl[1], fl[0]),
        tap3(fl[1], fl[0], ftl),
        tap3(fl[0], ftl, ft[0]),
        tap3(ftl, ft[0], ft[1]),
        tap3(ft[0], ft[1], ft[2]),
        tap3(ft[1], ft[2], ft[3]),
        tap3(ft[2], ft[3], ft[4]),
        tap3(ft[3], ft[4], ft[5]),
        tap3(ft[4], ft[5], ft[6]),
        tap3(ft[5], ft[6], ft[7]),
    ];
    walk_dst!(pred, 8, 8, |y, out| {
        let o = 7 - y;
        out.copy_from_slice(&buf[o..o + 8]);
    });
}

/// The shared body of `VL` and `VLTop`.
#[inline]
fn i8x8_pred_vl_body(pred: &mut PlaneCursorMut<'_>, f: &[u8; 16]) {
    let even: [u8; 11] = [
        tap2(f[0], f[1]),
        tap2(f[1], f[2]),
        tap2(f[2], f[3]),
        tap2(f[3], f[4]),
        tap2(f[4], f[5]),
        tap2(f[5], f[6]),
        tap2(f[6], f[7]),
        tap2(f[7], f[8]),
        tap2(f[8], f[9]),
        tap2(f[9], f[10]),
        tap2(f[10], f[11]),
    ];
    let odd: [u8; 11] = [
        tap3(f[0], f[1], f[2]),
        tap3(f[1], f[2], f[3]),
        tap3(f[2], f[3], f[4]),
        tap3(f[3], f[4], f[5]),
        tap3(f[4], f[5], f[6]),
        tap3(f[5], f[6], f[7]),
        tap3(f[6], f[7], f[8]),
        tap3(f[7], f[8], f[9]),
        tap3(f[8], f[9], f[10]),
        tap3(f[9], f[10], f[11]),
        tap3(f[10], f[11], f[12]),
    ];
    walk_dst!(pred, 8, 8, |y, out| {
        let o = y >> 1;
        let src = if y & 1 == 0 { &even } else { &odd };
        out.copy_from_slice(&src[o..o + 8]);
    });
}

/// C++: `WelsI8x8LumaPredVL_c`.
pub fn i8x8_luma_pred_vl(pred: &mut PlaneCursorMut<'_>, tl_avail: bool, _tr_avail: bool) {
    let f = i8x8_filter_top16(pred, tl_avail);
    i8x8_pred_vl_body(pred, &f);
}

/// C++: `WelsI8x8LumaPredVLTop_c`.
pub fn i8x8_luma_pred_vl_top(pred: &mut PlaneCursorMut<'_>, tl_avail: bool, _tr_avail: bool) {
    let f = i8x8_filter_top16_edge(pred, tl_avail);
    i8x8_pred_vl_body(pred, &f);
}

/// C++: `WelsI8x8LumaPredVR_c`. As with DDR, `bTLAvail` is unused.
pub fn i8x8_luma_pred_vr(pred: &mut PlaneCursorMut<'_>, _tl_avail: bool, tr_avail: bool) {
    let (ftl, fl, ft) = i8x8_filter_tl_left_top(pred, tr_avail);
    let even: [u8; 11] = [
        tap3(fl[5], fl[4], fl[3]),
        tap3(fl[3], fl[2], fl[1]),
        tap3(fl[1], fl[0], ftl),
        tap2(ftl, ft[0]),
        tap2(ft[0], ft[1]),
        tap2(ft[1], ft[2]),
        tap2(ft[2], ft[3]),
        tap2(ft[3], ft[4]),
        tap2(ft[4], ft[5]),
        tap2(ft[5], ft[6]),
        tap2(ft[6], ft[7]),
    ];
    let odd: [u8; 11] = [
        tap3(fl[6], fl[5], fl[4]),
        tap3(fl[4], fl[3], fl[2]),
        tap3(fl[2], fl[1], fl[0]),
        tap3(fl[0], ftl, ft[0]),
        tap3(ftl, ft[0], ft[1]),
        tap3(ft[0], ft[1], ft[2]),
        tap3(ft[1], ft[2], ft[3]),
        tap3(ft[2], ft[3], ft[4]),
        tap3(ft[3], ft[4], ft[5]),
        tap3(ft[4], ft[5], ft[6]),
        tap3(ft[5], ft[6], ft[7]),
    ];
    walk_dst!(pred, 8, 8, |y, out| {
        let o = 3 - (y >> 1);
        let src = if y & 1 == 0 { &even } else { &odd };
        out.copy_from_slice(&src[o..o + 8]);
    });
}

/// C++: `WelsI8x8LumaPredHU_c`.
pub fn i8x8_luma_pred_hu(pred: &mut PlaneCursorMut<'_>, tl_avail: bool, _tr_avail: bool) {
    let fl = i8x8_filter_left8(pred, tl_avail);
    let last = fl[7];
    let buf: [u8; 22] = [
        tap2(fl[0], fl[1]),
        tap3(fl[0], fl[1], fl[2]),
        tap2(fl[1], fl[2]),
        tap3(fl[1], fl[2], fl[3]),
        tap2(fl[2], fl[3]),
        tap3(fl[2], fl[3], fl[4]),
        tap2(fl[3], fl[4]),
        tap3(fl[3], fl[4], fl[5]),
        tap2(fl[4], fl[5]),
        tap3(fl[4], fl[5], fl[6]),
        tap2(fl[5], fl[6]),
        tap3(fl[5], fl[6], fl[7]),
        tap2(fl[6], fl[7]),
        tap3_edge(last, fl[6]),
        last,
        last,
        last,
        last,
        last,
        last,
        last,
        last,
    ];
    walk_dst!(pred, 8, 8, |y, out| {
        let o = y * 2;
        out.copy_from_slice(&buf[o..o + 8]);
    });
}

/// C++: `WelsI8x8LumaPredHD_c`. As with DDR and VR, `bTLAvail` is unused.
pub fn i8x8_luma_pred_hd(pred: &mut PlaneCursorMut<'_>, _tl_avail: bool, tr_avail: bool) {
    let (ftl, fl, ft) = i8x8_filter_tl_left_top(pred, tr_avail);
    let buf: [u8; 22] = [
        tap2(fl[6], fl[7]),
        tap3(fl[5], fl[6], fl[7]),
        tap2(fl[5], fl[6]),
        tap3(fl[4], fl[5], fl[6]),
        tap2(fl[4], fl[5]),
        tap3(fl[3], fl[4], fl[5]),
        tap2(fl[3], fl[4]),
        tap3(fl[2], fl[3], fl[4]),
        tap2(fl[2], fl[3]),
        tap3(fl[1], fl[2], fl[3]),
        tap2(fl[1], fl[2]),
        tap3(fl[0], fl[1], fl[2]),
        tap2(fl[0], fl[1]),
        tap3(ftl, fl[0], fl[1]),
        tap2(ftl, fl[0]),
        tap3(fl[0], ftl, ft[0]),
        tap3(ft[1], ft[0], ftl),
        tap3(ft[2], ft[1], ft[0]),
        tap3(ft[3], ft[2], ft[1]),
        tap3(ft[4], ft[3], ft[2]),
        tap3(ft[5], ft[4], ft[3]),
        tap3(ft[6], ft[5], ft[4]),
    ];
    walk_dst!(pred, 8, 8, |y, out| {
        let o = 14 - y * 2;
        out.copy_from_slice(&buf[o..o + 8]);
    });
}

// --- 8x8 chroma -------------------------------------------------------------

/// C++: `WelsIChromaPredV_c`.
pub fn chroma_pred_v(pred: &mut PlaneCursorMut<'_>) {
    let top: [u8; 8] = pred.row_n(-1, 0);
    walk_dst!(pred, 8, 8, |_y, out| {
        *out = top;
    });
}

/// C++: `WelsIChromaPredH_c`.
pub fn chroma_pred_h(pred: &mut PlaneCursorMut<'_>) {
    let left = read_col1::<8>(pred, 0, -1);
    walk_dst!(pred, 8, 8, |y, out| {
        *out = [left[y]; 8];
    });
}

/// C++: `WelsIChromaPredPlane_c`.
pub fn chroma_pred_plane(pred: &mut PlaneCursorMut<'_>) {
    let mut h = 0i32;
    let mut v = 0i32;
    for i in 0..4i32 {
        h += (i + 1) * (pred.at(4 + i as isize, -1) as i32 - pred.at(2 - i as isize, -1) as i32);
        v += (i + 1) * (pred.at(-1, 4 + i as isize) as i32 - pred.at(-1, 2 - i as isize) as i32);
    }

    let a = (pred.at(-1, 7) as i32 + pred.at(7, -1) as i32) << 4;
    let b = (17 * h + 16) >> 5;
    let c = (17 * v + 16) >> 5;

    for i in 0..8i32 {
        let row = pred.row_mut(i as isize, 0, 8);
        for j in 0..8i32 {
            row[j as usize] = WelsClip1((a + b * (j - 3) + c * (i - 3) + 16) >> 5);
        }
    }
}

/// C++: `WelsIChromaPredDc_c` — four quadrant means, not one.
pub fn chroma_pred_dc(pred: &mut PlaneCursorMut<'_>) {
    let top: [u8; 8] = pred.row_n(-1, 0);
    let left: [u8; 8] = std::array::from_fn(|i| pred.at(-1, i as isize));

    let sum = |s: &[u8]| s.iter().map(|&v| v as u32).sum::<u32>();
    let sum_t0 = sum(&top[0..4]);
    let sum_t1 = sum(&top[4..8]);
    let sum_l0 = sum(&left[0..4]);
    let sum_l1 = sum(&left[4..8]);

    let m1 = ((sum_t0 + sum_l0 + 4) >> 3) as u8;
    let m2 = ((sum_t1 + 2) >> 2) as u8;
    let m3 = ((sum_l1 + 2) >> 2) as u8;
    let m4 = ((sum_t1 + sum_l1 + 4) >> 3) as u8;

    let up = [m1, m1, m1, m1, m2, m2, m2, m2];
    let down = [m3, m3, m3, m3, m4, m4, m4, m4];
    for dy in 0..8 {
        let src = if dy < 4 { &up } else { &down };
        pred.row_mut(dy, 0, 8).copy_from_slice(src);
    }
}

/// C++: `WelsIChromaPredDcLeft_c`.
pub fn chroma_pred_dc_left(pred: &mut PlaneCursorMut<'_>) {
    let left = read_col1::<8>(pred, 0, -1);
    let sum = |s: &[u8]| s.iter().map(|&v| v as u32).sum::<u32>();
    let up = [((sum(&left[0..4]) + 2) >> 2) as u8; 8];
    let down = [((sum(&left[4..8]) + 2) >> 2) as u8; 8];
    walk_dst!(pred, 8, 8, |y, out| {
        *out = if y < 4 { up } else { down };
    });
}

/// C++: `WelsIChromaPredDcTop_c`.
pub fn chroma_pred_dc_top(pred: &mut PlaneCursorMut<'_>) {
    let top: [u8; 8] = pred.row_n(-1, 0);
    let sum = |s: &[u8]| s.iter().map(|&v| v as u32).sum::<u32>();
    let m1 = ((sum(&top[0..4]) + 2) >> 2) as u8;
    let m2 = ((sum(&top[4..8]) + 2) >> 2) as u8;
    let m = [m1, m1, m1, m1, m2, m2, m2, m2];
    walk_dst!(pred, 8, 8, |_y, out| {
        *out = m;
    });
}

/// C++: `WelsIChromaPredDcNA_c`.
pub fn chroma_pred_dc_na(pred: &mut PlaneCursorMut<'_>) {
    fill8x8(pred, 0x80);
}

// --- 16x16 luma -------------------------------------------------------------

/// Fills all sixteen rows of a 16x16 block with `v`.
#[inline(always)]
fn fill16x16(pred: &mut PlaneCursorMut<'_>, v: u8) {
    walk_dst!(pred, 16, 16, |_y, out| {
        *out = [v; 16];
    });
}

/// The sixteen samples of the column left of a 16x16 block.
#[inline(always)]
fn left16(pred: &PlaneCursorMut<'_>) -> [u8; 16] {
    read_col1::<16>(pred, 0, -1)
}

/// C++: `WelsI16x16LumaPredV_c`.
pub fn i16x16_luma_pred_v(pred: &mut PlaneCursorMut<'_>) {
    let top: [u8; 16] = pred.row_n(-1, 0);
    for dy in 0..16 {
        pred.row_mut(dy, 0, 16).copy_from_slice(&top);
    }
}

/// C++: `WelsI16x16LumaPredH_c`.
pub fn i16x16_luma_pred_h(pred: &mut PlaneCursorMut<'_>) {
    for dy in 0..16 {
        let v = pred.at(-1, dy);
        pred.row_mut(dy, 0, 16).fill(v);
    }
}

/// C++: `WelsI16x16LumaPredPlane_c`.
pub fn i16x16_luma_pred_plane(pred: &mut PlaneCursorMut<'_>) {
    let mut h = 0i32;
    let mut v = 0i32;
    for i in 0..8i32 {
        h += (i + 1) * (pred.at(8 + i as isize, -1) as i32 - pred.at(6 - i as isize, -1) as i32);
        v += (i + 1) * (pred.at(-1, 8 + i as isize) as i32 - pred.at(-1, 6 - i as isize) as i32);
    }

    let a = (pred.at(-1, 15) as i32 + pred.at(15, -1) as i32) << 4;
    let b = (5 * h + 32) >> 6;
    let c = (5 * v + 32) >> 6;

    for i in 0..16i32 {
        let row = pred.row_mut(i as isize, 0, 16);
        for j in 0..16i32 {
            row[j as usize] = WelsClip1((a + b * (j - 7) + c * (i - 7) + 16) >> 5);
        }
    }
}

/// C++: `WelsI16x16LumaPredDc_c`.
pub fn i16x16_luma_pred_dc(pred: &mut PlaneCursorMut<'_>) {
    let top: [u8; 16] = pred.row_n(-1, 0);
    let left = left16(pred);
    let sum: i32 = top
        .iter()
        .chain(left.iter())
        .map(|&v| v as i32)
        .sum::<i32>();
    fill16x16(pred, ((16 + sum) >> 5) as u8);
}

/// C++: `WelsI16x16LumaPredDcTop_c`.
pub fn i16x16_luma_pred_dc_top(pred: &mut PlaneCursorMut<'_>) {
    let top: [u8; 16] = pred.row_n(-1, 0);
    let sum: i32 = top.iter().map(|&v| v as i32).sum();
    fill16x16(pred, ((8 + sum) >> 4) as u8);
}

/// C++: `WelsI16x16LumaPredDcLeft_c`.
pub fn i16x16_luma_pred_dc_left(pred: &mut PlaneCursorMut<'_>) {
    let left = left16(pred);
    let sum: i32 = left.iter().map(|&v| v as i32).sum();
    fill16x16(pred, ((8 + sum) >> 4) as u8);
}

/// C++: `WelsI16x16LumaPredDcNA_c`.
pub fn i16x16_luma_pred_dc_na(pred: &mut PlaneCursorMut<'_>) {
    fill16x16(pred, 0x80);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clip1() {
        assert_eq!(WelsClip1(-10), 0);
        assert_eq!(WelsClip1(0), 0);
        assert_eq!(WelsClip1(128), 128);
        assert_eq!(WelsClip1(255), 255);
        assert_eq!(WelsClip1(300), 255);
    }

    #[test]
    fn test_i4x4_pred_v_h_dc() {
        let mut buf = [0u8; 64];
        let stride = 8usize;
        let center = 2 * stride + 1;

        // Top samples, one row above the block.
        buf[center - stride] = 10;
        buf[center - stride + 1] = 20;
        buf[center - stride + 2] = 30;
        buf[center - stride + 3] = 40;

        i4x4_luma_pred_v(&mut PlaneCursorMut::new(&mut buf, center, stride));
        assert_eq!(buf[center], 10);
        assert_eq!(buf[center + 1], 20);
        assert_eq!(buf[center + stride], 10);
        assert_eq!(buf[center + stride + 3], 40);

        // Left samples, one column left of the block.
        buf[center - 1] = 5;
        buf[center + stride - 1] = 15;
        buf[center + 2 * stride - 1] = 25;
        buf[center + 3 * stride - 1] = 35;

        i4x4_luma_pred_h(&mut PlaneCursorMut::new(&mut buf, center, stride));
        assert_eq!(buf[center], 5);
        assert_eq!(buf[center + 3], 5);
        assert_eq!(buf[center + stride], 15);
        assert_eq!(buf[center + 3 * stride + 3], 35);
    }
}
