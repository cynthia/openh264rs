// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

#![forbid(unsafe_code)]
//! Scalar forwards for the `deblock` kernels — see the module header.

use crate::common::deblocking_common::{
    deblock_chroma_eq4_scalar, deblock_chroma_eq42_scalar, deblock_chroma_lt4_scalar,
    deblock_chroma_lt42_scalar, deblock_luma_eq4_scalar, deblock_luma_lt4_scalar,
};
use crate::encoder::encoder_context::SMVUnitXY;
use crate::safe::plane::PlaneCursorMut;

#[inline(always)]
pub fn deblock_luma_lt4(
    pix: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
    tc: &[i8; 4],
) {
    deblock_luma_lt4_scalar(pix, step_x, step_y, alpha, beta, tc)
}

#[inline(always)]
pub fn deblock_luma_eq4(
    pix: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
) {
    deblock_luma_eq4_scalar(pix, step_x, step_y, alpha, beta)
}

#[inline(always)]
pub fn deblock_chroma_lt4(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
    tc: &[i8; 4],
) {
    deblock_chroma_lt4_scalar(cb, cr, step_x, step_y, alpha, beta, tc)
}

#[inline(always)]
pub fn deblock_chroma_eq4(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
) {
    deblock_chroma_eq4_scalar(cb, cr, step_x, step_y, alpha, beta)
}

#[inline(always)]
pub fn deblock_luma_lt4_h_u32(pix: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32, tc_w: u32) {
    let tc = tc_w.to_ne_bytes().map(|b| b as i8);
    let s = pix.stride() as isize;
    deblock_luma_lt4_scalar(pix, s, 1, alpha, beta, &tc)
}

#[inline(always)]
pub fn deblock_luma_lt4_v_u32(pix: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32, tc_w: u32) {
    let tc = tc_w.to_ne_bytes().map(|b| b as i8);
    let s = pix.stride() as isize;
    deblock_luma_lt4_scalar(pix, 1, s, alpha, beta, &tc)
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

#[inline(always)]
pub fn deblock_luma_lt4_h_bs(pix: &mut PlaneCursorMut<'_>, ab_tbl: u64, bs_w: u32) {
    let (a, b, tc) = unpack_ab_bs(ab_tbl, bs_w);
    deblock_luma_lt4_h_u32(pix, a, b, tc);
}

#[inline(always)]
pub fn deblock_luma_lt4_v_bs(pix: &mut PlaneCursorMut<'_>, ab_tbl: u64, bs_w: u32) {
    let (a, b, tc) = unpack_ab_bs(ab_tbl, bs_w);
    deblock_luma_lt4_v_u32(pix, a, b, tc);
}

#[inline(always)]
pub fn deblock_chroma_lt4_h_bs(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    ab_tbl: u64,
    bs_w: u32,
) {
    let (a, b, tc) = unpack_ab_bs(ab_tbl, bs_w);
    deblock_chroma_lt4_h_u32(cb, cr, a, b, tc);
}

#[inline(always)]
pub fn deblock_chroma_lt4_v_bs(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    ab_tbl: u64,
    bs_w: u32,
) {
    let (a, b, tc) = unpack_ab_bs(ab_tbl, bs_w);
    deblock_chroma_lt4_v_u32(cb, cr, a, b, tc);
}

#[inline(always)]
pub fn deblock_luma_eq4_h_fast(pix: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32) {
    let s = pix.stride() as isize;
    deblock_luma_eq4_scalar(pix, s, 1, alpha, beta)
}

#[inline(always)]
pub fn deblock_luma_eq4_v_fast(pix: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32) {
    let s = pix.stride() as isize;
    deblock_luma_eq4_scalar(pix, 1, s, alpha, beta)
}

#[inline(always)]
pub fn deblock_chroma_lt4_h_u32(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
    tc_w: u32,
) {
    let tc = tc_w.to_ne_bytes().map(|b| b as i8);
    let s = cb.stride() as isize;
    deblock_chroma_lt4_scalar(cb, cr, s, 1, alpha, beta, &tc)
}

#[inline(always)]
pub fn deblock_chroma_lt4_v_u32(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
    tc_w: u32,
) {
    let tc = tc_w.to_ne_bytes().map(|b| b as i8);
    let s = cb.stride() as isize;
    deblock_chroma_lt4_scalar(cb, cr, 1, s, alpha, beta, &tc)
}

#[inline(always)]
pub fn deblock_chroma_eq4_h_fast(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
) {
    let s = cb.stride() as isize;
    deblock_chroma_eq4_scalar(cb, cr, s, 1, alpha, beta)
}

#[inline(always)]
pub fn deblock_chroma_eq4_v_fast(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
) {
    let s = cb.stride() as isize;
    deblock_chroma_eq4_scalar(cb, cr, 1, s, alpha, beta)
}

#[inline(always)]
pub fn deblock_chroma_lt42(
    cbcr: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
    tc: &[i8; 4],
) {
    deblock_chroma_lt42_scalar(cbcr, step_x, step_y, alpha, beta, tc)
}

#[inline(always)]
pub fn deblock_chroma_eq42(
    cbcr: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
) {
    deblock_chroma_eq42_scalar(cbcr, step_x, step_y, alpha, beta)
}

/// Boundary strengths of one macroblock — see
/// [`bs_calc_scalar`](crate::encoder::deblocking::bs_calc_scalar).
#[inline(always)]
pub fn bs_calc(
    cur_nzc: &[i8; 24],
    cur_mv: &[SMVUnitXY; 16],
    left: Option<(&[i8; 24], &[SMVUnitXY; 16])>,
    top: Option<(&[i8; 24], &[SMVUnitXY; 16])>,
    inside: u8,
    bs: &mut [[[u8; 4]; 4]; 2],
) {
    crate::encoder::deblocking::bs_calc_scalar(cur_nzc, cur_mv, left, top, inside, bs)
}
