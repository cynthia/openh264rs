// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

#![forbid(unsafe_code)]
//! Scalar forwards for the `dct` kernels.

use crate::decoder::decode_mb_aux::{
    idct_four_res_add_pred_c, idct_res_add_pred_c, idct_res_add_pred8x8_c,
};
use crate::encoder::decode_mb_aux::{
    idct_four_t4_rec_c, idct_four_t4_rec_in_place_c, idct_rec_i16x16_dc_c, idct_t4_rec_c,
    idct_t4_rec_on_mb_in_place_c,
};
use crate::safe::plane::{PlaneCursor, PlaneCursorMut, SampleCursor};

#[inline(always)]
pub fn dct_4x4<A: SampleCursor, B: SampleCursor>(dct: &mut [i16; 16], pix1: &A, pix2: &B) {
    crate::encoder::encode_mb_aux::dct_4x4(dct, pix1, pix2)
}

#[inline(always)]
pub fn dct_four_4x4<A: SampleCursor, B: SampleCursor>(dct: &mut [i16; 64], pix1: &A, pix2: &B) {
    crate::encoder::encode_mb_aux::dct_four_4x4(dct, pix1, pix2)
}

#[inline(always)]
pub fn idct_res_add_pred(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 16]) {
    idct_res_add_pred_c(pred, rs)
}

#[inline(always)]
pub fn idct_four_res_add_pred(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 64], nzc: &[i8; 6]) {
    idct_four_res_add_pred_c(pred, rs, nzc)
}

#[inline(always)]
pub fn idct_res_add_pred8x8(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 64]) {
    idct_res_add_pred8x8_c(pred, rs)
}

#[inline(always)]
pub fn idct_two_res_add_pred8x8(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 128]) {
    idct_res_add_pred8x8_c(pred, rs[..64].first_chunk::<64>().unwrap());
    pred.with_offset(8, 0, |c| {
        idct_res_add_pred8x8_c(c, rs[64..128].first_chunk::<64>().unwrap());
    });
}

#[inline(always)]
pub fn idct_t4_rec(rec: &mut PlaneCursorMut<'_>, pred: &PlaneCursor<'_>, dct: &[i16; 16]) {
    idct_t4_rec_c(rec, pred, dct)
}

#[inline(always)]
pub fn idct_four_t4_rec(rec: &mut PlaneCursorMut<'_>, pred: &PlaneCursor<'_>, dct: &[i16; 64]) {
    idct_four_t4_rec_c(rec, pred, dct)
}

#[inline(always)]
pub fn idct_four_t4_rec_in_place(rec: &mut PlaneCursorMut<'_>, dct: &[i16; 64]) {
    idct_four_t4_rec_in_place_c(rec, dct)
}

#[inline(always)]
pub fn idct_t4_rec_on_mb_in_place(rec: &mut PlaneCursorMut<'_>, dct: &[i16; 256]) {
    idct_t4_rec_on_mb_in_place_c(rec, dct)
}

#[inline(always)]
pub fn idct_rec_i16x16_dc(rec: &mut PlaneCursorMut<'_>, pred: &PlaneCursor<'_>, dc: &[i16; 16]) {
    idct_rec_i16x16_dc_c(rec, pred, dc)
}
