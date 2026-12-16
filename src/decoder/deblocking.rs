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

//! # OpenH264 Video Decoder: In-Loop Deblocking Filter
//!
//! `codec/decoder/core/inc/deblocking.h`, `codec/decoder/core/src/deblocking.cpp`.
//!
//! The normative H.264/AVC in-loop adaptive deblocking filter: boundary strength (bS)
//! derivation for P- and B-slices, slice-level iteration, macroblock edge availability
//! masks, and SIMD dispatch table initialization.

#![deny(unsafe_code)]
#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![forbid(unsafe_code)]

// Constants & Configuration Flags

pub const LEFT_FLAG_BIT: i32 = 0;
pub const TOP_FLAG_BIT: i32 = 1;
pub const LEFT_FLAG_MASK: i32 = 0x01;
pub const TOP_FLAG_MASK: i32 = 0x02;

#[cfg(test)]
pub const MB_BLOCK4x4_NUM: usize = 16;
pub const LIST_0: usize = 0;
pub const LIST_1: usize = 1;
pub const LIST_A: usize = 2;
pub const REF_NOT_IN_LIST: i8 = -1;
pub const MV_A: usize = 2;

// AVC Macroblock Types
pub const MB_TYPE_INTRA4x4: u32 = 0x00000001;
pub const MB_TYPE_INTRA16x16: u32 = 0x00000002;
pub const MB_TYPE_INTRA8x8: u32 = 0x00000004;
pub const MB_TYPE_16x16: u32 = 0x00000008;
const MB_TYPE_16x8: u32 = 0x00000010;
const MB_TYPE_8x16: u32 = 0x00000020;
pub const MB_TYPE_SKIP: u32 = 0x00000100;
pub const MB_TYPE_INTRA_PCM: u32 = 0x00000200;

pub const MB_TYPE_INTRA: u32 =
    MB_TYPE_INTRA4x4 | MB_TYPE_INTRA16x16 | MB_TYPE_INTRA8x8 | MB_TYPE_INTRA_PCM;

#[inline(always)]
pub fn IS_INTRA(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_INTRA) != 0
}

#[inline(always)]
pub fn IS_SKIP(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_SKIP) != 0
}

#[inline(always)]
pub fn IS_INTER_16x16(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_16x16) != 0
}

// H.264 / AVC Static Deblocking Lookup Tables

// `g_kuiAlphaTable`, `g_kiBetaTable`, `g_kiTc0Table`, `g_kuiTableBIdx`, and
// `alpha_table` / `beta_table` / `tc0_table` live in `common::deblocking_common`
// and reach this module through the glob re-export below.

pub use crate::common::deblocking_common::*;
pub use crate::decoder::decoder_context::{MAX_DPB_COUNT, PicId, SDeblockingFilter, SRefPic};
pub use crate::decoder::decoder_core::DqLayerState;
pub use crate::decoder::picture::SPicture;
pub use crate::decoder::slice::EWelsSliceType;
#[cfg(test)]
use crate::safe::mb_grid::MbArray;

pub type PDeblockingFilterMbFunc = fn(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    filter: &mut SDeblockingFilter,
    boundry_flag: i32,
);

use crate::decoder::decoder_context::{SliceCtx, active_fmo};
use crate::safe::plane::PlaneCursorMut;

// Boundary Strength Evaluation Macros & Helper Primitives

#[inline(always)]
pub fn GET_ALPHA_BETA_FROM_QP(
    iQp: i32,
    iAlphaOffset: i32,
    iBetaOffset: i32,
    iIndexA: &mut i32,
    iAlpha: &mut i32,
    iBeta: &mut i32,
) {
    *iIndexA = iQp + iAlphaOffset;
    *iAlpha = alpha_table(*iIndexA) as i32;
    *iBeta = beta_table(iQp + iBetaOffset) as i32;
}

#[inline(always)]
pub fn TC0_TBL_LOOKUP(tc: &mut [i8; 4], iIndexA: i32, pBS: &[u8], bChroma: i8) {
    let tbl = tc0_table(iIndexA);
    tc[0] = tbl[(pBS[0] & 3) as usize] + bChroma;
    tc[1] = tbl[(pBS[1] & 3) as usize] + bChroma;
    tc[2] = tbl[(pBS[2] & 3) as usize] + bChroma;
    tc[3] = tbl[(pBS[3] & 3) as usize] + bChroma;
}

#[inline(always)]
fn pack_bs4(b0: u8, b1: u8, b2: u8, b3: u8) -> u32 {
    #[cfg(target_endian = "little")]
    {
        (b0 as u32) | ((b1 as u32) << 8) | ((b2 as u32) << 16) | ((b3 as u32) << 24)
    }
    #[cfg(not(target_endian = "little"))]
    {
        u32::from_ne_bytes([b0, b1, b2, b3])
    }
}

#[inline(always)]
fn mv_diff_ge4(a: [i16; MV_A], b: [i16; MV_A]) -> bool {
    let dx = (a[0] as i32 - b[0] as i32).wrapping_add(3) as u32;
    let dy = (a[1] as i32 - b[1] as i32).wrapping_add(3) as u32;
    dx.max(dy) >= 7
}

#[inline(always)]
fn nzc4_or(p: &[i8; 24], idx: [usize; 4]) -> u8 {
    (p[idx[0]] | p[idx[1]] | p[idx[2]] | p[idx[3]]) as u8
}

/// Classifies a B-slice edge's reference-picture match across two lists:
/// - `0`: reference sets differ (`bS = 1`)
/// - `1`: straight match (`p0 == q0 && p1 == q1 && p0 != p1`)
/// - `2`: crossed match (`p0 == q1 && p1 == q0 && p0 != p1`)
/// - `3`: all four equal (`straight && crossed`)
#[inline(always)]
fn b_ref_mode(
    rp0: Option<PicId>,
    rq0: Option<PicId>,
    rp1: Option<PicId>,
    rq1: Option<PicId>,
) -> u8 {
    if rp0 == rq0 && rp1 == rq1 {
        if rp0 == rp1 { 3 } else { 1 }
    } else if rp0 == rq1 && rp1 == rq0 {
        2
    } else {
        0
    }
}

#[cold]
#[inline(never)]
fn b_mv_bs_mode_crossed(
    mode: u8,
    mv0_p: [i16; MV_A],
    mv0_q: [i16; MV_A],
    mv1_p: [i16; MV_A],
    mv1_q: [i16; MV_A],
) -> u8 {
    match mode {
        2 => (mv_diff_ge4(mv0_p, mv1_q) || mv_diff_ge4(mv1_p, mv0_q)) as u8,
        3 => ((mv_diff_ge4(mv0_p, mv0_q) || mv_diff_ge4(mv1_p, mv1_q))
            && (mv_diff_ge4(mv0_p, mv1_q) || mv_diff_ge4(mv1_p, mv0_q))) as u8,
        _ => 1,
    }
}

#[inline(always)]
fn b_mv_bs_mode(
    mode: u8,
    mv0_p: [i16; MV_A],
    mv0_q: [i16; MV_A],
    mv1_p: [i16; MV_A],
    mv1_q: [i16; MV_A],
) -> u8 {
    if mode == 1 {
        (mv_diff_ge4(mv0_p, mv0_q) || mv_diff_ge4(mv1_p, mv1_q)) as u8
    } else {
        b_mv_bs_mode_crossed(mode, mv0_p, mv0_q, mv1_p, mv1_q)
    }
}

#[inline(always)]
fn slice_pair_lt<T>(s: &[T], lo: usize, hi: usize) -> (&T, &T) {
    let p = &s[..=hi];
    (&p[lo], &p[hi])
}

#[inline(always)]
fn tc0_pack_tbl(tbl: &[i8; 4], bs_w: u32, bChroma: i8) -> u32 {
    let b = bs_w.to_ne_bytes();
    pack_bs4(
        tbl[(b[0] & 3) as usize].wrapping_add(bChroma) as u8,
        tbl[(b[1] & 3) as usize].wrapping_add(bChroma) as u8,
        tbl[(b[2] & 3) as usize].wrapping_add(bChroma) as u8,
        tbl[(b[3] & 3) as usize].wrapping_add(bChroma) as u8,
    )
}

#[cfg(test)]
fn MB_BS_MV(
    pRefPic0: Option<PicId>,
    pRefPic1: Option<PicId>,
    iMotionVector: &MbArray<[[i16; MV_A]; MB_BLOCK4x4_NUM]>,
    iMbXy: usize,
    iMbBn: usize,
    iIndex: usize,
    iNeighIndex: usize,
) -> u8 {
    if pRefPic0 != pRefPic1 {
        1
    } else {
        mv_diff_ge4(iMotionVector.get(iMbXy)[iIndex], iMotionVector.get(iMbBn)[iNeighIndex]) as u8
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn ON_MB_BS(
    ref_p0: Option<PicId>,
    ref_q0: Option<PicId>,
    ref_p1: Option<PicId>,
    ref_q1: Option<PicId>,
    mv0: &MbArray<[[i16; MV_A]; MB_BLOCK4x4_NUM]>,
    mv1: &MbArray<[[i16; MV_A]; MB_BLOCK4x4_NUM]>,
    iMbXy: usize,
    iMbBn: usize,
    iIndex: usize,
    iNeighIndex: usize,
) -> u8 {
    let mode = b_ref_mode(ref_p0, ref_q0, ref_p1, ref_q1);
    b_mv_bs_mode(
        mode,
        mv0.get(iMbXy)[iIndex],
        mv0.get(iMbBn)[iNeighIndex],
        mv1.get(iMbXy)[iIndex],
        mv1.get(iMbBn)[iNeighIndex],
    )
}

#[cfg(test)]
fn SMB_EDGE_MV(
    pRefIds: &[Option<PicId>; MB_BLOCK4x4_NUM],
    iMotionVector: &[[i16; MV_A]; MB_BLOCK4x4_NUM],
    iIndex: usize,
    iNeighIndex: usize,
) -> u8 {
    if pRefIds[iIndex] != pRefIds[iNeighIndex] {
        1
    } else {
        mv_diff_ge4(iMotionVector[iIndex], iMotionVector[iNeighIndex]) as u8
    }
}

const MARGINAL_B_IDX: [[usize; 4]; 2] = [[0, 4, 8, 12], [0, 1, 2, 3]];
const MARGINAL_BN_IDX: [[usize; 4]; 2] = [[3, 7, 11, 15], [12, 13, 14, 15]];
const MARGINAL_B8_IDX: [[[usize; 4]; 2]; 2] = [
    [[0, 1, 4, 5], [8, 9, 12, 13]],
    [[0, 1, 4, 5], [2, 3, 6, 7]],
];
const MARGINAL_BN8_IDX: [[[usize; 4]; 2]; 2] = [
    [[2, 3, 6, 7], [10, 11, 14, 15]],
    [[8, 9, 12, 13], [10, 11, 14, 15]],
];
const MARGINAL_B_REF8: [[usize; 2]; 2] = [[0, 2], [0, 1]];
const MARGINAL_BN_REF8: [[usize; 2]; 2] = [[1, 3], [2, 3]];

#[inline(always)]
fn nz_bytes_to_01(w: u32) -> u32 {
    (((w & 0x7F7F_7F7F).wrapping_add(0x7F7F_7F7F) | w) & 0x8080_8080) >> 7
}

#[inline(always)]
fn marginal_nzc_w<const EDGE: usize>(
    nzc_curr: &[i8; 24],
    nzc_neigh: &[i8; 24],
    is_8x8_curr: bool,
    is_8x8_neigh: bool,
) -> u32 {
    let raw = if !is_8x8_curr && !is_8x8_neigh && EDGE == 1 {
        let c = u32::from_ne_bytes([
            nzc_curr[0] as u8,
            nzc_curr[1] as u8,
            nzc_curr[2] as u8,
            nzc_curr[3] as u8,
        ]);
        let n = u32::from_ne_bytes([
            nzc_neigh[12] as u8,
            nzc_neigh[13] as u8,
            nzc_neigh[14] as u8,
            nzc_neigh[15] as u8,
        ]);
        c | n
    } else {
        let (a, b, d, e) = marginal_nzc::<EDGE>(nzc_curr, nzc_neigh, is_8x8_curr, is_8x8_neigh);
        pack_bs4(a, b, d, e)
    };
    nz_bytes_to_01(raw)
}

#[inline(always)]
fn marginal_nzc<const EDGE: usize>(
    nzc_curr: &[i8; 24],
    nzc_neigh: &[i8; 24],
    is_8x8_curr: bool,
    is_8x8_neigh: bool,
) -> (u8, u8, u8, u8) {
    let (c0, c1, c2, c3) = if is_8x8_curr {
        let a = nzc4_or(nzc_curr, MARGINAL_B8_IDX[EDGE][0]);
        let b = nzc4_or(nzc_curr, MARGINAL_B8_IDX[EDGE][1]);
        (a, a, b, b)
    } else {
        (
            nzc_curr[MARGINAL_B_IDX[EDGE][0]] as u8,
            nzc_curr[MARGINAL_B_IDX[EDGE][1]] as u8,
            nzc_curr[MARGINAL_B_IDX[EDGE][2]] as u8,
            nzc_curr[MARGINAL_B_IDX[EDGE][3]] as u8,
        )
    };
    let (n0, n1, n2, n3) = if is_8x8_neigh {
        let a = nzc4_or(nzc_neigh, MARGINAL_BN8_IDX[EDGE][0]);
        let b = nzc4_or(nzc_neigh, MARGINAL_BN8_IDX[EDGE][1]);
        (a, a, b, b)
    } else {
        (
            nzc_neigh[MARGINAL_BN_IDX[EDGE][0]] as u8,
            nzc_neigh[MARGINAL_BN_IDX[EDGE][1]] as u8,
            nzc_neigh[MARGINAL_BN_IDX[EDGE][2]] as u8,
            nzc_neigh[MARGINAL_BN_IDX[EDGE][3]] as u8,
        )
    };
    (c0 | n0, c1 | n1, c2 | n2, c3 | n3)
}

const MARG_UNIFORM: u8 = 1 << 0;
const MARG_BOTH_ZERO: u8 = 1 << 1;

#[inline(never)]
fn bs_marginal_p_inner<const EDGE: usize>(
    pCurDqLayer: &DqLayerState,
    pDec: &SPicture,
    iNeighMb: usize,
    iMbXy: usize,
    flags: u8,
) -> u32 {
    assert!(iNeighMb < iMbXy);
    let uniform_both = (flags & MARG_UNIFORM) != 0;
    let (&is_8x8_neigh, &is_8x8_curr) =
        slice_pair_lt(pCurDqLayer.grid.transform_size8x8_flag.as_slice(), iNeighMb, iMbXy);
    let nz_w = if (flags & MARG_BOTH_ZERO) != 0 {
        0
    } else {
        let (nzc_neigh, nzc_curr) = slice_pair_lt(pCurDqLayer.grid.nzc.as_slice(), iNeighMb, iMbXy);
        let w = marginal_nzc_w::<EDGE>(nzc_curr, nzc_neigh, is_8x8_curr, is_8x8_neigh);
        if w == 0x0101_0101 {
            return 0x0202_0202;
        }
        w
    };

    let (ref_neigh, ref_curr) = slice_pair_lt(pDec.pRefPicture[LIST_0].as_slice(), iNeighMb, iMbXy);
    if uniform_both {
        let diff = if ref_curr[0] != ref_neigh[0] {
            true
        } else {
            let (mn, mc) = slice_pair_lt(pDec.pMv[LIST_0].as_slice(), iNeighMb, iMbXy);
            mv_diff_ge4(mc[0], mn[0])
        };
        return if diff { nz_w + 0x0101_0101 } else { nz_w << 1 };
    }

    let [nz0, nz1, nz2, nz3] = nz_w.to_ne_bytes();
    let same0 = (nz0 & nz1) == 0
        && ref_curr[MARGINAL_B_REF8[EDGE][0]] == ref_neigh[MARGINAL_BN_REF8[EDGE][0]];
    let same1 = (nz2 & nz3) == 0
        && ref_curr[MARGINAL_B_REF8[EDGE][1]] == ref_neigh[MARGINAL_BN_REF8[EDGE][1]];
    if !same0 && !same1 {
        return nz_w + 0x0101_0101;
    }

    let (mv_neigh, mv_curr) = slice_pair_lt(pDec.pMv[LIST_0].as_slice(), iNeighMb, iMbXy);
    let (c0, c1, c2, c3) = if is_8x8_curr {
        (
            MARGINAL_B8_IDX[EDGE][0][0],
            MARGINAL_B8_IDX[EDGE][0][0],
            MARGINAL_B8_IDX[EDGE][1][0],
            MARGINAL_B8_IDX[EDGE][1][0],
        )
    } else {
        (
            MARGINAL_B_IDX[EDGE][0],
            MARGINAL_B_IDX[EDGE][1],
            MARGINAL_B_IDX[EDGE][2],
            MARGINAL_B_IDX[EDGE][3],
        )
    };
    let (n0, n1, n2, n3) = if is_8x8_neigh {
        (
            MARGINAL_BN8_IDX[EDGE][0][0],
            MARGINAL_BN8_IDX[EDGE][0][0],
            MARGINAL_BN8_IDX[EDGE][1][0],
            MARGINAL_BN8_IDX[EDGE][1][0],
        )
    } else {
        (
            MARGINAL_BN_IDX[EDGE][0],
            MARGINAL_BN_IDX[EDGE][1],
            MARGINAL_BN_IDX[EDGE][2],
            MARGINAL_BN_IDX[EDGE][3],
        )
    };
    let (b0, b1) = if same0 {
        (
            if nz0 != 0 { 2 } else { mv_diff_ge4(mv_curr[c0 & 15], mv_neigh[n0 & 15]) as u8 },
            if nz1 != 0 { 2 } else { mv_diff_ge4(mv_curr[c1 & 15], mv_neigh[n1 & 15]) as u8 },
        )
    } else {
        (nz0 + 1, nz1 + 1)
    };
    let (b2, b3) = if same1 {
        (
            if nz2 != 0 { 2 } else { mv_diff_ge4(mv_curr[c2 & 15], mv_neigh[n2 & 15]) as u8 },
            if nz3 != 0 { 2 } else { mv_diff_ge4(mv_curr[c3 & 15], mv_neigh[n3 & 15]) as u8 },
        )
    } else {
        (nz2 + 1, nz3 + 1)
    };
    pack_bs4(b0, b1, b2, b3)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn bs_b_lane(
    nz: u8,
    mode: u8,
    mv0_c: &[[i16; MV_A]; 16],
    mv0_n: &[[i16; MV_A]; 16],
    mv1_c: &[[i16; MV_A]; 16],
    mv1_n: &[[i16; MV_A]; 16],
    c: usize,
    n: usize,
) -> u8 {
    if nz != 0 {
        2
    } else if mode == 0 {
        1
    } else {
        b_mv_bs_mode(mode, mv0_c[c & 15], mv0_n[n & 15], mv1_c[c & 15], mv1_n[n & 15])
    }
}

#[inline(never)]
fn bs_marginal_b_inner<const EDGE: usize>(
    pCurDqLayer: &DqLayerState,
    pDec: &SPicture,
    iNeighMb: usize,
    iMbXy: usize,
    flags: u8,
) -> u32 {
    assert!(iNeighMb < iMbXy);
    let uniform_both = (flags & MARG_UNIFORM) != 0;
    let (&is_8x8_neigh, &is_8x8_curr) =
        slice_pair_lt(pCurDqLayer.grid.transform_size8x8_flag.as_slice(), iNeighMb, iMbXy);

    let (nz0, nz1, nz2, nz3) = if (flags & MARG_BOTH_ZERO) != 0 {
        (0, 0, 0, 0)
    } else {
        let (nzc_neigh, nzc_curr) = slice_pair_lt(pCurDqLayer.grid.nzc.as_slice(), iNeighMb, iMbXy);
        let tup = if !is_8x8_curr && !is_8x8_neigh && EDGE == 1 {
            let c = u32::from_ne_bytes([
                nzc_curr[0] as u8,
                nzc_curr[1] as u8,
                nzc_curr[2] as u8,
                nzc_curr[3] as u8,
            ]);
            let n = u32::from_ne_bytes([
                nzc_neigh[12] as u8,
                nzc_neigh[13] as u8,
                nzc_neigh[14] as u8,
                nzc_neigh[15] as u8,
            ]);
            let [a, b, d, e] = (c | n).to_ne_bytes();
            (a, b, d, e)
        } else {
            marginal_nzc::<EDGE>(nzc_curr, nzc_neigh, is_8x8_curr, is_8x8_neigh)
        };
        if tup.0 != 0 && tup.1 != 0 && tup.2 != 0 && tup.3 != 0 {
            return 0x0202_0202;
        }
        tup
    };

    let (rq0_arr, rp0_arr) = slice_pair_lt(pDec.pRefPicture[LIST_0].as_slice(), iNeighMb, iMbXy);
    let (rq1_arr, rp1_arr) = slice_pair_lt(pDec.pRefPicture[LIST_1].as_slice(), iNeighMb, iMbXy);

    if uniform_both {
        let mode = b_ref_mode(rp0_arr[0], rq0_arr[0], rp1_arr[0], rq1_arr[0]);
        let v = if mode == 0 {
            1u8
        } else {
            let (mv0_n, mv0_c) = slice_pair_lt(pDec.pMv[LIST_0].as_slice(), iNeighMb, iMbXy);
            let (mv1_n, mv1_c) = slice_pair_lt(pDec.pMv[LIST_1].as_slice(), iNeighMb, iMbXy);
            b_mv_bs_mode(mode, mv0_c[0], mv0_n[0], mv1_c[0], mv1_n[0])
        };
        return pack_bs4(
            if nz0 != 0 { 2 } else { v },
            if nz1 != 0 { 2 } else { v },
            if nz2 != 0 { 2 } else { v },
            if nz3 != 0 { 2 } else { v },
        );
    }

    let m0 = if nz0 != 0 && nz1 != 0 {
        0u8
    } else {
        let br = MARGINAL_B_REF8[EDGE][0];
        let bnr = MARGINAL_BN_REF8[EDGE][0];
        b_ref_mode(rp0_arr[br], rq0_arr[bnr], rp1_arr[br], rq1_arr[bnr])
    };
    let m1 = if nz2 != 0 && nz3 != 0 {
        0u8
    } else {
        let br = MARGINAL_B_REF8[EDGE][1];
        let bnr = MARGINAL_BN_REF8[EDGE][1];
        b_ref_mode(rp0_arr[br], rq0_arr[bnr], rp1_arr[br], rq1_arr[bnr])
    };
    if (m0 | m1) == 0 {
        return pack_bs4(
            if nz0 != 0 { 2 } else { 1 },
            if nz1 != 0 { 2 } else { 1 },
            if nz2 != 0 { 2 } else { 1 },
            if nz3 != 0 { 2 } else { 1 },
        );
    }

    let (mv0_n, mv0_c) = slice_pair_lt(pDec.pMv[LIST_0].as_slice(), iNeighMb, iMbXy);
    let (mv1_n, mv1_c) = slice_pair_lt(pDec.pMv[LIST_1].as_slice(), iNeighMb, iMbXy);
    let (c0, c1, c2, c3) = if is_8x8_curr {
        (
            MARGINAL_B8_IDX[EDGE][0][0],
            MARGINAL_B8_IDX[EDGE][0][0],
            MARGINAL_B8_IDX[EDGE][1][0],
            MARGINAL_B8_IDX[EDGE][1][0],
        )
    } else {
        (
            MARGINAL_B_IDX[EDGE][0],
            MARGINAL_B_IDX[EDGE][1],
            MARGINAL_B_IDX[EDGE][2],
            MARGINAL_B_IDX[EDGE][3],
        )
    };
    let (n0, n1, n2, n3) = if is_8x8_neigh {
        (
            MARGINAL_BN8_IDX[EDGE][0][0],
            MARGINAL_BN8_IDX[EDGE][0][0],
            MARGINAL_BN8_IDX[EDGE][1][0],
            MARGINAL_BN8_IDX[EDGE][1][0],
        )
    } else {
        (
            MARGINAL_BN_IDX[EDGE][0],
            MARGINAL_BN_IDX[EDGE][1],
            MARGINAL_BN_IDX[EDGE][2],
            MARGINAL_BN_IDX[EDGE][3],
        )
    };
    let (b0, b1) = if m0 != 0 {
        (
            if nz0 != 0 {
                2
            } else {
                b_mv_bs_mode(m0, mv0_c[c0 & 15], mv0_n[n0 & 15], mv1_c[c0 & 15], mv1_n[n0 & 15])
            },
            if nz1 != 0 {
                2
            } else {
                b_mv_bs_mode(m0, mv0_c[c1 & 15], mv0_n[n1 & 15], mv1_c[c1 & 15], mv1_n[n1 & 15])
            },
        )
    } else {
        (if nz0 != 0 { 2 } else { 1 }, if nz1 != 0 { 2 } else { 1 })
    };
    let (b2, b3) = if m1 != 0 {
        (
            if nz2 != 0 {
                2
            } else {
                b_mv_bs_mode(m1, mv0_c[c2 & 15], mv0_n[n2 & 15], mv1_c[c2 & 15], mv1_n[n2 & 15])
            },
            if nz3 != 0 {
                2
            } else {
                b_mv_bs_mode(m1, mv0_c[c3 & 15], mv0_n[n3 & 15], mv1_c[c3 & 15], mv1_n[n3 & 15])
            },
        )
    } else {
        (if nz2 != 0 { 2 } else { 1 }, if nz3 != 0 { 2 } else { 1 })
    };
    pack_bs4(b0, b1, b2, b3)
}

const BS_FLAG_8X8: u8 = 1 << 0;
const BS_FLAG_RECORDED: u8 = 1 << 1;
const BS_FLAG_16X8: u8 = 1 << 2;
const BS_FLAG_8X16: u8 = 1 << 3;
const BS_FLAG_LUMA_ZERO: u8 = 1 << 4;

#[inline(always)]
fn bs_inside_16x16_u32(n: &[i8; 24], is_8x8: bool, bs: &mut [u32; 8]) -> u32 {
    if is_8x8 {
        let b0 = nzc4_or(n, [0, 1, 4, 5]);
        let b1 = nzc4_or(n, [2, 3, 6, 7]);
        let b2 = nzc4_or(n, [8, 9, 12, 13]);
        let b3 = nzc4_or(n, [10, 11, 14, 15]);
        if (b0 | b1 | b2 | b3) == 0 {
            return 0;
        }
        let v0 = (b0 | b1) << 1;
        let v1 = (b2 | b3) << 1;
        let h0 = (b0 | b2) << 1;
        let h1 = (b1 | b3) << 1;
        let v2 = pack_bs4(v0, v0, v1, v1);
        let h2 = pack_bs4(h0, h0, h1, h1);
        bs[2] = v2;
        bs[6] = h2;
        v2 | h2
    } else {
        let r0 = u32::from_ne_bytes([n[0] as u8, n[1] as u8, n[2] as u8, n[3] as u8]);
        let r1 = u32::from_ne_bytes([n[4] as u8, n[5] as u8, n[6] as u8, n[7] as u8]);
        let r2 = u32::from_ne_bytes([n[8] as u8, n[9] as u8, n[10] as u8, n[11] as u8]);
        let r3 = u32::from_ne_bytes([n[12] as u8, n[13] as u8, n[14] as u8, n[15] as u8]);
        if (r0 | r1 | r2 | r3) == 0 {
            return 0;
        }
        let h1 = ((r0 | r1) & 0x7F7F_7F7F) << 1;
        let h2 = ((r1 | r2) & 0x7F7F_7F7F) << 1;
        let h3 = ((r2 | r3) & 0x7F7F_7F7F) << 1;
        let c0 = pack_bs4(n[0] as u8, n[4] as u8, n[8] as u8, n[12] as u8);
        let c1 = pack_bs4(n[1] as u8, n[5] as u8, n[9] as u8, n[13] as u8);
        let c2 = pack_bs4(n[2] as u8, n[6] as u8, n[10] as u8, n[14] as u8);
        let c3 = pack_bs4(n[3] as u8, n[7] as u8, n[11] as u8, n[15] as u8);
        bs[1] = ((c0 | c1) & 0x7F7F_7F7F) << 1;
        bs[2] = ((c1 | c2) & 0x7F7F_7F7F) << 1;
        bs[3] = ((c2 | c3) & 0x7F7F_7F7F) << 1;
        bs[5] = h1;
        bs[6] = h2;
        bs[7] = h3;
        h1 | h3
    }
}

#[inline(always)]
fn bs_inside_half_split_u32(
    n: &[i8; 24],
    luma_zero: bool,
    slot: usize,
    diff: bool,
    bs: &mut [u32; 8],
) -> u32 {
    if luma_zero {
        let v = if diff { 0x0101_0101 } else { 0 };
        bs[slot] = v;
        return v;
    }
    let mut or = bs_inside_16x16_u32(n, false, bs);
    if diff {
        let upd = nz_bytes_to_01(bs[slot]) + 0x0101_0101;
        bs[slot] = upd;
        or |= upd;
    }
    or
}

#[inline(always)]
fn resolve_ref4(
    pFilter: &SDeblockingFilter,
    pDec: &SPicture,
    list: usize,
    mb_xy: usize,
    use_recorded: bool,
) -> [Option<PicId>; 4] {
    if use_recorded {
        return pDec.pRefPicture[list].as_slice()[mb_xy];
    }
    let idx = &pDec.pRefIndex[list].as_slice()[mb_xy];
    let list_ids = &pFilter.ref_ids[list];
    let mut out = [None; 4];
    for (slot, &i) in [0usize, 2, 8, 10].iter().enumerate() {
        let r = idx[i];
        if r > REF_NOT_IN_LIST {
            out[slot] = list_ids[r as usize];
        }
    }
    out
}

#[inline(never)]
fn bs_inside_normal_p_u32(
    pFilter: &SDeblockingFilter,
    pDec: &SPicture,
    n: &[i8; 24],
    mb_xy: usize,
    flags: u8,
    bs: &mut [u32; 8],
) -> u32 {
    let is_8x8 = (flags & BS_FLAG_8X8) != 0;
    let use_recorded = (flags & BS_FLAG_RECORDED) != 0;
    let mv = &pDec.pMv[LIST_0].as_slice()[mb_xy];
    let r = resolve_ref4(pFilter, pDec, LIST_0, mb_xy, use_recorded);
    if !is_8x8 && (flags & (BS_FLAG_16X8 | BS_FLAG_8X16)) != 0 {
        let is_16x8 = (flags & BS_FLAG_16X8) != 0;
        let (rq, mq, slot) = if is_16x8 { (2, 8, 6) } else { (1, 2, 2) };
        let diff = r[rq] != r[0] || mv_diff_ge4(mv[mq], mv[0]);
        return bs_inside_half_split_u32(n, (flags & BS_FLAG_LUMA_ZERO) != 0, slot, diff, bs);
    }
    let e_diff = |nz: u8, same_ref: bool, a: usize, b: usize| -> u8 {
        if nz != 0 {
            2
        } else if !same_ref {
            1
        } else {
            mv_diff_ge4(mv[a], mv[b]) as u8
        }
    };
    if is_8x8 {
        let b0 = nzc4_or(n, [0, 1, 4, 5]);
        let b1 = nzc4_or(n, [2, 3, 6, 7]);
        let b2 = nzc4_or(n, [8, 9, 12, 13]);
        let b3 = nzc4_or(n, [10, 11, 14, 15]);
        let v0 = e_diff(b0 | b1, r[1] == r[0], 2, 0);
        let v1 = e_diff(b2 | b3, r[3] == r[2], 10, 8);
        let h0 = e_diff(b0 | b2, r[2] == r[0], 8, 0);
        let h1 = e_diff(b1 | b3, r[3] == r[1], 10, 2);
        let v2 = pack_bs4(v0, v0, v1, v1);
        let h2 = pack_bs4(h0, h0, h1, h1);
        bs[2] = v2;
        bs[6] = h2;
        v2 | h2
    } else {
        let e_same = |a: usize, b: usize| -> u8 {
            if ((n[a] | n[b]) as u8) != 0 {
                2
            } else {
                mv_diff_ge4(mv[a], mv[b]) as u8
            }
        };
        let r01 = r[1] == r[0];
        let r23 = r[3] == r[2];
        let r02 = r[2] == r[0];
        let r13 = r[3] == r[1];
        let v1 = pack_bs4(e_same(1, 0), e_same(5, 4), e_same(9, 8), e_same(13, 12));
        let v2 = pack_bs4(
            e_diff((n[2] | n[1]) as u8, r01, 2, 1),
            e_diff((n[6] | n[5]) as u8, r01, 6, 5),
            e_diff((n[10] | n[9]) as u8, r23, 10, 9),
            e_diff((n[14] | n[13]) as u8, r23, 14, 13),
        );
        let v3 = pack_bs4(e_same(3, 2), e_same(7, 6), e_same(11, 10), e_same(15, 14));
        let h1 = pack_bs4(e_same(4, 0), e_same(5, 1), e_same(6, 2), e_same(7, 3));
        let h2 = pack_bs4(
            e_diff((n[8] | n[4]) as u8, r02, 8, 4),
            e_diff((n[9] | n[5]) as u8, r02, 9, 5),
            e_diff((n[10] | n[6]) as u8, r13, 10, 6),
            e_diff((n[11] | n[7]) as u8, r13, 11, 7),
        );
        let h3 = pack_bs4(e_same(12, 8), e_same(13, 9), e_same(14, 10), e_same(15, 11));
        bs[1] = v1;
        bs[2] = v2;
        bs[3] = v3;
        bs[5] = h1;
        bs[6] = h2;
        bs[7] = h3;
        v1 | v2 | v3 | h1 | h2 | h3
    }
}

#[inline(never)]
fn bs_b_edge4(
    n: &[i8; 24],
    mv0: &[[i16; MV_A]; 16],
    mv1: &[[i16; MV_A]; 16],
    m_lo: u8,
    m_hi: u8,
    pairs: [(u8, u8); 4],
) -> u32 {
    let mut out = 0u32;
    let modes = [m_lo, m_lo, m_hi, m_hi];
    for i in 0..4usize {
        let a = (pairs[i].0 & 15) as usize;
        let b = (pairs[i].1 & 15) as usize;
        let nz = (n[a] | n[b]) as u8;
        let v = bs_b_lane(nz, modes[i], mv0, mv0, mv1, mv1, a, b);
        out |= (v as u32) << (i * 8);
    }
    out
}

#[inline(never)]
fn bs_inside_normal_b_u32(
    pFilter: &SDeblockingFilter,
    pDec: &SPicture,
    n: &[i8; 24],
    mb_xy: usize,
    flags: u8,
    bs: &mut [u32; 8],
) -> u32 {
    let is_8x8 = (flags & BS_FLAG_8X8) != 0;
    let use_recorded = (flags & BS_FLAG_RECORDED) != 0;
    let mv0 = &pDec.pMv[LIST_0].as_slice()[mb_xy];
    let mv1 = &pDec.pMv[LIST_1].as_slice()[mb_xy];
    let r0 = resolve_ref4(pFilter, pDec, LIST_0, mb_xy, use_recorded);
    let r1 = resolve_ref4(pFilter, pDec, LIST_1, mb_xy, use_recorded);
    if !is_8x8 && (flags & (BS_FLAG_16X8 | BS_FLAG_8X16)) != 0 {
        let is_16x8 = (flags & BS_FLAG_16X8) != 0;
        let (rq, mq, slot) = if is_16x8 { (2, 8, 6) } else { (1, 2, 2) };
        let mode = b_ref_mode(r0[rq], r0[0], r1[rq], r1[0]);
        let diff = mode == 0 || b_mv_bs_mode(mode, mv0[mq], mv0[0], mv1[mq], mv1[0]) != 0;
        return bs_inside_half_split_u32(n, (flags & BS_FLAG_LUMA_ZERO) != 0, slot, diff, bs);
    }
    let m10 = b_ref_mode(r0[1], r0[0], r1[1], r1[0]);
    let m32 = b_ref_mode(r0[3], r0[2], r1[3], r1[2]);
    let m20 = b_ref_mode(r0[2], r0[0], r1[2], r1[0]);
    let m31 = b_ref_mode(r0[3], r0[1], r1[3], r1[1]);
    if is_8x8 {
        let b0 = nzc4_or(n, [0, 1, 4, 5]);
        let b1 = nzc4_or(n, [2, 3, 6, 7]);
        let b2 = nzc4_or(n, [8, 9, 12, 13]);
        let b3 = nzc4_or(n, [10, 11, 14, 15]);
        let v0 = bs_b_lane(b0 | b1, m10, mv0, mv0, mv1, mv1, 2, 0);
        let v1 = bs_b_lane(b2 | b3, m32, mv0, mv0, mv1, mv1, 10, 8);
        let h0 = bs_b_lane(b0 | b2, m20, mv0, mv0, mv1, mv1, 8, 0);
        let h1 = bs_b_lane(b1 | b3, m31, mv0, mv0, mv1, mv1, 10, 2);
        let v2 = pack_bs4(v0, v0, v1, v1);
        let h2 = pack_bs4(h0, h0, h1, h1);
        bs[2] = v2;
        bs[6] = h2;
        v2 | h2
    } else {
        let ms = |q: usize| if r0[q] == r1[q] { 3u8 } else { 1u8 };
        let (s0, s1, s2, s3) = (ms(0), ms(1), ms(2), ms(3));
        let v1 = bs_b_edge4(n, mv0, mv1, s0, s2, [(1, 0), (5, 4), (9, 8), (13, 12)]);
        let v2 = bs_b_edge4(n, mv0, mv1, m10, m32, [(2, 1), (6, 5), (10, 9), (14, 13)]);
        let v3 = bs_b_edge4(n, mv0, mv1, s1, s3, [(3, 2), (7, 6), (11, 10), (15, 14)]);
        let h1 = bs_b_edge4(n, mv0, mv1, s0, s1, [(4, 0), (5, 1), (6, 2), (7, 3)]);
        let h2 = bs_b_edge4(n, mv0, mv1, m20, m31, [(8, 4), (9, 5), (10, 6), (11, 7)]);
        let h3 = bs_b_edge4(n, mv0, mv1, s2, s3, [(12, 8), (13, 9), (14, 10), (15, 11)]);
        bs[1] = v1;
        bs[2] = v2;
        bs[3] = v3;
        bs[5] = h1;
        bs[6] = h2;
        bs[7] = h3;
        v1 | v2 | v3 | h1 | h2 | h3
    }
}



// Macroblock Availability

#[inline]
pub fn DeblockingAvailableNoInterlayer(pCurDqLayer: &DqLayerState, iFilterIdc: i32) -> i32 {
    let iMbY = pCurDqLayer.iMbY;
    let iMbX = pCurDqLayer.iMbX;
    let iMbXy = pCurDqLayer.iMbXyIndex;
    let bLeftFlag: bool;
    let bTopFlag: bool;

    if 2 == iFilterIdc {
        let pSliceIdc = &pCurDqLayer.grid.slice_idc;
        bLeftFlag =
            (iMbX > 0) && (*pSliceIdc.get(iMbXy as usize) == *pSliceIdc.get((iMbXy - 1) as usize));
        bTopFlag = (iMbY > 0)
            && (*pSliceIdc.get(iMbXy as usize)
                == *pSliceIdc.get((iMbXy - pCurDqLayer.iMbWidth) as usize));
    } else {
        bLeftFlag = iMbX > 0;
        bTopFlag = iMbY > 0;
    }
    ((bLeftFlag as i32) << LEFT_FLAG_BIT) | ((bTopFlag as i32) << TOP_FLAG_BIT)
}

// Edge Filtering Dispatch Subroutines



#[inline]
pub fn FilteringEdgeLumaIntraH(
    pFilter: &mut SDeblockingFilter,
    pPix: &mut PlaneCursorMut<'_>,
    iStride: i32,
) {
    let mut iIndexA = 0i32;
    let mut iAlpha = 0i32;
    let mut iBeta = 0i32;

    GET_ALPHA_BETA_FROM_QP(
        pFilter.iLumaQP as i32,
        pFilter.iSliceAlphaC0Offset as i32,
        pFilter.iSliceBetaOffset as i32,
        &mut iIndexA,
        &mut iAlpha,
        &mut iBeta,
    );

    if iAlpha > 0 && iBeta > 0 {
        deblock_luma_eq4_h_fast(pPix, iStride as isize, iAlpha, iBeta);
    }
}

#[inline]
pub fn FilteringEdgeLumaIntraV(
    pFilter: &mut SDeblockingFilter,
    pPix: &mut PlaneCursorMut<'_>,
    iStride: i32,
) {
    let mut iIndexA = 0i32;
    let mut iAlpha = 0i32;
    let mut iBeta = 0i32;

    GET_ALPHA_BETA_FROM_QP(
        pFilter.iLumaQP as i32,
        pFilter.iSliceAlphaC0Offset as i32,
        pFilter.iSliceBetaOffset as i32,
        &mut iIndexA,
        &mut iAlpha,
        &mut iBeta,
    );

    if iAlpha > 0 && iBeta > 0 {
        deblock_luma_eq4_v_fast(pPix, iStride as isize, iAlpha, iBeta);
    }
}



#[cold]
#[inline(never)]
fn filtering_edge_chroma_split_lt4<'a>(
    qp: [i8; 2],
    alpha_off: i32,
    beta_off: i32,
    pPixCb: &mut PlaneCursorMut<'a>,
    pPixCr: &mut PlaneCursorMut<'a>,
    iStride: i32,
    bs_w: u32,
    horiz: bool,
) {
    let pBS = bs_w.to_ne_bytes();
    let mut tc = [0i8; 4];
    let (sx, sy) = if horiz {
        (iStride as isize, 1)
    } else {
        (1, iStride as isize)
    };
    for i in 0..2 {
        let (mut iIndexA, mut iAlpha, mut iBeta) = (0, 0, 0);
        GET_ALPHA_BETA_FROM_QP(qp[i] as i32, alpha_off, beta_off, &mut iIndexA, &mut iAlpha, &mut iBeta);
        if iAlpha > 0 && iBeta > 0 {
            let pPixCbCr = if i == 0 { &mut *pPixCb } else { &mut *pPixCr };
            TC0_TBL_LOOKUP(&mut tc, iIndexA, &pBS, 1);
            deblock_chroma_lt42(pPixCbCr, sx, sy, iAlpha, iBeta, &tc);
        }
    }
}

#[cold]
#[inline(never)]
fn filtering_edge_chroma_split_eq4<'a>(
    qp: [i8; 2],
    alpha_off: i32,
    beta_off: i32,
    pPixCb: &mut PlaneCursorMut<'a>,
    pPixCr: &mut PlaneCursorMut<'a>,
    iStride: i32,
    horiz: bool,
) {
    let (sx, sy) = if horiz {
        (iStride as isize, 1)
    } else {
        (1, iStride as isize)
    };
    for i in 0..2 {
        let (mut iIndexA, mut iAlpha, mut iBeta) = (0, 0, 0);
        GET_ALPHA_BETA_FROM_QP(qp[i] as i32, alpha_off, beta_off, &mut iIndexA, &mut iAlpha, &mut iBeta);
        if iAlpha > 0 && iBeta > 0 {
            let pPixCbCr = if i == 0 { &mut *pPixCb } else { &mut *pPixCr };
            deblock_chroma_eq42(pPixCbCr, sx, sy, iAlpha, iBeta);
        }
    }
}

#[inline]
pub fn FilteringEdgeChromaIntraH<'a>(
    pFilter: &mut SDeblockingFilter,
    pPixCb: &mut PlaneCursorMut<'a>,
    pPixCr: &mut PlaneCursorMut<'a>,
    iStride: i32,
) {
    let alpha_off = pFilter.iSliceAlphaC0Offset as i32;
    let beta_off = pFilter.iSliceBetaOffset as i32;
    if pFilter.iChromaQP[0] == pFilter.iChromaQP[1] {
        let (mut iIndexA, mut iAlpha, mut iBeta) = (0, 0, 0);
        GET_ALPHA_BETA_FROM_QP(pFilter.iChromaQP[0] as i32, alpha_off, beta_off, &mut iIndexA, &mut iAlpha, &mut iBeta);
        if iAlpha > 0 && iBeta > 0 {
            deblock_chroma_eq4_h_fast(pPixCb, pPixCr, iStride as isize, iAlpha, iBeta);
        }
    } else {
        filtering_edge_chroma_split_eq4(pFilter.iChromaQP, alpha_off, beta_off, pPixCb, pPixCr, iStride, true);
    }
}

#[inline]
pub fn FilteringEdgeChromaIntraV<'a>(
    pFilter: &mut SDeblockingFilter,
    pPixCb: &mut PlaneCursorMut<'a>,
    pPixCr: &mut PlaneCursorMut<'a>,
    iStride: i32,
) {
    let alpha_off = pFilter.iSliceAlphaC0Offset as i32;
    let beta_off = pFilter.iSliceBetaOffset as i32;
    if pFilter.iChromaQP[0] == pFilter.iChromaQP[1] {
        let (mut iIndexA, mut iAlpha, mut iBeta) = (0, 0, 0);
        GET_ALPHA_BETA_FROM_QP(pFilter.iChromaQP[0] as i32, alpha_off, beta_off, &mut iIndexA, &mut iAlpha, &mut iBeta);
        if iAlpha > 0 && iBeta > 0 {
            deblock_chroma_eq4_v_fast(pPixCb, pPixCr, iStride as isize, iAlpha, iBeta);
        }
    } else {
        filtering_edge_chroma_split_eq4(pFilter.iChromaQP, alpha_off, beta_off, pPixCb, pPixCr, iStride, false);
    }
}

#[cold]
#[inline(never)]
fn filtering_edge_chroma_split_lt4_h_or<'a>(
    qp: [i8; 2],
    alpha_off: i32,
    beta_off: i32,
    pPixCb: &mut PlaneCursorMut<'a>,
    pPixCr: &mut PlaneCursorMut<'a>,
    iStride: i32,
) {
    let uiBSx4 = [3u8; 4];
    let mut iTc = [0i8; 4];
    for i in 0..2 {
        let (mut iIndexA, mut iAlpha, mut iBeta) = (0, 0, 0);
        GET_ALPHA_BETA_FROM_QP(qp[i] as i32, alpha_off, beta_off, &mut iIndexA, &mut iAlpha, &mut iBeta);
        if (iAlpha | iBeta) != 0 {
            TC0_TBL_LOOKUP(&mut iTc, iIndexA, &uiBSx4, 1);
            let pPixCbCr = if i == 0 { &mut *pPixCb } else { &mut *pPixCr };
            deblock_chroma_lt42(pPixCbCr, iStride as isize, 1, iAlpha, iBeta, &iTc);
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn filtering_edge_inter_margin_eq4<'a>(
    pFilter: &mut SDeblockingFilter,
    luma_qp: i32,
    cqp: [i8; 2],
    curY: &mut PlaneCursorMut<'_>,
    curCb: &mut PlaneCursorMut<'a>,
    curCr: &mut PlaneCursorMut<'a>,
    iLineSize: i32,
    iLineSizeUV: i32,
    horiz: bool,
) {
    pFilter.iLumaQP = luma_qp as i8;
    pFilter.iChromaQP = cqp;
    if horiz {
        FilteringEdgeLumaIntraH(pFilter, curY, iLineSize);
        FilteringEdgeChromaIntraH(pFilter, curCb, curCr, iLineSizeUV);
    } else {
        FilteringEdgeLumaIntraV(pFilter, curY, iLineSize);
        FilteringEdgeChromaIntraV(pFilter, curCb, curCr, iLineSizeUV);
    }
}

// Inter Macroblock Deblocking Sequence

const _: () = assert!(MAX_DPB_COUNT <= 127 && REF_NOT_IN_LIST == -1);

#[inline(always)]
fn resolve_ref_one(ref_list: &[Option<PicId>; MAX_DPB_COUNT], idx: i8) -> Option<PicId> {
    if (idx as u8) < (MAX_DPB_COUNT as u8) {
        ref_list[idx as usize]
    } else {
        None
    }
}

#[inline(never)]
fn alpha_beta_from_qp_ool(iQp: i32, iAlphaOffset: i32, iBetaOffset: i32) -> (i32, i32, i32) {
    let idx_a = iQp + iAlphaOffset;
    (idx_a, alpha_table(idx_a) as i32, beta_table(iQp + iBetaOffset) as i32)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn deblocking_inter_chunk_u32(
    pCurDqLayer: &DqLayerState,
    pDec: &mut SPicture,
    pFilter: &mut SDeblockingFilter,
    active_bs: &[[u32; 8]],
    active_off: &[u8],
    base_mb_xy: usize,
    base_fx: i32,
) {
    let Some(&last_off) = active_off.last() else {
        return;
    };
    let last_off = last_off as usize;
    let end_mb = base_mb_xy + last_off + 1;
    let mb_w = pCurDqLayer.iMbWidth as usize;
    let iMbY = pCurDqLayer.iMbY;
    let alpha_off = pFilter.iSliceAlphaC0Offset as i32;
    let beta_off = pFilter.iSliceBetaOffset as i32;

    let luma_qps = &pCurDqLayer.grid.luma_qp.as_slice()[..end_mb];
    let chroma_qps = &pCurDqLayer.grid.chroma_qp.as_slice()[..end_mb];
    let iLineSize = pDec.linesize(0);
    let iLineSizeUV = pDec.linesize(1);

    let [planeY, planeCb, planeCr] = pDec.planes_mut();
    let mut curY = planeY.cursor_mut((base_fx << 4) as isize, (iMbY << 4) as isize);
    let mut curCb = planeCb.cursor_mut((base_fx << 3) as isize, (iMbY << 3) as isize);
    let mut curCr = planeCr.cursor_mut((base_fx << 3) as isize, (iMbY << 3) as isize);

    let mut prev_off = 0usize;
    let mut cached_luma_qp = i32::MIN;
    let (mut cur_alpha, mut cur_beta) = (0i32, 0i32);
    let mut cur_luma_tbl = tc0_table(0);
    let mut luma_inner_active = false;
    let mut cached_cqp = i32::MIN;
    let (mut cur_c_alpha, mut cur_c_beta) = (0i32, 0i32);
    let mut cur_chroma_tbl = cur_luma_tbl;
    let mut last_luma_qp = 0i8;
    let mut last_cqp = [0i8; 2];

    for (bs, &off_u8) in active_bs.iter().zip(active_off.iter()) {
        let off = (off_u8 as usize).min(last_off);
        if off != prev_off {
            let step = (off - prev_off) as isize;
            curY = crate::safe::plane::RefSamples::advance(curY, step << 4, 0);
            curCb = crate::safe::plane::RefSamples::advance(curCb, step << 3, 0);
            curCr = crate::safe::plane::RefSamples::advance(curCr, step << 3, 0);
            prev_off = off;
        }
        let mb_xy = base_mb_xy + off;
        let [bs_v0, bs_v1, bs_v2, bs_v3, bs_h0, bs_h1, bs_h2, bs_h3] = *bs;
        let bs_inner_v = bs_v1 | bs_v2 | bs_v3;
        let bs_inner_h = bs_h1 | bs_h2 | bs_h3;

        let iCurLumaQp = luma_qps[mb_xy] as i32;
        let pCurChromaQp = chroma_qps[mb_xy];
        last_luma_qp = iCurLumaQp as i8;
        last_cqp = pCurChromaQp;

        if iCurLumaQp != cached_luma_qp {
            cached_luma_qp = iCurLumaQp;
            let mut cur_index_a = 0i32;
            GET_ALPHA_BETA_FROM_QP(
                iCurLumaQp,
                alpha_off,
                beta_off,
                &mut cur_index_a,
                &mut cur_alpha,
                &mut cur_beta,
            );
            luma_inner_active = cur_alpha > 0 && cur_beta > 0;
            cur_luma_tbl = tc0_table(cur_index_a);
        }

        let same_cur_cqp = pCurChromaQp[0] == pCurChromaQp[1];
        if same_cur_cqp && (bs_v0 | bs_h0 | bs_v2 | bs_h2) != 0 {
            let cq0 = pCurChromaQp[0] as i32;
            if cq0 != cached_cqp {
                cached_cqp = cq0;
                if cq0 == iCurLumaQp {
                    cur_c_alpha = cur_alpha;
                    cur_c_beta = cur_beta;
                    cur_chroma_tbl = cur_luma_tbl;
                } else {
                    let mut cur_c_index_a = 0i32;
                    GET_ALPHA_BETA_FROM_QP(
                        cq0,
                        alpha_off,
                        beta_off,
                        &mut cur_c_index_a,
                        &mut cur_c_alpha,
                        &mut cur_c_beta,
                    );
                    cur_chroma_tbl = tc0_table(cur_c_index_a);
                }
            }
        }

        // Vertical margin
        if bs_v0 != 0 {
            let left_xy = mb_xy - 1;
            let left_luma_qp = (iCurLumaQp + luma_qps[left_xy] as i32 + 1) >> 1;
            let left_cq = chroma_qps[left_xy];
            let cqp = [
                ((pCurChromaQp[0] as i32 + left_cq[0] as i32 + 1) >> 1) as i8,
                ((pCurChromaQp[1] as i32 + left_cq[1] as i32 + 1) >> 1) as i8,
            ];
            if bs_v0.to_ne_bytes()[0] == 0x04 {
                filtering_edge_inter_margin_eq4(
                    pFilter,
                    left_luma_qp,
                    cqp,
                    &mut curY,
                    &mut curCb,
                    &mut curCr,
                    iLineSize,
                    iLineSizeUV,
                    false,
                );
            } else {
                let (tbl, a, b) = if left_luma_qp == iCurLumaQp {
                    (cur_luma_tbl, cur_alpha, cur_beta)
                } else {
                    let (ia, al, be) = alpha_beta_from_qp_ool(left_luma_qp, alpha_off, beta_off);
                    (tc0_table(ia), al, be)
                };
                if a > 0 && b > 0 {
                    let tc_w = tc0_pack_tbl(tbl, bs_v0, 0);
                    deblock_luma_lt4_v_packed(&mut curY, iLineSize as isize, a, b, tc_w);
                }
                if cqp[0] == cqp[1] {
                    let (tbl, a, b) = if same_cur_cqp && cqp[0] == pCurChromaQp[0] {
                        (cur_chroma_tbl, cur_c_alpha, cur_c_beta)
                    } else {
                        let (ia, al, be) = alpha_beta_from_qp_ool(cqp[0] as i32, alpha_off, beta_off);
                        (tc0_table(ia), al, be)
                    };
                    if a > 0 && b > 0 {
                        let tc_w = tc0_pack_tbl(tbl, bs_v0, 1);
                        deblock_chroma_lt4_v_packed(&mut curCb, &mut curCr, iLineSizeUV as isize, a, b, tc_w);
                    }
                } else {
                    filtering_edge_chroma_split_lt4(cqp, alpha_off, beta_off, &mut curCb, &mut curCr, iLineSizeUV, bs_v0, false);
                }
            }
        }

        let h0_eq4 = bs_h0.to_ne_bytes()[0] == 0x04;

        if bs_inner_v != 0 && luma_inner_active && bs_v1 != 0 {
            let tc_w = tc0_pack_tbl(cur_luma_tbl, bs_v1, 0);
            curY.with_offset(4, 0, |c| deblock_luma_lt4_v_packed(c, iLineSize as isize, cur_alpha, cur_beta, tc_w));
        }

        // Interleave independent chroma edges (preserving cv0 -> cv2 -> ch0 -> ch2) between
        // consecutive vertical luma edges to hide cross-edge partial STLF stalls.
        if bs_v2 != 0 {
            curCb.with_offset(4, 0, |cb| {
                curCr.with_offset(4, 0, |cr| {
                    if same_cur_cqp {
                        if cur_c_alpha > 0 && cur_c_beta > 0 {
                            let tc_w = tc0_pack_tbl(cur_chroma_tbl, bs_v2, 1);
                            deblock_chroma_lt4_v_packed(cb, cr, iLineSizeUV as isize, cur_c_alpha, cur_c_beta, tc_w);
                        }
                    } else {
                        filtering_edge_chroma_split_lt4(
                            pCurChromaQp,
                            alpha_off,
                            beta_off,
                            cb,
                            cr,
                            iLineSizeUV,
                            bs_v2,
                            false,
                        );
                    }
                });
            });
            if luma_inner_active {
                let tc_w = tc0_pack_tbl(cur_luma_tbl, bs_v2, 0);
                curY.with_offset(8, 0, |c| deblock_luma_lt4_v_packed(c, iLineSize as isize, cur_alpha, cur_beta, tc_w));
            }
        }

        if bs_h0 != 0 && !h0_eq4 {
            let top_xy = mb_xy - mb_w;
            let top_cq = chroma_qps[top_xy];
            let cqp = [
                ((pCurChromaQp[0] as i32 + top_cq[0] as i32 + 1) >> 1) as i8,
                ((pCurChromaQp[1] as i32 + top_cq[1] as i32 + 1) >> 1) as i8,
            ];
            if cqp[0] == cqp[1] {
                let (tbl, a, b) = if same_cur_cqp && cqp[0] == pCurChromaQp[0] {
                    (cur_chroma_tbl, cur_c_alpha, cur_c_beta)
                } else {
                    let (ia, al, be) = alpha_beta_from_qp_ool(cqp[0] as i32, alpha_off, beta_off);
                    (tc0_table(ia), al, be)
                };
                if a > 0 && b > 0 {
                    let tc_w = tc0_pack_tbl(tbl, bs_h0, 1);
                    deblock_chroma_lt4_h_packed(&mut curCb, &mut curCr, iLineSizeUV as isize, a, b, tc_w);
                }
            } else {
                filtering_edge_chroma_split_lt4(cqp, alpha_off, beta_off, &mut curCb, &mut curCr, iLineSizeUV, bs_h0, true);
            }
        }

        if bs_inner_v != 0 && luma_inner_active && bs_v3 != 0 {
            let tc_w = tc0_pack_tbl(cur_luma_tbl, bs_v3, 0);
            curY.with_offset(12, 0, |c| deblock_luma_lt4_v_packed(c, iLineSize as isize, cur_alpha, cur_beta, tc_w));
        }

        if bs_h2 != 0 && !h0_eq4 {
            curCb.with_offset(0, 4, |cb| {
                curCr.with_offset(0, 4, |cr| {
                    if same_cur_cqp {
                        if cur_c_alpha > 0 && cur_c_beta > 0 {
                            let tc_w = tc0_pack_tbl(cur_chroma_tbl, bs_h2, 1);
                            deblock_chroma_lt4_h_packed(cb, cr, iLineSizeUV as isize, cur_c_alpha, cur_c_beta, tc_w);
                        }
                    } else {
                        filtering_edge_chroma_split_lt4(
                            pCurChromaQp,
                            alpha_off,
                            beta_off,
                            cb,
                            cr,
                            iLineSizeUV,
                            bs_h2,
                            true,
                        );
                    }
                });
            });
        }

        // Horizontal luma margin (and deferred horizontal chroma when top neighbor is intra).
        if bs_h0 != 0 {
            let top_xy = mb_xy - mb_w;
            let top_luma_qp = (iCurLumaQp + luma_qps[top_xy] as i32 + 1) >> 1;
            if h0_eq4 {
                let top_cq = chroma_qps[top_xy];
                let cqp = [
                    ((pCurChromaQp[0] as i32 + top_cq[0] as i32 + 1) >> 1) as i8,
                    ((pCurChromaQp[1] as i32 + top_cq[1] as i32 + 1) >> 1) as i8,
                ];
                filtering_edge_inter_margin_eq4(
                    pFilter,
                    top_luma_qp,
                    cqp,
                    &mut curY,
                    &mut curCb,
                    &mut curCr,
                    iLineSize,
                    iLineSizeUV,
                    true,
                );
                if bs_h2 != 0 {
                    curCb.with_offset(0, 4, |cb| {
                        curCr.with_offset(0, 4, |cr| {
                            filtering_edge_chroma_split_lt4(
                                pCurChromaQp,
                                alpha_off,
                                beta_off,
                                cb,
                                cr,
                                iLineSizeUV,
                                bs_h2,
                                true,
                            );
                        });
                    });
                }
            } else {
                let (tbl, a, b) = if top_luma_qp == iCurLumaQp {
                    (cur_luma_tbl, cur_alpha, cur_beta)
                } else {
                    let (ia, al, be) = alpha_beta_from_qp_ool(top_luma_qp, alpha_off, beta_off);
                    (tc0_table(ia), al, be)
                };
                if a > 0 && b > 0 {
                    let tc_w = tc0_pack_tbl(tbl, bs_h0, 0);
                    deblock_luma_lt4_h_packed(&mut curY, iLineSize as isize, a, b, tc_w);
                }
            }
        }

        if bs_inner_h != 0 && luma_inner_active {
            if bs_h1 != 0 {
                let tc_w = tc0_pack_tbl(cur_luma_tbl, bs_h1, 0);
                curY.with_offset(0, 4, |c| deblock_luma_lt4_h_packed(c, iLineSize as isize, cur_alpha, cur_beta, tc_w));
            }
            if bs_h2 != 0 {
                let tc_w = tc0_pack_tbl(cur_luma_tbl, bs_h2, 0);
                curY.with_offset(0, 8, |c| deblock_luma_lt4_h_packed(c, iLineSize as isize, cur_alpha, cur_beta, tc_w));
            }
            if bs_h3 != 0 {
                let tc_w = tc0_pack_tbl(cur_luma_tbl, bs_h3, 0);
                curY.with_offset(0, 12, |c| deblock_luma_lt4_h_packed(c, iLineSize as isize, cur_alpha, cur_beta, tc_w));
            }
        }
    }

    pFilter.iLumaQP = last_luma_qp;
    pFilter.iChromaQP = last_cqp;
}

// Intra Macroblock Deblocking Pipelines

#[inline(never)]
pub fn FilteringEdgeLumaHV(
    pCurDqLayer: &DqLayerState,
    pDec: &mut SPicture,
    pFilter: &mut SDeblockingFilter,
    iBoundryFlag: i32,
) {
    let iMbXyIndex = pCurDqLayer.iMbXyIndex;
    let iMbX = pCurDqLayer.iMbX;
    let iMbY = pCurDqLayer.iMbY;
    let iMbWidth = pCurDqLayer.iMbWidth;
    let iLineSize = pDec.linesize(0);

    // The macroblock's origin as a coordinate, and the plane it walks.
    let planeY = pDec.plane_mut(0);
    let (xY, yY) = ((iMbX << 4) as isize, (iMbY << 4) as isize);
    let mut curY = planeY.cursor_mut(xY, yY);
    let mb_xy = iMbXyIndex as usize;
    let luma_qps = &pCurDqLayer.grid.luma_qp.as_slice()[..=mb_xy];
    let iCurQp = luma_qps[mb_xy] as i32;

    // Luma V
    if (iBoundryFlag & LEFT_FLAG_MASK) != 0 {
        pFilter.iLumaQP = ((iCurQp + luma_qps[mb_xy - 1] as i32 + 1) >> 1) as i8;
        FilteringEdgeLumaIntraV(pFilter, &mut curY, iLineSize);
    }

    pFilter.iLumaQP = iCurQp as i8;
    let mut iIndexA = 0i32;
    let mut iAlpha = 0i32;
    let mut iBeta = 0i32;

    GET_ALPHA_BETA_FROM_QP(
        pFilter.iLumaQP as i32,
        pFilter.iSliceAlphaC0Offset as i32,
        pFilter.iSliceBetaOffset as i32,
        &mut iIndexA,
        &mut iAlpha,
        &mut iBeta,
    );

    let is_8x8 = pCurDqLayer.grid.transform_size8x8_flag.as_slice()[mb_xy];

    let mut tc_w = 0u32;

    if iAlpha > 0 && iBeta > 0 {
        tc_w = (tc0_table(iIndexA)[3] as u8 as u32).wrapping_mul(0x0101_0101);

        if !is_8x8 {
            deblock_luma_lt4_v_packed(
                &mut curY.reborrow(4, 0),
                iLineSize as isize,
                iAlpha,
                iBeta,
                tc_w,
            );
        }

        deblock_luma_lt4_v_packed(
            &mut curY.reborrow(8, 0),
            iLineSize as isize,
            iAlpha,
            iBeta,
            tc_w,
        );

        if !is_8x8 {
            deblock_luma_lt4_v_packed(
                &mut curY.reborrow(12, 0),
                iLineSize as isize,
                iAlpha,
                iBeta,
                tc_w,
            );
        }
    }

    // Luma H
    if (iBoundryFlag & TOP_FLAG_MASK) != 0 {
        pFilter.iLumaQP = ((iCurQp + luma_qps[(iMbXyIndex - iMbWidth) as usize] as i32 + 1) >> 1) as i8;
        FilteringEdgeLumaIntraH(pFilter, &mut curY, iLineSize);
    }

    pFilter.iLumaQP = iCurQp as i8;
    if iAlpha > 0 && iBeta > 0 {
        if !is_8x8 {
            deblock_luma_lt4_h_packed(
                &mut curY.reborrow(0, 4),
                iLineSize as isize,
                iAlpha,
                iBeta,
                tc_w,
            );
        }

        deblock_luma_lt4_h_packed(
            &mut curY.reborrow(0, 8),
            iLineSize as isize,
            iAlpha,
            iBeta,
            tc_w,
        );

        if !is_8x8 {
            deblock_luma_lt4_h_packed(
                &mut curY.reborrow(0, 12),
                iLineSize as isize,
                iAlpha,
                iBeta,
                tc_w,
            );
        }
    }
}

#[inline(never)]
pub fn FilteringEdgeChromaHV(
    pCurDqLayer: &DqLayerState,
    pDec: &mut SPicture,
    pFilter: &mut SDeblockingFilter,
    iBoundryFlag: i32,
) {
    let iMbXyIndex = pCurDqLayer.iMbXyIndex;
    let iMbX = pCurDqLayer.iMbX;
    let iMbY = pCurDqLayer.iMbY;
    let iMbWidth = pCurDqLayer.iMbWidth;
    let iLineSize = pDec.linesize(1);

    let [_, planeCb, planeCr] = pDec.planes_mut();
    let (xC, yC) = ((iMbX << 3) as isize, (iMbY << 3) as isize);
    let mut curCb = planeCb.cursor_mut(xC, yC);
    let mut curCr = planeCr.cursor_mut(xC, yC);
    let mb_xy = iMbXyIndex as usize;
    let chroma_qps = &pCurDqLayer.grid.chroma_qp.as_slice()[..=mb_xy];
    let pCurQp = chroma_qps[mb_xy];

    // Chroma V
    if (iBoundryFlag & LEFT_FLAG_MASK) != 0 {
        let left_cq = chroma_qps[mb_xy - 1];
        for i in 0..2 {
            pFilter.iChromaQP[i] = ((pCurQp[i] as i32 + left_cq[i] as i32 + 1) >> 1) as i8;
        }
        FilteringEdgeChromaIntraV(pFilter, &mut curCb, &mut curCr, iLineSize);
    }

    pFilter.iChromaQP = pCurQp;

    let mut iIndexA = 0i32;
    let mut iAlpha = 0i32;
    let mut iBeta = 0i32;
    let same_qp = pCurQp[0] == pCurQp[1];
    let alpha_off = pFilter.iSliceAlphaC0Offset as i32;
    let beta_off = pFilter.iSliceBetaOffset as i32;

    let mut tc_w = 0u32;

    if same_qp {
        GET_ALPHA_BETA_FROM_QP(
            pCurQp[0] as i32,
            alpha_off,
            beta_off,
            &mut iIndexA,
            &mut iAlpha,
            &mut iBeta,
        );
        if iAlpha > 0 && iBeta > 0 {
            tc_w = ((tc0_table(iIndexA)[3] + 1) as u8 as u32).wrapping_mul(0x0101_0101);
            deblock_chroma_lt4_v_packed(
                &mut curCb.reborrow(4, 0),
                &mut curCr.reborrow(4, 0),
                iLineSize as isize,
                iAlpha,
                iBeta,
                tc_w,
            );
        }
    } else {
        filtering_edge_chroma_split_lt4(
            pCurQp,
            alpha_off,
            beta_off,
            &mut curCb.reborrow(4, 0),
            &mut curCr.reborrow(4, 0),
            iLineSize,
            0x0303_0303,
            false,
        );
    }

    // Chroma H
    if (iBoundryFlag & TOP_FLAG_MASK) != 0 {
        let top_cq = chroma_qps[(iMbXyIndex - iMbWidth) as usize];
        for i in 0..2 {
            pFilter.iChromaQP[i] = ((pCurQp[i] as i32 + top_cq[i] as i32 + 1) >> 1) as i8;
        }
        FilteringEdgeChromaIntraH(pFilter, &mut curCb, &mut curCr, iLineSize);
    }

    pFilter.iChromaQP = pCurQp;

    if same_qp {
        if iAlpha > 0 && iBeta > 0 {
            deblock_chroma_lt4_h_packed(
                &mut curCb.reborrow(0, 4),
                &mut curCr.reborrow(0, 4),
                iLineSize as isize,
                iAlpha,
                iBeta,
                tc_w,
            );
        }
    } else {
        filtering_edge_chroma_split_lt4_h_or(
            pCurQp,
            alpha_off,
            beta_off,
            &mut curCb.reborrow(0, 4),
            &mut curCr.reborrow(0, 4),
            iLineSize,
        );
    }
}

#[inline]
fn DeblockingIntraMb(
    pCurDqLayer: &DqLayerState,
    pDec: &mut SPicture,
    pFilter: &mut SDeblockingFilter,
    iBoundryFlag: i32,
) {
    FilteringEdgeLumaHV(pCurDqLayer, pDec, pFilter, iBoundryFlag);
    FilteringEdgeChromaHV(pCurDqLayer, pDec, pFilter, iBoundryFlag);
}

// Macroblock-Level Top-Level Deblocking Dispatcher

/// `MbUsesList1` — `deblocking.cpp`. True when any 8x8 block of `iMbXy` predicts from
/// list 1, read from the per-slice record so the answer is that macroblock's own slice's. A
/// macroblock of an I or P slice always answers false.
#[inline]
fn MbUsesList1(pDec: &SPicture, iMbXy: i32) -> bool {
    pDec.pRefPicture[LIST_1].as_slice()[iMbXy as usize]
        .iter()
        .any(|r| r.is_some())
}

#[inline(never)]
pub(crate) fn wels_deblocking_mb_inner(
    pCurDqLayer: &DqLayerState,
    pDec: &mut SPicture,
    pFilter: &mut SDeblockingFilter,
    iBoundryFlag: i32,
    same_slice_p_base: i32,
    use_recorded_refs: bool,
) {
    let iMbXyIndex = pCurDqLayer.iMbXyIndex;
    let mb_xy = iMbXyIndex as usize;
    let mb_types = &pDec.pMbType.as_slice()[..=mb_xy];
    let iCurMbType = mb_types[mb_xy];

    let pSliceHeader = &pCurDqLayer
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader;
    let bBSlice = pSliceHeader.eSliceType == EWelsSliceType::B_SLICE;

    match iCurMbType {
        MB_TYPE_INTRA4x4 | MB_TYPE_INTRA8x8 | MB_TYPE_INTRA16x16 | MB_TYPE_INTRA_PCM => {
            DeblockingIntraMb(pCurDqLayer, pDec, pFilter, iBoundryFlag);
        }
        _ => {
            let uniform_curr = IS_INTER_16x16(iCurMbType) || (!bBSlice && IS_SKIP(iCurMbType));

            let bs_v0 = if (iBoundryFlag & LEFT_FLAG_MASK) != 0 {
                let iMbNb = iMbXyIndex - 1;
                let uiMbType = mb_types[iMbNb as usize];
                if IS_INTRA(uiMbType) {
                    0x0404_0404u32
                } else {
                    let same_p = iMbNb >= same_slice_p_base;
                    if !same_p && (bBSlice || MbUsesList1(pDec, iMbNb)) {
                        let uniform_both = IS_INTER_16x16(iCurMbType) && IS_INTER_16x16(uiMbType);
                        bs_marginal_b_inner::<0>(pCurDqLayer, pDec, iMbNb as usize, mb_xy, uniform_both as u8)
                    } else {
                        let uniform_nb = IS_INTER_16x16(uiMbType) || (same_p && IS_SKIP(uiMbType));
                        bs_marginal_p_inner::<0>(pCurDqLayer, pDec, iMbNb as usize, mb_xy, (uniform_curr && uniform_nb) as u8)
                    }
                }
            } else {
                0
            };

            let bs_h0 = if (iBoundryFlag & TOP_FLAG_MASK) != 0 {
                let iMbNb = iMbXyIndex - pCurDqLayer.iMbWidth;
                let uiMbType = mb_types[iMbNb as usize];
                if IS_INTRA(uiMbType) {
                    0x0404_0404u32
                } else {
                    let same_p = iMbNb >= same_slice_p_base;
                    if !same_p && (bBSlice || MbUsesList1(pDec, iMbNb)) {
                        let uniform_both = IS_INTER_16x16(iCurMbType) && IS_INTER_16x16(uiMbType);
                        bs_marginal_b_inner::<1>(pCurDqLayer, pDec, iMbNb as usize, mb_xy, uniform_both as u8)
                    } else {
                        let uniform_nb = IS_INTER_16x16(uiMbType) || (same_p && IS_SKIP(uiMbType));
                        bs_marginal_p_inner::<1>(pCurDqLayer, pDec, iMbNb as usize, mb_xy, (uniform_curr && uniform_nb) as u8)
                    }
                }
            } else {
                0
            };

            let mut bs = [bs_v0, 0, 0, 0, bs_h0, 0, 0, 0];
            let inner_or = if IS_SKIP(iCurMbType) && !bBSlice {
                0
            } else {
                let is_8x8 = pCurDqLayer.grid.transform_size8x8_flag.as_slice()[mb_xy];
                let nzc = &pCurDqLayer.grid.nzc.as_slice()[mb_xy];
                if IS_INTER_16x16(iCurMbType) {
                    bs_inside_16x16_u32(nzc, is_8x8, &mut bs)
                } else {
                    let flags = (is_8x8 as u8) | ((use_recorded_refs as u8) << 1);
                    if bBSlice {
                        bs_inside_normal_b_u32(pFilter, pDec, nzc, mb_xy, flags, &mut bs)
                    } else {
                        bs_inside_normal_p_u32(pFilter, pDec, nzc, mb_xy, flags, &mut bs)
                    }
                }
            };

            if (bs_v0 | bs_h0 | inner_or) != 0 {
                deblocking_inter_chunk_u32(
                    pCurDqLayer,
                    pDec,
                    pFilter,
                    std::slice::from_ref(&bs),
                    &[0],
                    mb_xy,
                    pCurDqLayer.iMbX,
                );
            }
        }
    }
}

pub fn WelsDeblockingMb(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    pFilter: &mut SDeblockingFilter,
    iBoundryFlag: i32,
) {
    wels_deblocking_mb_inner(pCurDqLayer, pDec, pFilter, iBoundryFlag, i32::MAX, false);
}

#[inline(always)]
fn bs_uniform_zero_nzc<const IS_B: bool>(
    ref0: &[[Option<PicId>; 4]],
    ref1: &[[Option<PicId>; 4]],
    mv0: &[[[i16; MV_A]; 16]],
    mv1: &[[[i16; MV_A]; 16]],
    nb: usize,
    mb_xy: usize,
) -> u32 {
    let rq0 = ref0[nb][0];
    let rp0 = ref0[mb_xy][0];
    if !IS_B {
        if rp0 != rq0 {
            return 0x0101_0101;
        }
        if mv_diff_ge4(mv0[mb_xy][0], mv0[nb][0]) { 0x0101_0101 } else { 0 }
    } else {
        let mode = b_ref_mode(rp0, rq0, ref1[mb_xy][0], ref1[nb][0]);
        if mode == 0 {
            return 0x0101_0101;
        }
        if b_mv_bs_mode(mode, mv0[mb_xy][0], mv0[nb][0], mv1[mb_xy][0], mv1[nb][0]) != 0 {
            0x0101_0101
        } else {
            0
        }
    }
}

#[inline(always)]
fn is_exact_intra_type(mb_type: u32) -> bool {
    matches!(
        mb_type,
        MB_TYPE_INTRA4x4 | MB_TYPE_INTRA8x8 | MB_TYPE_INTRA16x16 | MB_TYPE_INTRA_PCM
    )
}

#[inline(never)]
fn deblock_intra_mb_in_inter(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    pFilter: &mut SDeblockingFilter,
    mb: i32,
    fx: i32,
) {
    pCurDqLayer.iMbXyIndex = mb;
    pCurDqLayer.iMbX = fx;
    DeblockingIntraMb(
        pCurDqLayer,
        pDec,
        pFilter,
        TOP_FLAG_MASK | (((fx > 0) as i32) << LEFT_FLAG_BIT),
    );
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn deblock_inter_row_filter0<const IS_B: bool>(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    pFilter: &mut SDeblockingFilter,
    row_start: i32,
    row_end: i32,
    rx0: i32,
    fy: i32,
) {
    debug_assert!(fy > 0);
    pCurDqLayer.iMbY = fy;
    let mb_w = pCurDqLayer.iMbWidth as usize;
    let (mut prev_type, mut prev_luma_zero) = if rx0 > 0 {
        let p = (row_start - 1) as usize;
        (
            pDec.pMbType.as_slice()[p],
            (pCurDqLayer.grid.cbp.as_slice()[p] & 0x0f) == 0,
        )
    } else {
        (0u32, false)
    };
    const CHUNK: usize = 32;
    let mut active_bs = [[0u32; 8]; CHUNK];
    let mut active_off = [0u8; CHUNK];
    let mut mb = row_start;
    let mut fx = rx0;
    while mb < row_end {
        let run_end = (mb + CHUNK as i32).min(row_end);
        let end_u = run_end as usize;
        let mut cnt = 0usize;
        let mut cur_mb = mb;
        let mut cur_fx = fx;
        let mut hit_intra = false;
        let mut intra_type = 0u32;
        let mut intra_luma_zero = false;
        {
            let mb_types = &pDec.pMbType.as_slice()[..end_u];
            let cbps = &pCurDqLayer.grid.cbp.as_slice()[..end_u];
            let t8x8 = &pCurDqLayer.grid.transform_size8x8_flag.as_slice()[..end_u];
            let nzcs = &pCurDqLayer.grid.nzc.as_slice()[..end_u];
            let ref0 = &pDec.pRefPicture[LIST_0].as_slice()[..end_u];
            let mv0 = &pDec.pMv[LIST_0].as_slice()[..end_u];
            let ref1 = if IS_B { &pDec.pRefPicture[LIST_1].as_slice()[..end_u] } else { &[] };
            let mv1 = if IS_B { &pDec.pMv[LIST_1].as_slice()[..end_u] } else { &[] };

            while cur_mb < run_end {
                let mb_xy = cur_mb as usize;
                let cur_type = mb_types[mb_xy];
                let cur_luma_zero = (cbps[mb_xy] & 0x0f) == 0;
                if is_exact_intra_type(cur_type) {
                    hit_intra = true;
                    intra_type = cur_type;
                    intra_luma_zero = cur_luma_zero;
                    break;
                }
                let cur_16x16 = IS_INTER_16x16(cur_type);
                let uniform_curr = if IS_B {
                    cur_16x16
                } else {
                    cur_16x16 || IS_SKIP(cur_type)
                };

                let bs_v0 = if cur_fx > 0 {
                    let nb = mb_xy - 1;
                    if IS_INTRA(prev_type) {
                        0x0404_0404u32
                    } else {
                        let uniform_nb = if IS_B {
                            IS_INTER_16x16(prev_type)
                        } else {
                            IS_INTER_16x16(prev_type) || IS_SKIP(prev_type)
                        };
                        let ub = uniform_curr && uniform_nb;
                        let both_zero = cur_luma_zero && prev_luma_zero;
                        if ub && both_zero {
                            bs_uniform_zero_nzc::<IS_B>(ref0, ref1, mv0, mv1, nb, mb_xy)
                        } else {
                            let mflags = (ub as u8) | ((both_zero as u8) << 1);
                            if IS_B {
                                bs_marginal_b_inner::<0>(pCurDqLayer, pDec, nb, mb_xy, mflags)
                            } else {
                                bs_marginal_p_inner::<0>(pCurDqLayer, pDec, nb, mb_xy, mflags)
                            }
                        }
                    }
                } else {
                    0
                };

                let bs_h0 = {
                    let nb = mb_xy - mb_w;
                    let top_type = mb_types[nb];
                    if IS_INTRA(top_type) {
                        0x0404_0404u32
                    } else {
                        let uniform_nb = if IS_B {
                            IS_INTER_16x16(top_type)
                        } else {
                            IS_INTER_16x16(top_type) || IS_SKIP(top_type)
                        };
                        let ub = uniform_curr && uniform_nb;
                        let both_zero = cur_luma_zero && (cbps[nb] & 0x0f) == 0;
                        if ub && both_zero {
                            bs_uniform_zero_nzc::<IS_B>(ref0, ref1, mv0, mv1, nb, mb_xy)
                        } else {
                            let mflags = (ub as u8) | ((both_zero as u8) << 1);
                            if IS_B {
                                bs_marginal_b_inner::<1>(pCurDqLayer, pDec, nb, mb_xy, mflags)
                            } else {
                                bs_marginal_p_inner::<1>(pCurDqLayer, pDec, nb, mb_xy, mflags)
                            }
                        }
                    }
                };

                let (Some(slot), Some(off_slot)) =
                    (active_bs.get_mut(cnt), active_off.get_mut(cnt))
                else {
                    break;
                };
                *slot = [bs_v0, 0, 0, 0, bs_h0, 0, 0, 0];
                let inner_or = if (uniform_curr && cur_luma_zero) || (!IS_B && IS_SKIP(cur_type)) {
                    0
                } else {
                    let is_8x8 = t8x8[mb_xy];
                    let nzc = &nzcs[mb_xy];
                    if cur_16x16 {
                        bs_inside_16x16_u32(nzc, is_8x8, slot)
                    } else {
                        // `deblock_inter_row_filter0` only runs when `!has_skipped_nzc` on decoded
                        // rows, where `16x8`/`8x16` halves hold uniform refs and MVs (both lists)
                        // and `nonzero_count` has normalized every coded inter MB's `nzc` to 0/1.
                        let flags = (is_8x8 as u8)
                            | BS_FLAG_RECORDED
                            | ((((cur_type & MB_TYPE_16x8) != 0) as u8) << 2)
                            | ((((cur_type & MB_TYPE_8x16) != 0) as u8) << 3)
                            | ((cur_luma_zero as u8) << 4);
                        if IS_B {
                            bs_inside_normal_b_u32(pFilter, pDec, nzc, mb_xy, flags, slot)
                        } else {
                            bs_inside_normal_p_u32(pFilter, pDec, nzc, mb_xy, flags, slot)
                        }
                    }
                };

                if (bs_v0 | bs_h0 | inner_or) != 0 {
                    *off_slot = (cur_mb - mb) as u8;
                    cnt += 1;
                }
                prev_type = cur_type;
                prev_luma_zero = cur_luma_zero;
                cur_mb += 1;
                cur_fx += 1;
            }
        }
        if cnt > 0 {
            deblocking_inter_chunk_u32(
                pCurDqLayer,
                pDec,
                pFilter,
                &active_bs[..cnt],
                &active_off[..cnt],
                mb as usize,
                fx,
            );
        }
        if hit_intra {
            deblock_intra_mb_in_inter(pCurDqLayer, pDec, pFilter, cur_mb, cur_fx);
            prev_type = intra_type;
            prev_luma_zero = intra_luma_zero;
            cur_mb += 1;
            cur_fx += 1;
        }
        mb = cur_mb;
        fx = cur_fx;
    }
    pCurDqLayer.iMbXyIndex = row_end - 1;
    pCurDqLayer.iMbX = fx - 1;
}

/// Row-level `filter_idc == 0` deblocking entry point for `finish_slice_pass3`
/// (requires `row_start < row_end` and `pRefPicture` already recorded for the row).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn deblock_slice_row_filter0(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    pFilter: &mut SDeblockingFilter,
    row_start: i32,
    row_end: i32,
    rx0: i32,
    fy: i32,
    first_mb: i32,
    same_slice_p_base: i32,
    is_i_slice: bool,
    is_b_slice: bool,
    has_skipped_nzc: bool,
) {
    let mb_w = pCurDqLayer.iMbWidth;
    if !is_i_slice && !has_skipped_nzc && fy > 0 {
        let min_nb = row_start - mb_w;
        if min_nb >= first_mb && (is_b_slice || min_nb >= same_slice_p_base) {
            if is_b_slice {
                deblock_inter_row_filter0::<true>(
                    pCurDqLayer, pDec, pFilter, row_start, row_end, rx0, fy,
                );
            } else {
                deblock_inter_row_filter0::<false>(
                    pCurDqLayer, pDec, pFilter, row_start, row_end, rx0, fy,
                );
            }
            return;
        }
    }
    let top_flag = ((fy > 0) as i32) << TOP_FLAG_BIT;
    let mut fx = rx0;
    for mb in row_start..row_end {
        pCurDqLayer.iMbXyIndex = mb;
        pCurDqLayer.iMbX = fx;
        let boundary_flag = top_flag | (((fx > 0) as i32) << LEFT_FLAG_BIT);
        if is_i_slice && is_exact_intra_type(pDec.pMbType.as_slice()[mb as usize]) {
            DeblockingIntraMb(pCurDqLayer, pDec, pFilter, boundary_flag);
        } else {
            wels_deblocking_mb_inner(
                pCurDqLayer,
                pDec,
                pFilter,
                boundary_flag,
                same_slice_p_base,
                true,
            );
        }
        fx += 1;
    }
}

// Slice-Level In-Loop Deblocking Filter Pipelines

/// The two reference lists as [`PicId`]s — `SDeblockingFilter::ref_ids`'s one writer.
#[inline]
pub(crate) fn snapshot_ref_ids(refs: &SRefPic) -> [[Option<PicId>; MAX_DPB_COUNT]; LIST_A] {
    refs.pRefList
}

/// `WelsRecordRefPicturesMb` — `deblocking.cpp:1250`. Records, for one macroblock, the
/// reference picture each of its four 8x8 blocks predicts from, resolved through the reference
/// lists of the slice being decoded.
///
/// 8.7.2.1 makes an edge's boundary strength depend on which *pictures* the two blocks
/// reference, and a reference index names a picture only together with the lists of the slice
/// that coded it; deblocking filters across slice boundaries, so a neighbour's index has to be
/// resolved before its slice's lists are gone. A list the slice type does not use records
/// `None` — 8.4.2.1 gives a P macroblock no list-1 prediction.
#[inline]
pub fn WelsRecordRefPicturesMb(
    pCtx: &SliceCtx<'_>,
    pCurDqLayer: &DqLayerState,
    pDec: &mut SPicture,
    iMbXy: i32,
) {
    let mb_xy = iMbXy as usize;
    let mb_type = pDec.pMbType.as_slice()[mb_xy];
    let eSliceType = pCurDqLayer.sLayerInfo.sSliceInLayer.eSliceType;
    let is_p = eSliceType == EWelsSliceType::P_SLICE as u8;
    let is_b = eSliceType == EWelsSliceType::B_SLICE as u8;
    let [rp0, rp1] = &mut pDec.pRefPicture;
    if IS_INTRA(mb_type) || (!is_p && !is_b) {
        rp0.as_mut_slice()[mb_xy] = [None; 4];
        rp1.as_mut_slice()[mb_xy] = [None; 4];
        return;
    }
    let uniform = IS_INTER_16x16(mb_type) || (is_p && IS_SKIP(mb_type));
    let ri0 = &pDec.pRefIndex[LIST_0].as_slice()[mb_xy];
    let rl0 = &pCtx.sRefPic.pRefList[LIST_0];
    rp0.as_mut_slice()[mb_xy] = if uniform {
        [resolve_ref_one(rl0, ri0[0]); 4]
    } else {
        [
            resolve_ref_one(rl0, ri0[0]),
            resolve_ref_one(rl0, ri0[2]),
            resolve_ref_one(rl0, ri0[8]),
            resolve_ref_one(rl0, ri0[10]),
        ]
    };
    rp1.as_mut_slice()[mb_xy] = if is_b {
        let ri1 = &pDec.pRefIndex[LIST_1].as_slice()[mb_xy];
        let rl1 = &pCtx.sRefPic.pRefList[LIST_1];
        if uniform {
            [resolve_ref_one(rl1, ri1[0]); 4]
        } else {
            [
                resolve_ref_one(rl1, ri1[0]),
                resolve_ref_one(rl1, ri1[2]),
                resolve_ref_one(rl1, ri1[8]),
                resolve_ref_one(rl1, ri1[10]),
            ]
        }
    } else {
        [None; 4]
    };
}

/// `WelsRecordRefPicturesSlice` — `deblocking.cpp:1284`. [`WelsRecordRefPicturesMb`] over every
/// macroblock of the slice just decoded, walking it as [`WelsDeblockingFilterSlice`] below does.
///
/// Called before deblocking and before the `uiDisableDeblockingFilterIdc` test, so a slice that
/// does not filter its own edges still leaves behind what a neighbouring slice reads across the
/// boundary.
pub fn WelsRecordRefPicturesSlice(
    pCtx: &SliceCtx<'_>,
    pCurDqLayer: &DqLayerState,
    pDec: &mut SPicture,
) {
    let pSliceHeaderExt = &pCurDqLayer.sLayerInfo.sSliceInLayer.sSliceHeaderExt;
    let iTotalMbCount = pCtx
        .sps_of(pSliceHeaderExt.sSliceHeader.sps_ref)
        .map_or(0, |sps| sps.uiTotalMbCount as i32);
    let fmo_id = pCtx.fmo_id;
    let iTotalNumMb = pCurDqLayer.sLayerInfo.sSliceInLayer.iTotalMbInCurSlice;
    let mut iCountNumMb = 0i32;
    let mut iNextMbXyIndex = pSliceHeaderExt.sSliceHeader.iFirstMbInSlice;
    let pps_id = pSliceHeaderExt.sSliceHeader.pps_id;

    if iTotalNumMb <= 0 || iNextMbXyIndex < 0 || iNextMbXyIndex >= iTotalMbCount {
        return;
    }

    let use_fmo = pCtx
        .pps_of(pps_id)
        .is_some_and(|pps| pps.uiNumSliceGroups > 1);

    if !use_fmo {
        let start = iNextMbXyIndex as usize;
        let count = (iTotalNumMb as usize).min((iTotalMbCount - iNextMbXyIndex) as usize);
        let end = start + count;
        let eSliceType = pCurDqLayer.sLayerInfo.sSliceInLayer.eSliceType;
        if eSliceType == EWelsSliceType::P_SLICE as u8 {
            let ref_list0 = &pCtx.sRefPic.pRefList[LIST_0];
            let mb_types = &pDec.pMbType.as_slice()[start..end];
            let ref_idx0 = &pDec.pRefIndex[LIST_0].as_slice()[start..end];
            let [rp0, rp1] = &mut pDec.pRefPicture;
            let ref_pic0 = &mut rp0.as_mut_slice()[start..end];
            for ((&mb_t, ridx), rpic) in mb_types.iter().zip(ref_idx0.iter()).zip(ref_pic0.iter_mut()) {
                *rpic = if IS_INTRA(mb_t) {
                    [None; 4]
                } else {
                    [
                        if ridx[0] > REF_NOT_IN_LIST { ref_list0[ridx[0] as usize] } else { None },
                        if ridx[2] > REF_NOT_IN_LIST { ref_list0[ridx[2] as usize] } else { None },
                        if ridx[8] > REF_NOT_IN_LIST { ref_list0[ridx[8] as usize] } else { None },
                        if ridx[10] > REF_NOT_IN_LIST { ref_list0[ridx[10] as usize] } else { None },
                    ]
                };
            }
            rp1.as_mut_slice()[start..end].fill([None; 4]);
        } else if eSliceType == EWelsSliceType::B_SLICE as u8 {
            let ref_list0 = &pCtx.sRefPic.pRefList[LIST_0];
            let ref_list1 = &pCtx.sRefPic.pRefList[LIST_1];
            let mb_types = &pDec.pMbType.as_slice()[start..end];
            let ref_idx0 = &pDec.pRefIndex[LIST_0].as_slice()[start..end];
            let ref_idx1 = &pDec.pRefIndex[LIST_1].as_slice()[start..end];
            let [rp0, rp1] = &mut pDec.pRefPicture;
            let ref_pic0 = &mut rp0.as_mut_slice()[start..end];
            let ref_pic1 = &mut rp1.as_mut_slice()[start..end];
            for ((((&mb_t, ri0), ri1), out0), out1) in mb_types
                .iter()
                .zip(ref_idx0.iter())
                .zip(ref_idx1.iter())
                .zip(ref_pic0.iter_mut())
                .zip(ref_pic1.iter_mut())
            {
                if IS_INTRA(mb_t) {
                    *out0 = [None; 4];
                    *out1 = [None; 4];
                } else {
                    *out0 = [
                        if ri0[0] > REF_NOT_IN_LIST { ref_list0[ri0[0] as usize] } else { None },
                        if ri0[2] > REF_NOT_IN_LIST { ref_list0[ri0[2] as usize] } else { None },
                        if ri0[8] > REF_NOT_IN_LIST { ref_list0[ri0[8] as usize] } else { None },
                        if ri0[10] > REF_NOT_IN_LIST { ref_list0[ri0[10] as usize] } else { None },
                    ];
                    *out1 = [
                        if ri1[0] > REF_NOT_IN_LIST { ref_list1[ri1[0] as usize] } else { None },
                        if ri1[2] > REF_NOT_IN_LIST { ref_list1[ri1[2] as usize] } else { None },
                        if ri1[8] > REF_NOT_IN_LIST { ref_list1[ri1[8] as usize] } else { None },
                        if ri1[10] > REF_NOT_IN_LIST { ref_list1[ri1[10] as usize] } else { None },
                    ];
                }
            }
        } else {
            let [rp0, rp1] = &mut pDec.pRefPicture;
            rp0.as_mut_slice()[start..end].fill([None; 4]);
            rp1.as_mut_slice()[start..end].fill([None; 4]);
        }
        return;
    }

    loop {
        WelsRecordRefPicturesMb(pCtx, pCurDqLayer, pDec, iNextMbXyIndex);

        iCountNumMb += 1;
        if iCountNumMb >= iTotalNumMb {
            break;
        }

        if use_fmo {
            // Flexible Macroblock Ordering slice group transition
            iNextMbXyIndex = FmoNextMb(active_fmo(pCtx.sFmoList, fmo_id), iNextMbXyIndex);
        } else {
            iNextMbXyIndex += 1;
        }
        if iNextMbXyIndex == -1 || iNextMbXyIndex >= iTotalMbCount {
            break;
        }
    }
}

pub fn WelsDeblockingFilterSlice(
    pCtx: &SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    pDeblockMb: Option<PDeblockingFilterMbFunc>,
) {
    let pSliceHeaderExt = &pCurDqLayer.sLayerInfo.sSliceInLayer.sSliceHeaderExt;
    let iMbWidth = pCurDqLayer.iMbWidth;
    let iTotalMbCount = pCtx
        .sps_of(pSliceHeaderExt.sSliceHeader.sps_ref)
        .map_or(0, |sps| sps.uiTotalMbCount as i32);

    let mut pFilter = SDeblockingFilter::default();
    let fmo_id = pCtx.fmo_id;
    let mut iNextMbXyIndex: i32;
    let iTotalNumMb = pCurDqLayer.sLayerInfo.sSliceInLayer.iTotalMbInCurSlice;
    let mut iCountNumMb = 0i32;
    let mut iBoundryFlag: i32;
    let iFilterIdc = pSliceHeaderExt.sSliceHeader.uiDisableDeblockingFilterIdc as i32;

    pFilter.eSliceType = pCurDqLayer.sLayerInfo.sSliceInLayer.eSliceType as i32;

    pFilter.iSliceAlphaC0Offset = pSliceHeaderExt.sSliceHeader.iSliceAlphaC0Offset as i8;
    pFilter.iSliceBetaOffset = pSliceHeaderExt.sSliceHeader.iSliceBetaOffset as i8;

    let is_default_mb = pDeblockMb
        .is_some_and(|f| std::ptr::fn_addr_eq(f, WelsDeblockingMb as PDeblockingFilterMbFunc));
    if !is_default_mb {
        pFilter.ref_ids = snapshot_ref_ids(pCtx.sRefPic);
    }

    let pps_id = pSliceHeaderExt.sSliceHeader.pps_id;
    let use_fmo = pCtx
        .pps_of(pps_id)
        .is_some_and(|pps| pps.uiNumSliceGroups > 1);

    if iFilterIdc == 0 || iFilterIdc == 2 {
        iNextMbXyIndex = pSliceHeaderExt.sSliceHeader.iFirstMbInSlice;
        let b_slice = pSliceHeaderExt.sSliceHeader.eSliceType == EWelsSliceType::B_SLICE;
        let same_slice_p_base = if !use_fmo && !b_slice {
            iNextMbXyIndex
        } else {
            i32::MAX
        };
        pCurDqLayer.iMbX = iNextMbXyIndex % iMbWidth;
        pCurDqLayer.iMbY = iNextMbXyIndex / iMbWidth;
        pCurDqLayer.iMbXyIndex = iNextMbXyIndex;

        loop {
            iBoundryFlag = if iFilterIdc == 0 {
                ((pCurDqLayer.iMbX > 0) as i32)
                    | (((pCurDqLayer.iMbY > 0) as i32) << TOP_FLAG_BIT)
            } else {
                DeblockingAvailableNoInterlayer(pCurDqLayer, iFilterIdc)
            };

            if is_default_mb {
                wels_deblocking_mb_inner(
                    pCurDqLayer,
                    pDec,
                    &mut pFilter,
                    iBoundryFlag,
                    same_slice_p_base,
                    true,
                );
            } else if let Some(func) = pDeblockMb {
                func(pCurDqLayer, pDec, &mut pFilter, iBoundryFlag);
            }

            iCountNumMb += 1;
            if iCountNumMb >= iTotalNumMb {
                break;
            }

            if use_fmo {
                // Flexible Macroblock Ordering slice group transition
                iNextMbXyIndex = FmoNextMb(active_fmo(pCtx.sFmoList, fmo_id), iNextMbXyIndex);
                if iNextMbXyIndex == -1 || iNextMbXyIndex >= iTotalMbCount {
                    break;
                }
                pCurDqLayer.iMbX = iNextMbXyIndex % iMbWidth;
                pCurDqLayer.iMbY = iNextMbXyIndex / iMbWidth;
            } else {
                iNextMbXyIndex += 1;
                if iNextMbXyIndex >= iTotalMbCount {
                    break;
                }
                pCurDqLayer.iMbX += 1;
                if pCurDqLayer.iMbX >= iMbWidth {
                    pCurDqLayer.iMbX = 0;
                    pCurDqLayer.iMbY += 1;
                }
            }
            pCurDqLayer.iMbXyIndex = iNextMbXyIndex;
        }
    }
}

use crate::decoder::fmo::FmoNextMb;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safe::mb_grid::MbDims;

    // Boundary strength is decided by reference-picture identity, never by picture order
    // count; the two differ when the DPB holds two distinct pictures with a duplicate POC (an
    // IDR resets the POC counter, as does MMCO 5). Each test below holds the MVs equal and
    // varies only the reference.

    /// Two distinct slots, the shape every one of these tests needs.
    fn two_refs() -> (Option<PicId>, Option<PicId>) {
        let p = crate::safe::pool::Pool::new(vec![(), ()]);
        (Some(p.id(0)), Some(p.id(1)))
    }

    /// Two different references read as boundary strength 1 even though every
    /// motion vector agrees; one reference against itself falls through to the MVs.
    #[test]
    fn p3_mb_bs_mv_separates_distinct_references() {
        let (a, b) = two_refs();
        let mvs = MbArray::new(MbDims::new(2, 1), [[0i16; MV_A]; MB_BLOCK4x4_NUM]);

        {
            let mv = &mvs;
            assert_eq!(
                MB_BS_MV(a, b, mv, 0, 1, 0, 0),
                1,
                "two slots must read as different references"
            );
            assert_eq!(
                MB_BS_MV(a, a, mv, 0, 1, 0, 0),
                0,
                "one reference against itself falls through to the MV comparison"
            );
            // A null slot is a reference too, and it is not any picture.
            assert_eq!(MB_BS_MV(None, None, mv, 0, 1, 0, 0), 0);
            assert_eq!(MB_BS_MV(a, None, mv, 0, 1, 0, 0), 1);
        }
    }

    /// The same property one level down, in the 8x8 edge path.
    #[test]
    fn p3_smb_edge_mv_separates_distinct_references() {
        let (a, b) = two_refs();
        let mvs = [[0i16; MV_A]; MB_BLOCK4x4_NUM];

        {
            let mut refs: [Option<PicId>; MB_BLOCK4x4_NUM] = [a; MB_BLOCK4x4_NUM];
            assert_eq!(SMB_EDGE_MV(&refs, &mvs, 0, 1), 0, "one slot, equal MVs");

            refs[1] = b;
            assert_eq!(
                SMB_EDGE_MV(&refs, &mvs, 0, 1),
                1,
                "a second slot is a second reference"
            );
        }
    }

    /// B-slice edge: `ON_MB_BS` picks between the "lists agree" and "lists crossed" arms by
    /// comparing `ref_p0` with `ref_p1` and then `ref_p0` with `ref_q0`. With all four MV sets
    /// equal, the arm chosen is visible in the result.
    #[test]
    fn p3_on_mb_bs_arm_selection_is_by_identity() {
        let (a, b) = two_refs();
        // Chosen so the two arms disagree: straight comparisons (l0 vs l0, l1 vs l1)
        // exceed the 4-quarter-pel threshold, crossed ones (l0 vs l1) do not. That
        // makes the `ref_p0 == ref_p1` arm — an AND of both — false while the
        // `ref_p0 != ref_p1, ref_p0 == ref_q0` arm is true.
        let mut mv_l0 = MbArray::new(MbDims::new(2, 1), [[0i16; MV_A]; MB_BLOCK4x4_NUM]);
        let mut mv_l1 = MbArray::new(MbDims::new(2, 1), [[0i16; MV_A]; MB_BLOCK4x4_NUM]);
        mv_l0.get_mut(0)[0][0] = 64; // current MB, list 0
        mv_l1.get_mut(1)[0][0] = 64; // neighbour MB, list 1

        {
            let m0 = &mv_l0;
            let m1 = &mv_l1;

            // All four references are one slot.
            let same = ON_MB_BS(a, a, a, a, m0, m1, 0, 1, 0, 0);

            // p0/q0 are that slot; p1/q1 are a *different* slot.
            let distinct = ON_MB_BS(a, a, b, b, m0, m1, 0, 1, 0, 0);

            assert_eq!(same, 0, "one slot everywhere takes the lists-agree arm");
            assert_eq!(distinct, 1, "a second slot is a different reference");
        }
    }

    #[test]
    fn test_nz_bytes_to_01_all_bytes() {
        for b in 0..=255u32 {
            let exp = u32::from(b != 0);
            for lane in 0..4u32 {
                let w = b << (lane * 8);
                assert_eq!(nz_bytes_to_01(w), exp << (lane * 8), "b={b} lane={lane}");
            }
            let packed = b | ((b ^ 0x55) << 8) | (((b + 1) & 0xff) << 16) | (0x80 << 24);
            let want = u32::from(b != 0)
                | (u32::from((b ^ 0x55) != 0) << 8)
                | (u32::from(((b + 1) & 0xff) != 0) << 16)
                | (1 << 24);
            assert_eq!(nz_bytes_to_01(packed), want, "packed b={b}");
        }
    }

    #[test]
    fn test_cursor_with_offset_and_half_split_bs() {
        let mut buf = [0u8; 64];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = i as u8;
        }
        let mut cur = PlaneCursorMut::new(&mut buf, 10, 8);
        let got = cur.with_offset(2, 3, |c| {
            let v = c.at(0, 0);
            c.set(1, 0, 0xEE);
            v
        });
        assert_eq!(got, 10 + 3 * 8 + 2);
        assert_eq!(cur.at(0, 0), 10);
        assert_eq!(cur.at(3, 3), 0xEE);

        // `bs_inside_half_split_u32`: luma_zero skips nzc and sets only `slot` when `diff`.
        let mut n = [0i8; 24];
        n[4] = 1;
        n[10] = 1;
        for (slot, luma_zero, diff) in [
            (6, true, false),
            (6, true, true),
            (2, true, true),
            (6, false, false),
            (6, false, true),
            (2, false, true),
        ] {
            let mut bs = [0u32; 8];
            let or = bs_inside_half_split_u32(&n, luma_zero, slot, diff, &mut bs);
            assert_eq!(or != 0, (bs[1] | bs[2] | bs[3] | bs[5] | bs[6] | bs[7]) != 0);
            if luma_zero {
                assert_eq!(bs[slot], if diff { 0x0101_0101 } else { 0 });
                assert_eq!(or, bs[slot]);
            } else if diff {
                for lane in bs[slot].to_ne_bytes() {
                    assert!(lane == 1 || lane == 2);
                }
            }
        }
    }

    #[test]
    fn test_exp18_marg_both_zero_and_chunk_parity() {
        use crate::safe::plane::PaddedPlane;
        let (a, b) = two_refs();
        let dims = MbDims::new(4, 2);
        let mut dq = Box::new(DqLayerState::for_grid(dims));
        dq.iMbWidth = 4;
        dq.iMbY = 1;

        let make_pic = |seed: u8| {
            let mut y = PaddedPlane::new(64, 32, 16, 96);
            let mut u = PaddedPlane::new(32, 16, 8, 48);
            let mut v = PaddedPlane::new(32, 16, 8, 48);
            for r in 0..32usize {
                for (c, px) in y.row_mut(r as isize, 0, 64).iter_mut().enumerate() {
                    *px = seed.wrapping_add((r * 13 + c * 7) as u8);
                }
            }
            for r in 0..16usize {
                for (c, px) in u.row_mut(r as isize, 0, 32).iter_mut().enumerate() {
                    *px = seed.wrapping_add((r * 17 + c * 11 + 5) as u8);
                }
                for (c, px) in v.row_mut(r as isize, 0, 32).iter_mut().enumerate() {
                    *px = seed.wrapping_add((r * 19 + c * 5 + 9) as u8);
                }
            }
            SPicture::with_planes([y, u, v], dims)
        };

        let mut pic_ref = make_pic(23);
        let mut pic_bat = make_pic(23);
        // Set up distinct refs/MVs with all-zero nzc to check MARG_BOTH_ZERO and uniform helper.
        pic_ref.pRefPicture[LIST_0].get_mut(0)[0] = a;
        pic_ref.pRefPicture[LIST_0].get_mut(4)[0] = a;
        pic_ref.pRefPicture[LIST_0].get_mut(5)[0] = b;
        pic_ref.pRefPicture[LIST_1].get_mut(4)[0] = b;
        pic_ref.pRefPicture[LIST_1].get_mut(5)[0] = a;
        pic_ref.pMv[LIST_0].get_mut(4)[0] = [0, 3];
        pic_ref.pMv[LIST_0].get_mut(5)[0] = [0, 6];
        for t_nb in [false, true] {
            for t_cur in [false, true] {
                dq.grid.transform_size8x8_flag.as_mut_slice()[0] = t_nb;
                dq.grid.transform_size8x8_flag.as_mut_slice()[4] = t_nb;
                dq.grid.transform_size8x8_flag.as_mut_slice()[5] = t_cur;
                for u in [0u8, MARG_UNIFORM] {
                    assert_eq!(
                        bs_marginal_p_inner::<0>(&dq, &pic_ref, 4, 5, u | MARG_BOTH_ZERO),
                        bs_marginal_p_inner::<0>(&dq, &pic_ref, 4, 5, u),
                    );
                    assert_eq!(
                        bs_marginal_p_inner::<1>(&dq, &pic_ref, 0, 4, u | MARG_BOTH_ZERO),
                        bs_marginal_p_inner::<1>(&dq, &pic_ref, 0, 4, u),
                    );
                    assert_eq!(
                        bs_marginal_b_inner::<0>(&dq, &pic_ref, 4, 5, u | MARG_BOTH_ZERO),
                        bs_marginal_b_inner::<0>(&dq, &pic_ref, 4, 5, u),
                    );
                    assert_eq!(
                        bs_marginal_b_inner::<1>(&dq, &pic_ref, 0, 4, u | MARG_BOTH_ZERO),
                        bs_marginal_b_inner::<1>(&dq, &pic_ref, 0, 4, u),
                    );
                }
            }
        }
        assert_eq!(
            bs_uniform_zero_nzc::<false>(
                pic_ref.pRefPicture[LIST_0].as_slice(),
                &[],
                pic_ref.pMv[LIST_0].as_slice(),
                &[],
                0,
                4,
            ),
            0,
        );
        pic_ref.pMv[LIST_0].get_mut(4)[0] = [0, 4];
        assert_eq!(
            bs_uniform_zero_nzc::<false>(
                pic_ref.pRefPicture[LIST_0].as_slice(),
                &[],
                pic_ref.pMv[LIST_0].as_slice(),
                &[],
                0,
                4,
            ),
            0x0101_0101,
        );

        // Mixed QPs (equal luma/chroma, cache hit, split chroma) + h0_eq4 with bs_h2 != 0.
        let lqps = [26i8, 26, 30, 30, 26, 28, 26, 34];
        let cqps = [[26i8, 26], [26, 26], [29, 29], [29, 29], [26, 26], [28, 28], [26, 31], [32, 32]];
        dq.grid.luma_qp.as_mut_slice().copy_from_slice(&lqps);
        dq.grid.chroma_qp.as_mut_slice().copy_from_slice(&cqps);
        let bss = [
            [0, 0x0102_0001, 0x0201_0201, 0x0101_0101, 0x0404_0404, 0x0100_0201, 0x0201_0002, 0x0101_0101],
            [0x0102_0100, 0, 0x0101_0101, 0, 0x0201_0201, 0, 0x0102_0100, 0],
            [0x0404_0404, 0, 0, 0, 0x0404_0404, 0, 0x0202_0202, 0],
        ];
        let offs = [0u8, 2, 3];
        let mut f_ref = SDeblockingFilter::default();
        let mut f_bat = SDeblockingFilter::default();
        deblocking_inter_chunk_u32(&dq, &mut pic_bat, &mut f_bat, &[], &[], 4, 0);
        for (&bs, &off) in bss.iter().zip(offs.iter()) {
            deblocking_inter_chunk_u32(&dq, &mut pic_ref, &mut f_ref, &[bs], &[0], 4 + off as usize, off as i32);
        }
        deblocking_inter_chunk_u32(&dq, &mut pic_bat, &mut f_bat, &bss, &offs, 4, 0);
        assert_eq!(f_ref.iLumaQP, f_bat.iLumaQP);
        assert_eq!(f_ref.iChromaQP, f_bat.iChromaQP);
        for p in 0..3 {
            let (w, h) = if p == 0 { (64, 32) } else { (32, 16) };
            for r in 0..h {
                assert_eq!(
                    pic_ref.plane(p).row(r, 0, w),
                    pic_bat.plane(p).row(r, 0, w),
                    "plane={p} row={r}",
                );
            }
        }
    }
}
