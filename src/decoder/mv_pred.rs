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

//! # Motion Vector Prediction and Motion Info Caching (`mv_pred.h` / `mv_pred.cpp`)
//!
//! Implements motion vector prediction (MVP), directional match selection, component-wise
//! median calculation, P-skip and B-direct mode derivations (Spatial Direct and Temporal Direct),
//! collocated macroblock synchronization, POC reference remapping, and macroblock motion
//! vector and reference index cache propagation.

#![deny(unsafe_code)]
#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![forbid(unsafe_code)]

// ============================================================================
// Constants & Error Codes
// ============================================================================

pub const REF_NOT_AVAIL: i8 = -2;
pub const REF_NOT_IN_LIST: i8 = -1;

pub const LIST_0: usize = 0;
pub const LIST_1: usize = 1;
pub const LIST_A: usize = 2;

use crate::decoder::error_code::{
    ERR_INFO_REFERENCE_PIC_LOST, ERR_LEVEL_SLICE_DATA, ERR_NONE, GENERATE_ERROR_NO,
};

pub const dsRefLost: i32 = 0x02;

// Macroblock type bitmasks
pub const MB_TYPE_INTRA4x4: u32 = 0x00000001;
pub const MB_TYPE_INTRA16x16: u32 = 0x00000002;
pub const MB_TYPE_INTRA8x8: u32 = 0x00000004;
pub const MB_TYPE_16x16: u32 = 0x00000008;
pub const MB_TYPE_16x8: u32 = 0x00000010;
pub const MB_TYPE_8x16: u32 = 0x00000020;
pub const MB_TYPE_8x8: u32 = 0x00000040;
pub const MB_TYPE_8x8_REF0: u32 = 0x00000080;
pub const MB_TYPE_SKIP: u32 = 0x00000100;
pub const MB_TYPE_INTRA_PCM: u32 = 0x00000200;
pub const MB_TYPE_DIRECT: u32 = 0x00000800;
pub const MB_TYPE_P0L0: u32 = 0x00001000;
pub const MB_TYPE_P1L0: u32 = 0x00002000;
pub const MB_TYPE_P0L1: u32 = 0x00004000;
pub const MB_TYPE_P1L1: u32 = 0x00008000;
pub const MB_TYPE_L0: u32 = MB_TYPE_P0L0 | MB_TYPE_P1L0;
pub const MB_TYPE_L1: u32 = MB_TYPE_P0L1 | MB_TYPE_P1L1;

pub const SUB_MB_TYPE_8x8: u32 = 0x00000001;
pub const SUB_MB_TYPE_4x4: u32 = 0x00000008;

pub const MB_TYPE_INTRA: u32 =
    MB_TYPE_INTRA4x4 | MB_TYPE_INTRA16x16 | MB_TYPE_INTRA8x8 | MB_TYPE_INTRA_PCM;
pub const MB_TYPE_INTER: u32 = MB_TYPE_16x16
    | MB_TYPE_16x8
    | MB_TYPE_8x16
    | MB_TYPE_8x8
    | MB_TYPE_8x8_REF0
    | MB_TYPE_SKIP
    | MB_TYPE_DIRECT;

pub type MbType = u32;
pub type SubMbType = u32;

#[inline(always)]
pub fn IS_INTRA(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_INTRA) != 0
}

#[inline(always)]
pub fn IS_INTER(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_INTER) != 0
}

#[inline(always)]
pub fn IS_INTER_16x16(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_16x16) != 0
}

#[inline(always)]
pub fn IS_SKIP(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_SKIP) != 0
}

#[inline(always)]
pub fn IS_DIRECT(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_DIRECT) != 0
}

#[inline(always)]
pub fn IS_Inter_8x8(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_8x8) != 0
}

#[inline(always)]
pub fn IS_TYPE_L1(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_L1) != 0
}

#[inline(always)]
pub fn IS_SUB_8x8(sub_mb_type: u32) -> bool {
    (sub_mb_type & SUB_MB_TYPE_8x8) != 0
}

#[inline(always)]
pub fn IS_SUB_4x4(sub_mb_type: u32) -> bool {
    (sub_mb_type & SUB_MB_TYPE_4x4) != 0
}

// ============================================================================
// Lookup Tables
// ============================================================================

// ============================================================================
// Data Structures
// ============================================================================

pub use crate::decoder::picture::SPicture;

pub use crate::decoder::decoder_core::DqLayerState;

pub use crate::decoder::decode_slice::g_ksInterBSubMbTypeInfo;
pub use crate::decoder::decode_slice::{g_kuiCache30ScanIdx, g_kuiScan4};
pub use crate::decoder::decoder_context::PicRefs;
use crate::decoder::decoder_context::SliceCtx;

// ============================================================================
// Block Fill/Copy Primitives, in the grid's own units
// ============================================================================

/// Fills the 2x2 4x4-block square whose top-left is `origin` with one reference index,
/// including the sign extension of the broadcast.
///
/// `SetRectBlock`'s 1-byte path broadcasts through `val * 0x0101` in `uint32_t` and
/// truncates to 16 bits, and every caller here passes a sign-extended `int8_t`: for
/// `val = -1` the product is `0xFFFFFEFF`, so the pair written is `{-1, -2}`, not
/// `{-1, -1}`. The two `(uint8_t)REF_NOT_IN_LIST` sites are not this — the cast is to
/// unsigned there — so those are plain fills.
#[inline(always)]
pub fn set_rect_ref(block: &mut [i8; 16], origin: usize, val: i8) {
    let broadcast = (val as i32 as u32).wrapping_mul(0x0101);
    let pair = [broadcast as u8 as i8, (broadcast >> 8) as u8 as i8];
    block[origin] = pair[0];
    block[origin + 1] = pair[1];
    block[origin + 4] = pair[0];
    block[origin + 5] = pair[1];
}

/// Fills the 2x2 4x4-block square whose top-left is `origin` with one motion vector.
#[inline(always)]
pub fn set_rect_mv(block: &mut [[i16; 2]; 16], origin: usize, val: [i16; 2]) {
    block[origin] = val;
    block[origin + 1] = val;
    block[origin + 4] = val;
    block[origin + 5] = val;
}

// ============================================================================
// Mathematical Helper Functions
// ============================================================================

pub use crate::common::macros::WelsMedian;

/// Returns the minimum positive reference index (>= 0), or the other value if negative.
#[allow(dead_code)]
#[inline(always)]
pub fn WELS_MIN_POSITIVE(a: i8, b: i8) -> i8 {
    if a < 0 {
        b
    } else if b < 0 {
        a
    } else {
        std::cmp::min(a, b)
    }
}

// ============================================================================
// Motion Vector Predictor Implementations
// ============================================================================

/// Calculates the predicted motion vector for a P_SKIP macroblock from its spatial neighbors.
pub fn PredPSkipMvFromNeighbor(
    pCurDqLayer: &mut DqLayerState,
    pDec: &SPicture,
    iMvp: &mut [i16; 2],
) {
    let bTopAvail: bool;
    let bLeftTopAvail: bool;
    let bRightTopAvail: bool;
    let bLeftAvail: bool;

    let iCurXy = pCurDqLayer.iMbXyIndex;
    let iCurX = pCurDqLayer.iMbX;
    let iCurY = pCurDqLayer.iMbY;
    let iCurSliceIdc = *pCurDqLayer.grid.slice_idc.get(iCurXy as usize);

    let mut iLeftXy = 0;
    let mut iTopXy = 0;
    let mut iLeftTopXy = 0;
    let mut iRightTopXy = 0;

    if iCurX != 0 {
        iLeftXy = iCurXy - 1;
        let iLeftSliceIdc = *pCurDqLayer.grid.slice_idc.get(iLeftXy as usize);
        bLeftAvail = iLeftSliceIdc == iCurSliceIdc;
    } else {
        bLeftAvail = false;
    }

    if iCurY != 0 {
        iTopXy = iCurXy - pCurDqLayer.iMbWidth;
        let iTopSliceIdc = *pCurDqLayer.grid.slice_idc.get(iTopXy as usize);
        bTopAvail = iTopSliceIdc == iCurSliceIdc;
        if iCurX != 0 {
            iLeftTopXy = iTopXy - 1;
            let iLeftTopSliceIdc = *pCurDqLayer.grid.slice_idc.get(iLeftTopXy as usize);
            bLeftTopAvail = iLeftTopSliceIdc == iCurSliceIdc;
        } else {
            bLeftTopAvail = false;
        }
        if iCurX != (pCurDqLayer.iMbWidth - 1) {
            iRightTopXy = iTopXy + 1;
            let iRightTopSliceIdc = *pCurDqLayer.grid.slice_idc.get(iRightTopXy as usize);
            bRightTopAvail = iRightTopSliceIdc == iCurSliceIdc;
        } else {
            bRightTopAvail = false;
        }
    } else {
        bTopAvail = false;
        bLeftTopAvail = false;
        bRightTopAvail = false;
    }

    let pMbType = &pDec.pMbType;
    let iLeftType = if iCurX != 0 && bLeftAvail {
        *pMbType.get(iLeftXy as usize)
    } else {
        0
    };
    let iTopType = if iCurY != 0 && bTopAvail {
        *pMbType.get(iTopXy as usize)
    } else {
        0
    };
    let iLeftTopType = if iCurX != 0 && iCurY != 0 && bLeftTopAvail {
        *pMbType.get(iLeftTopXy as usize)
    } else {
        0
    };
    let iRightTopType = if iCurX != (pCurDqLayer.iMbWidth - 1) && iCurY != 0 && bRightTopAvail {
        *pMbType.get(iRightTopXy as usize)
    } else {
        0
    };

    let iMvA: [i16; 2];
    let iMvB: [i16; 2];
    let mut iMvC: [i16; 2];
    let iMvD: [i16; 2];
    let iLeftRef: i8;
    let iTopRef: i8;
    let iRightTopRef: i8;
    let iLeftTopRef: i8;

    // left
    if bLeftAvail && IS_INTER(iLeftType) {
        iMvA = pDec.pMv[0].get(iLeftXy as usize)[3];
        iLeftRef = pDec.pRefIndex[0].get(iLeftXy as usize)[3];
    } else {
        iMvA = [0, 0];
        iLeftRef = if !bLeftAvail {
            REF_NOT_AVAIL
        } else {
            REF_NOT_IN_LIST
        };
    }
    if iLeftRef == REF_NOT_AVAIL || (iLeftRef == 0 && (iMvA[0] == 0 && iMvA[1] == 0)) {
        *iMvp = [0, 0];
        return;
    }

    // top
    if bTopAvail && IS_INTER(iTopType) {
        iMvB = pDec.pMv[0].get(iTopXy as usize)[12];
        iTopRef = pDec.pRefIndex[0].get(iTopXy as usize)[12];
    } else {
        iMvB = [0, 0];
        iTopRef = if !bTopAvail {
            REF_NOT_AVAIL
        } else {
            REF_NOT_IN_LIST
        };
    }
    if iTopRef == REF_NOT_AVAIL || (iTopRef == 0 && (iMvB[0] == 0 && iMvB[1] == 0)) {
        *iMvp = [0, 0];
        return;
    }

    // right_top
    if bRightTopAvail && IS_INTER(iRightTopType) {
        iMvC = pDec.pMv[0].get(iRightTopXy as usize)[12];
        iRightTopRef = pDec.pRefIndex[0].get(iRightTopXy as usize)[12];
    } else {
        iMvC = [0, 0];
        iRightTopRef = if !bRightTopAvail {
            REF_NOT_AVAIL
        } else {
            REF_NOT_IN_LIST
        };
    }

    // left_top
    if bLeftTopAvail && IS_INTER(iLeftTopType) {
        iMvD = pDec.pMv[0].get(iLeftTopXy as usize)[15];
        iLeftTopRef = pDec.pRefIndex[0].get(iLeftTopXy as usize)[15];
    } else {
        iMvD = [0, 0];
        iLeftTopRef = if !bLeftTopAvail {
            REF_NOT_AVAIL
        } else {
            REF_NOT_IN_LIST
        };
    }

    let mut iDiagonalRef = iRightTopRef;
    if iDiagonalRef == REF_NOT_AVAIL {
        iDiagonalRef = iLeftTopRef;
        iMvC = iMvD;
    }

    if iTopRef == REF_NOT_AVAIL && iDiagonalRef == REF_NOT_AVAIL && iLeftRef >= REF_NOT_IN_LIST {
        *iMvp = iMvA;
        return;
    }

    let iMatchRef = (0 == iLeftRef) as i32 + (0 == iTopRef) as i32 + (0 == iDiagonalRef) as i32;
    if 1 == iMatchRef {
        if 0 == iLeftRef {
            *iMvp = iMvA;
        } else if 0 == iTopRef {
            *iMvp = iMvB;
        } else {
            *iMvp = iMvC;
        }
    } else {
        iMvp[0] = WelsMedian(iMvA[0], iMvB[0], iMvC[0]);
        iMvp[1] = WelsMedian(iMvA[1], iMvB[1], iMvC[1]);
    }
}

/// General median motion vector prediction kernel for 4x4, 8x8, or 16x16 block partitions.
pub fn PredMv(
    iMotionVector: &[[[i16; 2]; 30]; 2],
    iRefIndex: &[[i8; 30]; 2],
    listIdx: usize,
    iPartIdx: usize,
    iPartWidth: usize,
    iRef: i8,
    iMVP: &mut [i16; 2],
) {
    let kuiLeftIdx = (g_kuiCache30ScanIdx[iPartIdx] - 1) as usize;
    let kuiTopIdx = (g_kuiCache30ScanIdx[iPartIdx] - 6) as usize;
    let kuiRightTopIdx = kuiTopIdx + iPartWidth;
    let kuiLeftTopIdx = kuiTopIdx - 1;

    let kiLeftRef = iRefIndex[listIdx][kuiLeftIdx];
    let kiTopRef = iRefIndex[listIdx][kuiTopIdx];
    let kiRightTopRef = iRefIndex[listIdx][kuiRightTopIdx];
    let kiLeftTopRef = iRefIndex[listIdx][kuiLeftTopIdx];
    let mut iDiagonalRef = kiRightTopRef;

    let iAMV = iMotionVector[listIdx][kuiLeftIdx];
    let iBMV = iMotionVector[listIdx][kuiTopIdx];
    let mut iCMV = iMotionVector[listIdx][kuiRightTopIdx];

    if REF_NOT_AVAIL == iDiagonalRef {
        iDiagonalRef = kiLeftTopRef;
        iCMV = iMotionVector[listIdx][kuiLeftTopIdx];
    }

    let iMatchRef =
        (iRef == kiLeftRef) as i32 + (iRef == kiTopRef) as i32 + (iRef == iDiagonalRef) as i32;

    if REF_NOT_AVAIL == kiTopRef && REF_NOT_AVAIL == iDiagonalRef && kiLeftRef >= REF_NOT_IN_LIST {
        *iMVP = iAMV;
        return;
    }

    if 1 == iMatchRef {
        if iRef == kiLeftRef {
            *iMVP = iAMV;
        } else if iRef == kiTopRef {
            *iMVP = iBMV;
        } else {
            *iMVP = iCMV;
        }
    } else {
        iMVP[0] = WelsMedian(iAMV[0], iBMV[0], iCMV[0]);
        iMVP[1] = WelsMedian(iAMV[1], iBMV[1], iCMV[1]);
    }
}

/// Motion vector predictor for 8x16 macroblock partitions.
pub fn PredInter8x16Mv(
    iMotionVector: &[[[i16; 2]; 30]; 2],
    iRefIndex: &[[i8; 30]; 2],
    listIdx: usize,
    iPartIdx: usize,
    iRef: i8,
    iMVP: &mut [i16; 2],
) {
    if 0 == iPartIdx {
        let kiLeftRef = iRefIndex[listIdx][6];
        if iRef == kiLeftRef {
            *iMVP = iMotionVector[listIdx][6];
            return;
        }
    } else {
        let mut iDiagonalRef = iRefIndex[listIdx][5];
        let mut index = 5;
        if REF_NOT_AVAIL == iDiagonalRef {
            iDiagonalRef = iRefIndex[listIdx][2];
            index = 2;
        }
        if iRef == iDiagonalRef {
            *iMVP = iMotionVector[listIdx][index];
            return;
        }
    }

    PredMv(iMotionVector, iRefIndex, listIdx, iPartIdx, 2, iRef, iMVP);
}

/// Motion vector predictor for 16x8 macroblock partitions.
pub fn PredInter16x8Mv(
    iMotionVector: &[[[i16; 2]; 30]; 2],
    iRefIndex: &[[i8; 30]; 2],
    listIdx: usize,
    iPartIdx: usize,
    iRef: i8,
    iMVP: &mut [i16; 2],
) {
    if 0 == iPartIdx {
        let kiTopRef = iRefIndex[listIdx][1];
        if iRef == kiTopRef {
            *iMVP = iMotionVector[listIdx][1];
            return;
        }
    } else {
        let kiLeftRef = iRefIndex[listIdx][18];
        if iRef == kiLeftRef {
            *iMVP = iMotionVector[listIdx][18];
            return;
        }
    }

    PredMv(iMotionVector, iRefIndex, listIdx, iPartIdx, 4, iRef, iMVP);
}

// ============================================================================
// B-Slice Direct Mode Implementations
// ============================================================================

#[cold]
#[inline(never)]
fn ref_pic_lost_err() -> i32 {
    GENERATE_ERROR_NO(ERR_LEVEL_SLICE_DATA, ERR_INFO_REFERENCE_PIC_LOST)
}

#[inline(always)]
fn mv_is_near_zero(mv: [i16; 2]) -> bool {
    (mv[0] as i32 + 1) as u32 <= 2 && (mv[1] as i32 + 1) as u32 <= 2
}

#[inline(always)]
fn classify_coloc_mb(
    cur_mb_type: MbType,
    coloc_raw_type: MbType,
    direct_8x8_inf: bool,
) -> (MbType, SubMbType, MbType) {
    let is8x8 = IS_Inter_8x8(cur_mb_type);
    let mut coloc_mb_type = coloc_raw_type;
    if coloc_mb_type == MB_TYPE_SKIP {
        coloc_mb_type |= MB_TYPE_16x16 | MB_TYPE_P0L0 | MB_TYPE_P1L0;
    }

    // A co-located P_8x8ref0 is stored as MB_TYPE_8x8_REF0 (`g_ksInterPMbTypeInfo[4]`) and is
    // 8x8-partitioned just like MB_TYPE_8x8, so with direct_8x8_inference_flag = 0 it takes the
    // per-4x4 derivation of 8.4.1.2.2 / 8.4.1.2.3 rather than the 8x8-corner branch below.
    // `IS_Inter_8x8` tests only MB_TYPE_8x8 and is not used here; its other call sites mean
    // MB_TYPE_8x8 by it.
    let (mb_type, sub_mb_type) =
        if (coloc_mb_type & (MB_TYPE_8x8 | MB_TYPE_8x8_REF0)) != 0 && !direct_8x8_inf {
            (
                cur_mb_type | MB_TYPE_8x8 | MB_TYPE_L0 | MB_TYPE_L1,
                SUB_MB_TYPE_4x4 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_DIRECT,
            )
        } else if !is8x8 && (IS_INTER_16x16(coloc_mb_type) || IS_INTRA(coloc_mb_type)) {
            (
                cur_mb_type | MB_TYPE_16x16 | MB_TYPE_L0 | MB_TYPE_L1,
                SUB_MB_TYPE_8x8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_DIRECT,
            )
        } else {
            (
                cur_mb_type | MB_TYPE_8x8 | MB_TYPE_L0 | MB_TYPE_L1,
                SUB_MB_TYPE_8x8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_DIRECT,
            )
        };
    (mb_type, sub_mb_type, coloc_mb_type)
}

#[inline(never)]
fn populate_coloc_8x8(
    pCurDqLayer: &mut DqLayerState,
    colocPic: &SPicture,
    iMbXy: usize,
    coloc_mbType: MbType,
    bDirect8x8InferenceFlag: bool,
) {
    if !bDirect8x8InferenceFlag {
        pCurDqLayer.iColocMv[LIST_0] = *colocPic.pMv[LIST_0].get(iMbXy);
        pCurDqLayer.iColocRefIndex[LIST_0] = *colocPic.pRefIndex[LIST_0].get(iMbXy);
        if IS_TYPE_L1(coloc_mbType) {
            pCurDqLayer.iColocMv[LIST_1] = *colocPic.pMv[LIST_1].get(iMbXy);
            pCurDqLayer.iColocRefIndex[LIST_1] = *colocPic.pRefIndex[LIST_1].get(iMbXy);
        } else {
            // The cast is to `uint8_t` here, so this fill is the plain value.
            pCurDqLayer.iColocRefIndex[LIST_1].fill(REF_NOT_IN_LIST);
        }
    } else {
        let maxList = 1 + usize::from(IS_TYPE_L1(coloc_mbType));
        for listIdx in 0..maxList {
            let colocMvPtr = colocPic.pMv[listIdx].get(iMbXy);
            set_rect_mv(&mut pCurDqLayer.iColocMv[listIdx], 0, colocMvPtr[0]);
            set_rect_mv(&mut pCurDqLayer.iColocMv[listIdx], 2, colocMvPtr[3]);
            set_rect_mv(&mut pCurDqLayer.iColocMv[listIdx], 8, colocMvPtr[12]);
            set_rect_mv(&mut pCurDqLayer.iColocMv[listIdx], 10, colocMvPtr[15]);

            // Sign-extending fill: a negative ref index writes {-1, -2}, not
            // {-1, -1}. See [`set_rect_ref`].
            let colocRefPtr = colocPic.pRefIndex[listIdx].get(iMbXy);
            set_rect_ref(&mut pCurDqLayer.iColocRefIndex[listIdx], 0, colocRefPtr[0]);
            set_rect_ref(&mut pCurDqLayer.iColocRefIndex[listIdx], 2, colocRefPtr[3]);
            set_rect_ref(&mut pCurDqLayer.iColocRefIndex[listIdx], 8, colocRefPtr[12]);
            set_rect_ref(
                &mut pCurDqLayer.iColocRefIndex[listIdx],
                10,
                colocRefPtr[15],
            );
        }
        if !IS_TYPE_L1(coloc_mbType) {
            pCurDqLayer.iColocRefIndex[1].fill(REF_NOT_IN_LIST);
        }
    }
}

#[inline(never)]
fn populate_coloc_from_pic(
    pCurDqLayer: &mut DqLayerState,
    colocPic: &SPicture,
    iMbXy: usize,
    is_16x16: bool,
    coloc_mbType: MbType,
    bDirect8x8InferenceFlag: bool,
) {
    if IS_INTRA(coloc_mbType) {
        pCurDqLayer.iColocIntra.fill(1);
        return;
    }
    pCurDqLayer.iColocIntra.fill(0);
    if is_16x16 {
        let has_l1 = IS_TYPE_L1(coloc_mbType);
        pCurDqLayer.iColocMv[LIST_0][0] = colocPic.pMv[LIST_0].get(iMbXy)[0];
        pCurDqLayer.iColocMv[LIST_1][0] = if has_l1 {
            colocPic.pMv[LIST_1].get(iMbXy)[0]
        } else {
            [0i16; 2]
        };
        pCurDqLayer.iColocRefIndex[LIST_0][0] = colocPic.pRefIndex[LIST_0].get(iMbXy)[0];
        pCurDqLayer.iColocRefIndex[LIST_1][0] = if has_l1 {
            colocPic.pRefIndex[LIST_1].get(iMbXy)[0]
        } else {
            REF_NOT_IN_LIST
        };
    } else {
        populate_coloc_8x8(
            pCurDqLayer,
            colocPic,
            iMbXy,
            coloc_mbType,
            bDirect8x8InferenceFlag,
        );
    }
}

#[inline(always)]
fn coloc_16x16_is_zero(colocPic: &SPicture, coloc_mbType: MbType, iMbXy: usize) -> bool {
    let r0 = colocPic.pRefIndex[LIST_0].get(iMbXy)[0];
    if r0 == 0 {
        mv_is_near_zero(colocPic.pMv[LIST_0].get(iMbXy)[0])
    } else if r0 < 0 && IS_TYPE_L1(coloc_mbType) && colocPic.pRefIndex[LIST_1].get(iMbXy)[0] == 0 {
        mv_is_near_zero(colocPic.pMv[LIST_1].get(iMbXy)[0])
    } else {
        false
    }
}

/// Returns a 4-bit mask (bits 0..3 -> 8x8 corners 0, 3, 12, 15) indicating which
/// co-located 8x8 partitions have `colZeroFlag == 1` when `direct_8x8_inference_flag == 1`.
#[inline(never)]
fn coloc_zero_8x8_corners(colocPic: &SPicture, coloc_mbType: MbType, iMbXy: usize) -> u8 {
    const CORNERS: [usize; 4] = [0, 3, 12, 15];
    let ref0 = colocPic.pRefIndex[LIST_0].get(iMbXy);
    let r0 = [ref0[0], ref0[3], ref0[12], ref0[15]];
    let mut mask = 0u8;
    if r0[0] == 0 || r0[1] == 0 || r0[2] == 0 || r0[3] == 0 {
        let mv0 = colocPic.pMv[LIST_0].get(iMbXy);
        for (k, &idx) in CORNERS.iter().enumerate() {
            if r0[k] == 0 && mv_is_near_zero(mv0[idx]) {
                mask |= 1u8 << k;
            }
        }
    }
    if IS_TYPE_L1(coloc_mbType) && (r0[0] < 0 || r0[1] < 0 || r0[2] < 0 || r0[3] < 0) {
        let ref1 = colocPic.pRefIndex[LIST_1].get(iMbXy);
        let l1_cand = [
            r0[0] < 0 && ref1[0] == 0,
            r0[1] < 0 && ref1[3] == 0,
            r0[2] < 0 && ref1[12] == 0,
            r0[3] < 0 && ref1[15] == 0,
        ];
        if l1_cand[0] || l1_cand[1] || l1_cand[2] || l1_cand[3] {
            let mv1 = colocPic.pMv[LIST_1].get(iMbXy);
            for (k, &idx) in CORNERS.iter().enumerate() {
                if l1_cand[k] && mv_is_near_zero(mv1[idx]) {
                    mask |= 1u8 << k;
                }
            }
        }
    }
    mask
}

#[inline(never)]
fn write_spatial_direct_8x8_corners(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    iMbXy: usize,
    sub_type: SubMbType,
    iMvp: &[[i16; 2]; 2],
    ref_idx: &[i8; 2],
    zero_mask: u8,
) {
    const ORIGINS: [usize; 4] = [0, 2, 8, 10];
    *pCurDqLayer.grid.sub_mb_type.get_mut(iMbXy) = [sub_type; 4];
    *pCurDqLayer.grid.direct.get_mut(iMbXy) = [1; 16];
    *pDec.pRefIndex[LIST_0].get_mut(iMbXy) = [ref_idx[LIST_0]; 16];
    *pDec.pRefIndex[LIST_1].get_mut(iMbXy) = [ref_idx[LIST_1]; 16];
    *pCurDqLayer.grid.mvd[LIST_0].get_mut(iMbXy) = [[0; 2]; 16];
    *pCurDqLayer.grid.mvd[LIST_1].get_mut(iMbXy) = [[0; 2]; 16];
    let z0 = if ref_idx[LIST_0] == 0 {
        [0, 0]
    } else {
        iMvp[LIST_0]
    };
    let z1 = if ref_idx[LIST_1] == 0 {
        [0, 0]
    } else {
        iMvp[LIST_1]
    };
    let [dec_mv_l0, dec_mv_l1] = &mut pDec.pMv;
    let dst_l0 = dec_mv_l0.get_mut(iMbXy);
    let dst_l1 = dec_mv_l1.get_mut(iMbXy);
    for (k, &origin) in ORIGINS.iter().enumerate() {
        let is_zero = (zero_mask & (1u8 << k)) != 0;
        set_rect_mv(dst_l0, origin, if is_zero { z0 } else { iMvp[LIST_0] });
        set_rect_mv(dst_l1, origin, if is_zero { z1 } else { iMvp[LIST_1] });
    }
}

#[cold]
#[inline(never)]
fn fill_spatial_direct_mb_legacy(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    iMbXy: usize,
    sub_type: SubMbType,
    bIsLongRef: bool,
    iMvp: &[[i16; 2]; 2],
    ref_idx: &[i8; 2],
) {
    *pCurDqLayer.grid.sub_mb_type.get_mut(iMbXy) = [sub_type; 4];
    *pCurDqLayer.grid.direct.get_mut(iMbXy) = [1; 16];
    *pDec.pRefIndex[LIST_0].get_mut(iMbXy) = [ref_idx[LIST_0]; 16];
    *pDec.pRefIndex[LIST_1].get_mut(iMbXy) = [ref_idx[LIST_1]; 16];
    let (part_count, part_w) = if IS_SUB_4x4(sub_type) {
        (4i8, 1i8)
    } else {
        (
            g_ksInterBSubMbTypeInfo[0].iPartCount,
            g_ksInterBSubMbTypeInfo[0].iPartWidth,
        )
    };
    for i in 0..4 {
        FillSpatialDirect8x8Mv(
            pCurDqLayer,
            pDec,
            (i << 2) as i16,
            part_count,
            part_w,
            sub_type,
            bIsLongRef,
            iMvp,
            ref_idx,
            None,
            None,
        );
    }
}

/// Retrieves collocated macroblock parameters for spatial and temporal direct modes.
pub fn GetColocatedMb(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pDec: &SPicture,
    colocPic: Option<&SPicture>,
    mbType: &mut MbType,
    subMbType: &mut SubMbType,
) -> i32 {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;

    let curMbType = *pDec.pMbType.get(iMbXy);
    *mbType = curMbType;

    let Some(colocPic) = colocPic else {
        return ref_pic_lost_err();
    };

    let bDirect8x8InferenceFlag = pCtx
        .active_sps()
        .is_some_and(|sps| sps.bDirect8x8InferenceFlag);
    let (new_mb_type, new_sub_type, coloc_mbType) =
        classify_coloc_mb(curMbType, *colocPic.pMbType.get(iMbXy), bDirect8x8InferenceFlag);
    *mbType = new_mb_type;
    *subMbType = new_sub_type;

    populate_coloc_from_pic(
        pCurDqLayer,
        colocPic,
        iMbXy,
        IS_INTER_16x16(new_mb_type),
        coloc_mbType,
        bDirect8x8InferenceFlag,
    );

    ERR_NONE
}

#[inline(always)]
fn select_spatial_direct_mv(
    min_ref: i8,
    mv_a: [i16; 2],
    ref_a: i8,
    mv_b: [i16; 2],
    ref_b: i8,
    mv_c: [i16; 2],
    ref_c: i8,
) -> [i16; 2] {
    let ma = ref_a == min_ref;
    let mb = ref_b == min_ref;
    let mc = ref_c == min_ref;
    if (ma as u8) + (mb as u8) + (mc as u8) == 1 {
        if ma {
            mv_a
        } else if mb {
            mv_b
        } else {
            mv_c
        }
    } else {
        [
            WelsMedian(mv_a[0], mv_b[0], mv_c[0]),
            WelsMedian(mv_a[1], mv_b[1], mv_c[1]),
        ]
    }
}

/// Fast path for interior macroblocks whose left, top, and top-right neighbors
/// are all in the same slice (and have `ref_c != REF_NOT_AVAIL`). Intra
/// neighbors are masked branchlessly to `(REF_NOT_IN_LIST, [0, 0])` so only
/// true frame/slice boundaries hit `pred_spatial_direct_neighbors_slow`.
#[inline(always)]
fn try_pred_spatial_direct_interior(
    pCurDqLayer: &DqLayerState,
    pDec: &SPicture,
    iMbXy: usize,
) -> Option<([i8; 2], [[i16; 2]; 2])> {
    let iCurX = pCurDqLayer.iMbX;
    let iCurY = pCurDqLayer.iMbY;
    let iMbWidth = pCurDqLayer.iMbWidth;
    if !((iCurY > 0) & (iCurX > 0) & (iCurX < iMbWidth.saturating_sub(1))) {
        return None;
    }
    let mb_w = iMbWidth as usize;
    let top_xy = iMbXy.checked_sub(mb_w)?;
    let range = top_xy..=iMbXy;
    let &[s_top, s_rt, .., s_left, s_cur] =
        pCurDqLayer.grid.slice_idc.as_slice().get(range.clone())?
    else {
        return None;
    };
    if ((s_left ^ s_cur) | (s_top ^ s_cur) | (s_rt ^ s_cur)) != 0 {
        return None;
    }
    let &[t_top, t_rt, .., t_left, _] = pDec.pMbType.as_slice().get(range.clone())? else {
        return None;
    };
    let [r0_top, r0_rt, .., r0_left, _] = pDec.pRefIndex[LIST_0].as_slice().get(range.clone())?
    else {
        return None;
    };
    let [r1_top, r1_rt, .., r1_left, _] = pDec.pRefIndex[LIST_1].as_slice().get(range.clone())?
    else {
        return None;
    };
    let l_inter = IS_INTER(t_left);
    let t_inter = IS_INTER(t_top);
    let rt_inter = IS_INTER(t_rt);
    let r0_a = if l_inter { r0_left[3] } else { REF_NOT_IN_LIST };
    let r0_b = if t_inter { r0_top[12] } else { REF_NOT_IN_LIST };
    let r0_c = if rt_inter { r0_rt[12] } else { REF_NOT_IN_LIST };
    let r1_a = if l_inter { r1_left[3] } else { REF_NOT_IN_LIST };
    let r1_b = if t_inter { r1_top[12] } else { REF_NOT_IN_LIST };
    let r1_c = if rt_inter { r1_rt[12] } else { REF_NOT_IN_LIST };
    if (r0_c == REF_NOT_AVAIL) | (r1_c == REF_NOT_AVAIL) {
        return None;
    }
    // Treating i8 as u8 puts non-negative refs (0..=127) below all negative
    // sentinels (128..=255), matching `WELS_MIN_POSITIVE` modulo collapsing
    // all-negative results to `REF_NOT_IN_LIST`.
    let min0 = (r0_a as u8).min(r0_b as u8).min(r0_c as u8) as i8;
    let (ref0, mv0) = if min0 < 0 {
        (REF_NOT_IN_LIST, [0, 0])
    } else {
        let [m0_top, m0_rt, .., m0_left, _] = pDec.pMv[LIST_0].as_slice().get(range.clone())?
        else {
            return None;
        };
        let ma = if l_inter { m0_left[3] } else { [0, 0] };
        let mb = if t_inter { m0_top[12] } else { [0, 0] };
        let mc = if rt_inter { m0_rt[12] } else { [0, 0] };
        (min0, select_spatial_direct_mv(min0, ma, r0_a, mb, r0_b, mc, r0_c))
    };
    let min1 = (r1_a as u8).min(r1_b as u8).min(r1_c as u8) as i8;
    let (ref1, mv1) = if min1 < 0 {
        (REF_NOT_IN_LIST, [0, 0])
    } else {
        let [m1_top, m1_rt, .., m1_left, _] = pDec.pMv[LIST_1].as_slice().get(range)? else {
            return None;
        };
        let ma = if l_inter { m1_left[3] } else { [0, 0] };
        let mb = if t_inter { m1_top[12] } else { [0, 0] };
        let mc = if rt_inter { m1_rt[12] } else { [0, 0] };
        (min1, select_spatial_direct_mv(min1, ma, r1_a, mb, r1_b, mc, r1_c))
    };
    Some(([ref0, ref1], [mv0, mv1]))
}

#[cold]
#[inline(never)]
fn pred_spatial_direct_neighbors_slow(
    pCurDqLayer: &DqLayerState,
    pDec: &SPicture,
) -> (u64, u16) {
    let iCurXy = pCurDqLayer.iMbXyIndex;
    let iCurX = pCurDqLayer.iMbX;
    let iCurY = pCurDqLayer.iMbY;
    let iMbWidth = pCurDqLayer.iMbWidth;
    let slice_idc = &pCurDqLayer.grid.slice_idc;
    let mb_types = &pDec.pMbType;
    let iCurSliceIdc = *slice_idc.get(iCurXy as usize);

    let mut bLeftAvail = false;
    let mut bTopAvail = false;
    let mut bRightTopAvail = false;
    let mut bLeftTopAvail = false;
    let mut iLeftXy = 0usize;
    let mut iTopXy = 0usize;
    let mut iRightTopXy = 0usize;
    let mut iLeftTopXy = 0usize;

    if iCurX != 0 {
        iLeftXy = (iCurXy - 1) as usize;
        bLeftAvail = *slice_idc.get(iLeftXy) == iCurSliceIdc;
    }
    if iCurY != 0 {
        let top = iCurXy - iMbWidth;
        iTopXy = top as usize;
        bTopAvail = *slice_idc.get(iTopXy) == iCurSliceIdc;
        if iCurX != 0 {
            iLeftTopXy = (top - 1) as usize;
            bLeftTopAvail = *slice_idc.get(iLeftTopXy) == iCurSliceIdc;
        }
        if iCurX != iMbWidth - 1 {
            iRightTopXy = (top + 1) as usize;
            bRightTopAvail = *slice_idc.get(iRightTopXy) == iCurSliceIdc;
        }
    }

    let left_inter = bLeftAvail && IS_INTER(*mb_types.get(iLeftXy));
    let top_inter = bTopAvail && IS_INTER(*mb_types.get(iTopXy));
    let rt_inter = bRightTopAvail && IS_INTER(*mb_types.get(iRightTopXy));
    let lt_inter = bLeftTopAvail && IS_INTER(*mb_types.get(iLeftTopXy));
    let rt_default_ref = if bRightTopAvail {
        REF_NOT_IN_LIST
    } else {
        REF_NOT_AVAIL
    };

    let mut out_ref = [REF_NOT_IN_LIST; 2];
    let mut out_mv = [[0i16; 2]; 2];
    for listIdx in 0..2 {
        let mvs = &pDec.pMv[listIdx];
        let refs = &pDec.pRefIndex[listIdx];
        let (mv_a, ref_a) = if left_inter {
            (mvs.get(iLeftXy)[3], refs.get(iLeftXy)[3])
        } else {
            ([0, 0], REF_NOT_IN_LIST)
        };
        let (mv_b, ref_b) = if top_inter {
            (mvs.get(iTopXy)[12], refs.get(iTopXy)[12])
        } else {
            ([0, 0], REF_NOT_IN_LIST)
        };
        let (mut mv_c, mut ref_c) = if rt_inter {
            (mvs.get(iRightTopXy)[12], refs.get(iRightTopXy)[12])
        } else {
            ([0, 0], rt_default_ref)
        };
        if ref_c == REF_NOT_AVAIL {
            if lt_inter {
                mv_c = mvs.get(iLeftTopXy)[15];
                ref_c = refs.get(iLeftTopXy)[15];
            } else {
                mv_c = [0, 0];
            }
        }
        let min_ref = (ref_a as u8).min(ref_b as u8).min(ref_c as u8) as i8;
        if min_ref >= 0 {
            out_ref[listIdx] = min_ref;
            out_mv[listIdx] =
                select_spatial_direct_mv(min_ref, mv_a, ref_a, mv_b, ref_b, mv_c, ref_c);
        }
    }
    let packed_mv = (out_mv[0][0] as u16 as u64)
        | ((out_mv[0][1] as u16 as u64) << 16)
        | ((out_mv[1][0] as u16 as u64) << 32)
        | ((out_mv[1][1] as u16 as u64) << 48);
    let packed_ref = (out_ref[0] as u8 as u16) | ((out_ref[1] as u8 as u16) << 8);
    (packed_mv, packed_ref)
}

/// Derives motion predictors and reference indices for B-slice spatial direct mode.
pub fn PredMvBDirectSpatial(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    iMvp: &mut [[i16; 2]; 2],
    ref_idx: &mut [i8; 2],
    subMbType: &mut SubMbType,
) -> i32 {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let curMbType = *pDec.pMbType.get(iMbXy);

    let Some(colocPic) = pRefs.resolve(pCtx.ref_id(LIST_1, 0), Some(&*pDec)) else {
        return ref_pic_lost_err();
    };
    let coloc_raw_type = *colocPic.pMbType.get(iMbXy);
    let bIsLongRef = colocPic.bIsLongRef;

    let (mut out_ref, mut out_mv) =
        match try_pred_spatial_direct_interior(pCurDqLayer, &*pDec, iMbXy) {
            Some(pair) => pair,
            None => {
                let (pmv, pref) = pred_spatial_direct_neighbors_slow(pCurDqLayer, &*pDec);
                (
                    [pref as u8 as i8, (pref >> 8) as u8 as i8],
                    [
                        [pmv as u16 as i16, (pmv >> 16) as u16 as i16],
                        [(pmv >> 32) as u16 as i16, (pmv >> 48) as u16 as i16],
                    ],
                )
            }
        };

    let bSkipOrDirect = IS_SKIP(curMbType) || IS_DIRECT(curMbType);
    let direct_8x8_inf = pCtx
        .active_sps()
        .is_some_and(|sps| sps.bDirect8x8InferenceFlag);
    let (mut mbType, mut sub_type, coloc_mbType) =
        classify_coloc_mb(curMbType, coloc_raw_type, direct_8x8_inf);

    // The macroblock-level flags are cleared only under bSkipOrDirect. For B_Skip and
    // B_Direct_16x16 every sub-block is direct, so the macroblock word is the direct result.
    // This function also runs for a B_8x8 with at least one B_Direct_8x8 sub-block, where it
    // derives those sub-blocks only and the macroblock word (g_ksInterBMbTypeInfo[22]:
    // MB_TYPE_8x8 | P0L0 | P0L1 | P1L0 | P1L1) is the union over all four - an explicit
    // B_L1_8x8 beside an L0-only direct sub-block still uses list 1 - and GetColocatedMb()
    // trusts that word when this picture is later some other picture's co-located picture
    // (8.4.1.2.1), where the colZero test of 8.4.1.2.2 and the fallback of 8.4.1.2.3 read it.
    // The per-4x4 reference indices still decide per block: the parsers write REF_NOT_IN_LIST
    // into the unused list of every explicit sub-block. IS_Inter_8x8(mbType) cannot serve as
    // the discriminator, because GetColocatedMb() ORs the direct shape into mbType, so a
    // B_Direct_16x16 over an 8x8-partitioned co-located macroblock carries MB_TYPE_8x8 here
    // too. The subMbType clears are unconditional: that word is what the direct sub-blocks
    // themselves get.
    if out_ref[LIST_0] <= REF_NOT_IN_LIST && out_ref[LIST_1] <= REF_NOT_IN_LIST {
        out_ref = [0, 0];
    } else if out_ref[LIST_1] < 0 {
        if bSkipOrDirect {
            mbType &= !MB_TYPE_L1;
        }
        sub_type &= !MB_TYPE_L1;
    } else if out_ref[LIST_0] < 0 {
        if bSkipOrDirect {
            mbType &= !MB_TYPE_L0;
        }
        sub_type &= !MB_TYPE_L0;
    }
    *ref_idx = out_ref;
    *subMbType = sub_type;

    let is_16x16 = IS_INTER_16x16(mbType);
    let need_coloc = !IS_INTRA(coloc_mbType)
        && !bIsLongRef
        && ((out_ref[LIST_0] == 0 && out_mv[LIST_0] != [0, 0])
            || (out_ref[LIST_1] == 0 && out_mv[LIST_1] != [0, 0]));

    // Finish all reads from `colocPic` before mutating `pDec` (valid even when
    // `colocPic` aliases `pDec`). Skip populating `pCurDqLayer.iColoc*` on
    // `bSkipOrDirect` because no caller reads it once `PredMvBDirectSpatial`
    // writes the full macroblock's motion info.
    if !bSkipOrDirect {
        populate_coloc_from_pic(
            pCurDqLayer,
            colocPic,
            iMbXy,
            is_16x16,
            coloc_mbType,
            direct_8x8_inf,
        );
    }
    let mut zero_mask = 0u8;
    let mut use_legacy_8x8 = false;
    if need_coloc {
        if is_16x16 {
            if coloc_16x16_is_zero(colocPic, coloc_mbType, iMbXy) {
                if out_ref[LIST_0] == 0 {
                    out_mv[LIST_0] = [0, 0];
                }
                if out_ref[LIST_1] == 0 {
                    out_mv[LIST_1] = [0, 0];
                }
            }
        } else if bSkipOrDirect {
            if direct_8x8_inf {
                zero_mask = coloc_zero_8x8_corners(colocPic, coloc_mbType, iMbXy);
            } else {
                populate_coloc_from_pic(pCurDqLayer, colocPic, iMbXy, false, coloc_mbType, false);
                use_legacy_8x8 = true;
            }
        }
    }

    *iMvp = out_mv;
    *pDec.pMbType.get_mut(iMbXy) = mbType;
    if !is_16x16 && !bSkipOrDirect {
        return ERR_NONE;
    }
    if is_16x16 || (zero_mask == 0 && !use_legacy_8x8) {
        if !is_16x16 {
            *pCurDqLayer.grid.sub_mb_type.get_mut(iMbXy) = [sub_type; 4];
        }
        *pCurDqLayer.grid.direct.get_mut(iMbXy) = [1; 16];
        *pDec.pRefIndex[LIST_0].get_mut(iMbXy) = [out_ref[LIST_0]; 16];
        *pDec.pRefIndex[LIST_1].get_mut(iMbXy) = [out_ref[LIST_1]; 16];
        *pDec.pMv[LIST_0].get_mut(iMbXy) = [out_mv[LIST_0]; 16];
        *pDec.pMv[LIST_1].get_mut(iMbXy) = [out_mv[LIST_1]; 16];
        *pCurDqLayer.grid.mvd[LIST_0].get_mut(iMbXy) = [[0; 2]; 16];
        *pCurDqLayer.grid.mvd[LIST_1].get_mut(iMbXy) = [[0; 2]; 16];
    } else if !use_legacy_8x8 {
        write_spatial_direct_8x8_corners(
            pCurDqLayer,
            pDec,
            iMbXy,
            sub_type,
            &out_mv,
            &out_ref,
            zero_mask,
        );
    } else {
        fill_spatial_direct_mb_legacy(
            pCurDqLayer,
            pDec,
            iMbXy,
            sub_type,
            bIsLongRef,
            &out_mv,
            &out_ref,
        );
    }

    ERR_NONE
}

/// Derives motion predictors for B-slice temporal direct mode using POC distance scaling.
pub fn PredBDirectTemporal(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    iMvp: &mut [[i16; 2]; 2],
    ref_idx: &mut [i8; 2],
    subMbType: &mut SubMbType,
) -> i32 {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let curMbType = *pDec.pMbType.get(iMbXy);
    let bSkipOrDirect = IS_SKIP(curMbType) || IS_DIRECT(curMbType);

    let mut mbType: MbType = 0;
    let colocPicForMb = pRefs.resolve(pCtx.ref_id(LIST_1, 0), Some(&*pDec));
    let ret = GetColocatedMb(
        pCtx,
        pCurDqLayer,
        &*pDec,
        colocPicForMb,
        &mut mbType,
        subMbType,
    );
    if ret != ERR_NONE {
        return ret;
    }

    *pDec.pMbType.get_mut(iMbXy) = mbType;
    let pMvd = [0i16; 2];
    let ref0Count = std::cmp::min(
        pCurDqLayer
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .uiRefCount[LIST_0],
        pCtx.sRefPic.uiRefCount[LIST_0] as i32,
    );

    if IS_INTER_16x16(mbType) {
        ref_idx[LIST_0] = 0;
        ref_idx[LIST_1] = 0;
        UpdateP16x16DirectCabac(pCurDqLayer);
        UpdateP16x16RefIdx(pCurDqLayer, &mut *pDec, LIST_1 as i32, ref_idx[LIST_1]);
        *iMvp = [[0, 0]; 2];
        if pCurDqLayer.iColocIntra[0] != 0 {
            UpdateP16x16MotionOnly(pCurDqLayer, &mut *pDec, LIST_0 as i32, &iMvp[LIST_0]);
            UpdateP16x16MotionOnly(pCurDqLayer, &mut *pDec, LIST_1 as i32, &iMvp[LIST_1]);
            UpdateP16x16RefIdx(pCurDqLayer, &mut *pDec, LIST_0 as i32, ref_idx[LIST_0]);
        } else {
            ref_idx[LIST_0] = 0;
            let colocRefIndexL0 = pCurDqLayer.iColocRefIndex[LIST_0][0];
            let colocList = if colocRefIndexL0 >= 0 {
                ref_idx[LIST_0] =
                    MapColToList0(pCtx, pRefs, Some(&*pDec), colocRefIndexL0, ref0Count);
                LIST_0
            } else {
                LIST_1
            };
            let mv = pCurDqLayer.iColocMv[colocList][0];
            UpdateP16x16RefIdx(pCurDqLayer, &mut *pDec, LIST_0 as i32, ref_idx[LIST_0]);

            let scale = pCurDqLayer.sLayerInfo.sSliceInLayer.iMvScale[LIST_0]
                [ref_idx[LIST_0] as usize] as i32;
            iMvp[LIST_0][0] = ((scale * (mv[0] as i32) + 128) >> 8) as i16;
            iMvp[LIST_0][1] = ((scale * (mv[1] as i32) + 128) >> 8) as i16;
            UpdateP16x16MotionOnly(pCurDqLayer, &mut *pDec, LIST_0 as i32, &iMvp[LIST_0]);
            iMvp[LIST_1][0] = iMvp[LIST_0][0].wrapping_sub(mv[0]);
            iMvp[LIST_1][1] = iMvp[LIST_0][1].wrapping_sub(mv[1]);
            UpdateP16x16MotionOnly(pCurDqLayer, &mut *pDec, LIST_1 as i32, &iMvp[LIST_1]);
        }
        UpdateP16x16MvdCabac(pCurDqLayer, &pMvd, LIST_0 as i32);
        UpdateP16x16MvdCabac(pCurDqLayer, &pMvd, LIST_1 as i32);
    } else {
        if bSkipOrDirect {
            let mut pSubPartCount = [0i8; 4];
            let mut pPartW = [0i8; 4];
            for i in 0..4 {
                let iIdx8 = (i << 2) as i16;
                let iScan4Idx = g_kuiScan4[iIdx8 as usize] as usize;
                pCurDqLayer.grid.sub_mb_type.get_mut(iMbXy)[i as usize] = *subMbType;
                let mut colocList = LIST_0;

                ref_idx[LIST_1] = 0;
                UpdateP8x8RefIdxCabac(
                    pCurDqLayer,
                    &mut *pDec,
                    iIdx8 as i32,
                    ref_idx[LIST_1],
                    LIST_1 as i8,
                );
                if pCurDqLayer.iColocIntra[iScan4Idx] != 0 {
                    ref_idx[LIST_0] = 0;
                    UpdateP8x8RefIdxCabac(
                        pCurDqLayer,
                        &mut *pDec,
                        iIdx8 as i32,
                        ref_idx[LIST_0],
                        LIST_0 as i8,
                    );
                    *iMvp = [[0, 0]; 2];
                } else {
                    ref_idx[LIST_0] = 0;
                    let colocRefIndexL0 = pCurDqLayer.iColocRefIndex[LIST_0][iScan4Idx];
                    if colocRefIndexL0 >= 0 {
                        ref_idx[LIST_0] =
                            MapColToList0(pCtx, pRefs, Some(&*pDec), colocRefIndexL0, ref0Count);
                    } else {
                        colocList = LIST_1;
                    }
                    UpdateP8x8RefIdxCabac(
                        pCurDqLayer,
                        &mut *pDec,
                        iIdx8 as i32,
                        ref_idx[LIST_0],
                        LIST_0 as i8,
                    );
                }
                UpdateP8x8DirectCabac(pCurDqLayer, iIdx8 as i32);

                pSubPartCount[i as usize] = g_ksInterBSubMbTypeInfo[0].iPartCount;
                pPartW[i as usize] = g_ksInterBSubMbTypeInfo[0].iPartWidth;

                if IS_SUB_4x4(*subMbType) {
                    pSubPartCount[i as usize] = 4;
                    pPartW[i as usize] = 1;
                }
                FillTemporalDirect8x8Mv(
                    pCurDqLayer,
                    &mut *pDec,
                    iIdx8,
                    pSubPartCount[i as usize],
                    pPartW[i as usize],
                    *subMbType,
                    ref_idx,
                    colocList,
                    None,
                    None,
                );
            }
        }
    }
    ret
}

/// Maps collocated reference picture list 0 index into the current picture's List 0 reference list.
pub fn MapColToList0(
    pCtx: &mut SliceCtx<'_>,
    pRefs: PicRefs<'_>,
    pDec: Option<&SPicture>,
    colocRefIndexL0: i8,
    ref0Count: i32,
) -> i8 {
    if (*pCtx.iErrorCode & dsRefLost) == dsRefLost {
        return 0;
    }
    let pic1 = pRefs.resolve(pCtx.ref_id(LIST_1, 0), pDec);
    if let Some(pic1) = pic1.filter(|_| (colocRefIndexL0 as usize) < 17) {
        // The one resolution in the decode path whose handle comes out of another
        // picture rather than out of the context: the colocated picture's own list-0 entry.
        let ref_pic = pRefs.resolve(pic1.pRefPic[LIST_0][colocRefIndexL0 as usize], pDec);
        if let Some(ref_pic) = ref_pic {
            let iFramePoc = ref_pic.iFramePoc;
            for i in 0..ref0Count {
                let ref0 = pRefs.resolve(pCtx.ref_id(LIST_0, i as usize), pDec);
                if ref0.is_some_and(|r| r.iFramePoc == iFramePoc) {
                    return i as i8;
                }
            }
        }
    }
    0
}

// ============================================================================
// Macroblock Motion Cache & Buffer Update Routines
// ============================================================================

/// Updates motion vector and reference index cache for a 16x16 macroblock.
#[inline(always)]
pub fn UpdateP16x16MotionInfo(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    listIdx: usize,
    iRef: i8,
    iMVs: &[i16; 2],
) {
    let kiMV = *iMVs;
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;

    *pDec.pRefIndex[listIdx].get_mut(iMbXy) = [iRef; 16];
    *pDec.pMv[listIdx].get_mut(iMbXy) = [kiMV; 16];
}

/// Updates reference index cache for a 16x16 macroblock.
#[inline(always)]
pub fn UpdateP16x16RefIdx(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    listIdx: i32,
    iRef: i8,
) {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;

    *pDec.pRefIndex[listIdx as usize].get_mut(iMbXy) = [iRef; 16];
}

/// Updates motion vector only cache for a 16x16 macroblock.
#[inline(always)]
pub fn UpdateP16x16MotionOnly(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    listIdx: i32,
    iMVs: &[i16; 2],
) {
    let kiMV = *iMVs;
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;

    *pDec.pMv[listIdx as usize].get_mut(iMbXy) = [kiMV; 16];
}

/// Updates reference index and motion vector caches for a 16x8 macroblock partition.
#[inline(always)]
pub fn UpdateP16x8MotionInfo(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    iMotionVector: &mut [[[i16; 2]; 30]; LIST_A],
    iRefIndex: &mut [[i8; 30]; LIST_A],
    listIdx: usize,
    mut iPartIdx: usize,
    iRef: i8,
    iMVs: &[i16; 2],
) {
    let kiMV = *iMVs;
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let ref_ptr = pDec.pRefIndex[listIdx].get_mut(iMbXy);
    let mv_ptr = pDec.pMv[listIdx].get_mut(iMbXy);
    let ref_cache_ptr = &mut iRefIndex[listIdx];
    let mv_cache_ptr = &mut iMotionVector[listIdx];

    for _ in 0..2 {
        let kuiScan4Idx = g_kuiScan4[iPartIdx] as usize;
        let kuiScan4IdxPlus4 = 4 + kuiScan4Idx;
        let kuiCacheIdx = g_kuiCache30ScanIdx[iPartIdx] as usize;
        let kuiCacheIdxPlus6 = 6 + kuiCacheIdx;

        ref_ptr[kuiScan4Idx] = iRef;
        ref_ptr[kuiScan4Idx + 1] = iRef;
        ref_ptr[kuiScan4IdxPlus4] = iRef;
        ref_ptr[kuiScan4IdxPlus4 + 1] = iRef;

        mv_ptr[kuiScan4Idx] = kiMV;
        mv_ptr[1 + kuiScan4Idx] = kiMV;
        mv_ptr[kuiScan4IdxPlus4] = kiMV;
        mv_ptr[1 + kuiScan4IdxPlus4] = kiMV;

        ref_cache_ptr[kuiCacheIdx] = iRef;
        ref_cache_ptr[kuiCacheIdx + 1] = iRef;
        ref_cache_ptr[kuiCacheIdxPlus6] = iRef;
        ref_cache_ptr[kuiCacheIdxPlus6 + 1] = iRef;

        mv_cache_ptr[kuiCacheIdx] = kiMV;
        mv_cache_ptr[1 + kuiCacheIdx] = kiMV;
        mv_cache_ptr[kuiCacheIdxPlus6] = kiMV;
        mv_cache_ptr[1 + kuiCacheIdxPlus6] = kiMV;

        iPartIdx += 4;
    }
}

/// Updates reference index and motion vector caches for an 8x16 macroblock partition.
#[inline(always)]
pub fn UpdateP8x16MotionInfo(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    iMotionVector: &mut [[[i16; 2]; 30]; LIST_A],
    iRefIndex: &mut [[i8; 30]; LIST_A],
    listIdx: usize,
    mut iPartIdx: usize,
    iRef: i8,
    iMVs: &[i16; 2],
) {
    let kiMV = *iMVs;
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let ref_ptr = pDec.pRefIndex[listIdx].get_mut(iMbXy);
    let mv_ptr = pDec.pMv[listIdx].get_mut(iMbXy);
    let ref_cache_ptr = &mut iRefIndex[listIdx];
    let mv_cache_ptr = &mut iMotionVector[listIdx];

    for _ in 0..2 {
        let kuiScan4Idx = g_kuiScan4[iPartIdx] as usize;
        let kuiCacheIdx = g_kuiCache30ScanIdx[iPartIdx] as usize;
        let kuiScan4IdxPlus4 = 4 + kuiScan4Idx;
        let kuiCacheIdxPlus6 = 6 + kuiCacheIdx;

        ref_ptr[kuiScan4Idx] = iRef;
        ref_ptr[kuiScan4Idx + 1] = iRef;
        ref_ptr[kuiScan4IdxPlus4] = iRef;
        ref_ptr[kuiScan4IdxPlus4 + 1] = iRef;

        mv_ptr[kuiScan4Idx] = kiMV;
        mv_ptr[1 + kuiScan4Idx] = kiMV;
        mv_ptr[kuiScan4IdxPlus4] = kiMV;
        mv_ptr[1 + kuiScan4IdxPlus4] = kiMV;

        ref_cache_ptr[kuiCacheIdx] = iRef;
        ref_cache_ptr[kuiCacheIdx + 1] = iRef;
        ref_cache_ptr[kuiCacheIdxPlus6] = iRef;
        ref_cache_ptr[kuiCacheIdxPlus6 + 1] = iRef;

        mv_cache_ptr[kuiCacheIdx] = kiMV;
        mv_cache_ptr[1 + kuiCacheIdx] = kiMV;
        mv_cache_ptr[kuiCacheIdxPlus6] = kiMV;
        mv_cache_ptr[1 + kuiCacheIdxPlus6] = kiMV;

        iPartIdx += 8;
    }
}

/// Updates reference index cache for an 8x8 macroblock partition.
#[inline(always)]
pub fn Update8x8RefIdx(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    iPartIdx: i16,
    listIdx: usize,
    iRef: i8,
) {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let iScan4Idx = g_kuiScan4[iPartIdx as usize] as usize;
    let pDecRef = pDec.pRefIndex[listIdx].get_mut(iMbXy);
    pDecRef[iScan4Idx] = iRef;
    pDecRef[iScan4Idx + 1] = iRef;
    pDecRef[iScan4Idx + 4] = iRef;
    pDecRef[iScan4Idx + 5] = iRef;
}

// ============================================================================
// CABAC Cache Update Helpers
// ============================================================================

pub use crate::decoder::parse_mb_syn_cabac::UpdateP8x8RefIdxCabac;

#[inline(always)]
pub fn UpdateP8x8DirectCabac(pCurDqLayer: &mut DqLayerState, iPartIdx: i32) {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let iScan4Idx = g_kuiScan4[iPartIdx as usize] as usize;
    {
        let direct_ptr = pCurDqLayer.grid.direct.get_mut(iMbXy);
        direct_ptr[iScan4Idx] = 1;
        direct_ptr[iScan4Idx + 1] = 1;
        direct_ptr[iScan4Idx + 4] = 1;
        direct_ptr[iScan4Idx + 5] = 1;
    }
}

#[inline(always)]
pub fn UpdateP16x16DirectCabac(pCurDqLayer: &mut DqLayerState) {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    *pCurDqLayer.grid.direct.get_mut(iMbXy) = [1; 16];
}

#[inline(always)]
pub fn UpdateP16x16MvdCabac(pCurDqLayer: &mut DqLayerState, pMvd: &[i16; 2], iListIdx: i32) {
    let kMvd = *pMvd;
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    *pCurDqLayer.grid.mvd[iListIdx as usize].get_mut(iMbXy) = [kMvd; 16];
}

// ============================================================================
// Direct 8x8 Motion Vector Fill Routines
// ============================================================================

/// Populates motion vectors and clears MVDs for spatial direct 8x8 and 4x4 sub-partitions.
pub fn FillSpatialDirect8x8Mv(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    iIdx8: i16,
    iPartCount: i8,
    iPartW: i8,
    subMbType: SubMbType,
    bIsLongRef: bool,
    pMvDirect: &[[i16; 2]; 2],
    iRef: &[i8; 2],
    mut pMotionVector: Option<&mut [[[i16; 2]; 30]; LIST_A]>,
    mut pMvdCache: Option<&mut [[[i16; 2]; 30]; LIST_A]>,
) {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let check_col_zero = pMvDirect[LIST_0] != [0, 0] || pMvDirect[LIST_1] != [0, 0];

    for j in 0..iPartCount as i32 {
        let iPartIdx = (iIdx8 as i32 + j * iPartW as i32) as usize;
        let iScan4Idx = g_kuiScan4[iPartIdx] as usize;
        let iColocIdx = iScan4Idx;
        let iCacheIdx = g_kuiCache30ScanIdx[iPartIdx] as usize;

        let mut mv_l0 = pMvDirect[LIST_0];
        let mut mv_l1 = pMvDirect[LIST_1];

        if check_col_zero {
            let uiColZeroFlag = (0 == pCurDqLayer.iColocIntra[iColocIdx])
                && !bIsLongRef
                && (pCurDqLayer.iColocRefIndex[LIST_0][iColocIdx] == 0
                    || (pCurDqLayer.iColocRefIndex[LIST_0][iColocIdx] < 0
                        && pCurDqLayer.iColocRefIndex[LIST_1][iColocIdx] == 0));
            if uiColZeroFlag {
                let colocList = if 0 == pCurDqLayer.iColocRefIndex[LIST_0][iColocIdx] {
                    LIST_0
                } else {
                    LIST_1
                };
                let mv = pCurDqLayer.iColocMv[colocList][iColocIdx];
                if (mv[0] as i32 + 1) as u32 <= 2 && (mv[1] as i32 + 1) as u32 <= 2 {
                    if iRef[LIST_0] == 0 {
                        mv_l0 = [0, 0];
                    }
                    if iRef[LIST_1] == 0 {
                        mv_l1 = [0, 0];
                    }
                }
            }
        }

        if IS_SUB_8x8(subMbType) {
            {
                let dec_mv_l0 = pDec.pMv[LIST_0].get_mut(iMbXy);
                dec_mv_l0[iScan4Idx] = mv_l0;
                dec_mv_l0[iScan4Idx + 1] = mv_l0;
                dec_mv_l0[iScan4Idx + 4] = mv_l0;
                dec_mv_l0[iScan4Idx + 4 + 1] = mv_l0;

                let dec_mv_l1 = pDec.pMv[LIST_1].get_mut(iMbXy);
                dec_mv_l1[iScan4Idx] = mv_l1;
                dec_mv_l1[iScan4Idx + 1] = mv_l1;
                dec_mv_l1[iScan4Idx + 4] = mv_l1;
                dec_mv_l1[iScan4Idx + 4 + 1] = mv_l1;
            }
            {
                let mvd_l0 = pCurDqLayer.grid.mvd[LIST_0].get_mut(iMbXy);
                mvd_l0[iScan4Idx] = [0, 0];
                mvd_l0[iScan4Idx + 1] = [0, 0];
                mvd_l0[iScan4Idx + 4] = [0, 0];
                mvd_l0[iScan4Idx + 4 + 1] = [0, 0];

                let mvd_l1 = pCurDqLayer.grid.mvd[LIST_1].get_mut(iMbXy);
                mvd_l1[iScan4Idx] = [0, 0];
                mvd_l1[iScan4Idx + 1] = [0, 0];
                mvd_l1[iScan4Idx + 4] = [0, 0];
                mvd_l1[iScan4Idx + 4 + 1] = [0, 0];
            }
            if let Some(pMotionVector) = pMotionVector.as_deref_mut() {
                let mv_cache_l0 = &mut pMotionVector[LIST_0];
                mv_cache_l0[iCacheIdx] = mv_l0;
                mv_cache_l0[iCacheIdx + 1] = mv_l0;
                mv_cache_l0[iCacheIdx + 6] = mv_l0;
                mv_cache_l0[iCacheIdx + 6 + 1] = mv_l0;

                let mv_cache_l1 = &mut pMotionVector[LIST_1];
                mv_cache_l1[iCacheIdx] = mv_l1;
                mv_cache_l1[iCacheIdx + 1] = mv_l1;
                mv_cache_l1[iCacheIdx + 6] = mv_l1;
                mv_cache_l1[iCacheIdx + 6 + 1] = mv_l1;
            }
            if let Some(pMvdCache) = pMvdCache.as_deref_mut() {
                let mvd_cache_l0 = &mut pMvdCache[LIST_0];
                mvd_cache_l0[iCacheIdx] = [0, 0];
                mvd_cache_l0[iCacheIdx + 1] = [0, 0];
                mvd_cache_l0[iCacheIdx + 6] = [0, 0];
                mvd_cache_l0[iCacheIdx + 6 + 1] = [0, 0];

                let mvd_cache_l1 = &mut pMvdCache[LIST_1];
                mvd_cache_l1[iCacheIdx] = [0, 0];
                mvd_cache_l1[iCacheIdx + 1] = [0, 0];
                mvd_cache_l1[iCacheIdx + 6] = [0, 0];
                mvd_cache_l1[iCacheIdx + 6 + 1] = [0, 0];
            }
        } else {
            pDec.pMv[LIST_0].get_mut(iMbXy)[iScan4Idx] = mv_l0;
            pDec.pMv[LIST_1].get_mut(iMbXy)[iScan4Idx] = mv_l1;
            {
                pCurDqLayer.grid.mvd[LIST_0].get_mut(iMbXy)[iScan4Idx] = [0, 0];
                pCurDqLayer.grid.mvd[LIST_1].get_mut(iMbXy)[iScan4Idx] = [0, 0];
            }
            if let Some(pMotionVector) = pMotionVector.as_deref_mut() {
                pMotionVector[LIST_0][iCacheIdx] = mv_l0;
                pMotionVector[LIST_1][iCacheIdx] = mv_l1;
            }
            if let Some(pMvdCache) = pMvdCache.as_deref_mut() {
                pMvdCache[LIST_0][iCacheIdx] = [0, 0];
                pMvdCache[LIST_1][iCacheIdx] = [0, 0];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safe::mb_grid::{MbArray, MbDims};

    fn make_pic(dims: MbDims) -> SPicture {
        let mut pic = SPicture::default();
        pic.pMbType = MbArray::new(dims, 0);
        pic.pMv = [MbArray::new(dims, [[0; 2]; 16]), MbArray::new(dims, [[0; 2]; 16])];
        pic.pRefIndex = [MbArray::new(dims, [0; 16]), MbArray::new(dims, [0; 16])];
        pic
    }

    fn unpack_slow(packed: (u64, u16)) -> ([i8; 2], [[i16; 2]; 2]) {
        let (pmv, pref) = packed;
        (
            [pref as u8 as i8, (pref >> 8) as u8 as i8],
            [
                [pmv as u16 as i16, (pmv >> 16) as u16 as i16],
                [(pmv >> 32) as u16 as i16, (pmv >> 48) as u16 as i16],
            ],
        )
    }

    #[test]
    fn spatial_direct_min_positive_matches_unsigned() {
        let vals = [-128i8, -64, -2, -1, 0, 1, 2, 15, 127];
        for &a in &vals {
            for &b in &vals {
                for &c in &vals {
                    let legacy = WELS_MIN_POSITIVE(a, WELS_MIN_POSITIVE(b, c));
                    let legacy_norm = if legacy < 0 { REF_NOT_IN_LIST } else { legacy };
                    let fast = (a as u8).min(b as u8).min(c as u8) as i8;
                    let fast_norm = if fast < 0 { REF_NOT_IN_LIST } else { fast };
                    assert_eq!(fast_norm, legacy_norm, "a={a} b={b} c={c}");
                }
            }
        }
    }

    #[test]
    fn spatial_direct_interior_matches_slow_path() {
        let dims = MbDims::new(4, 3);
        let mut dq = DqLayerState::for_grid(dims);
        dq.iMbWidth = 4;
        let mut pic = make_pic(dims);
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            seed
        };

        // Borders and i32::MIN width return None without panicking.
        for &(x, y, w) in &[(0, 0, 4), (0, 1, 4), (1, 0, 4), (3, 1, 4), (1, 1, i32::MIN)] {
            dq.iMbX = x;
            dq.iMbY = y;
            dq.iMbWidth = w;
            dq.iMbXyIndex = y * 4 + x;
            assert!(try_pred_spatial_direct_interior(&dq, &pic, dq.iMbXyIndex as usize).is_none());
        }
        dq.iMbWidth = 4;

        let types = [
            MB_TYPE_INTRA4x4,
            MB_TYPE_16x16,
            MB_TYPE_8x8,
            MB_TYPE_SKIP,
            MB_TYPE_DIRECT,
        ];
        let refs = [REF_NOT_AVAIL, REF_NOT_IN_LIST, 0, 1, 2, 31];
        let mvs: [[i16; 2]; 7] = [
            [0, 0],
            [1, -1],
            [-2, 2],
            [i16::MIN, i16::MAX],
            [i16::MAX, i16::MIN],
            [17, -42],
            [-100, 300],
        ];
        let mut fast_hits = 0usize;
        for _ in 0..500 {
            let (x, y) = (1 + (next() % 2) as i32, 1 + (next() % 2) as i32);
            let xy = (y * 4 + x) as usize;
            dq.iMbX = x;
            dq.iMbY = y;
            dq.iMbXyIndex = xy as i32;
            let cur_s = (next() % 2) as i32;
            *dq.grid.slice_idc.get_mut(xy) = cur_s;
            for &nb in &[xy - 1, xy - 4, xy - 3, xy - 5] {
                *dq.grid.slice_idc.get_mut(nb) = if next() % 6 == 0 { cur_s ^ 1 } else { cur_s };
                *pic.pMbType.get_mut(nb) = types[(next() as usize) % types.len()];
                for l in 0..2 {
                    for slot in 0..16 {
                        pic.pRefIndex[l].get_mut(nb)[slot] = refs[(next() as usize) % refs.len()];
                        pic.pMv[l].get_mut(nb)[slot] = mvs[(next() as usize) % mvs.len()];
                    }
                }
            }
            let slow = unpack_slow(pred_spatial_direct_neighbors_slow(&dq, &pic));
            if let Some(fast) = try_pred_spatial_direct_interior(&dq, &pic, xy) {
                assert_eq!(fast, slow, "mismatch at ({x},{y})");
                fast_hits += 1;
            }
        }
        assert!(fast_hits > 100 && fast_hits < 500, "fast_hits={fast_hits}");
    }

    #[test]
    fn spatial_direct_coloc_8x8_corners_and_sign_ext() {
        let dims = MbDims::new(4, 3);
        let xy = 5usize;
        let sub_type = SUB_MB_TYPE_8x8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_DIRECT;
        let mut coloc = make_pic(dims);
        // Set distinct corner ref indices and boundary MVs (-2, -1, 1, 2, i16::MIN).
        let corners = [0usize, 3, 12, 15];
        let r0_vals = [0i8, -1, 1, -1];
        let r1_vals = [0i8, 0, 0, -1];
        let mv0_vals = [[1i16, -1], [0, 0], [0, 0], [0, 0]];
        let mv1_vals = [[0i16, 0], [-2, 0], [0, 0], [i16::MIN, 0]];
        for k in 0..4 {
            coloc.pRefIndex[LIST_0].get_mut(xy)[corners[k]] = r0_vals[k];
            coloc.pRefIndex[LIST_1].get_mut(xy)[corners[k]] = r1_vals[k];
            coloc.pMv[LIST_0].get_mut(xy)[corners[k]] = mv0_vals[k];
            coloc.pMv[LIST_1].get_mut(xy)[corners[k]] = mv1_vals[k];
        }
        // Make corner 1 colZero via L1 in the second test case.
        for &(coloc_type, c1_mv1, ref_idx) in &[
            (MB_TYPE_8x8 | MB_TYPE_L0 | MB_TYPE_L1, [-2i16, 0], [0i8, 0]),
            (MB_TYPE_8x8 | MB_TYPE_L0 | MB_TYPE_L1, [-1, 1], [0, 1]),
            (MB_TYPE_8x8 | MB_TYPE_L0, [0, 0], [1, 0]),
            (MB_TYPE_8x8 | MB_TYPE_L0 | MB_TYPE_L1, [0, 0], [0, REF_NOT_IN_LIST]),
        ] {
            coloc.pMv[LIST_1].get_mut(xy)[3] = c1_mv1;
            let mvp = [[12i16, -7], [5, 9]];
            let mut dq_ref = DqLayerState::for_grid(dims);
            dq_ref.iMbXyIndex = xy as i32;
            let mut pic_ref = make_pic(dims);
            populate_coloc_from_pic(&mut dq_ref, &coloc, xy, false, coloc_type, true);
            // Verify sign-extension quirk preserved on corner 1 (r0 = -1 -> {-1, -2}).
            assert_eq!(dq_ref.iColocRefIndex[LIST_0][2], -1);
            assert_eq!(dq_ref.iColocRefIndex[LIST_0][3], -2);
            fill_spatial_direct_mb_legacy(&mut dq_ref, &mut pic_ref, xy, sub_type, false, &mvp, &ref_idx);

            let mut dq_fast = DqLayerState::for_grid(dims);
            dq_fast.iMbXyIndex = xy as i32;
            let mut pic_fast = make_pic(dims);
            let mask = coloc_zero_8x8_corners(&coloc, coloc_type, xy);
            write_spatial_direct_8x8_corners(&mut dq_fast, &mut pic_fast, xy, sub_type, &mvp, &ref_idx, mask);

            assert_eq!(pic_fast.pMv[LIST_0].get(xy), pic_ref.pMv[LIST_0].get(xy));
            assert_eq!(pic_fast.pMv[LIST_1].get(xy), pic_ref.pMv[LIST_1].get(xy));
            assert_eq!(pic_fast.pRefIndex[LIST_0].get(xy), pic_ref.pRefIndex[LIST_0].get(xy));
            assert_eq!(pic_fast.pRefIndex[LIST_1].get(xy), pic_ref.pRefIndex[LIST_1].get(xy));
            assert_eq!(dq_fast.grid.sub_mb_type.get(xy), dq_ref.grid.sub_mb_type.get(xy));
            assert_eq!(dq_fast.grid.direct.get(xy), dq_ref.grid.direct.get(xy));
        }
        assert!(mv_is_near_zero([-1, 1]));
        assert!(!mv_is_near_zero([i16::MIN, 0]));
        assert!(!mv_is_near_zero([0, 2]));
    }
}

/// Calculates and populates temporal direct motion vectors for 8x8 or 4x4 direct sub-partitions.
pub fn FillTemporalDirect8x8Mv(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    iIdx8: i16,
    iPartCount: i8,
    iPartW: i8,
    subMbType: SubMbType,
    iRef: &[i8; 2],
    colocList: usize,
    mut pMotionVector: Option<&mut [[[i16; 2]; 30]; LIST_A]>,
    mut pMvdCache: Option<&mut [[[i16; 2]; 30]; LIST_A]>,
) {
    let pSlice = &mut pCurDqLayer.sLayerInfo.sSliceInLayer;
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let mut pMvDirect = [[0i16; 2]; 2];

    for j in 0..iPartCount as i32 {
        let iPartIdx = (iIdx8 as i32 + j * iPartW as i32) as usize;
        let iScan4Idx = g_kuiScan4[iPartIdx] as usize;
        let iColocIdx = g_kuiScan4[iPartIdx] as usize;
        let iCacheIdx = g_kuiCache30ScanIdx[iPartIdx] as usize;

        let mv = pCurDqLayer.iColocMv[colocList][iColocIdx];

        let mut pMV = [[0i16; 2]; 2];
        if IS_SUB_8x8(subMbType) {
            if pCurDqLayer.iColocIntra[iColocIdx] == 0 {
                let ref0 = iRef[LIST_0] as usize;
                let scale = pSlice.iMvScale[LIST_0][ref0] as i32;
                pMvDirect[LIST_0][0] = ((scale * (mv[0] as i32) + 128) >> 8) as i16;
                pMvDirect[LIST_0][1] = ((scale * (mv[1] as i32) + 128) >> 8) as i16;
            }
            pMV[0] = pMvDirect[LIST_0];
            pMV[1] = pMV[0];
            {
                let dec_mv_l0 = pDec.pMv[LIST_0].get_mut(iMbXy);
                dec_mv_l0[iScan4Idx] = pMV[0];
                dec_mv_l0[iScan4Idx + 1] = pMV[1];
                dec_mv_l0[iScan4Idx + 4] = pMV[0];
                dec_mv_l0[iScan4Idx + 4 + 1] = pMV[1];
            }
            {
                let mvd_l0 = pCurDqLayer.grid.mvd[LIST_0].get_mut(iMbXy);
                mvd_l0[iScan4Idx] = [0, 0];
                mvd_l0[iScan4Idx + 1] = [0, 0];
                mvd_l0[iScan4Idx + 4] = [0, 0];
                mvd_l0[iScan4Idx + 4 + 1] = [0, 0];
            }
            if let Some(pMotionVector) = pMotionVector.as_deref_mut() {
                let mv_cache_l0 = &mut pMotionVector[LIST_0];
                mv_cache_l0[iCacheIdx] = pMV[0];
                mv_cache_l0[iCacheIdx + 1] = pMV[1];
                mv_cache_l0[iCacheIdx + 6] = pMV[0];
                mv_cache_l0[iCacheIdx + 6 + 1] = pMV[1];
            }
            if let Some(pMvdCache) = pMvdCache.as_deref_mut() {
                let mvd_cache_l0 = &mut pMvdCache[LIST_0];
                mvd_cache_l0[iCacheIdx] = [0, 0];
                mvd_cache_l0[iCacheIdx + 1] = [0, 0];
                mvd_cache_l0[iCacheIdx + 6] = [0, 0];
                mvd_cache_l0[iCacheIdx + 6 + 1] = [0, 0];
            }

            if pCurDqLayer.iColocIntra[g_kuiScan4[iIdx8 as usize] as usize] == 0 {
                pMvDirect[LIST_1][0] = pMvDirect[LIST_0][0].wrapping_sub(mv[0]);
                pMvDirect[LIST_1][1] = pMvDirect[LIST_0][1].wrapping_sub(mv[1]);
            }
            pMV[0] = pMvDirect[LIST_1];
            pMV[1] = pMV[0];
            {
                let dec_mv_l1 = pDec.pMv[LIST_1].get_mut(iMbXy);
                dec_mv_l1[iScan4Idx] = pMV[0];
                dec_mv_l1[iScan4Idx + 1] = pMV[1];
                dec_mv_l1[iScan4Idx + 4] = pMV[0];
                dec_mv_l1[iScan4Idx + 4 + 1] = pMV[1];
            }
            {
                let mvd_l1 = pCurDqLayer.grid.mvd[LIST_1].get_mut(iMbXy);
                mvd_l1[iScan4Idx] = [0, 0];
                mvd_l1[iScan4Idx + 1] = [0, 0];
                mvd_l1[iScan4Idx + 4] = [0, 0];
                mvd_l1[iScan4Idx + 4 + 1] = [0, 0];
            }
            if let Some(pMotionVector) = pMotionVector.as_deref_mut() {
                let mv_cache_l1 = &mut pMotionVector[LIST_1];
                mv_cache_l1[iCacheIdx] = pMV[0];
                mv_cache_l1[iCacheIdx + 1] = pMV[1];
                mv_cache_l1[iCacheIdx + 6] = pMV[0];
                mv_cache_l1[iCacheIdx + 6 + 1] = pMV[1];
            }
            if let Some(pMvdCache) = pMvdCache.as_deref_mut() {
                let mvd_cache_l1 = &mut pMvdCache[LIST_1];
                mvd_cache_l1[iCacheIdx] = [0, 0];
                mvd_cache_l1[iCacheIdx + 1] = [0, 0];
                mvd_cache_l1[iCacheIdx + 6] = [0, 0];
                mvd_cache_l1[iCacheIdx + 6 + 1] = [0, 0];
            }
        } else {
            if pCurDqLayer.iColocIntra[iColocIdx] == 0 {
                let ref0 = iRef[LIST_0] as usize;
                let scale = pSlice.iMvScale[LIST_0][ref0] as i32;
                pMvDirect[LIST_0][0] = ((scale * (mv[0] as i32) + 128) >> 8) as i16;
                pMvDirect[LIST_0][1] = ((scale * (mv[1] as i32) + 128) >> 8) as i16;
            }
            pMV[0] = pMvDirect[LIST_0];
            pDec.pMv[LIST_0].get_mut(iMbXy)[iScan4Idx] = pMV[0];
            {
                let mvd_l0 = pCurDqLayer.grid.mvd[LIST_0].get_mut(iMbXy);
                mvd_l0[iScan4Idx] = [0, 0];
            }
            if let Some(pMotionVector) = pMotionVector.as_deref_mut() {
                let mv_cache_l0 = &mut pMotionVector[LIST_0];
                mv_cache_l0[iCacheIdx] = pMV[0];
            }
            if let Some(pMvdCache) = pMvdCache.as_deref_mut() {
                let mvd_cache_l0 = &mut pMvdCache[LIST_0];
                mvd_cache_l0[iCacheIdx] = [0, 0];
            }

            if pCurDqLayer.iColocIntra[iColocIdx] == 0 {
                pMvDirect[LIST_1][0] = pMvDirect[LIST_0][0].wrapping_sub(mv[0]);
                pMvDirect[LIST_1][1] = pMvDirect[LIST_0][1].wrapping_sub(mv[1]);
            }
            pMV[0] = pMvDirect[LIST_1];
            pDec.pMv[LIST_1].get_mut(iMbXy)[iScan4Idx] = pMV[0];
            {
                let mvd_l1 = pCurDqLayer.grid.mvd[LIST_1].get_mut(iMbXy);
                mvd_l1[iScan4Idx] = [0, 0];
            }
            if let Some(pMotionVector) = pMotionVector.as_deref_mut() {
                let mv_cache_l1 = &mut pMotionVector[LIST_1];
                mv_cache_l1[iCacheIdx] = pMV[0];
            }
            if let Some(pMvdCache) = pMvdCache.as_deref_mut() {
                let mvd_cache_l1 = &mut pMvdCache[LIST_1];
                mvd_cache_l1[iCacheIdx] = [0, 0];
            }
        }
    }
}
