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

#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]

//! Reference picture buffer management, list construction, reordering, and DPB lifecycle.
//!
//! `codec/decoder/core/inc/manage_dec_ref.h`, `codec/decoder/core/src/manage_dec_ref.cpp`.

#![deny(unsafe_code)]
#![forbid(unsafe_code)]

use crate::decoder::decoder_core::DqLayerState;
pub use crate::decoder::error_concealment::ERROR_CON_IDC::*;
pub use crate::decoder::nalu::EWelsNalUnitType::*;
pub use crate::decoder::slice::{
    EWelsSliceType::*, MMCO_END, MMCO_LONG, MMCO_LONG2UNUSED, MMCO_RESET, MMCO_SET_MAX_LONG,
    MMCO_SHORT2LONG, MMCO_SHORT2UNUSED,
};
pub const MAX_REF_PIC_COUNT: usize = 16;
pub const MAX_DPB_COUNT: usize = MAX_REF_PIC_COUNT + 1; // 17
pub const MAX_MMCO_COUNT: usize = 66;

pub const LIST_0: usize = 0;
pub const LIST_1: usize = 1;
pub const LIST_A: usize = 2;

// Error Codes matching `codec/decoder/core/inc/error_code.h`
use crate::decoder::error_code::*;

// Decoding status flags (bitwise error code flags)
pub const dsNoParamSets: i32 = 0x10;
pub const dsDataErrorConcealed: i32 = 0x20;
pub const dsOutOfMemory: i32 = 0x4000;

// Log levels — the bit mask at `codec_app_def.h:323-331`.
pub use crate::common::wels_trace::{WELS_LOG_ERROR, WELS_LOG_INFO, WELS_LOG_WARNING, WelsLog};

// ============================================================================
// Data Structures
// ============================================================================

pub use crate::decoder::decoder_context::SPicture;

use crate::decoder::decoder_context::ec_active_idc;
use crate::decoder::decoder_context::{active_pps, active_sps, pic_and_refs_mut, ref_set, sps_of};
use crate::decoder::pic_queue::RefSlot;
pub use crate::decoder::slice::SRefPicMarking;

pub use crate::decoder::slice::SSliceHeader;

pub use crate::decoder::decoder_context::SWelsDecoderContext;
use crate::decoder::decoder_context::{
    cur_au, dec_pic, long_ref_pic, pic_pool_mut, pool_pic, pool_pic_mut, prev_dpb_id, ref_pic,
    short_ref_pic,
};
pub use crate::decoder::pic_queue::PicId;

// ============================================================================
// Core Reference Management Implementation
// ============================================================================

/// Shifts `len` entries of one DPB list from `src` to `dst`, overlap-safe.
///
/// `len` is clamped to the list bounds, so a shift that would run past the end drops
/// the overflowing entries. `uiShortRefCount` and `iMaxRefIdx` are bitstream-derived and
/// unclamped on the way in, so they can reach `MAX_DPB_COUNT`.
#[inline]
fn shift_dpb_entries(list: &mut [Option<PicId>], src: usize, dst: usize, len: usize) {
    let len = len
        .min(list.len().saturating_sub(src))
        .min(list.len().saturating_sub(dst));
    list.copy_within(src..src + len, dst);
}

/// Unmarks a reconstructed picture as unused for reference and resets its identifiers.
///
/// Matches `static void SetUnRef (PPicture pRef)` in `manage_dec_ref.cpp`.
pub extern "C" fn SetUnRef(ref_pic: &mut SPicture) {
    if ref_pic.iRefCount <= 0 {
        ref_pic.bUsedAsRef = false;
        ref_pic.bIsLongRef = false;
        ref_pic.iFrameNum = -1;
        ref_pic.iFrameWrapNum = -1;
        ref_pic.iLongTermFrameIdx = -1;
        ref_pic.uiLongTermPicNum = 0;
        ref_pic.uiQualityId = 0xFF; // -1 as u8
        ref_pic.uiTemporalId = 0xFF; // -1 as u8
        ref_pic.uiSpatialId = 0xFF; // -1 as u8
        ref_pic.iSpsId = -1;
        ref_pic.bIsComplete = false;
        ref_pic.bIsNonExisting = false;
        ref_pic.iRefCount = 0;
        ref_pic.pSetUnRef = None;

        if ref_pic.eSliceType == I_SLICE {
            return;
        }
        let lists = if ref_pic.eSliceType == P_SLICE { 1 } else { 2 };
        for i in 0..MAX_DPB_COUNT {
            for list in 0..lists {
                ref_pic.pRefPic[list][i] = None;
            }
        }
    } else {
        ref_pic.pSetUnRef = Some(SetUnRef);
    }
}

/// Flushes all reference pictures from short-term and long-term lists and invokes `SetUnRef`.
///
/// Matches `void WelsResetRefPic (PWelsDecoderContext pCtx)` in `manage_dec_ref.cpp`.
pub fn WelsResetRefPic(pCtx: &mut SWelsDecoderContext) {
    let bTmpRefSet = false;
    ref_set(pCtx, bTmpRefSet).uiLongRefCount[LIST_0] = 0;
    ref_set(pCtx, bTmpRefSet).uiShortRefCount[LIST_0] = 0;

    ref_set(pCtx, bTmpRefSet).uiRefCount[LIST_0] = 0;
    ref_set(pCtx, bTmpRefSet).uiRefCount[LIST_1] = 0;

    for i in 0..MAX_DPB_COUNT {
        let entry = ref_set(pCtx, bTmpRefSet).pShortRefList[LIST_0][i];
        if let Some(pPic) = pool_pic_mut(&mut pCtx.pPicBuff, entry) {
            SetUnRef(pPic);
            ref_set(pCtx, bTmpRefSet).pShortRefList[LIST_0][i] = None;
        }
    }
    ref_set(pCtx, bTmpRefSet).uiShortRefCount[LIST_0] = 0;

    for i in 0..MAX_DPB_COUNT {
        let entry = ref_set(pCtx, bTmpRefSet).pLongRefList[LIST_0][i];
        if let Some(pPic) = pool_pic_mut(&mut pCtx.pPicBuff, entry) {
            SetUnRef(pPic);
            ref_set(pCtx, bTmpRefSet).pLongRefList[LIST_0][i] = None;
        }
    }
    ref_set(pCtx, bTmpRefSet).uiLongRefCount[LIST_0] = 0;
}

/// Clears reference list pointers and counts without invoking `SetUnRef`.
///
/// Matches `void WelsResetRefPicWithoutUnRef (PWelsDecoderContext pCtx)` in `manage_dec_ref.cpp`.
// Retained for future multi-threaded decoding.
#[allow(dead_code)]
pub fn WelsResetRefPicWithoutUnRef(pCtx: &mut SWelsDecoderContext) {
    let bTmpRefSet = false;
    ref_set(pCtx, bTmpRefSet).uiLongRefCount[LIST_0] = 0;
    ref_set(pCtx, bTmpRefSet).uiShortRefCount[LIST_0] = 0;

    ref_set(pCtx, bTmpRefSet).uiRefCount[LIST_0] = 0;
    ref_set(pCtx, bTmpRefSet).uiRefCount[LIST_1] = 0;

    for i in 0..MAX_DPB_COUNT {
        ref_set(pCtx, bTmpRefSet).pShortRefList[LIST_0][i] = None;
    }
    ref_set(pCtx, bTmpRefSet).uiShortRefCount[LIST_0] = 0;

    for i in 0..MAX_DPB_COUNT {
        ref_set(pCtx, bTmpRefSet).pLongRefList[LIST_0][i] = None;
    }
    ref_set(pCtx, bTmpRefSet).uiLongRefCount[LIST_0] = 0;
}

/// Deletes a short-term reference picture with `iFrameNum` from `pShortRefList[0]`.
///
/// Matches `static PPicture WelsDelShortFromList (PRefPic pRefPic, int32_t iFrameNum)`.
pub fn WelsDelShortFromList(
    pCtx: &mut SWelsDecoderContext,
    bTmpRefSet: bool,
    iFrameNum: i32,
) -> Option<PicId> {
    let count = ref_set(pCtx, bTmpRefSet).uiShortRefCount[LIST_0] as usize;

    for i in 0..count {
        let slot = ref_set(pCtx, bTmpRefSet).pShortRefList[LIST_0][i];
        let matched = match pool_pic_mut(&mut pCtx.pPicBuff, slot) {
            Some(pic) if pic.iFrameNum == iFrameNum => {
                pic.bUsedAsRef = false;
                true
            }
            _ => false,
        };
        if matched {
            let iMoveSize = count - i - 1;
            let ref_pic = ref_set(pCtx, bTmpRefSet);
            ref_pic.pShortRefList[LIST_0][i] = None;

            if iMoveSize > 0 {
                shift_dpb_entries(&mut ref_pic.pShortRefList[LIST_0], i + 1, i, iMoveSize);
            }
            ref_pic.uiShortRefCount[LIST_0] -= 1;
            let new_count = ref_pic.uiShortRefCount[LIST_0] as usize;
            ref_pic.pShortRefList[LIST_0][new_count] = None;
            return slot;
        }
    }
    None
}

/// Deletes a short-term reference picture and immediately calls `SetUnRef`.
pub fn WelsDelShortFromListSetUnref(
    pCtx: &mut SWelsDecoderContext,
    bTmpRefSet: bool,
    iFrameNum: i32,
) -> Option<PicId> {
    let slot = WelsDelShortFromList(pCtx, bTmpRefSet, iFrameNum);
    if let Some(pPic) = pool_pic_mut(&mut pCtx.pPicBuff, slot) {
        SetUnRef(pPic);
    }
    slot
}

/// Deletes a long-term reference picture with `uiLongTermFrameIdx` from `pLongRefList[0]`.
///
/// Matches `static PPicture WelsDelLongFromList (PRefPic pRefPic, uint32_t uiLongTermFrameIdx)`.
pub fn WelsDelLongFromList(
    pCtx: &mut SWelsDecoderContext,
    bTmpRefSet: bool,
    uiLongTermFrameIdx: u32,
) -> Option<PicId> {
    let count = ref_set(pCtx, bTmpRefSet).uiLongRefCount[LIST_0] as usize;

    for i in 0..count {
        let slot = ref_set(pCtx, bTmpRefSet).pLongRefList[LIST_0][i];
        let matched = match pool_pic_mut(&mut pCtx.pPicBuff, slot) {
            Some(pic) if pic.iLongTermFrameIdx == uiLongTermFrameIdx as i32 => {
                pic.bUsedAsRef = false;
                pic.bIsLongRef = false;
                true
            }
            _ => false,
        };
        if matched {
            let iMoveSize = count - i - 1;
            let ref_pic = ref_set(pCtx, bTmpRefSet);

            if iMoveSize > 0 {
                shift_dpb_entries(&mut ref_pic.pLongRefList[LIST_0], i + 1, i, iMoveSize);
            }
            ref_pic.uiLongRefCount[LIST_0] -= 1;
            let new_count = ref_pic.uiLongRefCount[LIST_0] as usize;
            ref_pic.pLongRefList[LIST_0][new_count] = None;
            return slot;
        }
    }
    None
}

/// Deletes a long-term reference picture and immediately calls `SetUnRef`.
pub fn WelsDelLongFromListSetUnref(
    pCtx: &mut SWelsDecoderContext,
    bTmpRefSet: bool,
    uiLongTermFrameIdx: u32,
) -> Option<PicId> {
    let slot = WelsDelLongFromList(pCtx, bTmpRefSet, uiLongTermFrameIdx);
    if let Some(pPic) = pool_pic_mut(&mut pCtx.pPicBuff, slot) {
        SetUnRef(pPic);
    }
    slot
}

/// Inserts a decoded picture at index 0 of `pShortRefList[0]`.
///
/// Matches `static int32_t AddShortTermToList (PRefPic pRefPic, PPicture pPic)`.
pub fn AddShortTermToList(
    pCtx: &mut SWelsDecoderContext,
    bTmpRefSet: bool,
    slot: Option<PicId>,
) -> i32 {
    let Some(_) = slot else {
        return ERR_INFO_INVALID_PTR;
    };
    let Some(pic) = pool_pic_mut(&mut pCtx.pPicBuff, slot) else {
        return ERR_INFO_INVALID_PTR;
    };
    pic.bUsedAsRef = true;
    pic.bIsLongRef = false;
    pic.iLongTermFrameIdx = -1;
    let iPicFrameNum = pic.iFrameNum;

    let short_count = ref_set(pCtx, bTmpRefSet).uiShortRefCount[LIST_0] as usize;

    if short_count > 0 {
        for iPos in 0..short_count {
            let entry = ref_set(pCtx, bTmpRefSet).pShortRefList[LIST_0][iPos];
            let Some(iCurFrameNum) = pool_pic(&pCtx.pPicBuff, entry).map(|p| p.iFrameNum) else {
                return ERR_INFO_INVALID_PTR;
            };
            if iPicFrameNum == iCurFrameNum {
                ref_set(pCtx, bTmpRefSet).pShortRefList[LIST_0][iPos] = slot;
                return ERR_INFO_DUPLICATE_FRAME_NUM;
            }
        }
        let ref_pic = ref_set(pCtx, bTmpRefSet);
        shift_dpb_entries(&mut ref_pic.pShortRefList[LIST_0], 0, 1, short_count);
    }
    let ref_pic = ref_set(pCtx, bTmpRefSet);
    ref_pic.pShortRefList[LIST_0][0] = slot;
    ref_pic.uiShortRefCount[LIST_0] += 1;
    ERR_NONE
}

/// Inserts a decoded picture into `pLongRefList[0]`, keeping it sorted in ascending order of `iLongTermFrameIdx`.
///
/// Matches `static int32_t AddLongTermToList (PRefPic pRefPic, PPicture pPic, int32_t iLongTermFrameIdx, uint32_t uiLongTermPicNum)`.
pub fn AddLongTermToList(
    pCtx: &mut SWelsDecoderContext,
    bTmpRefSet: bool,
    slot: Option<PicId>,
    iLongTermFrameIdx: i32,
    uiLongTermPicNum: u32,
) -> i32 {
    let Some(_) = slot else {
        return ERR_INFO_INVALID_PTR;
    };
    let Some(pic) = pool_pic_mut(&mut pCtx.pPicBuff, slot) else {
        return ERR_INFO_INVALID_PTR;
    };
    pic.bUsedAsRef = true;
    pic.bIsLongRef = true;
    pic.iLongTermFrameIdx = iLongTermFrameIdx;
    pic.uiLongTermPicNum = uiLongTermPicNum;
    let iPicLongTermFrameIdx = pic.iLongTermFrameIdx;

    let long_count = ref_set(pCtx, bTmpRefSet).uiLongRefCount[LIST_0] as usize;

    if long_count == 0 {
        ref_set(pCtx, bTmpRefSet).pLongRefList[LIST_0][0] = slot;
    } else {
        let mut insert_idx = long_count.min(MAX_REF_PIC_COUNT);
        for i in 0..insert_idx {
            let entry = ref_set(pCtx, bTmpRefSet).pLongRefList[LIST_0][i];
            let Some(iCurLongTermFrameIdx) =
                pool_pic(&pCtx.pPicBuff, entry).map(|p| p.iLongTermFrameIdx)
            else {
                return ERR_INFO_INVALID_PTR;
            };
            if iCurLongTermFrameIdx > iPicLongTermFrameIdx {
                insert_idx = i;
                break;
            }
        }
        let move_count = long_count - insert_idx;
        let ref_pic = ref_set(pCtx, bTmpRefSet);
        if move_count > 0 {
            shift_dpb_entries(
                &mut ref_pic.pLongRefList[LIST_0],
                insert_idx,
                insert_idx + 1,
                move_count,
            );
        }
        ref_pic.pLongRefList[LIST_0][insert_idx] = slot;
    }

    let ref_pic = ref_set(pCtx, bTmpRefSet);
    if (ref_pic.uiLongRefCount[LIST_0] as usize) < MAX_REF_PIC_COUNT {
        ref_pic.uiLongRefCount[LIST_0] += 1;
    }
    ERR_NONE
}

/// Converts a short-term reference picture (already detached from `pShortRefList`)
/// into a long-term reference picture.
///
/// ITU-T H.264 8.2.5.4.3: insert the detached short-term slot directly into
/// `pLongRefList` instead of scanning `pRefList[LIST_0][0..uiRefCount[LIST_0]]`,
/// which omits short-term references outside `num_ref_idx_l0_active` (or on I slices).
/// Departs from upstream `manage_dec_ref.cpp:201-214, 773`.
pub fn MarkAsLongTerm(
    pCtx: &mut SWelsDecoderContext,
    bTmpRefSet: bool,
    slot: Option<PicId>,
    iLongTermFrameIdx: i32,
    uiLongTermPicNum: u32,
) -> i32 {
    let _ = WelsDelLongFromListSetUnref(pCtx, bTmpRefSet, iLongTermFrameIdx as u32);
    AddLongTermToList(pCtx, bTmpRefSet, slot, iLongTermFrameIdx, uiLongTermPicNum)
}

/// Locates the long-term frame index corresponding to `iAncLTRFrameNum`.
pub fn GetLTRFrameIndex(
    pCtx: &mut SWelsDecoderContext,
    bTmpRefSet: bool,
    iAncLTRFrameNum: i32,
) -> i32 {
    let long_count = ref_set(pCtx, bTmpRefSet).uiLongRefCount[LIST_0] as usize;
    for i in 0..long_count {
        let entry = ref_set(pCtx, bTmpRefSet).pLongRefList[LIST_0][i];
        if let Some(pPic) = pool_pic(&pCtx.pPicBuff, entry) {
            if pPic.iFrameNum == iAncLTRFrameNum {
                return pPic.iLongTermFrameIdx;
            }
        }
    }
    -1
}

/// Evaluates short-term frame number wrapping modulo `1 << uiLog2MaxFrameNum`.
///
/// Matches `static void WrapShortRefPicNum (PWelsDecoderContext pCtx)`.
pub fn WrapShortRefPicNum(pCtx: &mut SWelsDecoderContext, pCurDqLayer: Option<&mut DqLayerState>) {
    let Some(pCurDqLayer) = pCurDqLayer else {
        return;
    };
    let Some(pSps) = sps_of(
        &pCtx.sSpsPpsCtx,
        pCurDqLayer
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .sps_ref,
    ) else {
        return;
    };

    let iMaxPicNum = 1i32 << pSps.uiLog2MaxFrameNum;
    let iShortRefCount = pCtx.sRefPic.uiShortRefCount[LIST_0] as usize;

    let iSliceFrameNum = pCurDqLayer
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader
        .iFrameNum;
    for i in 0..iShortRefCount {
        let slot = pCtx.sRefPic.pShortRefList[LIST_0][i];
        if let Some(pPic) = pool_pic_mut(&mut pCtx.pPicBuff, slot) {
            pPic.iFrameWrapNum = if pPic.iFrameNum > iSliceFrameNum {
                pPic.iFrameNum - iMaxPicNum
            } else {
                pPic.iFrameNum
            };
        }
    }
}

/// Evicts the oldest short-term reference picture when DPB reaches capacity.
///
/// Matches `static int32_t SlidingWindow (PWelsDecoderContext pCtx, PRefPic pRefPic)`.
pub fn SlidingWindow(pCtx: &mut SWelsDecoderContext, bTmpRefSet: bool) -> i32 {
    let num_ref_frames =
        active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps).map_or(1, |sps| sps.iNumRefFrames as u8);

    let counts = ref_set(pCtx, bTmpRefSet);
    let (uiShort, uiLong) = (
        counts.uiShortRefCount[LIST_0],
        counts.uiLongRefCount[LIST_0],
    );
    if uiShort + uiLong >= num_ref_frames {
        if uiShort == 0 {
            WelsLog(
                pCtx.sLogCtx,
                WELS_LOG_ERROR,
                "No reference picture in short term list when sliding window",
            );
            return ERR_INFO_INVALID_MMCO_REF_NUM_NOT_ENOUGH;
        }
        let short_count = uiShort as isize;
        for i in (0..short_count).rev() {
            let entry = ref_set(pCtx, bTmpRefSet).pShortRefList[LIST_0][i as usize];
            let iCurFrameNum = pool_pic(&pCtx.pPicBuff, entry).map(|p| p.iFrameNum);
            if let Some(iCurFrameNum) = iCurFrameNum {
                let slot = WelsDelShortFromList(pCtx, bTmpRefSet, iCurFrameNum);
                match pool_pic_mut(&mut pCtx.pPicBuff, slot) {
                    Some(pPic) => {
                        SetUnRef(pPic);
                        break;
                    }
                    None => return ERR_INFO_INVALID_MMCO_REF_NUM_OVERFLOW,
                }
            }
        }
    }
    ERR_NONE
}

/// Ensures at least 1 free slot in the DPB for error concealment operations.
///
/// Matches `static int32_t RemainOneBufferInDpbForEC (PWelsDecoderContext pCtx, PRefPic pRefPic)`.
pub fn RemainOneBufferInDpbForEC(pCtx: &mut SWelsDecoderContext, bTmpRefSet: bool) -> i32 {
    // The loop below mutates `uiLongRefCount`, so its condition reads the live field.
    let num_ref_frames =
        active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps).map_or(1, |sps| sps.iNumRefFrames as u8);

    if ref_set(pCtx, bTmpRefSet).uiShortRefCount[0] + ref_set(pCtx, bTmpRefSet).uiLongRefCount[0]
        < num_ref_frames
    {
        return ERR_NONE;
    }

    let mut iRet = ERR_NONE;
    if ref_set(pCtx, bTmpRefSet).uiShortRefCount[0] > 0 {
        iRet = SlidingWindow(pCtx, bTmpRefSet);
    } else {
        let mut iLongTermFrameIdx = 0i32;
        let iMaxLongTermFrameIdx = ref_set(pCtx, bTmpRefSet).iMaxLongTermFrameIdx;
        let iCurrLTRFrameIdx = GetLTRFrameIndex(pCtx, bTmpRefSet, pCtx.iFrameNumOfAuMarkedLtr);

        while (ref_set(pCtx, bTmpRefSet).uiLongRefCount[0] >= num_ref_frames)
            && (iLongTermFrameIdx <= iMaxLongTermFrameIdx)
        {
            if iLongTermFrameIdx == iCurrLTRFrameIdx {
                iLongTermFrameIdx += 1;
                continue;
            }
            WelsDelLongFromListSetUnref(pCtx, bTmpRefSet, iLongTermFrameIdx as u32);
            iLongTermFrameIdx += 1;
        }
    }

    if ref_set(pCtx, bTmpRefSet).uiShortRefCount[0] + ref_set(pCtx, bTmpRefSet).uiLongRefCount[0]
        >= num_ref_frames
    {
        WelsLog(
            pCtx.sLogCtx,
            WELS_LOG_WARNING,
            "RemainOneBufferInDpbForEC(): empty one DPB failed for EC!",
        );
        iRet = ERR_INFO_REF_COUNT_OVERFLOW;
    }
    iRet
}

/// Detects missing IDR frames during error concealment and constructs a synthetic reference frame.
///
/// Matches `static int32_t WelsCheckAndRecoverForFutureDecoding (PWelsDecoderContext pCtx)`.
//
// `clippy::absurd_extreme_comparisons`: the guard's `<= 0` on the sum of two `u8` counts
// means `== 0`. The sum cannot overflow, as both counts are bounded by `MAX_DPB_COUNT`.
#[allow(clippy::absurd_extreme_comparisons)]
pub fn WelsCheckAndRecoverForFutureDecoding(pCtx: &mut SWelsDecoderContext) -> i32 {
    if (pCtx.sRefPic.uiShortRefCount[LIST_0] + pCtx.sRefPic.uiLongRefCount[LIST_0] <= 0)
        && (pCtx.eSliceType != I_SLICE && pCtx.eSliceType != SI_SLICE)
    {
        let ec_mode = ec_active_idc(&pCtx.pParam);

        if ec_mode != ERROR_CON_DISABLE {
            let sps_id = active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps).map(|s| s.iSpsId);
            let pps_id = active_pps(&pCtx.sSpsPpsCtx, pCtx.active_pps).map(|p| p.iPpsId);
            let ec_slot = match pic_pool_mut(pCtx) {
                Some(pool) => pool.prefetch_free(),
                None => None,
            };
            let eSliceType = pCtx.eSliceType;
            let prev = prev_dpb_id(&pCtx.pLastDecPicInfo);
            let (pRef, pRefs) = pic_and_refs_mut(&mut pCtx.pPicBuff, ec_slot);
            if let Some(pRef) = pRef {
                pRef.bIsComplete = false;
                pRef.bIsNonExisting = false;
                if let Some(iSpsId) = sps_id {
                    pRef.iSpsId = iSpsId;
                }
                if let Some(iPpsId) = pps_id {
                    pRef.iPpsId = iPpsId;
                }
                if eSliceType == B_SLICE {
                    for list in 0..LIST_A {
                        for i in 0..MAX_DPB_COUNT {
                            pRef.pRefPic[list][i] = None;
                        }
                    }
                }

                pCtx.iErrorCode |= dsDataErrorConcealed;

                let bCrossIdr = ec_mode == ERROR_CON_FRAME_COPY_CROSS_IDR
                    || ec_mode == ERROR_CON_SLICE_COPY_CROSS_IDR
                    || ec_mode == ERROR_CON_SLICE_COPY_CROSS_IDR_FREEZE_RES_CHANGE
                    || ec_mode == ERROR_CON_SLICE_MV_COPY_CROSS_IDR
                    || ec_mode == ERROR_CON_SLICE_MV_COPY_CROSS_IDR_FREEZE_RES_CHANGE;

                // Copy from the previous picture when the dimensions match and the mode
                // is cross-IDR; log and skip when source and destination are the same
                // slot; gray-fill otherwise.
                let spans = |pic: &SPicture| {
                    [
                        (0usize, (pic.linesize(0) * pic.iHeightInPixel) as usize),
                        (1, (pic.linesize(1) * pic.iHeightInPixel / 2) as usize),
                        (2, (pic.linesize(2) * pic.iHeightInPixel / 2) as usize),
                    ]
                };
                match pRefs.classify(prev) {
                    RefSlot::Other(prev_pic)
                        if bCrossIdr
                            && pRef.iWidthInPixel == prev_pic.iWidthInPixel
                            && pRef.iHeightInPixel == prev_pic.iHeightInPixel =>
                    {
                        for (i, len) in spans(pRef) {
                            if pRef.plane(i).is_empty() || prev_pic.plane(i).is_empty() {
                                continue;
                            }
                            let (src_base, dst_base) =
                                (prev_pic.plane(i).origin(), pRef.plane(i).origin());
                            let src = &prev_pic.plane(i).as_slice()[src_base..src_base + len];
                            pRef.plane_mut(i).as_mut_slice()[dst_base..dst_base + len]
                                .copy_from_slice(src);
                        }
                    }
                    RefSlot::Current if bCrossIdr => {
                        WelsLog(
                            pCtx.sLogCtx,
                            WELS_LOG_WARNING,
                            "WelsInitRefList()::EC memcpy overlap.",
                        );
                    }
                    _ => {
                        for (i, len) in spans(pRef) {
                            let plane = pRef.plane_mut(i);
                            if plane.is_empty() {
                                continue;
                            }
                            let base = plane.origin();
                            plane.as_mut_slice()[base..base + len].fill(128);
                        }
                    }
                }
                pRef.iFrameNum = 0;
                pRef.iFramePoc = 0;
                pRef.uiTemporalId = 0;
                pRef.uiQualityId = 0;
                pRef.eSliceType = eSliceType;

                pRef.expand_as_reference();
                AddShortTermToList(pCtx, false, ec_slot);
            } else {
                WelsLog(
                    pCtx.sLogCtx,
                    WELS_LOG_ERROR,
                    "WelsInitRefList()::PrefetchPic for EC errors.",
                );
                pCtx.iErrorCode |= dsOutOfMemory;
                return ERR_INFO_REF_COUNT_OVERFLOW;
            }
        }
    }
    ERR_NONE
}

/// Processes an individual MMCO memory management command.
///
/// Matches `static int32_t MMCOProcess (...)` in `manage_dec_ref.cpp`.
pub fn MMCOProcess(
    pCtx: &mut SWelsDecoderContext,
    bTmpRefSet: bool,
    uiMmcoType: u32,
    iShortFrameNum: i32,
    uiLongTermPicNum: u32,
    iLongTermFrameIdx: i32,
    iMaxLongTermFrameIdx: i32,
) -> i32 {
    let mut iRet = ERR_NONE;

    match uiMmcoType {
        MMCO_SHORT2UNUSED => {
            if WelsDelShortFromListSetUnref(pCtx, bTmpRefSet, iShortFrameNum).is_none() {
                WelsLog(
                    pCtx.sLogCtx,
                    WELS_LOG_WARNING,
                    "MMCO_SHORT2UNUSED: delete an empty entry from short term list",
                );
            }
        }
        MMCO_LONG2UNUSED => {
            if WelsDelLongFromListSetUnref(pCtx, bTmpRefSet, uiLongTermPicNum).is_none() {
                WelsLog(
                    pCtx.sLogCtx,
                    WELS_LOG_WARNING,
                    "MMCO_LONG2UNUSED: delete an empty entry from long term list",
                );
            }
        }
        MMCO_SHORT2LONG => {
            if iLongTermFrameIdx > ref_set(pCtx, bTmpRefSet).iMaxLongTermFrameIdx {
                return ERR_INFO_INVALID_MMCO_LONG_TERM_IDX_EXCEED_MAX;
            }
            let short_slot = WelsDelShortFromList(pCtx, bTmpRefSet, iShortFrameNum);
            if short_slot.is_none() {
                WelsLog(
                    pCtx.sLogCtx,
                    WELS_LOG_WARNING,
                    "MMCO_LONG2LONG: delete an empty entry from short term list",
                );
            } else if pool_pic(&pCtx.pPicBuff, short_slot).is_some_and(|p| p.bIsNonExisting) {
                // ITU-T H.264 8.2.5.4.3: a non-existing frame cannot be marked as long-term.
                if let Some(pPic) = pool_pic_mut(&mut pCtx.pPicBuff, short_slot) {
                    SetUnRef(pPic);
                }
                WelsLog(
                    pCtx.sLogCtx,
                    WELS_LOG_WARNING,
                    "MMCO_SHORT2LONG: cannot mark a non-existing gap frame as long-term",
                );
            } else {
                pCtx.bCurAuContainLtrMarkSeFlag = true;
                pCtx.iFrameNumOfAuMarkedLtr = iShortFrameNum;
                WelsLog(
                    pCtx.sLogCtx,
                    WELS_LOG_INFO,
                    &format!(
                        "ex_mark_avc():::MMCO_SHORT2LONG:::LTR marking....iFrameNum: {}",
                        pCtx.iFrameNumOfAuMarkedLtr
                    ),
                );
                iRet = MarkAsLongTerm(
                    pCtx,
                    bTmpRefSet,
                    short_slot,
                    iLongTermFrameIdx,
                    uiLongTermPicNum,
                );
            }
        }
        MMCO_SET_MAX_LONG => {
            ref_set(pCtx, bTmpRefSet).iMaxLongTermFrameIdx = iMaxLongTermFrameIdx;
            let mut i = 0;
            while i < (ref_set(pCtx, bTmpRefSet).uiLongRefCount[LIST_0] as usize) {
                let entry = ref_set(pCtx, bTmpRefSet).pLongRefList[LIST_0][i];
                let iCurLongTermFrameIdx =
                    pool_pic(&pCtx.pPicBuff, entry).map(|p| p.iLongTermFrameIdx);
                match iCurLongTermFrameIdx {
                    Some(idx) if idx > ref_set(pCtx, bTmpRefSet).iMaxLongTermFrameIdx => {
                        WelsDelLongFromListSetUnref(pCtx, bTmpRefSet, idx as u32);
                    }
                    _ => i += 1,
                }
            }
        }
        MMCO_RESET => {
            WelsResetRefPic(pCtx);
            if bTmpRefSet {
                pCtx.sTmpRefPic = pCtx.sRefPic;
            }
            {
                let last = &mut pCtx.pLastDecPicInfo;
                last.bLastHasMmco5 = true;
            }
        }
        MMCO_LONG => {
            if iLongTermFrameIdx > ref_set(pCtx, bTmpRefSet).iMaxLongTermFrameIdx {
                return ERR_INFO_INVALID_MMCO_LONG_TERM_IDX_EXCEED_MAX;
            }
            WelsDelLongFromListSetUnref(pCtx, bTmpRefSet, iLongTermFrameIdx as u32);
            let num_ref_frames = active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps)
                .map_or(1, |sps| sps.iNumRefFrames as u8);
            if ref_set(pCtx, bTmpRefSet).uiLongRefCount[LIST_0]
                + ref_set(pCtx, bTmpRefSet).uiShortRefCount[LIST_0]
                >= num_ref_frames.max(1)
            {
                return ERR_INFO_INVALID_MMCO_REF_NUM_OVERFLOW;
            }
            pCtx.bCurAuContainLtrMarkSeFlag = true;
            pCtx.iFrameNumOfAuMarkedLtr = pCtx.iFrameNum;
            WelsLog(
                pCtx.sLogCtx,
                WELS_LOG_INFO,
                &format!(
                    "ex_mark_avc():::MMCO_LONG:::LTR marking....iFrameNum: {}",
                    pCtx.iFrameNum
                ),
            );
            iRet = AddLongTermToList(
                pCtx,
                bTmpRefSet,
                pCtx.pDec,
                iLongTermFrameIdx,
                uiLongTermPicNum,
            );
        }
        _ => {}
    }
    iRet
}

/// Executes all parsed MMCO memory management commands in sequence.
///
/// Matches `static int32_t MMCO (PWelsDecoderContext pCtx, PRefPic pRefPic, PRefPicMarking pRefPicMarking)`.
pub fn MMCO(
    pCtx: &mut SWelsDecoderContext,
    pCurDqLayer: Option<&DqLayerState>,
    bTmpRefSet: bool,
    marking: &SRefPicMarking,
) -> i32 {
    let ps = &pCtx.sSpsPpsCtx;
    let uiLog2MaxFrameNum = pCurDqLayer
        .and_then(|layer| sps_of(ps, layer.sLayerInfo.sps_ref))
        .or_else(|| active_sps(ps, pCtx.active_sps))
        .map_or(4, |sps| sps.uiLog2MaxFrameNum);

    let mut i = 0usize;
    while i < MAX_MMCO_COUNT && marking.sMmcoRef[i].uiMmcoType != MMCO_END {
        let uiMmcoType = marking.sMmcoRef[i].uiMmcoType;
        let iShortFrameNum = (pCtx.iFrameNum - marking.sMmcoRef[i].iDiffOfPicNum)
            & ((1i32 << uiLog2MaxFrameNum) - 1);
        let uiLongTermPicNum = marking.sMmcoRef[i].uiLongTermPicNum;
        let iLongTermFrameIdx = marking.sMmcoRef[i].iLongTermFrameIdx;
        let iMaxLongTermFrameIdx = marking.sMmcoRef[i].iMaxLongTermFrameIdx;

        if uiMmcoType > MMCO_LONG {
            return ERR_INFO_INVALID_MMCO_OPCODE_BASE;
        }
        let iRet = MMCOProcess(
            pCtx,
            bTmpRefSet,
            uiMmcoType,
            iShortFrameNum,
            uiLongTermPicNum,
            iLongTermFrameIdx,
            iMaxLongTermFrameIdx,
        );
        if iRet != ERR_NONE {
            return iRet;
        }
        i += 1;
    }
    if i == MAX_MMCO_COUNT {
        return ERR_INFO_INVALID_MMCO_NUM;
    }
    ERR_NONE
}

/// ITU-T H.264 8.2.5.2: decoding process for gaps in `frame_num` when
/// `gaps_in_frame_num_value_allowed_flag == 1`.
///
/// Generates non-existing short-term reference frames for each `UnusedShortTermFrameNum`
/// between `PrevRefFrameNum` and `target_frame_num`, applying 8.2.5.3 sliding-window
/// eviction before each insertion. Departs from upstream `decoder_core.cpp:2724`, which
/// handles only `bGapsInFrameNumValueAllowedFlag == false`.
pub fn WelsFillFrameNumGaps(
    pCtx: &mut SWelsDecoderContext,
    sps_ref: Option<crate::decoder::decoder_context::SpsRef>,
    target_frame_num: i32,
) -> i32 {
    let Some(sps) = sps_of(&pCtx.sSpsPpsCtx, sps_ref).copied() else {
        return ERR_NONE;
    };
    let (bGapsAllowed, uiLog2MaxFrameNum, iSpsId, iNumRefFrames) = (
        sps.bGapsInFrameNumValueAllowedFlag,
        sps.uiLog2MaxFrameNum,
        sps.iSpsId,
        sps.iNumRefFrames,
    );
    if !bGapsAllowed {
        return ERR_NONE;
    }

    let prev = pCtx.pLastDecPicInfo.iPrevFrameNum;
    if prev < 0 {
        return ERR_NONE;
    }
    let max_frame_num = 1i32 << uiLog2MaxFrameNum;
    let wrap = max_frame_num - 1;
    let target = target_frame_num & wrap;
    let prev_wrapped = prev & wrap;
    if target == prev_wrapped || target == ((prev_wrapped + 1) & wrap) {
        return ERR_NONE;
    }

    let gap_len = (target - prev_wrapped - 1) & wrap;
    let mut unused_fn = (prev_wrapped + 1) & wrap;

    // Bound work on large `frame_num` gaps: only the final `max_kept` non-existing
    // frames can survive sliding-window eviction.
    let long_cnt = pCtx.sRefPic.uiLongRefCount[LIST_0] as i32;
    let max_kept = (iNumRefFrames - long_cnt).clamp(0, MAX_REF_PIC_COUNT as i32);
    if gap_len > max_kept {
        while pCtx.sRefPic.uiShortRefCount[LIST_0] > 0 {
            let last_idx = (pCtx.sRefPic.uiShortRefCount[LIST_0] - 1) as usize;
            let entry = pCtx.sRefPic.pShortRefList[LIST_0][last_idx];
            if let Some(fnum) = pool_pic(&pCtx.pPicBuff, entry).map(|p| p.iFrameNum) {
                let _ = WelsDelShortFromListSetUnref(pCtx, false, fnum);
            } else {
                break;
            }
        }
        unused_fn = (target - max_kept) & wrap;
        let skipped_last_fn = (unused_fn - 1) & wrap;
        pCtx.pLastDecPicInfo.iPrevFrameNum = skipped_last_fn;
        if sps.uiPocType != 0 {
            let prev_poc_fn = if pCtx.pLastDecPicInfo.bPrevPicHasMmco5 {
                0
            } else {
                pCtx.pLastDecPicInfo.iPrevPocFrameNum
            };
            let prev_off = if pCtx.pLastDecPicInfo.bPrevPicHasMmco5 {
                0i64
            } else {
                pCtx.pLastDecPicInfo.iPrevFrameNumOffset as i64
            };
            let new_off = if prev_poc_fn > skipped_last_fn {
                prev_off.saturating_add(max_frame_num as i64)
            } else {
                prev_off
            };
            pCtx.pLastDecPicInfo.iPrevFrameNumOffset =
                new_off.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
            pCtx.pLastDecPicInfo.iPrevPocFrameNum = skipped_last_fn;
            pCtx.pLastDecPicInfo.bPrevPicHasMmco5 = false;
        }
    }

    let pps_id = active_pps(&pCtx.sSpsPpsCtx, pCtx.active_pps).map(|p| p.iPpsId);
    while unused_fn != target {
        // Evict any stale short-term entry carrying `unused_fn` before sliding-window
        // eviction so `AddShortTermToList` cannot hit `ERR_INFO_DUPLICATE_FRAME_NUM`
        // and orphan the replaced slot with `bUsedAsRef = true`.
        let _ = WelsDelShortFromListSetUnref(pCtx, false, unused_fn);
        if SlidingWindow(pCtx, false) != ERR_NONE {
            break;
        }
        let prev_pic_id = prev_dpb_id(&pCtx.pLastDecPicInfo);
        let Some(gap_slot) =
            pic_pool_mut(pCtx).and_then(|pool| pool.prefetch_free_excluding(prev_pic_id))
        else {
            break;
        };
        // ITU-T H.264 8.2.5.2: when `pic_order_cnt_type != 0`, derive POC for each
        // generated non-existing frame as a non-IDR reference frame (`nal_ref_idc = 1`,
        // `delta_pic_order_cnt = [0, 0]`).
        let gap_poc = if sps.uiPocType != 0 {
            let mut gap_sh = SSliceHeader::default();
            gap_sh.iFrameNum = unused_fn;
            let (_, _, poc) = crate::decoder::decoder_core::DerivePictureOrderCount(
                &sps,
                &gap_sh,
                false,
                1,
                &mut pCtx.pLastDecPicInfo,
            );
            pCtx.pLastDecPicInfo.bLastHasMmco5 = false;
            crate::decoder::decoder_core::FinishPictureOrderCount(&mut pCtx.pLastDecPicInfo);
            poc
        } else {
            0
        };
        let (pGap, pRefs) = pic_and_refs_mut(&mut pCtx.pPicBuff, Some(gap_slot));
        if let Some(pGap) = pGap {
            let spans = [
                (0usize, (pGap.linesize(0) * pGap.iHeightInPixel) as usize),
                (1, (pGap.linesize(1) * pGap.iHeightInPixel / 2) as usize),
                (2, (pGap.linesize(2) * pGap.iHeightInPixel / 2) as usize),
            ];
            match pRefs.classify(prev_pic_id) {
                RefSlot::Other(prev_pic)
                    if pGap.iWidthInPixel == prev_pic.iWidthInPixel
                        && pGap.iHeightInPixel == prev_pic.iHeightInPixel =>
                {
                    for (i, len) in spans {
                        if pGap.plane(i).is_empty() || prev_pic.plane(i).is_empty() {
                            continue;
                        }
                        let (src_base, dst_base) =
                            (prev_pic.plane(i).origin(), pGap.plane(i).origin());
                        let src = &prev_pic.plane(i).as_slice()[src_base..src_base + len];
                        pGap.plane_mut(i).as_mut_slice()[dst_base..dst_base + len]
                            .copy_from_slice(src);
                    }
                }
                _ => {
                    for (i, len) in spans {
                        let plane = pGap.plane_mut(i);
                        if plane.is_empty() {
                            continue;
                        }
                        let base = plane.origin();
                        plane.as_mut_slice()[base..base + len].fill(128);
                    }
                }
            }
            pGap.bIsComplete = false;
            pGap.bIsNonExisting = true;
            pGap.iSpsId = iSpsId;
            if let Some(pid) = pps_id {
                pGap.iPpsId = pid;
            }
            pGap.iFrameNum = unused_fn;
            pGap.iFramePoc = gap_poc;
            pGap.uiTemporalId = 0;
            pGap.uiQualityId = 0;
            pGap.bIdrFlag = false;
            pGap.eSliceType = P_SLICE;
            pGap.pRefPic = [[None; MAX_DPB_COUNT]; LIST_A];
            pGap.pMbType
                .as_mut_slice()
                .fill(crate::decoder::mv_pred::MB_TYPE_INTRA16x16);
            pGap.expand_as_reference();
        }
        if AddShortTermToList(pCtx, false, Some(gap_slot)) != ERR_NONE {
            if let Some(pGap) = pool_pic_mut(&mut pCtx.pPicBuff, Some(gap_slot)) {
                SetUnRef(pGap);
            }
            break;
        }
        pCtx.pLastDecPicInfo.iPrevFrameNum = unused_fn;
        unused_fn = (unused_fn + 1) & wrap;
    }

    // If all DPB slots are occupied by long-term references (`SlidingWindow` cannot
    // evict a short-term slot), still advance `PrevRefFrameNum` and POC state across
    // any remaining gap frames per 8.2.5.2.
    if unused_fn != target {
        let last_gap_fn = (target - 1) & wrap;
        pCtx.pLastDecPicInfo.iPrevFrameNum = last_gap_fn;
        if sps.uiPocType != 0 {
            let prev_poc_fn = if pCtx.pLastDecPicInfo.bPrevPicHasMmco5 {
                0
            } else {
                pCtx.pLastDecPicInfo.iPrevPocFrameNum
            };
            let prev_off = if pCtx.pLastDecPicInfo.bPrevPicHasMmco5 {
                0i64
            } else {
                pCtx.pLastDecPicInfo.iPrevFrameNumOffset as i64
            };
            let new_off = if prev_poc_fn > last_gap_fn {
                prev_off.saturating_add(max_frame_num as i64)
            } else {
                prev_off
            };
            pCtx.pLastDecPicInfo.iPrevFrameNumOffset =
                new_off.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
            pCtx.pLastDecPicInfo.iPrevPocFrameNum = last_gap_fn;
            pCtx.pLastDecPicInfo.bPrevPicHasMmco5 = false;
        }
    }

    ERR_NONE
}

/// Populates `pRefList[LIST_0]` for standard P-slices.
///
/// Matches `int32_t WelsInitRefList (PWelsDecoderContext pCtx, int32_t iPoc)` in `manage_dec_ref.cpp`.
pub fn WelsInitRefList(
    pCtx: &mut SWelsDecoderContext,
    pCurDqLayer: Option<&mut DqLayerState>,
    _iPoc: i32,
) -> i32 {
    let err = WelsCheckAndRecoverForFutureDecoding(pCtx);
    if err != ERR_NONE {
        return err;
    }
    WrapShortRefPicNum(pCtx, pCurDqLayer);

    for i in 0..MAX_DPB_COUNT {
        pCtx.sRefPic.pRefList[LIST_0][i] = None;
    }

    let mut iCount = 0usize;
    let short_count = pCtx.sRefPic.uiShortRefCount[LIST_0] as usize;
    for i in 0..short_count {
        if iCount < MAX_REF_PIC_COUNT {
            pCtx.sRefPic.pRefList[LIST_0][iCount] = pCtx.sRefPic.pShortRefList[LIST_0][i];
            iCount += 1;
        }
    }

    let long_count = pCtx.sRefPic.uiLongRefCount[LIST_0] as usize;
    for i in 0..long_count {
        if iCount < MAX_REF_PIC_COUNT {
            pCtx.sRefPic.pRefList[LIST_0][iCount] = pCtx.sRefPic.pLongRefList[LIST_0][i];
            iCount += 1;
        }
    }
    pCtx.sRefPic.uiRefCount[LIST_0] = iCount as u8;
    ERR_NONE
}

/// Populates dual reference picture lists (`pRefList[0]` and `pRefList[1]`) for B-slices.
///
/// Matches `int32_t WelsInitBSliceRefList (PWelsDecoderContext pCtx, int32_t iPoc)` in `manage_dec_ref.cpp`.
pub fn WelsInitBSliceRefList(
    pCtx: &mut SWelsDecoderContext,
    pCurDqLayer: Option<&mut DqLayerState>,
    iPoc: i32,
) -> i32 {
    let err = WelsCheckAndRecoverForFutureDecoding(pCtx);
    if err != ERR_NONE {
        return err;
    }
    // ITU-T H.264 8.2.4.2.3: when `pic_order_cnt_type == 0`, non-existing gap frames
    // have no derived POC and are excluded from both initial B-slice reference lists.
    let exclude_non_existing = pCurDqLayer
        .as_deref()
        .and_then(|dq| {
            sps_of(
                &pCtx.sSpsPpsCtx,
                dq.sLayerInfo
                    .sSliceInLayer
                    .sSliceHeaderExt
                    .sSliceHeader
                    .sps_ref,
            )
        })
        .or_else(|| active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps))
        .is_some_and(|sps| sps.uiPocType == 0);
    WrapShortRefPicNum(pCtx, pCurDqLayer);

    for i in 0..MAX_DPB_COUNT {
        pCtx.sRefPic.pRefList[LIST_0][i] = None;
        pCtx.sRefPic.pRefList[LIST_1][i] = None;
    }

    let mut iLSCurrPocCount = 0usize;
    let mut iLTCurrPocCount = 0usize;
    let mut pLSCurrPocList0: [Option<PicId>; MAX_DPB_COUNT] = [None; MAX_DPB_COUNT];
    let mut pLTCurrPocList0: [Option<PicId>; MAX_DPB_COUNT] = [None; MAX_DPB_COUNT];

    let short_count = pCtx.sRefPic.uiShortRefCount[LIST_0] as usize;
    for i in 0..short_count {
        let poc = short_ref_pic(&pCtx.pPicBuff, &pCtx.sRefPic, i)
            .filter(|p| !(exclude_non_existing && p.bIsNonExisting))
            .map(|p| p.iFramePoc);
        if matches!(poc, Some(poc) if poc < iPoc) {
            pLSCurrPocList0[iLSCurrPocCount] = pCtx.sRefPic.pShortRefList[LIST_0][i];
            iLSCurrPocCount += 1;
        }
    }
    for i in (0..short_count).rev() {
        let poc = short_ref_pic(&pCtx.pPicBuff, &pCtx.sRefPic, i)
            .filter(|p| !(exclude_non_existing && p.bIsNonExisting))
            .map(|p| p.iFramePoc);
        if matches!(poc, Some(poc) if poc > iPoc) {
            pLTCurrPocList0[iLTCurrPocCount] = pCtx.sRefPic.pShortRefList[LIST_0][i];
            iLTCurrPocCount += 1;
        }
    }

    // ITU-T H.264 8.2.4.2.3 / 8.2.4.1: long-term reference frames follow short-term
    // references in ascending `LongTermPicNum` (`LongTermFrameIdx`) order, which
    // `AddLongTermToList` already maintains. Do not sort `pLongRefList` by POC as
    // upstream does (`manage_dec_ref.cpp:303-311`).
    let long_count = pCtx.sRefPic.uiLongRefCount[LIST_0] as usize;

    let iCurrPocCount = iLSCurrPocCount + iLTCurrPocCount;
    let mut iCount = 0usize;

    // LIST_0 assembly
    for i in 0..iLSCurrPocCount {
        pCtx.sRefPic.pRefList[LIST_0][iCount] = pLSCurrPocList0[i];
        iCount += 1;
    }
    if iLSCurrPocCount > 1 {
        for i in 0..iLSCurrPocCount {
            for j in (i + 1)..iLSCurrPocCount {
                let poc_j = ref_pic(&pCtx.pPicBuff, &pCtx.sRefPic, LIST_0, j).map(|p| p.iFramePoc);
                let poc_i = ref_pic(&pCtx.pPicBuff, &pCtx.sRefPic, LIST_0, i).map(|p| p.iFramePoc);
                if matches!((poc_j, poc_i), (Some(pj), Some(pi)) if pj > pi) {
                    pCtx.sRefPic.pRefList[LIST_0].swap(i, j);
                }
            }
        }
    }
    for i in 0..iLTCurrPocCount {
        pCtx.sRefPic.pRefList[LIST_0][iCount] = pLTCurrPocList0[i];
        iCount += 1;
    }
    if iLTCurrPocCount > 1 {
        for i in iLSCurrPocCount..iCurrPocCount {
            for j in (i + 1)..iCurrPocCount {
                let poc_j = ref_pic(&pCtx.pPicBuff, &pCtx.sRefPic, LIST_0, j).map(|p| p.iFramePoc);
                let poc_i = ref_pic(&pCtx.pPicBuff, &pCtx.sRefPic, LIST_0, i).map(|p| p.iFramePoc);
                if matches!((poc_j, poc_i), (Some(pj), Some(pi)) if pj < pi) {
                    pCtx.sRefPic.pRefList[LIST_0].swap(i, j);
                }
            }
        }
    }
    for i in 0..long_count {
        pCtx.sRefPic.pRefList[LIST_0][iCount] = pCtx.sRefPic.pLongRefList[LIST_0][i];
        iCount += 1;
    }
    pCtx.sRefPic.uiRefCount[LIST_0] = iCount as u8;

    // LIST_1 assembly
    iCount = 0;
    for i in 0..iLTCurrPocCount {
        pCtx.sRefPic.pRefList[LIST_1][iCount] = pLTCurrPocList0[i];
        iCount += 1;
    }
    if iLTCurrPocCount > 1 {
        for i in 0..iLTCurrPocCount {
            for j in (i + 1)..iLTCurrPocCount {
                let poc_j = ref_pic(&pCtx.pPicBuff, &pCtx.sRefPic, LIST_1, j).map(|p| p.iFramePoc);
                let poc_i = ref_pic(&pCtx.pPicBuff, &pCtx.sRefPic, LIST_1, i).map(|p| p.iFramePoc);
                if matches!((poc_j, poc_i), (Some(pj), Some(pi)) if pj < pi) {
                    pCtx.sRefPic.pRefList[LIST_1].swap(i, j);
                }
            }
        }
    }
    for i in 0..iLSCurrPocCount {
        pCtx.sRefPic.pRefList[LIST_1][iCount] = pLSCurrPocList0[i];
        iCount += 1;
    }
    if iLSCurrPocCount > 1 {
        for i in iLTCurrPocCount..iCurrPocCount {
            for j in (i + 1)..iCurrPocCount {
                let poc_j = ref_pic(&pCtx.pPicBuff, &pCtx.sRefPic, LIST_1, j).map(|p| p.iFramePoc);
                let poc_i = ref_pic(&pCtx.pPicBuff, &pCtx.sRefPic, LIST_1, i).map(|p| p.iFramePoc);
                if matches!((poc_j, poc_i), (Some(pj), Some(pi)) if pj > pi) {
                    pCtx.sRefPic.pRefList[LIST_1].swap(i, j);
                }
            }
        }
    }
    for i in 0..long_count {
        pCtx.sRefPic.pRefList[LIST_1][iCount] = pCtx.sRefPic.pLongRefList[LIST_0][i];
        iCount += 1;
    }
    pCtx.sRefPic.uiRefCount[LIST_1] = iCount as u8;

    // H.264 8.2.4.2.3 step 3: when RefPicList1 has more than one entry and is identical to
    // RefPicList0, switch RefPicList1[0] and RefPicList1[1].
    if iCount > 1
        && pCtx.sRefPic.pRefList[LIST_1][..iCount] == pCtx.sRefPic.pRefList[LIST_0][..iCount]
    {
        pCtx.sRefPic.pRefList[LIST_1].swap(0, 1);
    }

    ERR_NONE
}

/// Modifies the active reference picture lists based on parsed RPLR commands.
///
/// Matches `int32_t WelsReorderRefList (PWelsDecoderContext pCtx)` in `manage_dec_ref.cpp`.
pub fn WelsReorderRefList(
    pCtx: &mut SWelsDecoderContext,
    pCurDqLayer: Option<&mut DqLayerState>,
) -> i32 {
    if pCtx.eSliceType == I_SLICE || pCtx.eSliceType == SI_SLICE {
        return ERR_NONE;
    }
    let Some(pCurDqLayer) = pCurDqLayer else {
        return ERR_INFO_INVALID_PTR;
    };

    let Some(reorder_syn) = pCurDqLayer.sRefPicListReordering.as_ref() else {
        return ERR_INFO_INVALID_PTR;
    };

    let Some(pSps) = sps_of(
        &pCtx.sSpsPpsCtx,
        pCurDqLayer
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .sps_ref,
    ) else {
        return ERR_INFO_INVALID_PTR;
    };

    let list_count = if pCtx.eSliceType == B_SLICE { 2 } else { 1 };

    for listIdx in 0..list_count {
        let iRefCount = pCurDqLayer
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .uiRefCount[listIdx];
        // 8.2.4.3 runs one command per entry of the list being modified, and that list is
        // num_ref_idx_lX_active long, which duplicated references can push past
        // `iPicQueueNumber` (num_ref_frames + 2) — so the extent covers both.
        // `ParseRefPicListReordering` rejects more than `uiRefCount` commands, and rejects
        // `uiRefCount` above MAX_REF_PIC_COUNT, so the extents stay inside `pRefList`.
        let iMaxRefIdx = (pCtx.iPicQueueNumber as usize)
            .max(iRefCount.max(0) as usize)
            .min(MAX_REF_PIC_COUNT);
        let mut iPredFrameNum = pCurDqLayer
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .iFrameNum;
        let iMaxPicNum = 1i32 << pSps.uiLog2MaxFrameNum;
        let mut iReorderingIndex = 0usize;

        if iRefCount <= 0 {
            pCtx.iErrorCode = dsNoParamSets;
            return ERR_INFO_REFERENCE_PIC_LOST;
        }

        if reorder_syn.bRefPicListReorderingFlag[listIdx] {
            // ITU-T H.264 8.2.4.3.1 / 8.2.4.3.2: look up the target reference directly in
            // `pShortRefList` / `pLongRefList` rather than scanning `pRefList[0..iMaxRefIdx]`,
            // so a reference pushed past `MAX_REF_PIC_COUNT - 1` by earlier duplicate-entry
            // commands is still found. Departs from upstream `manage_dec_ref.cpp:355-433`.
            let short_count = pCtx.sRefPic.uiShortRefCount[LIST_0] as usize;
            let long_count = pCtx.sRefPic.uiLongRefCount[LIST_0] as usize;
            while iReorderingIndex < MAX_REF_PIC_COUNT
                && iReorderingIndex <= iMaxRefIdx
                && reorder_syn.sReorderingSyn[listIdx][iReorderingIndex].uiReorderingOfPicNumsIdc
                    != 3
            {
                let uiReorderingOfPicNumsIdc =
                    reorder_syn.sReorderingSyn[listIdx][iReorderingIndex].uiReorderingOfPicNumsIdc;
                let mut target_slot: Option<PicId> = None;

                if uiReorderingOfPicNumsIdc < 2 {
                    let iAbsDiffPicNum = (reorder_syn.sReorderingSyn[listIdx][iReorderingIndex]
                        .uiAbsDiffPicNumMinus1
                        + 1) as i32;
                    if uiReorderingOfPicNumsIdc == 0 {
                        iPredFrameNum -= iAbsDiffPicNum;
                    } else {
                        iPredFrameNum += iAbsDiffPicNum;
                    }
                    iPredFrameNum &= iMaxPicNum - 1;

                    for i in 0..short_count {
                        let slot = pCtx.sRefPic.pShortRefList[LIST_0][i];
                        // ITU-T H.264 8.2.4.3.1: `picNumLX` shall not match a
                        // short-term reference picture marked as "non-existing".
                        let cur = short_ref_pic(&pCtx.pPicBuff, &pCtx.sRefPic, i)
                            .filter(|c| {
                                c.iFrameNum == iPredFrameNum && !c.bIsLongRef && !c.bIsNonExisting
                            })
                            .map(|c| (c.uiQualityId, c.iSpsId));
                        if let Some((uiQualityId, iSpsId)) = cur {
                            if pCurDqLayer.sLayerInfo.sNalHeaderExt.uiQualityId == uiQualityId
                                && pCurDqLayer
                                    .sLayerInfo
                                    .sSliceInLayer
                                    .sSliceHeaderExt
                                    .sSliceHeader
                                    .iSpsId
                                    != iSpsId
                            {
                                WelsLog(
                                    pCtx.sLogCtx,
                                    WELS_LOG_WARNING,
                                    &format!(
                                        "WelsReorderRefList()::::BASE LAYER::::iSpsId:{}, ref_sps_id:{}",
                                        pCurDqLayer
                                            .sLayerInfo
                                            .sSliceInLayer
                                            .sSliceHeaderExt
                                            .sSliceHeader
                                            .iSpsId,
                                        iSpsId
                                    ),
                                );
                                pCtx.iErrorCode = dsNoParamSets;
                                return ERR_INFO_REFERENCE_PIC_LOST;
                            }
                            target_slot = slot;
                            break;
                        }
                    }
                } else if uiReorderingOfPicNumsIdc == 2 {
                    let target_long = reorder_syn.sReorderingSyn[listIdx][iReorderingIndex]
                        .uiLongTermPicNum as i32;
                    for i in 0..long_count {
                        let slot = pCtx.sRefPic.pLongRefList[LIST_0][i];
                        let cur = long_ref_pic(&pCtx.pPicBuff, &pCtx.sRefPic, i)
                            .filter(|c| c.bIsLongRef && c.iLongTermFrameIdx == target_long)
                            .map(|c| (c.uiQualityId, c.iSpsId));
                        if let Some((uiQualityId, iSpsId)) = cur {
                            if pCurDqLayer.sLayerInfo.sNalHeaderExt.uiQualityId == uiQualityId
                                && pCurDqLayer
                                    .sLayerInfo
                                    .sSliceInLayer
                                    .sSliceHeaderExt
                                    .sSliceHeader
                                    .iSpsId
                                    != iSpsId
                            {
                                WelsLog(
                                    pCtx.sLogCtx,
                                    WELS_LOG_WARNING,
                                    &format!(
                                        "WelsReorderRefList()::::BASE LAYER::::iSpsId:{}, ref_sps_id:{}",
                                        pCurDqLayer
                                            .sLayerInfo
                                            .sSliceInLayer
                                            .sSliceHeaderExt
                                            .sSliceHeader
                                            .iSpsId,
                                        iSpsId
                                    ),
                                );
                                pCtx.iErrorCode = dsNoParamSets;
                                return ERR_INFO_REFERENCE_PIC_LOST;
                            }
                            target_slot = slot;
                            break;
                        }
                    }
                }

                let Some(pPic) = target_slot else {
                    return ERR_INFO_REFERENCE_PIC_LOST;
                };

                shift_dpb_entries(
                    &mut pCtx.sRefPic.pRefList[listIdx],
                    iReorderingIndex,
                    iReorderingIndex + 1,
                    MAX_REF_PIC_COUNT - iReorderingIndex,
                );
                pCtx.sRefPic.pRefList[listIdx][iReorderingIndex] = Some(pPic);
                iReorderingIndex += 1;

                let mut n_idx = iReorderingIndex;
                for c_idx in iReorderingIndex..=MAX_REF_PIC_COUNT {
                    if pCtx.sRefPic.pRefList[listIdx][c_idx] != Some(pPic) {
                        pCtx.sRefPic.pRefList[listIdx][n_idx] =
                            pCtx.sRefPic.pRefList[listIdx][c_idx];
                        n_idx += 1;
                    }
                }
                for clear_idx in n_idx..=MAX_REF_PIC_COUNT {
                    pCtx.sRefPic.pRefList[listIdx][clear_idx] = None;
                }
            }
        }
    }
    ERR_NONE
}

/// Reference picture list reordering used in production by `InitRefPicList` for
/// non-Baseline CABAC slices (upstream `manage_dec_ref.cpp` still labels it "test code").
///
/// Matches `int32_t WelsReorderRefList2 (PWelsDecoderContext pCtx)` in `manage_dec_ref.cpp`.
pub fn WelsReorderRefList2(
    pCtx: &mut SWelsDecoderContext,
    pCurDqLayer: Option<&mut DqLayerState>,
) -> i32 {
    if pCtx.eSliceType == I_SLICE || pCtx.eSliceType == SI_SLICE {
        return ERR_NONE;
    }
    let Some(pCurDqLayer) = pCurDqLayer else {
        return ERR_INFO_INVALID_PTR;
    };

    let Some(reorder_syn) = pCurDqLayer.sRefPicListReordering.as_ref() else {
        return ERR_INFO_INVALID_PTR;
    };

    let Some(pSps) = sps_of(
        &pCtx.sSpsPpsCtx,
        pCurDqLayer
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .sps_ref,
    ) else {
        return ERR_INFO_INVALID_PTR;
    };

    let iShortRefCount = pCtx.sRefPic.uiShortRefCount[LIST_0] as usize;
    let iLongRefCount = pCtx.sRefPic.uiLongRefCount[LIST_0] as usize;
    let iCurFrameNum = pCurDqLayer
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader
        .iFrameNum;
    let iMaxPicNum = 1i32 << pSps.uiLog2MaxFrameNum;
    let iListCount = if pCtx.eSliceType == B_SLICE { 2 } else { 1 };

    for listIdx in 0..iListCount {
        let mut iCount = 0usize;
        let iRefCount = (pCurDqLayer
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .uiRefCount[listIdx] as usize)
            .min(MAX_REF_PIC_COUNT);
        if iRefCount == 0 {
            pCtx.iErrorCode = dsNoParamSets;
            return ERR_INFO_REFERENCE_PIC_LOST;
        }

        if reorder_syn.bRefPicListReorderingFlag[listIdx] {
            let mut iPredFrameNum = iCurFrameNum;
            let mut i = 0usize;
            while i < MAX_REF_PIC_COUNT
                && reorder_syn.sReorderingSyn[listIdx][i].uiReorderingOfPicNumsIdc != 3
            {
                // 8.2.4.3 runs the commands over a list num_ref_idx_lX_active entries long,
                // so the bound is `iRefCount` rather than `iPicQueueNumber`
                // (num_ref_frames + 2): duplicated references can push the list past the latter.
                if iCount >= iRefCount {
                    break;
                }

                let uiReorderingOfPicNumsIdc =
                    reorder_syn.sReorderingSyn[listIdx][i].uiReorderingOfPicNumsIdc;
                let mut target_slot: Option<PicId> = None;
                if uiReorderingOfPicNumsIdc < 2 {
                    let iAbsDiffPicNum =
                        (reorder_syn.sReorderingSyn[listIdx][i].uiAbsDiffPicNumMinus1 + 1) as i32;
                    if uiReorderingOfPicNumsIdc == 0 {
                        if iPredFrameNum - iAbsDiffPicNum < 0 {
                            iPredFrameNum -= iAbsDiffPicNum - iMaxPicNum;
                        } else {
                            iPredFrameNum -= iAbsDiffPicNum;
                        }
                    } else {
                        if iPredFrameNum + iAbsDiffPicNum >= iMaxPicNum {
                            iPredFrameNum += iAbsDiffPicNum - iMaxPicNum;
                        } else {
                            iPredFrameNum += iAbsDiffPicNum;
                        }
                    }
                    if iPredFrameNum > iCurFrameNum {
                        iPredFrameNum -= iMaxPicNum;
                    }
                    for j in 0..iShortRefCount {
                        let cur = short_ref_pic(&pCtx.pPicBuff, &pCtx.sRefPic, j);
                        // ITU-T H.264 8.2.4.3.1: `picNumLX` shall not match a
                        // short-term reference picture marked as "non-existing".
                        if cur.is_some_and(|c| {
                            !c.bIsLongRef && !c.bIsNonExisting && c.iFrameWrapNum == iPredFrameNum
                        }) {
                            target_slot = pCtx.sRefPic.pShortRefList[LIST_0][j];
                            break;
                        }
                    }
                } else if uiReorderingOfPicNumsIdc == 2 {
                    // ITU-T H.264 8.2.4.3.2 / 8.2.4.3.1: match `iLongTermFrameIdx`
                    // (`LongTermPicNum` for frames) without mutating `iPredFrameNum`
                    // (`picNumLXPred`). Departs from upstream `manage_dec_ref.cpp:495-516`.
                    let target_long =
                        reorder_syn.sReorderingSyn[listIdx][i].uiLongTermPicNum as i32;
                    for j in 0..iLongRefCount {
                        let cur = long_ref_pic(&pCtx.pPicBuff, &pCtx.sRefPic, j);
                        if cur.is_some_and(|c| c.bIsLongRef && c.iLongTermFrameIdx == target_long) {
                            target_slot = pCtx.sRefPic.pLongRefList[LIST_0][j];
                            break;
                        }
                    }
                }

                let Some(pPic) = target_slot else {
                    return ERR_INFO_REFERENCE_PIC_LOST;
                };

                for j in (iCount + 1..=iRefCount).rev() {
                    pCtx.sRefPic.pRefList[listIdx][j] = pCtx.sRefPic.pRefList[listIdx][j - 1];
                }
                pCtx.sRefPic.pRefList[listIdx][iCount] = Some(pPic);
                iCount += 1;

                let mut k_write = iCount;
                for j in iCount..=iRefCount {
                    if pCtx.sRefPic.pRefList[listIdx][j] != Some(pPic) {
                        pCtx.sRefPic.pRefList[listIdx][k_write] = pCtx.sRefPic.pRefList[listIdx][j];
                        k_write += 1;
                    }
                }
                for clear_idx in k_write..=iRefCount {
                    pCtx.sRefPic.pRefList[listIdx][clear_idx] = None;
                }
                i += 1;
            }
            for clear_idx in iRefCount..MAX_DPB_COUNT {
                pCtx.sRefPic.pRefList[listIdx][clear_idx] = None;
            }
        }

        let start_fill = (1usize).max(iCount.max(pCtx.sRefPic.uiRefCount[listIdx] as usize));
        for i in start_fill..iRefCount {
            pCtx.sRefPic.pRefList[listIdx][i] = pCtx.sRefPic.pRefList[listIdx][i - 1];
        }
        pCtx.sRefPic.uiRefCount[listIdx] =
            (iCount.max(pCtx.sRefPic.uiRefCount[listIdx] as usize)).min(iRefCount) as u8;
    }
    ERR_NONE
}

/// Commits the newly reconstructed picture into the reference picture buffer pool.
///
/// Matches `int32_t WelsMarkAsRef (PWelsDecoderContext pCtx, PPicture pLastDec)` in `manage_dec_ref.cpp`.
pub fn WelsMarkAsRef(
    pCtx: &mut SWelsDecoderContext,
    pCurDqLayer: Option<&mut DqLayerState>,
    mut pLastDec: Option<&mut SPicture>,
) -> i32 {
    // `dec!()` is the current picture: the thread arm re-borrows the caller's
    // picture, the pool arm re-resolves the handle.
    macro_rules! dec {
        () => {
            match pLastDec {
                Some(ref mut p) => Some(&mut **p),
                None => dec_pic(&mut pCtx.pPicBuff, pCtx.pDec),
            }
        };
    }
    let isThreadCtx = pLastDec.is_some();

    if dec!().is_none() {
        return ERR_INFO_INVALID_PTR;
    }

    let bTmpRefSet = isThreadCtx;

    let Some(pCurDqLayer) = pCurDqLayer else {
        return ERR_INFO_INVALID_PTR;
    };
    // Shared from here down: nothing in this function writes the layer.
    let pCurDqLayer = &*pCurDqLayer;
    let Some(pRefPicMarking) = pCurDqLayer.sRefPicMarking.as_ref() else {
        return ERR_INFO_INVALID_PTR;
    };

    let (uiQualityId, uiTemporalId) = (
        pCurDqLayer.sLayerInfo.sNalHeaderExt.uiQualityId,
        pCurDqLayer.sLayerInfo.sNalHeaderExt.uiTemporalId,
    );
    if let Some(pDec) = dec!() {
        pDec.bIsNonExisting = false;
        pDec.uiQualityId = uiQualityId;
        pDec.uiTemporalId = uiTemporalId;
    }
    if let Some(iSpsId) = active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps).map(|s| s.iSpsId) {
        if let Some(pDec) = dec!() {
            pDec.iSpsId = iSpsId;
        }
    }
    if let Some(iPpsId) = active_pps(&pCtx.sSpsPpsCtx, pCtx.active_pps).map(|p| p.iPpsId) {
        if let Some(pDec) = dec!() {
            pDec.iPpsId = iPpsId;
        }
    }

    let mut bIsIDRAU = false;
    if let Some(au) = cur_au(&mut pCtx.access_unit) {
        for j in au.uiStartPos..=au.uiEndPos {
            if let Some(nal) = au.node(j as usize) {
                if nal.sNalHeaderExt.sNalUnitHeader.eNalUnitType == NAL_UNIT_CODED_SLICE_IDR
                    || nal.sNalHeaderExt.bIdrFlag
                {
                    bIsIDRAU = true;
                    break;
                }
            }
        }
    }

    let mut iRet = ERR_NONE;
    if bIsIDRAU {
        if pRefPicMarking.bLongTermRefFlag {
            ref_set(pCtx, bTmpRefSet).iMaxLongTermFrameIdx = 0;
            AddLongTermToList(pCtx, bTmpRefSet, pCtx.pDec, 0, 0);
        } else {
            ref_set(pCtx, bTmpRefSet).iMaxLongTermFrameIdx = -1;
        }
    } else {
        if pRefPicMarking.bAdaptiveRefPicMarkingModeFlag {
            iRet = MMCO(pCtx, Some(pCurDqLayer), bTmpRefSet, pRefPicMarking);
            if iRet != ERR_NONE {
                let ec_mode = ec_active_idc(&pCtx.pParam);
                if ec_mode != ERROR_CON_DISABLE {
                    iRet = RemainOneBufferInDpbForEC(pCtx, bTmpRefSet);
                    if iRet != ERR_NONE {
                        return iRet;
                    }
                } else {
                    return iRet;
                }
            }
            if pCtx.pLastDecPicInfo.bLastHasMmco5 {
                if let Some(pDec) = dec!() {
                    pDec.iFrameNum = 0;
                    pDec.iFramePoc = 0;
                }
            }
        } else {
            iRet = SlidingWindow(pCtx, bTmpRefSet);
            if iRet != ERR_NONE {
                let ec_mode = ec_active_idc(&pCtx.pParam);
                if ec_mode != ERROR_CON_DISABLE {
                    iRet = RemainOneBufferInDpbForEC(pCtx, bTmpRefSet);
                    if iRet != ERR_NONE {
                        return iRet;
                    }
                } else {
                    return iRet;
                }
            }
        }
    }

    if !dec!().is_some_and(|pDec| pDec.bIsLongRef) {
        let num_ref_frames =
            active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps).map_or(1, |sps| sps.iNumRefFrames as u8);
        let counts = ref_set(pCtx, bTmpRefSet);
        let bDpbFull =
            counts.uiLongRefCount[LIST_0] + counts.uiShortRefCount[LIST_0] >= num_ref_frames.max(1);
        if bDpbFull {
            let ec_mode = ec_active_idc(&pCtx.pParam);
            if ec_mode != ERROR_CON_DISABLE {
                iRet = RemainOneBufferInDpbForEC(pCtx, bTmpRefSet);
                if iRet != ERR_NONE {
                    return iRet;
                }
            } else {
                return ERR_INFO_INVALID_MMCO_REF_NUM_OVERFLOW;
            }
        }
        iRet = AddShortTermToList(pCtx, bTmpRefSet, pCtx.pDec);
    }

    iRet
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::slice::SRefPicListReorderSyn;

    #[test]
    fn test_set_unref_resets_fields() {
        let mut pic = SPicture::default();
        pic.iRefCount = 0;
        pic.bUsedAsRef = true;
        pic.bIsLongRef = true;
        pic.iFrameNum = 42;

        {
            SetUnRef(&mut pic);
            assert!(!pic.bUsedAsRef);
            assert!(!pic.bIsLongRef);
            assert_eq!(pic.iFrameNum, -1);
            assert_eq!(pic.iFrameWrapNum, -1);
            assert_eq!(pic.iLongTermFrameIdx, -1);
        }
    }

    #[test]
    fn test_add_short_term_to_list_and_delete() {
        let mut pic1 = SPicture::default();
        pic1.iFrameNum = 10;
        let mut pic2 = SPicture::default();
        pic2.iFrameNum = 12;

        {
            let pool = crate::decoder::pic_queue::PicPool::over(vec![
                Some(Box::new(pic1)),
                Some(Box::new(pic2)),
            ]);
            let (s1, s2) = (Some(pool.id(0)), Some(pool.id(1)));
            let mut ctx = SWelsDecoderContext::new_boxed();
            ctx.pPicBuff = Some(pool);
            let pCtx = &mut *ctx;

            let res1 = AddShortTermToList(pCtx, false, s1);
            assert_eq!(res1, ERR_NONE);
            assert_eq!(ref_set(pCtx, false).uiShortRefCount[LIST_0], 1);
            assert_eq!(ref_set(pCtx, false).pShortRefList[LIST_0][0], s1);

            let res2 = AddShortTermToList(pCtx, false, s2);
            assert_eq!(res2, ERR_NONE);
            assert_eq!(ref_set(pCtx, false).uiShortRefCount[LIST_0], 2);
            assert_eq!(ref_set(pCtx, false).pShortRefList[LIST_0][0], s2);
            assert_eq!(ref_set(pCtx, false).pShortRefList[LIST_0][1], s1);

            let deleted = WelsDelShortFromList(pCtx, false, 10);
            assert_eq!(deleted, s1);
            assert_eq!(ref_set(pCtx, false).uiShortRefCount[LIST_0], 1);
            assert_eq!(ref_set(pCtx, false).pShortRefList[LIST_0][0], s2);
        }
    }

    #[test]
    fn test_add_long_term_sorted_order() {
        let pic1 = SPicture::default();
        let pic2 = SPicture::default();

        {
            let pool = crate::decoder::pic_queue::PicPool::over(vec![
                Some(Box::new(pic1)),
                Some(Box::new(pic2)),
            ]);
            let (s1, s2) = (Some(pool.id(0)), Some(pool.id(1)));
            let mut ctx = SWelsDecoderContext::new_boxed();
            ctx.pPicBuff = Some(pool);
            let pCtx = &mut *ctx;

            AddLongTermToList(pCtx, false, s1, 5, 5);
            AddLongTermToList(pCtx, false, s2, 2, 2);

            assert_eq!(ref_set(pCtx, false).uiLongRefCount[LIST_0], 2);
            assert_eq!(ref_set(pCtx, false).pLongRefList[LIST_0][0], s2);
            assert_eq!(ref_set(pCtx, false).pLongRefList[LIST_0][1], s1);
        }
    }

    #[test]
    fn test_wels_reset_ref_pic() {
        let mut pic = SPicture::default();
        pic.iFrameNum = 1;

        {
            let pool = crate::decoder::pic_queue::PicPool::over(vec![Some(Box::new(pic))]);
            let s = Some(pool.id(0));
            let mut ctx = SWelsDecoderContext::new_boxed();
            ctx.pPicBuff = Some(pool);
            let pCtx = &mut *ctx;

            AddShortTermToList(pCtx, false, s);
            assert_eq!(pCtx.sRefPic.uiShortRefCount[LIST_0], 1);
            WelsResetRefPic(pCtx);
            assert_eq!(pCtx.sRefPic.uiShortRefCount[LIST_0], 0);
            assert_eq!(pCtx.sRefPic.pShortRefList[LIST_0][0], None);
        }
    }

    #[test]
    fn test_b_slice_ref_list_swaps_l1_when_identical_to_l0() {
        let mut pic0 = SPicture::default();
        pic0.iFrameNum = 0;
        pic0.iFramePoc = 0;
        pic0.bUsedAsRef = true;
        pic0.bIsLongRef = false;

        let mut pic1 = SPicture::default();
        pic1.iFrameNum = 1;
        pic1.iFramePoc = 2;
        pic1.bUsedAsRef = true;
        pic1.bIsLongRef = false;

        let pool = crate::decoder::pic_queue::PicPool::over(vec![
            Some(Box::new(pic0)),
            Some(Box::new(pic1)),
        ]);
        let (s0, s1) = (Some(pool.id(0)), Some(pool.id(1)));
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(pool);
        let pCtx = &mut *ctx;

        AddShortTermToList(pCtx, false, s0);
        AddShortTermToList(pCtx, false, s1);

        // Current B-slice POC = 4 (both short-term refs have POC < 4):
        // L0 = [s1 (POC 2), s0 (POC 0)]; L1 must swap to [s0 (POC 0), s1 (POC 2)].
        assert_eq!(WelsInitBSliceRefList(pCtx, None, 4), ERR_NONE);
        assert_eq!(pCtx.sRefPic.pRefList[LIST_0][0], s1);
        assert_eq!(pCtx.sRefPic.pRefList[LIST_0][1], s0);
        assert_eq!(pCtx.sRefPic.pRefList[LIST_1][0], s0);
        assert_eq!(pCtx.sRefPic.pRefList[LIST_1][1], s1);

        // Current B-slice POC = 1 (s0 has POC 0 < 1, s1 has POC 2 > 1):
        // L0 = [s0, s1], L1 = [s1, s0] (already distinct, so no swap).
        assert_eq!(WelsInitBSliceRefList(pCtx, None, 1), ERR_NONE);
        assert_eq!(pCtx.sRefPic.pRefList[LIST_0][0], s0);
        assert_eq!(pCtx.sRefPic.pRefList[LIST_0][1], s1);
        assert_eq!(pCtx.sRefPic.pRefList[LIST_1][0], s1);
        assert_eq!(pCtx.sRefPic.pRefList[LIST_1][1], s0);
    }

    #[test]
    fn test_mmco5_reset_resyncs_threaded_snapshot() {
        // C++ test: ManageDecRefMmco5Test.Mmco5ResetInvalidatesThreadedSnapshot
        let mut pic = SPicture::default();
        pic.iFrameNum = 999;
        pic.eSliceType = I_SLICE;

        let pool = crate::decoder::pic_queue::PicPool::over(vec![Some(Box::new(pic))]);
        let s = Some(pool.id(0));
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(pool);
        let pCtx = &mut *ctx;

        AddShortTermToList(pCtx, false, s);
        assert_eq!(pCtx.sRefPic.uiShortRefCount[LIST_0], 1);
        pCtx.sTmpRefPic = pCtx.sRefPic; // snapshot for threaded handoff

        // Process MMCO_RESET with bTmpRefSet = true
        let ret = MMCOProcess(pCtx, true, MMCO_RESET, 0, 0, 0, 0);
        assert_eq!(ret, ERR_NONE);

        // sRefPic must be cleared by WelsResetRefPic
        assert_eq!(pCtx.sRefPic.uiShortRefCount[LIST_0], 0);
        assert_eq!(pCtx.sRefPic.pShortRefList[LIST_0][0], None);

        // sTmpRefPic must also be re-synced to sRefPic (cleared of stale refs)
        assert_eq!(pCtx.sTmpRefPic.uiShortRefCount[LIST_0], 0);
        assert_eq!(pCtx.sTmpRefPic.pShortRefList[LIST_0][0], None);
    }

    #[test]
    fn test_b_slice_long_term_refs_ordered_by_long_term_idx_not_poc() {
        // Two short-term refs straddling B-slice POC 6 so L0 and L1 start distinct,
        // plus two long-term refs whose LongTermFrameIdx order (0 then 1) is the
        // reverse of their POC order (POC 20 vs POC 4).
        let mut st_before = SPicture::default();
        st_before.iFrameNum = 0;
        st_before.iFramePoc = 2;
        st_before.bUsedAsRef = true;

        let mut st_after = SPicture::default();
        st_after.iFrameNum = 1;
        st_after.iFramePoc = 10;
        st_after.bUsedAsRef = true;

        let mut lt_idx0 = SPicture::default();
        lt_idx0.iFrameNum = 2;
        lt_idx0.iFramePoc = 20;
        lt_idx0.bUsedAsRef = true;

        let mut lt_idx1 = SPicture::default();
        lt_idx1.iFrameNum = 3;
        lt_idx1.iFramePoc = 4;
        lt_idx1.bUsedAsRef = true;

        let pool = crate::decoder::pic_queue::PicPool::over(vec![
            Some(Box::new(st_before)),
            Some(Box::new(st_after)),
            Some(Box::new(lt_idx0)),
            Some(Box::new(lt_idx1)),
        ]);
        let (s_before, s_after, s_lt0, s_lt1) = (
            Some(pool.id(0)),
            Some(pool.id(1)),
            Some(pool.id(2)),
            Some(pool.id(3)),
        );
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(pool);
        let pCtx = &mut *ctx;

        AddShortTermToList(pCtx, false, s_before);
        AddShortTermToList(pCtx, false, s_after);
        AddLongTermToList(pCtx, false, s_lt1, 1, 2);
        AddLongTermToList(pCtx, false, s_lt0, 0, 2);

        // Stored long-term list is in ascending LongTermFrameIdx order: [s_lt0, s_lt1].
        assert_eq!(pCtx.sRefPic.pLongRefList[LIST_0][0], s_lt0);
        assert_eq!(pCtx.sRefPic.pLongRefList[LIST_0][1], s_lt1);

        assert_eq!(WelsInitBSliceRefList(pCtx, None, 6), ERR_NONE);

        // Both B lists must place s_lt0 (idx 0, POC 20) before s_lt1 (idx 1, POC 4).
        assert_eq!(
            &pCtx.sRefPic.pRefList[LIST_0][..4],
            &[s_before, s_after, s_lt0, s_lt1]
        );
        assert_eq!(
            &pCtx.sRefPic.pRefList[LIST_1][..4],
            &[s_after, s_before, s_lt0, s_lt1]
        );

        // Stored long-term list must remain unchanged afterwards.
        assert_eq!(pCtx.sRefPic.pLongRefList[LIST_0][0], s_lt0);
        assert_eq!(pCtx.sRefPic.pLongRefList[LIST_0][1], s_lt1);
    }

    #[test]
    fn test_mmco_short_to_long_works_when_short_ref_is_outside_active_ref_list() {
        let mut pic0 = SPicture::default();
        pic0.iFrameNum = 5;
        pic0.bUsedAsRef = true;

        let mut pic1 = SPicture::default();
        pic1.iFrameNum = 6;
        pic1.bUsedAsRef = true;

        let pool = crate::decoder::pic_queue::PicPool::over(vec![
            Some(Box::new(pic0)),
            Some(Box::new(pic1)),
        ]);
        let (s0, s1) = (Some(pool.id(0)), Some(pool.id(1)));
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(pool);
        let pCtx = &mut *ctx;

        AddShortTermToList(pCtx, false, s0);
        AddShortTermToList(pCtx, false, s1);
        pCtx.sRefPic.iMaxLongTermFrameIdx = 1;
        // Simulate an I-slice or 1-ref P-slice where `pRefList[0][0..uiRefCount]`
        // does not include `s0` (`iFrameNum == 5`).
        pCtx.sRefPic.pRefList[LIST_0][0] = s1;
        pCtx.sRefPic.uiRefCount[LIST_0] = 1;

        assert_eq!(
            MMCOProcess(pCtx, false, MMCO_SHORT2LONG, 5, 0, 0, 0),
            ERR_NONE
        );
        assert_eq!(pCtx.sRefPic.uiShortRefCount[LIST_0], 1);
        assert_eq!(pCtx.sRefPic.pShortRefList[LIST_0][0], s1);
        assert_eq!(pCtx.sRefPic.uiLongRefCount[LIST_0], 1);
        assert_eq!(pCtx.sRefPic.pLongRefList[LIST_0][0], s0);
    }

    #[test]
    fn test_fill_frame_num_gaps_inserts_non_existing_short_term_refs_with_sliding_window() {
        let pool = crate::decoder::pic_queue::PicPool::over(vec![
            Some(Box::new(SPicture::default())),
            Some(Box::new(SPicture::default())),
            Some(Box::new(SPicture::default())),
            Some(Box::new(SPicture::default())),
            Some(Box::new(SPicture::default())),
        ]);
        let s_initial = Some(pool.id(0));
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(pool);
        ctx.sSpsPpsCtx.sSpsBuffer[0].iSpsId = 0;
        ctx.sSpsPpsCtx.sSpsBuffer[0].bGapsInFrameNumValueAllowedFlag = true;
        ctx.sSpsPpsCtx.sSpsBuffer[0].uiLog2MaxFrameNum = 4; // MaxFrameNum = 16
        ctx.sSpsPpsCtx.sSpsBuffer[0].iNumRefFrames = 3;
        ctx.active_sps = Some(crate::decoder::decoder_context::SpsRef {
            id: 0,
            subset: false,
        });
        let pCtx = &mut *ctx;

        if let Some(p) = pool_pic_mut(&mut pCtx.pPicBuff, s_initial) {
            p.iFrameNum = 14;
        }
        AddShortTermToList(pCtx, false, s_initial);
        pCtx.pLastDecPicInfo.iPrevFrameNum = 14;

        // Jump from 14 to 2 (mod 16): missing frame_nums are 15, 0, 1.
        // With max_num_ref_frames == 3, frame 14 is evicted and [1, 0, 15] remain.
        let sps_ref = pCtx.active_sps;
        assert_eq!(WelsFillFrameNumGaps(pCtx, sps_ref, 2), ERR_NONE);
        assert_eq!(pCtx.pLastDecPicInfo.iPrevFrameNum, 1);
        assert_eq!(pCtx.sRefPic.uiShortRefCount[LIST_0], 3);
        let fnums: Vec<i32> = (0..3)
            .map(|i| {
                pool_pic(&pCtx.pPicBuff, pCtx.sRefPic.pShortRefList[LIST_0][i])
                    .unwrap()
                    .iFrameNum
            })
            .collect();
        assert_eq!(fnums, vec![1, 0, 15]);
    }

    #[test]
    fn test_reorder_ref_list2_long_term_idx_preserves_pred_pic_num_and_reports_missing() {
        let mut st0 = SPicture::default();
        st0.iFrameNum = 3;
        st0.bUsedAsRef = true;

        let mut lt0 = SPicture::default();
        lt0.iFrameNum = 1;
        lt0.bUsedAsRef = true;

        let mut lt1 = SPicture::default();
        lt1.iFrameNum = 2;
        lt1.bUsedAsRef = true;

        let pool = crate::decoder::pic_queue::PicPool::over(vec![
            Some(Box::new(st0)),
            Some(Box::new(lt0)),
            Some(Box::new(lt1)),
        ]);
        let (s_st0, s_lt0, s_lt1) = (Some(pool.id(0)), Some(pool.id(1)), Some(pool.id(2)));

        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(pool);
        ctx.eSliceType = P_SLICE;
        ctx.sSpsPpsCtx.sSpsBuffer[0].iSpsId = 0;
        ctx.sSpsPpsCtx.sSpsBuffer[0].uiLog2MaxFrameNum = 4;
        let sps_ref = Some(crate::decoder::decoder_context::SpsRef {
            id: 0,
            subset: false,
        });
        ctx.active_sps = sps_ref;

        let mut dq = Box::new(DqLayerState::for_grid(crate::safe::mb_grid::MbDims::none()));
        dq.sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .sps_ref = sps_ref;
        dq.sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .iFrameNum = 4;
        dq.sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .uiRefCount[LIST_0] = 3;

        let pCtx = &mut *ctx;
        AddShortTermToList(pCtx, false, s_st0);
        // Match `ParseDecRefPicMarking` + `MMCO`: `uiLongTermPicNum` is left 0 on both
        // long-term entries while `iLongTermFrameIdx` distinguishes 0 vs 1.
        AddLongTermToList(pCtx, false, s_lt0, 0, 0);
        AddLongTermToList(pCtx, false, s_lt1, 1, 0);

        assert_eq!(WelsInitRefList(pCtx, Some(&mut *dq), 8), ERR_NONE);
        assert_eq!(&pCtx.sRefPic.pRefList[LIST_0][..3], &[s_st0, s_lt0, s_lt1]);

        // Command 0: long-term idx 1 (`s_lt1`) -> index 0.
        // Command 1: short-term `CurrPicNum (4) - 1 = 3` (`s_st0`) -> index 1
        //            (verifies `idc == 2` did not clobber `iPredFrameNum`).
        // Remaining entry `s_lt0` compacts into index 2.
        let mut syn = SRefPicListReorderSyn::default();
        syn.bRefPicListReorderingFlag[LIST_0] = true;
        syn.sReorderingSyn[LIST_0][0].uiReorderingOfPicNumsIdc = 2;
        syn.sReorderingSyn[LIST_0][0].uiLongTermPicNum = 1;
        syn.sReorderingSyn[LIST_0][1].uiReorderingOfPicNumsIdc = 0;
        syn.sReorderingSyn[LIST_0][1].uiAbsDiffPicNumMinus1 = 0;
        syn.sReorderingSyn[LIST_0][2].uiReorderingOfPicNumsIdc = 3;
        dq.sRefPicListReordering = Some(syn);

        assert_eq!(WelsReorderRefList2(pCtx, Some(&mut *dq)), ERR_NONE);
        assert_eq!(&pCtx.sRefPic.pRefList[LIST_0][..3], &[s_lt1, s_st0, s_lt0]);
        assert_eq!(pCtx.sRefPic.pRefList[LIST_0][3], None);

        // Missing long-term reference reports `ERR_INFO_REFERENCE_PIC_LOST`.
        let mut bad_syn = SRefPicListReorderSyn::default();
        bad_syn.bRefPicListReorderingFlag[LIST_0] = true;
        bad_syn.sReorderingSyn[LIST_0][0].uiReorderingOfPicNumsIdc = 2;
        bad_syn.sReorderingSyn[LIST_0][0].uiLongTermPicNum = 5;
        bad_syn.sReorderingSyn[LIST_0][1].uiReorderingOfPicNumsIdc = 3;
        dq.sRefPicListReordering = Some(bad_syn);
        assert_eq!(
            WelsReorderRefList2(pCtx, Some(&mut *dq)),
            ERR_INFO_REFERENCE_PIC_LOST
        );
    }

    #[test]
    fn test_fill_frame_num_gaps_full_long_term_dpb_and_clean_gap_slot_state() {
        let pool = crate::decoder::pic_queue::CreatePicBuff(false, 3, 16, 16).unwrap();
        let (s0, s1) = (pool.id(0), pool.id(1));

        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(pool);
        ctx.sSpsPpsCtx.sSpsBuffer[0].iSpsId = 0;
        ctx.sSpsPpsCtx.sSpsBuffer[0].bGapsInFrameNumValueAllowedFlag = true;
        ctx.sSpsPpsCtx.sSpsBuffer[0].uiLog2MaxFrameNum = 6; // MaxFrameNum = 64
        ctx.sSpsPpsCtx.sSpsBuffer[0].iNumRefFrames = 1;
        ctx.sSpsPpsCtx.sSpsBuffer[0].uiPocType = 2;
        let sps_ref = Some(crate::decoder::decoder_context::SpsRef {
            id: 0,
            subset: false,
        });
        ctx.active_sps = sps_ref;

        // Case 1: all `iNumRefFrames` (1) slots are pinned by a long-term ref (`max_kept == 0`).
        // Both a large gap (> 32) and a small gap (<= 32) must still advance `iPrevFrameNum`
        // and `iPrevFrameNumOffset`.
        AddLongTermToList(&mut ctx, false, Some(s0), 0, 0);
        ctx.pLastDecPicInfo.iPrevFrameNum = 10;
        ctx.pLastDecPicInfo.iPrevPocFrameNum = 10;
        assert_eq!(WelsFillFrameNumGaps(&mut ctx, sps_ref, 50), ERR_NONE);
        assert_eq!(ctx.pLastDecPicInfo.iPrevFrameNum, 49);
        assert_eq!(ctx.pLastDecPicInfo.iPrevPocFrameNum, 49);

        // Small wrap gap from 62 to 2 (`gap_len == 3 <= 32`) while DPB is still full of LTRs.
        ctx.pLastDecPicInfo.iPrevFrameNum = 62;
        ctx.pLastDecPicInfo.iPrevPocFrameNum = 62;
        assert_eq!(WelsFillFrameNumGaps(&mut ctx, sps_ref, 2), ERR_NONE);
        assert_eq!(ctx.pLastDecPicInfo.iPrevFrameNum, 1);
        assert_eq!(ctx.pLastDecPicInfo.iPrevFrameNumOffset, 64);

        // Case 2: free the LTR, dirty `s1`'s colocated fields as if it had been an I-slice
        // carrying stale `pRefPic`, and verify `WelsFillFrameNumGaps` scrubs it.
        let _ = WelsDelLongFromListSetUnref(&mut ctx, false, 0);
        if let Some(p1) = pool_pic_mut(&mut ctx.pPicBuff, Some(s1)) {
            p1.eSliceType = I_SLICE;
            p1.pRefPic[LIST_0][0] = Some(s0);
            p1.pMbType.as_mut_slice().fill(0);
        }
        AddShortTermToList(&mut ctx, false, Some(s0));
        ctx.pLastDecPicInfo.iPrevFrameNum = 5;
        ctx.pLastDecPicInfo.iPrevPocFrameNum = 5;
        assert_eq!(WelsFillFrameNumGaps(&mut ctx, sps_ref, 7), ERR_NONE);
        let gap_pic = pool_pic(&ctx.pPicBuff, pCtx_short(&ctx, 0)).unwrap();
        assert_eq!(gap_pic.iFrameNum, 6);
        assert!(gap_pic.bIsNonExisting);
        assert!(!gap_pic.bIsComplete);
        assert_eq!(gap_pic.eSliceType, P_SLICE);
        assert_eq!(gap_pic.pRefPic[LIST_0][0], None);
        assert!(
            gap_pic
                .pMbType
                .as_slice()
                .iter()
                .all(|&t| t == crate::decoder::mv_pred::MB_TYPE_INTRA16x16)
        );
    }

    #[test]
    fn test_non_existing_gap_frames_rejected_by_rplr_and_excluded_from_b_poc0_lists() {
        let pool = crate::decoder::pic_queue::CreatePicBuff(false, 6, 16, 16).unwrap();
        let (s0, s1) = (pool.id(0), pool.id(1));

        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(pool);
        ctx.sSpsPpsCtx.sSpsBuffer[0].iSpsId = 0;
        ctx.sSpsPpsCtx.sSpsBuffer[0].bGapsInFrameNumValueAllowedFlag = true;
        ctx.sSpsPpsCtx.sSpsBuffer[0].uiLog2MaxFrameNum = 4; // MaxFrameNum = 16
        ctx.sSpsPpsCtx.sSpsBuffer[0].iNumRefFrames = 4;
        ctx.sSpsPpsCtx.sSpsBuffer[0].uiPocType = 0;
        let sps_ref = Some(crate::decoder::decoder_context::SpsRef {
            id: 0,
            subset: false,
        });
        ctx.active_sps = sps_ref;

        if let Some(p0) = pool_pic_mut(&mut ctx.pPicBuff, Some(s0)) {
            p0.iFrameNum = 0;
            p0.iFramePoc = 0;
            p0.bIsComplete = true;
        }
        if let Some(p1) = pool_pic_mut(&mut ctx.pPicBuff, Some(s1)) {
            p1.iFrameNum = 1;
            p1.iFramePoc = 8;
            p1.bIsComplete = true;
        }
        AddShortTermToList(&mut ctx, false, Some(s0));
        AddShortTermToList(&mut ctx, false, Some(s1));
        ctx.pLastDecPicInfo.iPrevFrameNum = 1;

        // Jump from frame_num 1 to 3: creates one non-existing gap frame with frame_num 2.
        assert_eq!(WelsFillFrameNumGaps(&mut ctx, sps_ref, 3), ERR_NONE);
        assert_eq!(ctx.sRefPic.uiShortRefCount[LIST_0], 3);
        let gap_slot = ctx.sRefPic.pShortRefList[LIST_0][0];
        let gap_pic = pool_pic(&ctx.pPicBuff, gap_slot).unwrap();
        assert_eq!(gap_pic.iFrameNum, 2);
        assert!(gap_pic.bIsNonExisting);
        assert!(!gap_pic.bIsComplete);

        // H.264 8.2.4.2.3: for `pic_order_cnt_type == 0`, B-slice default reference lists
        // must exclude the non-existing gap frame (which has `iFramePoc == 0`).
        let mut dq = Box::new(DqLayerState::for_grid(crate::safe::mb_grid::MbDims::none()));
        dq.sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .sps_ref = sps_ref;
        dq.sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .iFrameNum = 3;
        dq.sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .uiRefCount = [2, 2];
        ctx.eSliceType = B_SLICE;

        assert_eq!(WelsInitBSliceRefList(&mut ctx, Some(&mut *dq), 4), ERR_NONE);
        assert_eq!(ctx.sRefPic.uiRefCount[LIST_0], 2);
        assert_eq!(ctx.sRefPic.uiRefCount[LIST_1], 2);
        assert_eq!(ctx.sRefPic.pRefList[LIST_0][..2], [Some(s0), Some(s1)]);
        assert_eq!(ctx.sRefPic.pRefList[LIST_1][..2], [Some(s1), Some(s0)]);

        // H.264 8.2.4.3.1: RPLR targeting the non-existing gap frame (`frame_num = 2`,
        // `3 - 1 = 2`) must return `ERR_INFO_REFERENCE_PIC_LOST` in both reorderers.
        ctx.eSliceType = P_SLICE;
        assert_eq!(WelsInitRefList(&mut ctx, Some(&mut *dq), 4), ERR_NONE);
        let mut syn = SRefPicListReorderSyn::default();
        syn.bRefPicListReorderingFlag[LIST_0] = true;
        syn.sReorderingSyn[LIST_0][0].uiReorderingOfPicNumsIdc = 0;
        syn.sReorderingSyn[LIST_0][0].uiAbsDiffPicNumMinus1 = 0; // diff = 1 -> frame_num 2
        syn.sReorderingSyn[LIST_0][1].uiReorderingOfPicNumsIdc = 3;
        dq.sRefPicListReordering = Some(syn);

        assert_eq!(
            WelsReorderRefList(&mut ctx, Some(&mut *dq)),
            ERR_INFO_REFERENCE_PIC_LOST
        );
        assert_eq!(
            WelsReorderRefList2(&mut ctx, Some(&mut *dq)),
            ERR_INFO_REFERENCE_PIC_LOST
        );

        // Targeting an existing short-term frame (`frame_num = 1`, `3 - 2 = 1`) still succeeds.
        let mut ok_syn = SRefPicListReorderSyn::default();
        ok_syn.bRefPicListReorderingFlag[LIST_0] = true;
        ok_syn.sReorderingSyn[LIST_0][0].uiReorderingOfPicNumsIdc = 0;
        ok_syn.sReorderingSyn[LIST_0][0].uiAbsDiffPicNumMinus1 = 1; // diff = 2 -> frame_num 1
        ok_syn.sReorderingSyn[LIST_0][1].uiReorderingOfPicNumsIdc = 3;
        dq.sRefPicListReordering = Some(ok_syn);

        assert_eq!(WelsReorderRefList(&mut ctx, Some(&mut *dq)), ERR_NONE);
        assert_eq!(ctx.sRefPic.pRefList[LIST_0][0], Some(s1));
    }

    #[test]
    fn test_fill_frame_num_gaps_tight_bound_and_duplicate_frame_num_unrefs_old_slot() {
        let pool = crate::decoder::pic_queue::CreatePicBuff(false, 5, 16, 16).unwrap();
        let s0 = pool.id(0);

        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(pool);
        ctx.sSpsPpsCtx.sSpsBuffer[0].iSpsId = 0;
        ctx.sSpsPpsCtx.sSpsBuffer[0].bGapsInFrameNumValueAllowedFlag = true;
        ctx.sSpsPpsCtx.sSpsBuffer[0].uiLog2MaxFrameNum = 4; // MaxFrameNum = 16
        ctx.sSpsPpsCtx.sSpsBuffer[0].iNumRefFrames = 2;
        ctx.sSpsPpsCtx.sSpsBuffer[0].uiPocType = 2;
        let sps_ref = Some(crate::decoder::decoder_context::SpsRef {
            id: 0,
            subset: false,
        });
        ctx.active_sps = sps_ref;

        // Place a stale short-term ref with `iFrameNum = 6` while `iPrevFrameNum = 5`.
        // Jumping to `target = 7` creates gap frame 6 and must unref `s0` rather than
        // leaking it with `bUsedAsRef == true`.
        if let Some(p0) = pool_pic_mut(&mut ctx.pPicBuff, Some(s0)) {
            p0.iFrameNum = 6;
            p0.bIsComplete = true;
        }
        AddShortTermToList(&mut ctx, false, Some(s0));
        ctx.pLastDecPicInfo.iPrevFrameNum = 5;
        ctx.pLastDecPicInfo.iPrevPocFrameNum = 5;

        assert_eq!(WelsFillFrameNumGaps(&mut ctx, sps_ref, 7), ERR_NONE);
        assert_eq!(ctx.sRefPic.uiShortRefCount[LIST_0], 1);
        assert_ne!(ctx.sRefPic.pShortRefList[LIST_0][0], Some(s0));
        assert!(!pool_pic(&ctx.pPicBuff, Some(s0)).unwrap().bUsedAsRef);

        // Now jump from 6 to 13 (`gap_len = 6 > max_kept = 2`, yet `<= 32`):
        // fast-forward evicts old short-term refs and leaves only `[12, 11]`.
        assert_eq!(WelsFillFrameNumGaps(&mut ctx, sps_ref, 13), ERR_NONE);
        assert_eq!(ctx.sRefPic.uiShortRefCount[LIST_0], 2);
        let fnums: Vec<i32> = (0..2)
            .map(|i| {
                pool_pic(&ctx.pPicBuff, ctx.sRefPic.pShortRefList[LIST_0][i])
                    .unwrap()
                    .iFrameNum
            })
            .collect();
        assert_eq!(fnums, vec![12, 11]);
    }

    #[test]
    fn test_fill_frame_num_gaps_lazy_pool_preserves_unreferenced_prev_pic() {
        let mut pool = crate::decoder::pic_queue::CreatePicBuffLazy(false, 6, 16, 16).unwrap();
        let prev_id = pool.prefetch_free().unwrap();
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(pool);
        ctx.sSpsPpsCtx.sSpsBuffer[0].iSpsId = 0;
        ctx.sSpsPpsCtx.sSpsBuffer[0].bGapsInFrameNumValueAllowedFlag = true;
        ctx.sSpsPpsCtx.sSpsBuffer[0].uiLog2MaxFrameNum = 4;
        ctx.sSpsPpsCtx.sSpsBuffer[0].iNumRefFrames = 4;
        let sps_ref = Some(crate::decoder::decoder_context::SpsRef {
            id: 0,
            subset: false,
        });
        ctx.active_sps = sps_ref;

        if let Some(prev) = pool_pic_mut(&mut ctx.pPicBuff, Some(prev_id)) {
            prev.iFrameNum = 1;
            prev.bUsedAsRef = false;
            prev.iRefCount = 0;
            prev.plane_mut(0).as_mut_slice().fill(0x5a);
        }
        ctx.pLastDecPicInfo.pPreviousDecodedPictureInDpb = Some(prev_id);
        ctx.pLastDecPicInfo.iPrevFrameNum = 1;

        assert_eq!(WelsFillFrameNumGaps(&mut ctx, sps_ref, 5), ERR_NONE);
        assert_eq!(ctx.sRefPic.uiShortRefCount[LIST_0], 3);
        for i in 0..3 {
            let slot = ctx.sRefPic.pShortRefList[LIST_0][i];
            assert_ne!(slot, Some(prev_id));
            let pic = pool_pic(&ctx.pPicBuff, slot).unwrap();
            let base = pic.plane(0).origin();
            assert_eq!(pic.plane(0).as_slice()[base], 0x5a);
        }
    }

    fn pCtx_short(ctx: &SWelsDecoderContext, idx: usize) -> Option<PicId> {
        ctx.sRefPic.pShortRefList[LIST_0][idx]
    }
}
