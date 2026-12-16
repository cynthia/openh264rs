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

#![forbid(unsafe_code)]
/*
 *      decoder_core.rs: Wels decoder framework core implementation in Rust
 */
#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![deny(unsafe_code)]

use std::ffi::c_void;

// Constants
pub const MIN_ACCESS_UNIT_CAPACITY: usize = 262144;
pub const MAX_ACCESS_UNIT_CAPACITY: usize = 4194304;
pub const MAX_BUFFERED_NUM: usize = 8;
pub use crate::decoder::nalu::MAX_NAL_UNIT_NUM_IN_AU;
pub const MAX_NAL_UNITS_IN_LAYER: usize = 128;
pub const MAX_MB_SIZE: i32 = 36864;
pub const MAX_REF_PIC_COUNT: usize = 16;
pub const MAX_DPB_COUNT: usize = 17;
pub const MAX_MMCO_COUNT: usize = 66;
pub const MAX_PPS_COUNT: usize = 256;
pub const MAX_SPS_COUNT: usize = 32;
pub const MAX_LAYER_NUM: usize = 8;
pub const BASE_QUALITY_ID: u8 = 0;

pub const SLICE_HEADER_IDR_PIC_ID_MAX: u32 = 65535;
pub const SLICE_HEADER_REDUNDANT_PIC_CNT_MAX: u32 = 127;
pub const SLICE_HEADER_ALPHAC0_BETA_OFFSET_MIN: i32 = -12;
pub const SLICE_HEADER_ALPHAC0_BETA_OFFSET_MAX: i32 = 12;
pub const SLICE_HEADER_INTER_LAYER_ALPHAC0_BETA_OFFSET_MIN: i32 = -12;
pub const SLICE_HEADER_INTER_LAYER_ALPHAC0_BETA_OFFSET_MAX: i32 = 12;
pub const MAX_NUM_REF_IDX_L0_ACTIVE_MINUS1: u32 = 15;
pub const MAX_NUM_REF_IDX_L1_ACTIVE_MINUS1: u32 = 15;
pub const SLICE_HEADER_CABAC_INIT_IDC_MAX: u32 = 2;

pub const LIST_0: usize = 0;
pub const LIST_1: usize = 1;
pub const LIST_A: usize = 2;

// Macroblock Types -- `wels_common_defs.h:276-283`.
pub use crate::decoder::decode_slice::{
    MB_TYPE_8x8, MB_TYPE_8x8_REF0, MB_TYPE_8x16, MB_TYPE_16x8, MB_TYPE_16x16, MB_TYPE_SKIP,
};

// Error Codes
pub use crate::decoder::error_code::ERR_NONE;
use crate::decoder::error_code::*;

// Bitmask Error Status Flags
pub const dsErrorFree: i32 = 0x00;
pub const dsFramePending: i32 = 0x01;
pub const dsRefLost: i32 = 0x02;
pub const dsBitstreamError: i32 = 0x04;
pub const dsNoParamSets: i32 = 0x10;
pub const dsDataErrorConcealed: i32 = 0x20;
pub const dsRefListNullPtrs: i32 = 0x40;
pub const dsOutOfMemory: i32 = 0x4000;

// MMCO Types
pub const MMCO_END: u32 = 0;
pub const MMCO_SHORT2UNUSED: u32 = 1;
pub const MMCO_LONG2UNUSED: u32 = 2;
pub const MMCO_SHORT2LONG: u32 = 3;
pub const MMCO_SET_MAX_LONG: u32 = 4;
pub const MMCO_RESET: u32 = 5;
pub const MMCO_LONG: u32 = 6;

// Overwrite Flags
pub const OVERWRITE_NONE: i32 = 0;
pub const OVERWRITE_PPS: i32 = 1;
pub const OVERWRITE_SPS: i32 = 2;
pub const OVERWRITE_SUBSETSPS: i32 = 4;

pub use crate::decoder::error_concealment::ERROR_CON_IDC::*;

// Log levels
pub use crate::common::wels_trace::{
    WELS_LOG_DEBUG, WELS_LOG_ERROR, WELS_LOG_INFO, WELS_LOG_WARNING,
};

pub const videoFormatI420: i32 = 23;

pub use crate::common::macros::{WELS_ABS, WELS_MIN};

#[inline]
pub fn IS_VCL_NAL(t: EWelsNalUnitType, _unused: i32) -> bool {
    matches!(
        t,
        NAL_UNIT_CODED_SLICE
            | NAL_UNIT_CODED_SLICE_DPA
            | NAL_UNIT_CODED_SLICE_DPB
            | NAL_UNIT_CODED_SLICE_DPC
            | NAL_UNIT_CODED_SLICE_IDR
            | NAL_UNIT_CODED_SLICE_EXT
    )
}

pub use crate::decoder::slice::EWelsSliceType::*;

pub use crate::decoder::nalu::EWelsNalUnitType;
pub use crate::decoder::nalu::EWelsNalUnitType::*;

// Data Structures

use crate::decoder::decoder_context::{
    IMinInt32, PICT_INFO_LIST_SIZE, SPictInfo, SPictReoderingStatus, ec_active_idc, slice_split,
};

pub use crate::decoder::decoder_context::ParseOnlyBsBuffers;

pub use crate::decoder::parameter_sets::{SPps, SSps};

pub use crate::decoder::slice::SPredWeightTable;

pub use crate::decoder::slice::{SRefPicListReorderSyn, SRefPicMarking};

pub use crate::decoder::bit_stream::RawDataBuffer;
use crate::decoder::bit_stream::{READER_SLOP, RESERVED_NAL_BYTES};
pub use crate::decoder::decoder_context::{FEEDBACK_UNKNOWN_NAL, FEEDBACK_VCL_NAL};
pub use crate::decoder::decoder_context::{SNalUnitHeader, SNalUnitHeaderExt};
pub use crate::decoder::slice::{SSlice, SSliceHeader, SSliceHeaderExt};
use crate::safe::bits::BsCursor;
pub use crate::safe::mb_grid::{MbDims, MbGrid};

use crate::decoder::decoder_context::{
    SpsRef, active_fmo, active_pps, active_sps, au_has_nals, cur_and_refs, cur_au, dec_pic,
    fmo_of_mut, parser_bs, pic_pool_mut, pps_of, ref_id, ref_pic, sps_of, sps_ref_of,
    subset_sps_of,
};
pub use crate::decoder::nalu::SAccessUnit;

#[derive(Debug, Clone)]
pub struct SLayerInfo {
    pub sNalHeaderExt: SNalUnitHeaderExt,
    pub sSliceInLayer: SSlice,
    /// The layer's copies of the slice header's parameter-set ids.
    pub sps_ref: Option<SpsRef>,
    pub pps_id: Option<i32>,
    pub subset_sps_id: Option<i32>,
}

impl Default for SLayerInfo {
    fn default() -> Self {
        Self {
            sNalHeaderExt: SNalUnitHeaderExt::default(),
            sSliceInLayer: SSlice::default(),
            sps_ref: None,
            pps_id: None,
            subset_sps_id: None,
        }
    }
}

/// The decoder's DQ-layer state.
#[repr(C)]
#[derive(Debug, Clone)]
pub struct DqLayerState {
    /// Every per-macroblock array the layer owns, dimensioned by the allocation (not
    /// the current slice) and indexed with bounds checks. Sized once at
    /// [`InitialDqLayersContext`] and dropped with the layer.
    pub grid: MbGrid,
    pub sLayerInfo: SLayerInfo,
    pub iMbX: i32,
    pub iMbY: i32,
    pub iMbXyIndex: i32,
    pub iMbWidth: i32,
    pub iMbHeight: i32,
    pub(crate) tcoeff_row_reuse: bool,

    pub sRefPicListReordering: Option<SRefPicListReorderSyn>,
    pub sPredWeightTable: Option<SPredWeightTable>,
    pub sRefPicMarking: Option<SRefPicMarking>,

    pub iColocMv: [[[i16; 2]; 16]; 2],
    pub iColocRefIndex: [[i8; 16]; 2],
    pub iColocIntra: [i8; 16],

    pub bUseWeightPredictionFlag: bool,
    pub bUseWeightedBiPredIdc: bool,
    pub uiLayerDqId: u8,
    /// 16-byte-aligned 384-byte scratchpad for B-slice LIST_1 bi-prediction.
    pub bi_pred_scratch: crate::decoder::decode_slice::BiPredScratch,
}

impl DqLayerState {
    /// A layer whose [`grid`](Self::grid) covers `dims`, every other field zeroed.
    /// Returns the `scaled_tcoeff` slot for `mb_xy`: column index `iMbX` while
    /// row-pipelined slice decoding reuses the first row's slice in L2, else `mb_xy`.
    #[inline(always)]
    pub(crate) fn tcoeff_index(&self, mb_xy: usize) -> usize {
        if self.tcoeff_row_reuse {
            self.iMbX as usize
        } else {
            mb_xy
        }
    }

    fn from_grid(grid: MbGrid) -> Self {
        Self {
            grid,
            sLayerInfo: SLayerInfo::default(),
            iMbX: 0,
            iMbY: 0,
            iMbXyIndex: 0,
            // Not the allocation's dimensions: the *current slice's*, zero until
            // `InitDqLayerInfo` writes them.
            iMbWidth: 0,
            iMbHeight: 0,
            tcoeff_row_reuse: false,
            sRefPicListReordering: None,
            sPredWeightTable: None,
            sRefPicMarking: None,
            iColocMv: [[[0; 2]; 16]; 2],
            iColocRefIndex: [[0; 16]; 2],
            iColocIntra: [0; 16],
            bUseWeightPredictionFlag: false,
            bUseWeightedBiPredIdc: false,
            uiLayerDqId: 0,
            bi_pred_scratch: crate::decoder::decode_slice::BiPredScratch::new(),
        }
    }

    #[cfg(test)]
    pub fn for_grid(dims: MbDims) -> Self {
        Self::from_grid(MbGrid::new(dims))
    }

    pub(crate) fn for_grid_row_tcoeff(dims: MbDims) -> Self {
        Self::from_grid(MbGrid::new_row_tcoeff(dims))
    }
}

pub use crate::api::codec_api::SBufferInfo;

pub use crate::decoder::decoder_context::SDecoderStatistics;

pub use crate::decoder::decoder_context::{SDecodingParam, SLogContext};

pub use crate::decoder::decoder_context::SWelsDecoderContext;

pub use crate::decoder::nalu::SNalUnit;

// Logging and Bitstream Reading Helpers

pub use crate::common::wels_trace::WelsLog;

#[inline]
pub fn BsGetBits(buf: &[u8], pBs: &mut BsCursor, n: u32, pOut: &mut u32) -> i32 {
    crate::decoder::dec_golomb::BsGetBits(buf, pBs, n as i32, pOut)
}

#[inline]
pub fn BsGetOneBit(buf: &[u8], pBs: &mut BsCursor, pOut: &mut u32) -> i32 {
    crate::decoder::dec_golomb::BsGetBits(buf, pBs, 1, pOut)
}

#[inline]
pub fn BsGetUe(buf: &[u8], pBs: &mut BsCursor, pOut: &mut u32) -> i32 {
    crate::decoder::dec_golomb::BsGetUe(buf, pBs, pOut) as i32
}

#[inline]
pub fn BsGetSe(buf: &[u8], pBs: &mut BsCursor, pOut: &mut i32) -> i32 {
    crate::decoder::dec_golomb::BsGetSe(buf, pBs, pOut)
}

// External and Internal Helper Stubs

/// Number of decoding threads — always 0, as multi-threaded decoding is unsupported.
/// `GetThreadCount` in `decoder_context.h`.
///
/// The literal must be `0`, not `1`: most callers only test `> 1` or `<= 1`, but
/// `api/codec_api.rs` branches on `<= 0` to increment `uiDecodeTimeStamp`.
#[inline]
pub fn GetThreadCount(_pCtx: &SWelsDecoderContext) -> i32 {
    0
}

pub fn ResetDecStatNums(pDecStat: &mut SDecoderStatistics) {
    let width = pDecStat.uiWidth;
    let height = pDecStat.uiHeight;
    let avg_luma_qp = pDecStat.iAvgLumaQp;
    let profile = pDecStat.uiProfile;
    let level = pDecStat.uiLevel;
    *pDecStat = SDecoderStatistics::default();
    pDecStat.uiWidth = width;
    pDecStat.uiHeight = height;
    pDecStat.iAvgLumaQp = avg_luma_qp;
    pDecStat.uiProfile = profile;
    pDecStat.uiLevel = level;
}

fn UpdateDecStatFreezingInfo(idr_flag: bool, pDecStat: &mut SDecoderStatistics) {
    if idr_flag {
        pDecStat.uiFreezingIDRNum += 1;
    } else {
        pDecStat.uiFreezingNonIDRNum += 1;
    }
}

#[inline]
pub fn UpdateDecStatNoFreezingInfo(pCtx: &mut SWelsDecoderContext, pCurDq: Option<&DqLayerState>) {
    let Some(pCurDq) = pCurDq else {
        return;
    };
    let bEcDisabled = pCtx.pParam.eEcActiveIdc == ERROR_CON_DISABLE;
    if pCtx.pDec.is_none() {
        return;
    }
    let Some(bIsComplete) = dec_pic(&mut pCtx.pPicBuff, pCtx.pDec).map(|p| p.bIsComplete) else {
        return;
    };
    let pDecStat = &mut pCtx.pDecoderStatistics;

    if pDecStat.iAvgLumaQp == -1 {
        pDecStat.iAvgLumaQp = 0;
    }

    let mut iTotalQp = 0i64;
    let kiMbNum = ((pCurDq.iMbWidth * pCurDq.iMbHeight).max(0) as usize)
        .min(pCurDq.grid.luma_qp.as_slice().len())
        .min(pCurDq.grid.mb_correctly_decoded_flag.as_slice().len());
    if bEcDisabled {
        for iMb in 0..kiMbNum {
            iTotalQp += *pCurDq.grid.luma_qp.get(iMb) as i64;
        }
        if kiMbNum > 0 {
            iTotalQp /= kiMbNum as i64;
        }
    } else {
        let mut iCorrectMbNum = 0i64;
        for iMb in 0..kiMbNum {
            let correct = if *pCurDq.grid.mb_correctly_decoded_flag.get(iMb) {
                1i64
            } else {
                0i64
            };
            iCorrectMbNum += correct;
            iTotalQp += (*pCurDq.grid.luma_qp.get(iMb) as i64) * correct;
        }
        if iCorrectMbNum == 0 {
            iTotalQp = pDecStat.iAvgLumaQp as i64;
        } else {
            iTotalQp /= iCorrectMbNum;
        }
    }

    if pDecStat.uiDecodedFrameCount == u32::MAX {
        ResetDecStatNums(pDecStat);
        pDecStat.iAvgLumaQp = iTotalQp as i32;
    } else {
        let count = pDecStat.uiDecodedFrameCount as i64;
        pDecStat.iAvgLumaQp =
            ((pDecStat.iAvgLumaQp as i64 * count + iTotalQp) / (count + 1)) as i32;
    }

    if pCurDq.sLayerInfo.sNalHeaderExt.bIdrFlag {
        if bIsComplete {
            pDecStat.uiIDRCorrectNum += 1;
        } else if !bEcDisabled {
            pDecStat.uiEcIDRNum += 1;
        }
    }
}

#[inline]
pub fn UpdateDecStat(pCtx: &mut SWelsDecoderContext, pCurDq: Option<&DqLayerState>, bOutput: bool) {
    {
        if pCtx.bFreezeOutput {
            if let Some(pCurDq) = pCurDq {
                {
                    let stat = &mut pCtx.pDecoderStatistics;
                    UpdateDecStatFreezingInfo(pCurDq.sLayerInfo.sNalHeaderExt.bIdrFlag, stat);
                }
            }
        } else if bOutput {
            UpdateDecStatNoFreezingInfo(pCtx, pCurDq);
        }
    }
}

#[inline]
pub fn WelsTargetSliceConstruction(
    pCtx: &mut SWelsDecoderContext,
    pCurDqLayer: Option<&mut DqLayerState>,
) -> i32 {
    {
        match pCurDqLayer {
            Some(dq) => {
                dq.grid.ensure_full_tcoeff();
                crate::decoder::decode_slice::WelsTargetSliceConstruction(pCtx, dq)
            }
            None => ERR_NONE,
        }
    }
}

#[inline]
pub fn WelsDecodeSlice(
    pCtx: &mut SWelsDecoderContext,
    pCurDqLayer: Option<&mut DqLayerState>,
    bFreshSlice: bool,
    pCurNal: Option<usize>,
) -> i32 {
    {
        match pCurDqLayer {
            Some(dq) => {
                dq.grid.ensure_full_tcoeff();
                crate::decoder::decode_slice::WelsDecodeSlice(pCtx, dq, bFreshSlice, pCurNal)
            }
            None => ERR_NONE,
        }
    }
}

#[inline]
pub fn WelsInitRefList(
    pCtx: &mut SWelsDecoderContext,
    pCurDqLayer: Option<&mut DqLayerState>,
    iPoc: i32,
) -> i32 {
    crate::decoder::manage_dec_ref::WelsInitRefList(pCtx, pCurDqLayer, iPoc)
}

#[inline]
pub fn WelsInitBSliceRefList(
    pCtx: &mut SWelsDecoderContext,
    pCurDqLayer: Option<&mut DqLayerState>,
    iPoc: i32,
) -> i32 {
    crate::decoder::manage_dec_ref::WelsInitBSliceRefList(pCtx, pCurDqLayer, iPoc)
}

#[inline]
pub fn WelsReorderRefList(
    pCtx: &mut SWelsDecoderContext,
    pCurDqLayer: Option<&mut DqLayerState>,
) -> i32 {
    crate::decoder::manage_dec_ref::WelsReorderRefList(pCtx, pCurDqLayer)
}

#[inline]
pub fn WelsReorderRefList2(
    pCtx: &mut SWelsDecoderContext,
    pCurDqLayer: Option<&mut DqLayerState>,
) -> i32 {
    crate::decoder::manage_dec_ref::WelsReorderRefList2(pCtx, pCurDqLayer)
}

#[inline]
pub fn WelsMarkAsRef(
    pCtx: &mut SWelsDecoderContext,
    pCurDqLayer: Option<&mut DqLayerState>,
) -> i32 {
    crate::decoder::manage_dec_ref::WelsMarkAsRef(pCtx, pCurDqLayer, None)
}

#[inline]
pub fn ComputeColocatedTemporalScaling(
    pCtx: &mut SWelsDecoderContext,
    pCurDqLayer: Option<&mut DqLayerState>,
) {
    {
        if let Some(dq) = pCurDqLayer {
            let (pDec, pRefs, mut view, _nal) = slice_split(pCtx, None);
            let pDec = pDec.map(|p| &*p);
            let _ = crate::decoder::decode_slice::ComputeColocatedTemporalScaling(
                &mut view, dq, pRefs, pDec,
            );
        }
    }
}

/// Whether this SPS needs the Annex C bumping process to put pictures into output
/// order — `NeedsPictureReordering` in `decoder_core.cpp`.
///
/// Decoding order is already output order, so pictures go out directly at zero
/// latency, for three families:
///
/// * the baseline and scalable-baseline profiles, which are emitted in decode order
///   by design;
/// * `pic_order_cnt_type == 2`, whose output order equals decoding order by
///   definition (ITU-T H.264 8.2.1.3 — upstream C++ also excluded type 1 because
///   it did not derive type 1 POCs);
/// * a VUI whose `max_num_reorder_frames` is 0 (E.2.1): the encoder has stated that
///   no picture precedes another in output order that follows it in decoding order.
pub fn NeedsPictureReordering(kpSps: &SSps) -> bool {
    if kpSps.uiProfileIdc == 66 || kpSps.uiProfileIdc == 83 {
        return false;
    }
    if kpSps.uiPocType == 2 {
        return false;
    }
    if kpSps.sVui.bBitstreamRestrictionFlag && kpSps.sVui.uiMaxNumReorderFrames == 0 {
        return false;
    }
    true
}

/// Derives `(TopFieldOrderCnt, BottomFieldOrderCnt, PicOrderCnt)` for one picture per
/// ITU-T H.264 clause 8.2.1 (types 0, 1, and 2), staging the current picture's POC
/// state onto `info` without committing `prev*` until [`FinishPictureOrderCount`] runs
/// after decoding and reference picture marking (handling MMCO 5 per 8.2.1 Note 1).
///
/// Departs from upstream C++ (`decoder_core.cpp`), which derived POC only for type 0
/// during slice-header parsing and added `delta_pic_order_cnt_bottom` without `Min`.
pub fn DerivePictureOrderCount(
    kpSps: &SSps,
    kpSh: &SSliceHeader,
    bIsIdr: bool,
    uiNalRefIdc: u8,
    info: &mut crate::decoder::decoder_context::SWelsLastDecPicInfo,
) -> (i32, i32, i32) {
    // Reserve `<= IMinInt32` (`-0x7FFFFFFF`), which `pPictInfoList` and
    // `ReleaseBufferedReadyPictureReorder` use as the empty-slot sentinel.
    let clamp_poc = |v: i64| v.clamp((IMinInt32 + 1) as i64, i32::MAX as i64) as i32;
    let clamp_i32 = |v: i64| v.clamp(i32::MIN as i64, i32::MAX as i64) as i32;

    info.bCurPicIsIdr = bIsIdr;
    info.uiCurPicNalRefIdc = uiNalRefIdc;
    info.iCurPicFrameNum = kpSh.iFrameNum;
    info.iCurPicRawPocLsb = kpSh.iPicOrderCntLsb;

    let mut poc_msb_i64 = 0i64;
    let mut fn_offset_i64 = 0i64;
    let (top_i64, bottom_i64) = match kpSps.uiPocType {
        0 => {
            let (prev_msb, prev_lsb) = if bIsIdr {
                (0i64, 0i64)
            } else if info.bPrevRefHasMmco5 {
                (0i64, info.iPrevPicOrderCntLsb as i64)
            } else {
                (
                    info.iPrevPicOrderCntMsb as i64,
                    info.iPrevPicOrderCntLsb as i64,
                )
            };
            let max_poc_lsb = 1i64 << (kpSps.iLog2MaxPocLsb.clamp(4, 16) as u32);
            let poc_lsb = kpSh.iPicOrderCntLsb as i64;
            poc_msb_i64 = if poc_lsb < prev_lsb && (prev_lsb - poc_lsb) >= (max_poc_lsb / 2) {
                prev_msb.saturating_add(max_poc_lsb)
            } else if poc_lsb > prev_lsb && (poc_lsb - prev_lsb) > (max_poc_lsb / 2) {
                prev_msb.saturating_sub(max_poc_lsb)
            } else {
                prev_msb
            };
            let top = poc_msb_i64.saturating_add(poc_lsb);
            let bottom = if !kpSh.bFieldPicFlag {
                top.saturating_add(kpSh.iDeltaPicOrderCntBottom as i64)
            } else {
                top
            };
            (top, bottom)
        }
        1 => {
            let max_frame_num = 1i64 << kpSps.uiLog2MaxFrameNum.clamp(4, 16);
            let prev_fn_offset = if info.bPrevPicHasMmco5 {
                0i64
            } else {
                info.iPrevFrameNumOffset as i64
            };
            let prev_fn = if info.bPrevPicHasMmco5 {
                0
            } else {
                info.iPrevPocFrameNum
            };
            fn_offset_i64 = if bIsIdr {
                0
            } else if prev_fn > kpSh.iFrameNum {
                prev_fn_offset.saturating_add(max_frame_num)
            } else {
                prev_fn_offset
            };

            let cycle_len = kpSps.iNumRefFramesInPocCycle.clamp(0, 256) as usize;
            let mut abs_frame_num = if cycle_len != 0 {
                fn_offset_i64.saturating_add(kpSh.iFrameNum as i64)
            } else {
                0
            };
            if uiNalRefIdc == 0 && abs_frame_num > 0 {
                abs_frame_num -= 1;
            }

            let mut expected_poc = if abs_frame_num > 0 && cycle_len > 0 {
                let mut expected_delta_per_cycle = 0i64;
                for &off in &kpSps.iOffsetForRefFrame[..cycle_len] {
                    expected_delta_per_cycle = expected_delta_per_cycle.saturating_add(off as i64);
                }
                let poc_cycle_cnt = (abs_frame_num - 1) / (cycle_len as i64);
                let fn_in_cycle = ((abs_frame_num - 1) % (cycle_len as i64)) as usize;
                let mut acc = poc_cycle_cnt.saturating_mul(expected_delta_per_cycle);
                for &off in &kpSps.iOffsetForRefFrame[..=fn_in_cycle] {
                    acc = acc.saturating_add(off as i64);
                }
                acc
            } else {
                0
            };
            if uiNalRefIdc == 0 {
                expected_poc = expected_poc.saturating_add(kpSps.iOffsetForNonRefPic as i64);
            }

            let top = expected_poc.saturating_add(kpSh.iDeltaPicOrderCnt[0] as i64);
            let bottom = if !kpSh.bFieldPicFlag {
                top.saturating_add(kpSps.iOffsetForTopToBottomField as i64)
                    .saturating_add(kpSh.iDeltaPicOrderCnt[1] as i64)
            } else if !kpSh.bBottomFiledFlag {
                top
            } else {
                expected_poc
                    .saturating_add(kpSps.iOffsetForTopToBottomField as i64)
                    .saturating_add(kpSh.iDeltaPicOrderCnt[0] as i64)
            };
            (top, bottom)
        }
        2 => {
            let max_frame_num = 1i64 << kpSps.uiLog2MaxFrameNum.clamp(4, 16);
            let prev_fn_offset = if info.bPrevPicHasMmco5 {
                0i64
            } else {
                info.iPrevFrameNumOffset as i64
            };
            let prev_fn = if info.bPrevPicHasMmco5 {
                0
            } else {
                info.iPrevPocFrameNum
            };
            fn_offset_i64 = if bIsIdr {
                0
            } else if prev_fn > kpSh.iFrameNum {
                prev_fn_offset.saturating_add(max_frame_num)
            } else {
                prev_fn_offset
            };

            let sum = fn_offset_i64.saturating_add(kpSh.iFrameNum as i64);
            let temp_poc = if bIsIdr {
                0
            } else if uiNalRefIdc == 0 {
                2i64.saturating_mul(sum).saturating_sub(1)
            } else {
                2i64.saturating_mul(sum)
            };
            (temp_poc, temp_poc)
        }
        _ => (0, 0),
    };

    let top = clamp_poc(top_i64);
    let bottom = clamp_poc(bottom_i64);
    let frame_poc = top.min(bottom);
    info.iCurPicOrderCntMsb = clamp_i32(poc_msb_i64);
    info.iCurTopFieldOrderCnt = top;
    info.iCurBottomFieldOrderCnt = bottom;
    info.iCurFrameNumOffset = clamp_i32(fn_offset_i64);
    info.iCurFramePoc = frame_poc;
    (top, bottom, frame_poc)
}

/// Commits the current picture's POC state to the "previous picture" fields of `info`
/// after decoding and reference picture marking complete, applying the MMCO 5 post-decode
/// adjustment in ITU-T H.264 8.2.1 (and Note 1).
pub fn FinishPictureOrderCount(info: &mut crate::decoder::decoder_context::SWelsLastDecPicInfo) {
    if info.bLastHasMmco5 {
        let temp_poc = (info.iCurTopFieldOrderCnt as i64).min(info.iCurBottomFieldOrderCnt as i64);
        let top_after = ((info.iCurTopFieldOrderCnt as i64) - temp_poc)
            .clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        info.iPrevPicOrderCntMsb = 0;
        info.iPrevPicOrderCntLsb = top_after;
        info.iPrevFrameNumOffset = 0;
        info.iPrevPocFrameNum = 0;
        info.iCurFramePoc = 0;
        info.bPrevRefHasMmco5 = true;
        info.bPrevPicHasMmco5 = true;
    } else {
        if info.uiCurPicNalRefIdc != 0 {
            info.iPrevPicOrderCntMsb = info.iCurPicOrderCntMsb;
            info.iPrevPicOrderCntLsb = info.iCurPicRawPocLsb;
            info.bPrevRefHasMmco5 = false;
        }
        info.iPrevFrameNumOffset = info.iCurFrameNumOffset;
        info.iPrevPocFrameNum = if info.bCurPicIsIdr {
            0
        } else {
            info.iCurPicFrameNum
        };
        info.bPrevPicHasMmco5 = false;
    }
}

fn DerivePictureOrderCountForNal(pCtx: &mut SWelsDecoderContext, nal_idx: Option<usize>) -> i32 {
    let Some((sps_ref, sh, is_idr, nal_ref_idc)) = nal_idx
        .and_then(|i| pCtx.access_unit.as_deref().and_then(|au| au.node(i)))
        .map(|nal| {
            let sh = nal
                .sNalData
                .sVclNal
                .sSliceHeaderExt
                .sSliceHeader
                .clone();
            let is_idr = nal.sNalHeaderExt.bIdrFlag
                || nal.sNalHeaderExt.sNalUnitHeader.eNalUnitType == NAL_UNIT_CODED_SLICE_IDR;
            let nal_ref_idc = nal.sNalHeaderExt.sNalUnitHeader.uiNalRefIdc;
            (sh.sps_ref, sh, is_idr, nal_ref_idc)
        })
    else {
        return 0;
    };
    let Some(sps) = sps_of(&pCtx.sSpsPpsCtx, sps_ref) else {
        return 0;
    };
    let (_, _, frame_poc) =
        DerivePictureOrderCount(sps, &sh, is_idr, nal_ref_idc, &mut pCtx.pLastDecPicInfo);
    frame_poc
}

/// Size of the decoded picture buffer in frames — A.3.1 over Table A-1.
/// `GetDpbSize` in `decoder_core.cpp`.
///
/// `MaxDpbMbs / (PicWidthInMbs * FrameHeightInMbs)`, capped at 16 frames, unless the
/// VUI carries `max_dec_frame_buffering`, which replaces it; then never below
/// `max_num_ref_frames`, and never below one frame.
///
/// The Table A-1 row is resolved here by [`crate::decoder::nalu::GetLevelLimits`], which
/// maps `level_idc` 9 — and 11 with `constraint_set3_flag` — to level 1b. `ParseSps`
/// rejects an unknown `level_idc`, so the `None` arm (the 16-frame maximum) is
/// unreachable in decoding.
pub fn GetDpbSize(kpSps: &SSps) -> i32 {
    let mut iDpbFrames = MAX_REF_PIC_COUNT as i32;
    if let Some(kpLevelLimits) =
        crate::decoder::nalu::GetLevelLimits(kpSps.uiLevelIdc as i32, kpSps.bLevel1b)
    {
        if kpSps.uiTotalMbCount > 0 {
            iDpbFrames = (kpLevelLimits.uiMaxDPBMbs / kpSps.uiTotalMbCount) as i32;
            iDpbFrames = iDpbFrames.min(MAX_REF_PIC_COUNT as i32);
        }
    }
    if kpSps.sVui.bBitstreamRestrictionFlag {
        iDpbFrames = (kpSps.sVui.uiMaxDecFrameBuffering as i32).clamp(1, MAX_REF_PIC_COUNT as i32);
    }
    iDpbFrames.max(kpSps.iNumRefFrames).max(1)
}

/// Adaptive picture-queue size, `iNumRefFrames + 2` (the extra two are the EC MV copy
/// exchange buffers) — or, for a stream that reorders, `GetDpbSize() +
/// iNumRefFrames + 3`. `GetTargetRefListSize` in `decoder.cpp`.
pub fn GetTargetRefListSize(pCtx: &mut SWelsDecoderContext) -> i32 {
    let kpSps = active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps).copied();
    let mut iNumRefFrames = match kpSps {
        None => MAX_REF_PIC_COUNT as i32 + 2,
        Some(kpSps) => {
            let iThreadCount = GetThreadCount(pCtx);
            if iThreadCount > 1 {
                // Thread and reordering buffering need more DPB space.
                MAX_DPB_COUNT as i32 + iThreadCount
            } else if NeedsPictureReordering(&kpSps) {
                // A stream that reorders holds pictures past the point they stop
                // being references: the display layer keeps up to `GetDpbSize()` of
                // them and lags the specification's bumping by at most one reference
                // frame plus one, since it emits one picture per completed picture.
                // Plus the picture being decoded, plus the two for the EC exchange.
                GetDpbSize(&kpSps) + kpSps.iNumRefFrames + 3
            } else {
                kpSps.iNumRefFrames + 2
            }
        }
    };
    // LONG_TERM_REF: picture queue size is at least 2.
    if iNumRefFrames < 2 {
        iNumRefFrames = 2;
    }
    iNumRefFrames
}

pub fn SyncPictureResolutionExt(pCtx: &mut SWelsDecoderContext, iWidth: u32, iHeight: u32) -> i32 {
    {
        let iPicWidth = (iWidth << 4) as i32;
        let iPicHeight = (iHeight << 4) as i32;
        let iPicBufSize = GetTargetRefListSize(pCtx);
        pCtx.iPicQueueNumber = iPicBufSize;

        // `WelsRequestMem` (`decoder.cpp`). The caller (`AllocPicBuffOnNewSeqBegin`)
        // has already run `WelsResetRefPic`, so the reference lists are clear of the
        // pool being dropped or reordered here.
        let size_changed = pCtx.bHaveGotMemory
            && (iPicWidth != pCtx.iImgWidthInPixel || iPicHeight != pCtx.iImgHeightInPixel);
        if size_changed {
            // Destroy, forget the DPB back-reference into the pool being freed,
            // rebuild at the new size.
            let pool = pCtx.pPicBuff.take();
            crate::decoder::pic_queue::DestroyPicBuff(pCtx, pool);
            pCtx.pLastDecPicInfo.pPreviousDecodedPictureInDpb = None;
            pCtx.last_output_pic = None;
        }

        if pCtx.pPicBuff.is_none() {
            let Some(pool) = CreatePicBuffLazyZeroed(
                crate::decoder::decoder_context::parse_only(&pCtx.pParam),
                iPicBufSize,
                iPicWidth,
                iPicHeight,
            ) else {
                return 1;
            };
            pCtx.pPicBuff = Some(pool);
            // The size the pictures were built at. `pDec` is cleared because the id it
            // holds names a slot of the pool that was just dropped.
            pCtx.iImgWidthInPixel = iPicWidth;
            pCtx.iImgHeightInPixel = iPicHeight;
            pCtx.bHaveGotMemory = true;
            pCtx.pDec = None;
        } else {
            // Same resolution, different queue size: a stream that changes
            // `num_ref_frames` without changing resolution.
            let capacity = pic_pool_mut(pCtx).map_or(0, |pool| pool.capacity());
            if capacity != iPicBufSize {
                WelsLog(
                    pCtx.sLogCtx,
                    WELS_LOG_INFO,
                    &format!(
                        "WelsRequestMem(): memory re-alloc for no resolution change (size = {} * {}), ref list size change from {} to {}",
                        iPicWidth, iPicHeight, capacity, iPicBufSize
                    ),
                );
                let iErr = if capacity < iPicBufSize {
                    let parse_only = crate::decoder::decoder_context::parse_only(&pCtx.pParam);
                    let Some(pool) = pCtx.pPicBuff.as_deref_mut() else {
                        return ERR_INFO_INVALID_PARAM;
                    };
                    if pool.is_lazy() {
                        IncreasePicBuffLazy(
                            pool,
                            parse_only,
                            capacity,
                            iPicWidth,
                            iPicHeight,
                            iPicBufSize,
                        )
                    } else {
                        IncreasePicBuff(
                            pool,
                            parse_only,
                            capacity,
                            iPicWidth,
                            iPicHeight,
                            iPicBufSize,
                        )
                    }
                } else {
                    DecreasePicBuff(pCtx, capacity, iPicWidth, iPicHeight, iPicBufSize)
                };
                if iErr != ERR_NONE {
                    return iErr;
                }
                // The pool's pictures were built at this size, and `pDec` names a slot
                // whose occupant the resize may have moved or dropped.
                pCtx.iImgWidthInPixel = iPicWidth;
                pCtx.iImgHeightInPixel = iPicHeight;
                pCtx.bHaveGotMemory = true;
                pCtx.pDec = None;
            }
            // Report the pool's real capacity, resized or not.
            let capacity = pic_pool_mut(pCtx).map_or(0, |pool| pool.capacity());
            pCtx.iPicQueueNumber = capacity;
        }
        let iErr = InitialDqLayersContext(pCtx, iPicWidth, iPicHeight);
        if iErr != ERR_NONE {
            return iErr;
        }
        ERR_NONE
    }
}

#[inline]
pub fn WelsResetRefPic(pCtx: &mut SWelsDecoderContext) {
    crate::decoder::manage_dec_ref::WelsResetRefPic(pCtx)
}

use crate::decoder::error_concealment::{ImplementErrorCon, MarkECFrameAsRef, NeedErrorCon};

#[inline]
/// `ResetActiveSPSForEachLayer` in `decoder_context.h`.
pub fn ResetActiveSPSForEachLayer(pCtx: &mut SWelsDecoderContext) {
    if pCtx.iTotalNumMbRec == 0 {
        for i in 0..MAX_LAYER_NUM {
            pCtx.sSpsPpsCtx.pActiveLayerSps[i] = None;
        }
    }
}

/// Reads the three feedback fields `DECODER_OPTION_VCL_NAL`,
/// `DECODER_OPTION_TEMPORAL_ID` and `DECODER_OPTION_IS_REF_PIC` from the access unit's
/// **first** NAL (`uiStartPos`, not the last — the AU is ordered and the base layer
/// leads it). With no AU available the three fields keep their per-call reset values.
pub fn GetVclNalTemporalId(pCtx: &mut SWelsDecoderContext) {
    let Some(pAccessUnit) = cur_au(&mut pCtx.access_unit) else {
        return;
    };
    let idx = pAccessUnit.uiStartPos as usize;
    let Some(nal) = pAccessUnit.node(idx) else {
        return;
    };
    let uiTemporalId = nal.sNalHeaderExt.uiTemporalId;
    let uiNalRefIdc = nal.sNalHeaderExt.sNalUnitHeader.uiNalRefIdc;
    pCtx.iFeedbackVclNalInAu = FEEDBACK_VCL_NAL;
    pCtx.iFeedbackTidInAu = i32::from(uiTemporalId);
    pCtx.iFeedbackNalRefIdc = i32::from(uiNalRefIdc);
}

use crate::decoder::fmo::{FmoNextMb, FmoParamUpdate};

use crate::common::cpu_core::WELS_CPU_SSE2;
use crate::decoder::decode_mb_aux::{idct_four_res_add_pred, idct_res_add_pred8x8};
use crate::decoder::error_concealment::InitErrorCon;
use crate::decoder::get_intra_predictor::{
    chroma_pred_dc, chroma_pred_dc_left, chroma_pred_dc_na, chroma_pred_dc_top, chroma_pred_h,
    chroma_pred_plane, chroma_pred_v, i4x4_luma_pred_dc, i4x4_luma_pred_dc_left,
    i4x4_luma_pred_dc_na, i4x4_luma_pred_dc_top, i4x4_luma_pred_ddl, i4x4_luma_pred_ddl_top,
    i4x4_luma_pred_ddr, i4x4_luma_pred_h, i4x4_luma_pred_hd, i4x4_luma_pred_hu, i4x4_luma_pred_v,
    i4x4_luma_pred_vl, i4x4_luma_pred_vl_top, i4x4_luma_pred_vr, i8x8_luma_pred_dc,
    i8x8_luma_pred_dc_left, i8x8_luma_pred_dc_na, i8x8_luma_pred_dc_top, i8x8_luma_pred_ddl,
    i8x8_luma_pred_ddl_top, i8x8_luma_pred_ddr, i8x8_luma_pred_h, i8x8_luma_pred_hd,
    i8x8_luma_pred_hu, i8x8_luma_pred_v, i8x8_luma_pred_vl, i8x8_luma_pred_vl_top,
    i8x8_luma_pred_vr, i16x16_luma_pred_dc, i16x16_luma_pred_dc_left, i16x16_luma_pred_dc_na,
    i16x16_luma_pred_dc_top, i16x16_luma_pred_h, i16x16_luma_pred_plane, i16x16_luma_pred_v,
};
use crate::decoder::nalu::{
    CheckAccessUnitBoundaryExt, IS_PARAM_SETS_NALS, ParseNonVclNal, ResetFmoList,
};
use crate::decoder::parse_mb_syn_cavlc::InitVlcTable;
use crate::decoder::pic_queue::{
    CreatePicBuffLazyZeroed, DecreasePicBuff, IncreasePicBuff, IncreasePicBuffLazy,
};
#[cfg(test)]
use crate::decoder::pic_queue::CreatePicBuff;
/// The kernel set the dispatch sites below call: `simd::x86_64` or `simd::aarch64` by
/// default, `simd::scalar` under `--features scalar` or on a target with neither. The
/// kernels share their names with the scalars in this module, so the module qualifier
/// has to stay at each site.
use crate::simd::{detect_cpu_features, kernels};

// Core Functions
#[inline]
pub(crate) fn stamp_dst_planes(
    pDec: &mut crate::decoder::picture::SPicture,
    sFrameCrop: &crate::decoder::parameter_sets::SPosOffset,
    ppDst: &mut [*mut u8; 3],
    pDstInfo: &mut SBufferInfo,
) -> Option<crate::decoder::decoder_context::OutputPicRef> {
    let stride0 = pDec.linesize(0);
    let stride1 = pDec.linesize(1);
    let crop0 = (sFrameCrop.iTopOffset * 2 * stride0 + sFrameCrop.iLeftOffset * 2) as usize;
    let crop1 = (sFrameCrop.iTopOffset * stride1 + sFrameCrop.iLeftOffset) as usize;

    ppDst[0] = pDec.data_ptr(0);
    ppDst[1] = pDec.data_ptr(1);
    ppDst[2] = pDec.data_ptr(2);

    if !ppDst[0].is_null() {
        ppDst[0] = ppDst[0].wrapping_add(crop0);
    }
    if !ppDst[1].is_null() {
        ppDst[1] = ppDst[1].wrapping_add(crop1);
    }
    if !ppDst[2].is_null() {
        ppDst[2] = ppDst[2].wrapping_add(crop1);
    }

    pDstInfo.pDst[..3].copy_from_slice(&ppDst[..3]);

    let id = pDec.pic_id()?;
    if ppDst[0].is_null() {
        return None;
    }
    Some(crate::decoder::decoder_context::OutputPicRef {
        id,
        dst: pDstInfo.pDst.map(|p| p as usize),
        offsets: [
            pDec.plane(0).origin().checked_add(crop0)?,
            pDec.plane(1).origin().checked_add(crop1)?,
            pDec.plane(2).origin().checked_add(crop1)?,
        ],
    })
}

pub fn DecodeFrameConstruction(
    pCtx: &mut SWelsDecoderContext,
    pCurDq: Option<&DqLayerState>,
    ppDst: &mut [*mut u8; 3],
    pDstInfo: &mut SBufferInfo,
) -> i32 {
    let Some(pCurDq) = pCurDq else {
        return ERR_INFO_INVALID_PTR;
    };
    if dec_pic(&mut pCtx.pPicBuff, pCtx.pDec).is_none() {
        return ERR_INFO_INVALID_PTR;
    }

    let kiWidth = pCurDq.iMbWidth << 4;
    let kiHeight = pCurDq.iMbHeight << 4;
    let kiTotalNumMbInCurLayer = pCurDq.iMbWidth * pCurDq.iMbHeight;
    let mut bFrameCompleteFlag = true;

    if pCtx.bNewSeqBegin {
        let sFrameCrop = sps_of(
            &pCtx.sSpsPpsCtx,
            pCurDq
                .sLayerInfo
                .sSliceInLayer
                .sSliceHeaderExt
                .sSliceHeader
                .sps_ref,
        )
        .map(|sps| sps.sFrameCrop);
        if let Some(sFrameCrop) = sFrameCrop {
            pCtx.sFrameCrop = sFrameCrop;
        }
        // Clear `bParamSetsLostFlag` once an IDR or complete picture is reconstructed.
        pCtx.bParamSetsLostFlag = false;
        if pCtx.iTotalNumMbRec == kiTotalNumMbInCurLayer {
            pCtx.bPrintFrameErrorTraceFlag = true;
            pCtx.iIgnoredErrorInfoPacketCount = 0;
        }
    }

    let kiActualWidth = kiWidth - (pCtx.sFrameCrop.iLeftOffset + pCtx.sFrameCrop.iRightOffset) * 2;
    let kiActualHeight =
        kiHeight - (pCtx.sFrameCrop.iTopOffset + pCtx.sFrameCrop.iBottomOffset) * 2;

    if pCtx.pParam.eEcActiveIdc == ERROR_CON_DISABLE {
        {
            let stat = &mut pCtx.pDecoderStatistics;
            if stat.uiWidth != kiActualWidth as u32 || stat.uiHeight != kiActualHeight as u32 {
                stat.uiResolutionChangeTimes += 1;
                stat.uiWidth = kiActualWidth as u32;
                stat.uiHeight = kiActualHeight as u32;
            }
        }
        UpdateDecStatNoFreezingInfo(pCtx, Some(pCurDq));
    }

    if pCtx.pParam.bParseOnly {
        if pCtx.iErrorCode == dsErrorFree {
            let sps_dims = active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps).map(|sps| {
                (
                    (sps.iMbWidth as i32) * 16
                        - ((sps.sFrameCrop.iLeftOffset + sps.sFrameCrop.iRightOffset) << 1),
                    (sps.iMbHeight as i32) * 16
                        - ((sps.sFrameCrop.iTopOffset + sps.sFrameCrop.iBottomOffset) << 1),
                )
            });
            // The IDR SPS/PPS prepend, the two capacity checks, `ExpandBsLenBuffer`,
            // and the per-NAL copy out of `sSavedData`. Both capacity checks are
            // hoisted above the copies: they are functions only of `iNalNum` and the
            // access unit's index range, which no copy changes.
            let (iIdx0, iEndIdx0) = match cur_au(&mut pCtx.access_unit) {
                Some(au) => (au.uiStartPos as i32, au.uiEndPos as i32),
                None => (0, -1),
            };
            let (bIdrFlag, bSubSps) =
                match cur_au(&mut pCtx.access_unit).and_then(|au| au.node(iIdx0 as usize)) {
                    Some(nal) => (
                        nal.sNalHeaderExt.bIdrFlag,
                        nal.sNalHeaderExt.sNalUnitHeader.eNalUnitType == NAL_UNIT_CODED_SLICE_EXT,
                    ),
                    None => (false, false),
                };
            let bDoPrepend = bIdrFlag && pCtx.bFrameFinish;
            let iSpsId = active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps)
                .map(|sps| sps.iSpsId)
                .unwrap_or(-1);
            let iPpsId = active_pps(&pCtx.sSpsPpsCtx, pCtx.active_pps)
                .map(|pps| pps.iPpsId)
                .unwrap_or(-1);
            let mut iNalNumAfter = parser_bs(&mut pCtx.pParserBsInfo)
                .map(|p| p.iNalNum)
                .unwrap_or(0);
            let iMaxNalNum = |pCtx: &SWelsDecoderContext| -> i32 {
                pCtx.pParserBsInfo
                    .as_deref()
                    .map(|p| p.pNalLenInByte.len() as i32)
                    .unwrap_or(0)
            };
            if bDoPrepend {
                // 2 reserved for sps+pps.
                if iNalNumAfter > iMaxNalNum(pCtx) - 2 {
                    WelsLog(
                        pCtx.sLogCtx,
                        WELS_LOG_INFO,
                        &format!(
                            "DecodeFrameConstruction(): current NAL num ({}) plus sps & pps exceeds permitted num ({}). Will expand",
                            iNalNumAfter,
                            iMaxNalNum(pCtx)
                        ),
                    );
                    if ExpandBsLenBuffer(pCtx, iNalNumAfter + 2) != ERR_NONE {
                        return ERR_INFO_OUT_OF_MEMORY;
                    }
                }
                iNalNumAfter += 2;
            }
            let iNalTotal = iNalNumAfter + iEndIdx0 - iIdx0 + 1;
            if iNalTotal > iMaxNalNum(pCtx) {
                WelsLog(
                    pCtx.sLogCtx,
                    WELS_LOG_INFO,
                    &format!(
                        "DecodeFrameConstruction(): current NAL num ({}) exceeds permitted num ({}). Will expand",
                        iNalTotal,
                        iMaxNalNum(pCtx)
                    ),
                );
                if ExpandBsLenBuffer(pCtx, iNalTotal) != ERR_NONE {
                    return ERR_INFO_OUT_OF_MEMORY;
                }
            }

            let SWelsDecoderContext {
                access_unit,
                pParserBsInfo,
                sSavedData,
                sSpsBsInfo,
                sSubsetSpsBsInfo,
                sPpsBsInfo,
                bFrameFinish,
                bParamSetsLostFlag,
                iErrorCode,
                ..
            } = &mut *pCtx;
            if let (Some(pCurAu), Some(pParser)) =
                (access_unit.as_deref_mut(), parser_bs(pParserBsInfo))
            {
                let mut iTotalNalLen: i32 = 0;
                for i in 0..pParser.iNalNum {
                    if let Some(len) = pParser.pNalLenInByte.as_slice().get(i as usize) {
                        iTotalNalLen += *len;
                    }
                }
                let mut iDstPos = iTotalNalLen.max(0) as usize;
                let mut iIdx = pCurAu.uiStartPos as i32;
                let iEndIdx = pCurAu.uiEndPos as i32;
                if let Some(nal) = pCurAu.node(iIdx as usize) {
                    pParser.uiOutBsTimeStamp = nal.uiTimeStamp;
                }
                if let Some((w, h)) = sps_dims {
                    pParser.iSpsWidthInPixel = w;
                    pParser.iSpsHeightInPixel = h;
                }

                // An IDR that opens a frame gets the active SPS and PPS written in
                // front of it, from the caches `ParseSps`/`ParsePps` fill, whether or
                // not the source stream repeated them. This makes the parse-only
                // output independently decodable.
                if bDoPrepend {
                    *bParamSetsLostFlag = false;
                    let sps_row = if bSubSps {
                        sSubsetSpsBsInfo.get(iSpsId.max(0) as usize)
                    } else {
                        sSpsBsInfo.get(iSpsId.max(0) as usize)
                    };
                    let pps_row = sPpsBsInfo.get(iPpsId.max(0) as usize);
                    if let (Some(sps_row), Some(pps_row)) = (sps_row, pps_row) {
                        let kSpsLen = sps_row.uiSpsBsLen as usize;
                        let kPpsLen = pps_row.uiPpsBsLen as usize;
                        if iDstPos + kSpsLen + kPpsLen >= MAX_ACCESS_UNIT_CAPACITY {
                            *iErrorCode |= dsOutOfMemory;
                            pParser.iNalNum = 0;
                            return ERR_INFO_OUT_OF_MEMORY;
                        }
                        pParser.pDstBuff[iDstPos..iDstPos + kSpsLen]
                            .copy_from_slice(&sps_row.pSpsBsBuf[..kSpsLen]);
                        let iSlot = pParser.iNalNum as usize;
                        if let Some(slot) = pParser.pNalLenInByte.get_mut(iSlot) {
                            *slot = kSpsLen as i32;
                            pParser.iNalNum += 1;
                        }
                        iDstPos += kSpsLen;
                        pParser.pDstBuff[iDstPos..iDstPos + kPpsLen]
                            .copy_from_slice(&pps_row.pPpsBsBuf[..kPpsLen]);
                        let iSlot = pParser.iNalNum as usize;
                        if let Some(slot) = pParser.pNalLenInByte.get_mut(iSlot) {
                            *slot = kPpsLen as i32;
                            pParser.iNalNum += 1;
                        }
                        iDstPos += kPpsLen;
                    }
                    *bFrameFinish = false;
                }

                while iIdx <= iEndIdx {
                    let pCurNal = pCurAu.node(iIdx as usize);
                    if let Some(pCurNal) = pCurNal {
                        let iNalLen = pCurNal.sNalData.sVclNal.iNalLength;
                        let iNalPos = pCurNal.sNalData.sVclNal.iNalPos;
                        let iSlot = pParser.iNalNum as usize;
                        let lens = pParser.pNalLenInByte.as_mut_slice();
                        if let Some(slot) = lens.get_mut(iSlot) {
                            *slot = iNalLen;
                            pParser.iNalNum += 1;
                        }
                        // The source is `sSavedData`, the EBSP copy `ParseNalHeader`
                        // made; `sRawData` holds the de-escaped RBSP and is the wrong
                        // bytes to hand out.
                        if iDstPos + iNalLen.max(0) as usize >= MAX_ACCESS_UNIT_CAPACITY {
                            *iErrorCode |= dsOutOfMemory;
                            pParser.iNalNum = 0;
                            return ERR_INFO_OUT_OF_MEMORY;
                        }
                        if iNalLen > 0 {
                            let kLen = iNalLen as usize;
                            if let Some(src) = sSavedData.bytes().get(iNalPos..iNalPos + kLen) {
                                pParser.pDstBuff[iDstPos..iDstPos + kLen].copy_from_slice(src);
                                iDstPos += kLen;
                            }
                        }
                    }
                    iIdx += 1;
                }

                if pCtx.iTotalNumMbRec == kiTotalNumMbInCurLayer {
                    pCtx.iTotalNumMbRec = 0;
                    pCtx.bFramePending = false;
                    pCtx.bFrameFinish = true;
                } else if pCtx.iTotalNumMbRec != 0 {
                    pCtx.bFramePending = true;
                    if let Some(pic) = dec_pic(&mut pCtx.pPicBuff, pCtx.pDec) {
                        pic.bIsComplete = false;
                    }
                    pCtx.bFrameFinish = false;
                    pCtx.iErrorCode |= dsFramePending;
                    return ERR_INFO_PARSEONLY_PENDING;
                }
            }
        } else {
            if let Some(pParser) = parser_bs(&mut pCtx.pParserBsInfo) {
                pParser.uiOutBsTimeStamp = 0;
                pParser.iNalNum = 0;
                pParser.iSpsWidthInPixel = 0;
                pParser.iSpsHeightInPixel = 0;
            }
            return ERR_INFO_PARSEONLY_ERROR;
        }
        return ERR_NONE;
    }

    let Some(pic) = dec_pic(&mut pCtx.pPicBuff, pCtx.pDec) else {
        return ERR_INFO_INVALID_PTR;
    };

    if pCtx.iTotalNumMbRec != kiTotalNumMbInCurLayer {
        bFrameCompleteFlag = false;
        if pCtx.bInstantDecFlag {
            return ERR_INFO_MB_NUM_INADEQUATE;
        }
    } else if pCurDq.sLayerInfo.sNalHeaderExt.bIdrFlag && pCtx.iErrorCode == dsErrorFree {
        pic.bIsComplete = true;
        pCtx.bFreezeOutput = false;
    }

    pCtx.iTotalNumMbRec = 0;

    pDstInfo.uiOutYuvTimeStamp = pic.uiTimeStamp;
    pDstInfo.UsrData.sys_mut().iFormat = videoFormatI420;
    pDstInfo.UsrData.sys_mut().iWidth = kiActualWidth;
    pDstInfo.UsrData.sys_mut().iHeight = kiActualHeight;
    pDstInfo.UsrData.sys_mut().iStride[0] = pic.linesize(0);
    pDstInfo.UsrData.sys_mut().iStride[1] = pic.linesize(1);
    let sFrameCrop = pCtx.sFrameCrop;
    let out_ref = stamp_dst_planes(pic, &sFrameCrop, ppDst, pDstInfo);
    pCtx.last_output_pic = out_ref;
    pDstInfo.iBufferStatus = 1;

    let bOutResChange = pCtx.iLastImgWidthInPixel != pDstInfo.UsrData.sys().iWidth
        || pCtx.iLastImgHeightInPixel != pDstInfo.UsrData.sys().iHeight;
    pCtx.iLastImgWidthInPixel = pDstInfo.UsrData.sys().iWidth;
    pCtx.iLastImgHeightInPixel = pDstInfo.UsrData.sys().iHeight;

    if pCtx.pParam.eEcActiveIdc == ERROR_CON_DISABLE {
        pDstInfo.iBufferStatus = (bFrameCompleteFlag && pic.bIsComplete) as i32;
    } else if pCtx.pParam.eEcActiveIdc == ERROR_CON_SLICE_COPY_CROSS_IDR_FREEZE_RES_CHANGE
        || pCtx.pParam.eEcActiveIdc == ERROR_CON_SLICE_MV_COPY_CROSS_IDR_FREEZE_RES_CHANGE
            && pCtx.iErrorCode != dsErrorFree
            && bOutResChange
    {
        pCtx.bFreezeOutput = true;
    }

    if pDstInfo.iBufferStatus == 0 {
        if !bFrameCompleteFlag {
            pCtx.iErrorCode |= dsBitstreamError;
        }
        return ERR_INFO_MB_NUM_INADEQUATE;
    }

    if pCtx.bFreezeOutput {
        pDstInfo.iBufferStatus = 0;
    }

    pCtx.iMbEcedNum = pic.iMbEcedNum;
    pCtx.iMbNum = pic.iMbNum;
    pCtx.iMbEcedPropNum = pic.iMbEcedPropNum;

    if pCtx.pParam.eEcActiveIdc != ERROR_CON_DISABLE {
        if pDstInfo.iBufferStatus != 0 {
            {
                let stat = &mut pCtx.pDecoderStatistics;
                if stat.uiWidth != kiActualWidth as u32 || stat.uiHeight != kiActualHeight as u32 {
                    stat.uiResolutionChangeTimes += 1;
                    stat.uiWidth = kiActualWidth as u32;
                    stat.uiHeight = kiActualHeight as u32;
                }
            }
        }
        UpdateDecStat(pCtx, Some(pCurDq), pDstInfo.iBufferStatus != 0);
    }

    ERR_NONE
}

#[inline]
pub fn CheckSliceNeedReconstruct(uiLayerDqId: u8, uiTargetDqId: u8) -> bool {
    uiLayerDqId == uiTargetDqId
}

#[inline]
pub fn GetTargetDqId(uiTargetDqId: u8, psParam: &SDecodingParam) -> u8 {
    WELS_MIN(uiTargetDqId, psParam.uiTargetDqLayer)
}

/// The header of NAL `i` of the access unit under construction, or `None`.
#[inline]
fn nal_hdr(pCtx: &SWelsDecoderContext, i: Option<usize>) -> Option<&SNalUnitHeaderExt> {
    let i = i?;
    pCtx.access_unit
        .as_deref()
        .and_then(|au| au.node(i))
        .map(|nal| &nal.sNalHeaderExt)
}

#[inline]
pub fn HandleReferenceLostL0(pCtx: &mut SWelsDecoderContext) {
    pCtx.iErrorCode |= dsBitstreamError;
}

#[inline]
pub fn HandleReferenceLost(pCtx: &mut SWelsDecoderContext) {
    pCtx.iErrorCode |= dsRefLost;
}

#[inline]
pub fn WelsDecodeConstructSlice(
    pCtx: &mut SWelsDecoderContext,
    pCurDqLayer: Option<&mut DqLayerState>,
) -> i32 {
    {
        let iRet = WelsTargetSliceConstruction(pCtx, pCurDqLayer);
        if iRet != ERR_NONE {
            HandleReferenceLostL0(pCtx);
        }
        iRet
    }
}

pub fn ParsePredWeightedTable(
    pCtx: &mut SWelsDecoderContext,
    kiRbspStart: usize,
    pBs: &mut BsCursor,
    pSh: &mut SSliceHeader,
) -> i32 {
    {
        let buf = pCtx.sRawData.window_from(kiRbspStart);
        let mut uiCode: u32 = 0;
        let mut iCode: i32 = 0;

        if BsGetUe(buf, pBs, &mut uiCode) != ERR_NONE {
            return ERR_INFO_INVALID_ACCESS;
        }
        if uiCode > 7 {
            return GENERATE_ERROR_NO(
                ERR_LEVEL_SLICE_HEADER,
                ERR_INFO_INVALID_LUMA_LOG2_WEIGHT_DENOM,
            );
        }
        let luma_denom = uiCode;

        // `Option`, not a defaulted scalar: the two arms below need "no SPS" and
        // "monochrome SPS" kept apart, and they treat them in opposite directions —
        // the first parses nothing without an SPS, the second parses chroma weights
        // because there is none. Collapsing them desynchronises the slice header.
        let uiChromaArrayType =
            sps_of(&pCtx.sSpsPpsCtx, pSh.sps_ref).map(|sps| sps.uiChromaArrayType);

        let pwt = std::sync::Arc::make_mut(
            pSh.sPredWeightTable
                .get_or_insert_with(|| std::sync::Arc::new(SPredWeightTable::default())),
        );
        pwt.uiLumaLog2WeightDenom = luma_denom;

        if uiChromaArrayType.is_some_and(|t| t != 0) {
            if BsGetUe(buf, pBs, &mut uiCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            if uiCode > 7 {
                return GENERATE_ERROR_NO(
                    ERR_LEVEL_SLICE_HEADER,
                    ERR_INFO_INVALID_CHROMA_LOG2_WEIGHT_DENOM,
                );
            }
            pwt.uiChromaLog2WeightDenom = uiCode;
        }

        if (pwt.uiLumaLog2WeightDenom | pwt.uiChromaLog2WeightDenom) > 7 {
            return ERR_NONE;
        }

        let mut iList = 0;
        while iList < LIST_A {
            for i in 0..(pSh.uiRefCount[iList] as usize) {
                if i >= MAX_REF_PIC_COUNT {
                    break;
                }
                if BsGetOneBit(buf, pBs, &mut uiCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                if uiCode != 0 {
                    if BsGetSe(buf, pBs, &mut iCode) != ERR_NONE {
                        return ERR_INFO_INVALID_ACCESS;
                    }
                    if iCode < -128 || iCode > 127 {
                        return GENERATE_ERROR_NO(
                            ERR_LEVEL_SLICE_HEADER,
                            ERR_INFO_INVALID_LUMA_WEIGHT,
                        );
                    }
                    pwt.sPredList[iList].iLumaWeight[i] = iCode;

                    if BsGetSe(buf, pBs, &mut iCode) != ERR_NONE {
                        return ERR_INFO_INVALID_ACCESS;
                    }
                    if iCode < -128 || iCode > 127 {
                        return GENERATE_ERROR_NO(
                            ERR_LEVEL_SLICE_HEADER,
                            ERR_INFO_INVALID_LUMA_OFFSET,
                        );
                    }
                    pwt.sPredList[iList].iLumaOffset[i] = iCode;
                } else {
                    pwt.sPredList[iList].iLumaWeight[i] = 1 << pwt.uiLumaLog2WeightDenom;
                    pwt.sPredList[iList].iLumaOffset[i] = 0;
                }

                if uiChromaArrayType == Some(0) {
                    continue;
                }

                if BsGetOneBit(buf, pBs, &mut uiCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                if uiCode != 0 {
                    for j in 0..2 {
                        if BsGetSe(buf, pBs, &mut iCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        if iCode < -128 || iCode > 127 {
                            return GENERATE_ERROR_NO(
                                ERR_LEVEL_SLICE_HEADER,
                                ERR_INFO_INVALID_CHROMA_WEIGHT,
                            );
                        }
                        pwt.sPredList[iList].iChromaWeight[i][j] = iCode;

                        if BsGetSe(buf, pBs, &mut iCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        if iCode < -128 || iCode > 127 {
                            return GENERATE_ERROR_NO(
                                ERR_LEVEL_SLICE_HEADER,
                                ERR_INFO_INVALID_CHROMA_OFFSET,
                            );
                        }
                        pwt.sPredList[iList].iChromaOffset[i][j] = iCode;
                    }
                } else {
                    for j in 0..2 {
                        pwt.sPredList[iList].iChromaWeight[i][j] =
                            1 << pwt.uiChromaLog2WeightDenom;
                        pwt.sPredList[iList].iChromaOffset[i][j] = 0;
                    }
                }
            }
            iList += 1;
            if pSh.eSliceType != B_SLICE {
                break;
            }
        }
        ERR_NONE
    }
}

pub fn CreateImplicitWeightTable(
    pCtx: &mut SWelsDecoderContext,
    pCurDqLayer: Option<&mut DqLayerState>,
) {
    let Some(pCurDqLayer) = pCurDqLayer else {
        return;
    };
    let (pps_id, iPoc, uiRefCount) = {
        let pSliceHeader = &pCurDqLayer
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader;
        (
            pSliceHeader.pps_id,
            pSliceHeader.iPicOrderCnt,
            pSliceHeader.uiRefCount,
        )
    };
    let Some(uiWeightedBipredIdc) =
        pps_of(&pCtx.sSpsPpsCtx, pps_id).map(|pps| pps.uiWeightedBipredIdc)
    else {
        return;
    };

    if pCurDqLayer.bUseWeightedBiPredIdc && uiWeightedBipredIdc == 2 {
        let ref0 = ref_pic(&pCtx.pPicBuff, &pCtx.sRefPic, LIST_0, 0);
        let ref1 = ref_pic(&pCtx.pPicBuff, &pCtx.sRefPic, LIST_1, 0);
        if let (Some(ref0), Some(ref1)) = (ref0, ref1) {
            if uiRefCount[0] == 1
                && uiRefCount[1] == 1
                && (ref0.iFramePoc as i64 + ref1.iFramePoc as i64 == 2 * (iPoc as i64))
            {
                pCurDqLayer.bUseWeightedBiPredIdc = false;
                return;
            }
        }

        if let Some(pred_weight_table) = pCurDqLayer.sPredWeightTable.as_mut() {
            pred_weight_table.uiLumaLog2WeightDenom = 5;
            pred_weight_table.uiChromaLog2WeightDenom = 5;
            for iRef0 in 0..(uiRefCount[0] as usize) {
                let ref0_poc = ref_pic(&pCtx.pPicBuff, &pCtx.sRefPic, LIST_0, iRef0)
                    .map(|p| (p.iFramePoc, p.bIsLongRef));
                if let Some((iPoc0, bIsLongRef0)) = ref0_poc {
                    for iRef1 in 0..(uiRefCount[1] as usize) {
                        let ref1_poc = ref_pic(&pCtx.pPicBuff, &pCtx.sRefPic, LIST_1, iRef1)
                            .map(|p| (p.iFramePoc, p.bIsLongRef));
                        if let Some((iPoc1, bIsLongRef1)) = ref1_poc {
                            pred_weight_table.iImplicitWeight[iRef0][iRef1] = 32;
                            if !bIsLongRef0 && !bIsLongRef1 {
                                let iTd = ((iPoc1 as i64) - (iPoc0 as i64)).clamp(-128, 127) as i32;
                                if iTd != 0 {
                                    let iTb =
                                        ((iPoc as i64) - (iPoc0 as i64)).clamp(-128, 127) as i32;
                                    let iTx = (16384 + (WELS_ABS(iTd) >> 1)) / iTd;
                                    let iDistScaleFactor = (iTb * iTx + 32) >> 8;
                                    if iDistScaleFactor >= -64 && iDistScaleFactor <= 128 {
                                        pred_weight_table.iImplicitWeight[iRef0][iRef1] =
                                            64 - iDistScaleFactor;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

pub fn ParseRefPicListReordering(
    pCtx: &mut SWelsDecoderContext,
    kiRbspStart: usize,
    pBs: &mut BsCursor,
    pSh: &mut SSliceHeader,
) -> i32 {
    {
        let buf = pCtx.sRawData.window_from(kiRbspStart);
        let keSt = pSh.eSliceType;
        if keSt == I_SLICE || keSt == SI_SLICE {
            return ERR_NONE;
        }
        let pRefPicListReordering = &mut pSh.pRefPicListReordering;
        let Some(pSps) = sps_of(&pCtx.sSpsPpsCtx, pSh.sps_ref) else {
            return ERR_INFO_INVALID_PTR;
        };

        let mut iList = 0;
        let mut uiCode: u32 = 0;
        loop {
            if BsGetOneBit(buf, pBs, &mut uiCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            pRefPicListReordering.bRefPicListReorderingFlag[iList] = uiCode != 0;

            if pRefPicListReordering.bRefPicListReorderingFlag[iList] {
                let reord = pRefPicListReordering.entries_mut();
                let mut iIdx = 0;
                loop {
                    if BsGetUe(buf, pBs, &mut uiCode) != ERR_NONE {
                        return ERR_INFO_INVALID_ACCESS;
                    }
                    let kuiIdc = uiCode;
                    if (iIdx >= MAX_REF_PIC_COUNT && kuiIdc != 3) || kuiIdc > 3 {
                        return GENERATE_ERROR_NO(
                            ERR_LEVEL_SLICE_HEADER,
                            ERR_INFO_INVALID_REF_REORDERING,
                        );
                    }
                    reord[iList][iIdx].uiReorderingOfPicNumsIdc = kuiIdc as _;

                    if kuiIdc == 3 {
                        break;
                    }
                    if iIdx >= pSh.uiRefCount[iList] as usize || iIdx >= MAX_REF_PIC_COUNT {
                        return GENERATE_ERROR_NO(
                            ERR_LEVEL_SLICE_HEADER,
                            ERR_INFO_INVALID_REF_REORDERING,
                        );
                    }
                    if kuiIdc == 0 || kuiIdc == 1 {
                        if BsGetUe(buf, pBs, &mut uiCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        if uiCode >= (1u32 << pSps.uiLog2MaxFrameNum) {
                            return GENERATE_ERROR_NO(
                                ERR_LEVEL_SLICE_HEADER,
                                ERR_INFO_INVALID_REF_REORDERING,
                            );
                        }
                        reord[iList][iIdx].uiAbsDiffPicNumMinus1 = uiCode;
                    } else if kuiIdc == 2 {
                        if BsGetUe(buf, pBs, &mut uiCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        if uiCode >= MAX_REF_PIC_COUNT as u32 {
                            return GENERATE_ERROR_NO(
                                ERR_LEVEL_SLICE_HEADER,
                                ERR_INFO_INVALID_REF_REORDERING,
                            );
                        }
                        reord[iList][iIdx].uiLongTermPicNum = uiCode as u16;
                    }
                    iIdx += 1;
                }
            }
            if keSt != B_SLICE {
                break;
            }
            iList += 1;
            if iList >= LIST_A {
                break;
            }
        }
        ERR_NONE
    }
}

pub fn ParseDecRefPicMarking(
    pCtx: &mut SWelsDecoderContext,
    kiRbspStart: usize,
    pBs: &mut BsCursor,
    pSh: &mut SSliceHeader,
    sps_ref: Option<SpsRef>,
    kbIdrFlag: bool,
) -> i32 {
    {
        let buf = pCtx.sRawData.window_from(kiRbspStart);
        let Some((uiLog2MaxFrameNum, iNumRefFrames)) =
            sps_of(&pCtx.sSpsPpsCtx, sps_ref).map(|sps| (sps.uiLog2MaxFrameNum, sps.iNumRefFrames))
        else {
            return ERR_INFO_INVALID_PTR;
        };
        let kpRefMarking = &mut pSh.sRefMarking;
        let mut uiCode: u32 = 0;

        if kbIdrFlag {
            if BsGetOneBit(buf, pBs, &mut uiCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            kpRefMarking.bNoOutputOfPriorPicsFlag = uiCode != 0;
            if BsGetOneBit(buf, pBs, &mut uiCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            kpRefMarking.bLongTermRefFlag = uiCode != 0;
        } else {
            if BsGetOneBit(buf, pBs, &mut uiCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            kpRefMarking.bAdaptiveRefPicMarkingModeFlag = uiCode != 0;
            if kpRefMarking.bAdaptiveRefPicMarkingModeFlag {
                let mmco = kpRefMarking.mmco_mut();
                let mut iIdx = 0;
                let mut bAllowMmco5 = true;
                let mut bMmco4Exist = false;
                let mut bMmco5Exist = false;
                let mut bMmco6Exist = false;

                while iIdx < MAX_MMCO_COUNT {
                    if BsGetUe(buf, pBs, &mut uiCode) != ERR_NONE {
                        return ERR_INFO_INVALID_ACCESS;
                    }
                    let kuiMmco = uiCode;
                    mmco[iIdx].uiMmcoType = kuiMmco;
                    if kuiMmco == MMCO_END {
                        break;
                    }
                    if kuiMmco == MMCO_SHORT2UNUSED || kuiMmco == MMCO_SHORT2LONG {
                        bAllowMmco5 = false;
                        if BsGetUe(buf, pBs, &mut uiCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        mmco[iIdx].iDiffOfPicNum = 1 + (uiCode as i32);
                        mmco[iIdx].iShortFrameNum = (pSh.iFrameNum - mmco[iIdx].iDiffOfPicNum)
                            & ((1 << uiLog2MaxFrameNum) - 1);
                    } else if kuiMmco == MMCO_LONG2UNUSED {
                        bAllowMmco5 = false;
                        if BsGetUe(buf, pBs, &mut uiCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        mmco[iIdx].uiLongTermPicNum = uiCode;
                    }
                    if kuiMmco == MMCO_SHORT2LONG || kuiMmco == MMCO_LONG {
                        if kuiMmco == MMCO_LONG {
                            if bMmco6Exist {
                                return -1;
                            }
                            bMmco6Exist = true;
                        }
                        if BsGetUe(buf, pBs, &mut uiCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        mmco[iIdx].iLongTermFrameIdx = uiCode as i32;
                    } else if kuiMmco == MMCO_SET_MAX_LONG {
                        if bMmco4Exist {
                            return -1;
                        }
                        bMmco4Exist = true;
                        if BsGetUe(buf, pBs, &mut uiCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        let iMaxLongTermFrameIdx = -1 + (uiCode as i32);
                        if iMaxLongTermFrameIdx > iNumRefFrames {
                            return GENERATE_ERROR_NO(
                                ERR_LEVEL_SLICE_HEADER,
                                ERR_INFO_INVALID_REF_MARKING,
                            );
                        }
                        mmco[iIdx].iMaxLongTermFrameIdx = iMaxLongTermFrameIdx;
                    } else if kuiMmco == MMCO_RESET {
                        if !bAllowMmco5 || bMmco5Exist {
                            return -1;
                        }
                        bMmco5Exist = true;
                        // Do not zero `prevPicOrderCnt*` or `iPicOrderCntLsb` while
                        // parsing the slice header: ITU-T H.264 7.4.1.2.4 needs the
                        // coded `pic_order_cnt_lsb` for AU boundary checks, and 8.2.1
                        // Note 1 updates POC state only after decoding the picture
                        // (`FinishPictureOrderCount` + `WelsMarkAsRef`).
                    }
                    iIdx += 1;
                }
            }
        }
        ERR_NONE
    }
}

pub fn FillDefaultSliceHeaderExt(
    pShExt: &mut SSliceHeaderExt,
    pNalExt: &SNalUnitHeaderExt,
) -> bool {
    {
        pShExt.bBasePredWeightTableFlag =
            !(pNalExt.bNoInterLayerPredFlag || pNalExt.uiQualityId > 0);
        pShExt.uiRefLayerDqId = 255;
        pShExt.uiDisableInterLayerDeblockingFilterIdc = 0;
        pShExt.iInterLayerSliceAlphaC0Offset = 0;
        pShExt.iInterLayerSliceBetaOffset = 0;
        pShExt.bConstrainedIntraResamplingFlag = false;
        pShExt.uiRefLayerChromaPhaseXPlus1Flag = 0;
        pShExt.uiRefLayerChromaPhaseYPlus1 = 1;
        pShExt.iScaledRefLayerPicWidthInSampleLuma = pShExt.sSliceHeader.iMbWidth << 4;
        pShExt.iScaledRefLayerPicHeightInSampleLuma = pShExt.sSliceHeader.iMbHeight << 4;
        pShExt.bSliceSkipFlag = false;
        pShExt.bAdaptiveBaseModeFlag = false;
        pShExt.bDefaultBaseModeFlag = false;
        pShExt.bAdaptiveMotionPredFlag = false;
        pShExt.bDefaultMotionPredFlag = false;
        pShExt.bAdaptiveResidualPredFlag = false;
        pShExt.bDefaultResidualPredFlag = false;
        pShExt.bTCoeffLevelPredFlag = false;
        pShExt.uiScanIdxStart = 0;
        pShExt.uiScanIdxEnd = 15;
        true
    }
}

pub fn InitBsBuffer(pCtx: &mut SWelsDecoderContext) -> i32 {
    match RawDataBuffer::try_new_zeroed(MIN_ACCESS_UNIT_CAPACITY * MAX_BUFFERED_NUM) {
        Ok(raw) => pCtx.sRawData = raw,
        Err(()) => return ERR_INFO_OUT_OF_MEMORY,
    }

    if pCtx.pParam.bParseOnly {
        pCtx.pParserBsInfo = Some(Box::new(ParseOnlyBsBuffers {
            pDstBuff: vec![0u8; MAX_ACCESS_UNIT_CAPACITY],
            pNalLenInByte: vec![0i32; MAX_NAL_UNITS_IN_LAYER + 2],
            ..Default::default()
        }));

        match RawDataBuffer::try_new_zeroed(pCtx.sRawData.len()) {
            Ok(saved) => pCtx.sSavedData = saved,
            Err(()) => return ERR_INFO_OUT_OF_MEMORY,
        }
    }
    ERR_NONE
}

pub fn ExpandBsLenBuffer(pCtx: &mut SWelsDecoderContext, kiCurrLen: i32) -> i32 {
    if !parser_bs(&mut pCtx.pParserBsInfo).is_some_and(|p| !p.pNalLenInByte.as_slice().is_empty()) {
        return ERR_INFO_INVALID_ACCESS;
    }
    if kiCurrLen >= MAX_MB_SIZE + 2 {
        pCtx.iErrorCode |= dsOutOfMemory;
        return ERR_INFO_OUT_OF_MEMORY;
    }
    let Some(pParser) = parser_bs(&mut pCtx.pParserBsInfo) else {
        return ERR_INFO_INVALID_ACCESS;
    };
    let mut iNewLen = kiCurrLen << 1;
    iNewLen = WELS_MIN(iNewLen, MAX_MB_SIZE + 2);
    pParser.pNalLenInByte.resize(iNewLen as usize, 0);
    ERR_NONE
}

pub fn WelsInitDecoderFuncs(pCtx: &mut SWelsDecoderContext) {
    {
        let cpu_flag = pCtx.uiCpuFlag;

        // 3. IDCT Inverse Transform
        pCtx.pIdctResAddPredFunc = Some(crate::decoder::decode_mb_aux::idct_res_add_pred_c);
        pCtx.pIdctResAddPredFunc8x8 = Some(idct_res_add_pred8x8);
        pCtx.pIdctFourResAddPredFunc = Some(idct_four_res_add_pred);

        if (cpu_flag & WELS_CPU_SSE2) != 0 {
            pCtx.pIdctResAddPredFunc = Some(kernels::dct::idct_res_add_pred);
        }

        // 4. Intra Prediction
        pCtx.pGetI4x4LumaPredFunc = [
            Some(i4x4_luma_pred_v),
            Some(i4x4_luma_pred_h),
            Some(i4x4_luma_pred_dc),
            Some(i4x4_luma_pred_ddl),
            Some(i4x4_luma_pred_ddr),
            Some(i4x4_luma_pred_vr),
            Some(i4x4_luma_pred_hd),
            Some(i4x4_luma_pred_vl),
            Some(i4x4_luma_pred_hu),
            Some(i4x4_luma_pred_dc_left),
            Some(i4x4_luma_pred_dc_top),
            Some(i4x4_luma_pred_dc_na),
            Some(i4x4_luma_pred_ddl_top),
            Some(i4x4_luma_pred_vl_top),
        ];

        pCtx.pGetI16x16LumaPredFunc = [
            Some(i16x16_luma_pred_v),
            Some(i16x16_luma_pred_h),
            Some(i16x16_luma_pred_dc),
            Some(i16x16_luma_pred_plane),
            Some(i16x16_luma_pred_dc_left),
            Some(i16x16_luma_pred_dc_top),
            Some(i16x16_luma_pred_dc_na),
        ];

        pCtx.pGetIChromaPredFunc = [
            Some(chroma_pred_dc),
            Some(chroma_pred_h),
            Some(chroma_pred_v),
            Some(chroma_pred_plane),
            Some(chroma_pred_dc_left),
            Some(chroma_pred_dc_top),
            Some(chroma_pred_dc_na),
        ];

        pCtx.pGetI8x8LumaPredFunc = [
            Some(i8x8_luma_pred_v),
            Some(i8x8_luma_pred_h),
            Some(i8x8_luma_pred_dc),
            Some(i8x8_luma_pred_ddl),
            Some(i8x8_luma_pred_ddr),
            Some(i8x8_luma_pred_vr),
            Some(i8x8_luma_pred_hd),
            Some(i8x8_luma_pred_vl),
            Some(i8x8_luma_pred_hu),
            Some(i8x8_luma_pred_dc_left),
            Some(i8x8_luma_pred_dc_top),
            Some(i8x8_luma_pred_dc_na),
            Some(i8x8_luma_pred_ddl_top),
            Some(i8x8_luma_pred_vl_top),
        ];

        // The vector predictors, for the slots that have one. `WELS_CPU_SSE2` names the
        // slot, not the instruction set: the aarch64 kernel set reports it too, so this
        // one test installs the SSE2 kernels on x86_64 and the NEON kernels on aarch64.
        //
        // The slots left scalar are the ones with nothing to vectorize — the DC fills
        // with no neighbour to average (`DC_128`, chroma `DC_L`) and the 4x4 `*_TOP`
        // variants, which upstream also leaves in C on x86.
        if (cpu_flag & WELS_CPU_SSE2) != 0 {
            use crate::decoder::decoder_context::{
                C_PRED_DC, C_PRED_DC_T, C_PRED_H, C_PRED_P, C_PRED_V, I4_PRED_DC, I4_PRED_DDL,
                I4_PRED_DDR, I4_PRED_H, I4_PRED_HD, I4_PRED_HU, I4_PRED_V, I4_PRED_VL, I4_PRED_VR,
                I16_PRED_DC, I16_PRED_DC_128, I16_PRED_DC_L, I16_PRED_DC_T, I16_PRED_H, I16_PRED_P,
                I16_PRED_V,
            };
            use kernels::intra_pred::*;

            pCtx.pGetI16x16LumaPredFunc[I16_PRED_V] = Some(dec_i16x16_luma_pred_v);
            pCtx.pGetI16x16LumaPredFunc[I16_PRED_H] = Some(dec_i16x16_luma_pred_h);
            pCtx.pGetI16x16LumaPredFunc[I16_PRED_DC] = Some(dec_i16x16_luma_pred_dc);
            pCtx.pGetI16x16LumaPredFunc[I16_PRED_P] = Some(dec_i16x16_luma_pred_plane);
            pCtx.pGetI16x16LumaPredFunc[I16_PRED_DC_T] = Some(dec_i16x16_luma_pred_dc_top);
            pCtx.pGetI16x16LumaPredFunc[I16_PRED_DC_L] = Some(dec_i16x16_luma_pred_dc_left);
            pCtx.pGetI16x16LumaPredFunc[I16_PRED_DC_128] = Some(dec_i16x16_luma_pred_dc_na);

            pCtx.pGetIChromaPredFunc[C_PRED_DC] = Some(dec_chroma_pred_dc);
            pCtx.pGetIChromaPredFunc[C_PRED_H] = Some(dec_chroma_pred_h);
            pCtx.pGetIChromaPredFunc[C_PRED_V] = Some(dec_chroma_pred_v);
            pCtx.pGetIChromaPredFunc[C_PRED_P] = Some(dec_chroma_pred_plane);
            pCtx.pGetIChromaPredFunc[C_PRED_DC_T] = Some(dec_chroma_pred_dc_top);

            pCtx.pGetI4x4LumaPredFunc[I4_PRED_V] = Some(dec_i4x4_luma_pred_v);
            pCtx.pGetI4x4LumaPredFunc[I4_PRED_H] = Some(dec_i4x4_luma_pred_h);
            pCtx.pGetI4x4LumaPredFunc[I4_PRED_DC] = Some(dec_i4x4_luma_pred_dc);
            pCtx.pGetI4x4LumaPredFunc[I4_PRED_DDL] = Some(dec_i4x4_luma_pred_ddl);
            pCtx.pGetI4x4LumaPredFunc[I4_PRED_DDR] = Some(dec_i4x4_luma_pred_ddr);
            pCtx.pGetI4x4LumaPredFunc[I4_PRED_VR] = Some(dec_i4x4_luma_pred_vr);
            pCtx.pGetI4x4LumaPredFunc[I4_PRED_HD] = Some(dec_i4x4_luma_pred_hd);
            pCtx.pGetI4x4LumaPredFunc[I4_PRED_VL] = Some(dec_i4x4_luma_pred_vl);
            pCtx.pGetI4x4LumaPredFunc[I4_PRED_HU] = Some(dec_i4x4_luma_pred_hu);
        }
    }
}

/// Detected host CPU core count. `GetCPUCount` in `decoder.cpp`.
pub fn GetCPUCount() -> i32 {
    std::thread::available_parallelism()
        .map(|n| n.get().min(i32::MAX as usize) as i32)
        .unwrap_or(1)
}

/// Detects SIMD hardware capabilities. `WelsCPUFeatureDetect` in `decoder.cpp`.
pub fn WelsCPUFeatureDetect(pCpuCores: &mut i32) -> u32 {
    *pCpuCores = GetCPUCount();
    detect_cpu_features()
}

/// Fills the decoder context's default field values. `WelsDecoderDefaults` in
/// `decoder.cpp`.
pub fn WelsDecoderDefaults(pCtx: &mut SWelsDecoderContext, pLogCtx: Option<&SLogContext>) {
    if let Some(pLogCtx) = pLogCtx {
        pCtx.sLogCtx = *pLogCtx;
    }
    let mut iCpuCores = 1i32;
    pCtx.bHaveGotMemory = false;
    pCtx.uiCpuFlag = 0;
    pCtx.bAuReadyFlag = false;
    pCtx.uiCpuFlag = WelsCPUFeatureDetect(&mut iCpuCores);
    pCtx.iImgWidthInPixel = 0;
    pCtx.iImgHeightInPixel = 0;
    pCtx.iLastImgWidthInPixel = 0;
    pCtx.iLastImgHeightInPixel = 0;
    pCtx.bFreezeOutput = true;
    pCtx.iFrameNum = -1;
    {
        let info = &mut pCtx.pLastDecPicInfo;
        info.iPrevFrameNum = -1;
    }
    pCtx.iErrorCode = ERR_NONE;
    pCtx.pDec = None;
    pCtx.last_output_pic = None;
    WelsResetRefPic(pCtx);
    pCtx.iActiveFmoNum = 0;
    pCtx.pPicBuff = None;
    {
        let info = &mut pCtx.pLastDecPicInfo;
        info.pPreviousDecodedPictureInDpb = None;
    }
    {
        let stat = &mut pCtx.pDecoderStatistics;
        stat.iAvgLumaQp = -1;
        stat.iStatisticsLogInterval = 1000;
    }
    pCtx.bUseScalingList = false;
    pCtx.iFeedbackNalRefIdc = -1;
    {
        let info = &mut pCtx.pLastDecPicInfo;
        info.iPrevPicOrderCntMsb = 0;
        info.iPrevPicOrderCntLsb = 0;
        info.iPrevFrameNumOffset = 0;
        info.iPrevPocFrameNum = 0;
        info.iCurPicOrderCntMsb = 0;
        info.iCurTopFieldOrderCnt = 0;
        info.iCurBottomFieldOrderCnt = 0;
        info.iCurFrameNumOffset = 0;
        info.iCurFramePoc = 0;
        info.iCurPicFrameNum = 0;
        info.iCurPicRawPocLsb = 0;
        info.uiCurPicNalRefIdc = 0;
        info.bCurPicIsIdr = false;
        info.bPrevRefHasMmco5 = false;
        info.bPrevPicHasMmco5 = false;
    }
}

/// Fills the SPS/PPS context's default field values. `WelsDecoderSpsPpsDefaults` in
/// `decoder.cpp`.
pub fn WelsDecoderSpsPpsDefaults(
    sSpsPpsCtx: &mut crate::decoder::decoder_context::SWelsDecoderSpsPpsCTX,
) {
    sSpsPpsCtx.bSpsExistAheadFlag = false;
    sSpsPpsCtx.bSubspsExistAheadFlag = false;
    sSpsPpsCtx.bPpsExistAheadFlag = false;
    sSpsPpsCtx.bAvcBasedFlag = true;
    sSpsPpsCtx.bump_generation();
}

/// Fills last-decoded-picture info defaults. `WelsDecoderLastDecPicInfoDefaults` in
/// `decoder.cpp`.
pub fn WelsDecoderLastDecPicInfoDefaults(
    sLastDecPicInfo: &mut crate::decoder::decoder_context::SWelsLastDecPicInfo,
) {
    sLastDecPicInfo.iPrevPicOrderCntMsb = 0;
    sLastDecPicInfo.iPrevPicOrderCntLsb = 0;
    sLastDecPicInfo.iPrevFrameNumOffset = 0;
    sLastDecPicInfo.iPrevPocFrameNum = 0;
    sLastDecPicInfo.iCurPicOrderCntMsb = 0;
    sLastDecPicInfo.iCurTopFieldOrderCnt = 0;
    sLastDecPicInfo.iCurBottomFieldOrderCnt = 0;
    sLastDecPicInfo.iCurFrameNumOffset = 0;
    sLastDecPicInfo.iCurFramePoc = 0;
    sLastDecPicInfo.iCurPicFrameNum = 0;
    sLastDecPicInfo.iCurPicRawPocLsb = 0;
    sLastDecPicInfo.uiCurPicNalRefIdc = 0;
    sLastDecPicInfo.bCurPicIsIdr = false;
    sLastDecPicInfo.bPrevRefHasMmco5 = false;
    sLastDecPicInfo.bPrevPicHasMmco5 = false;
    sLastDecPicInfo.pPreviousDecodedPictureInDpb = None;
    sLastDecPicInfo.iPrevFrameNum = -1;
    sLastDecPicInfo.bLastHasMmco5 = false;
}

/// Resets the picture reordering buffer list. `ResetReorderingPictureBuffers` in
/// `decoder.cpp`. `iLargestBufferedPicIndex + 1` is clamped to the array's length.
pub fn ResetReorderingPictureBuffers(
    pPictReoderingStatus: &mut SPictReoderingStatus,
    pPictInfo: &mut [SPictInfo; PICT_INFO_LIST_SIZE],
    fullReset: bool,
) {
    let pictInfoListCount = if fullReset {
        pPictInfo.len()
    } else {
        ((pPictReoderingStatus.iLargestBufferedPicIndex + 1).max(0) as usize).min(pPictInfo.len())
    };
    pPictReoderingStatus.iPictInfoIndex = 0;
    pPictReoderingStatus.iMinPOC = IMinInt32;
    pPictReoderingStatus.iNumOfPicts = 0;
    pPictReoderingStatus.iLastWrittenPOC = IMinInt32;
    pPictReoderingStatus.iLargestBufferedPicIndex = 0;
    for info in pPictInfo.iter_mut().take(pictInfoListCount) {
        info.iPOC = IMinInt32;
        info.iPicBuffIdx = -1;
    }
    pPictInfo[0].sBufferInfo.iBufferStatus = 0;
    pPictReoderingStatus.iOutputSeqNum = 0;
    pPictReoderingStatus.iPrevCoreSeqNum = IMinInt32;
}

/// `CWelsDecoder::OutputStatisticsLog` — `welsDecoderExt.cpp`.
///
/// One line every `iStatisticsLogInterval` decoded frames (1000 by default). The
/// interval is a modulus over `uiDecodedFrameCount`, so that counter must advance on
/// both of `DecodeFrame2`'s tails: a counter that never moves prints nothing and
/// divides by zero in `DECODER_OPTION_GET_STATISTICS`'s two speed fields.
pub fn OutputStatisticsLog(pCtx: &mut SWelsDecoderContext) {
    let s = pCtx.pDecoderStatistics;
    if s.uiDecodedFrameCount == 0
        || s.iStatisticsLogInterval == 0
        || s.uiDecodedFrameCount % s.iStatisticsLogInterval != 0
    {
        return;
    }
    WelsLog(
        pCtx.sLogCtx,
        WELS_LOG_INFO,
        &format!(
            "DecoderStatistics: uiWidth={}, uiHeight={}, fAverageFrameSpeedInMs={:.1}, \
             fActualAverageFrameSpeedInMs={:.1}, uiDecodedFrameCount={}, \
             uiResolutionChangeTimes={}, uiIDRCorrectNum={}, uiAvgEcRatio={}, \
             uiAvgEcPropRatio={}, uiEcIDRNum={}, uiEcFrameNum={}, uiIDRLostNum={}, \
             uiFreezingIDRNum={}, uiFreezingNonIDRNum={}, iAvgLumaQp={}, \
             iSpsReportErrorNum={}, iSubSpsReportErrorNum={}, iPpsReportErrorNum={}, \
             iSpsNoExistNalNum={}, iSubSpsNoExistNalNum={}, iPpsNoExistNalNum={}, \
             uiProfile={}, uiLevel={}, iCurrentActiveSpsId={}, iCurrentActivePpsId={},",
            s.uiWidth,
            s.uiHeight,
            s.fAverageFrameSpeedInMs,
            s.fActualAverageFrameSpeedInMs,
            s.uiDecodedFrameCount,
            s.uiResolutionChangeTimes,
            s.uiIDRCorrectNum,
            s.uiAvgEcRatio,
            s.uiAvgEcPropRatio,
            s.uiEcIDRNum,
            s.uiEcFrameNum,
            s.uiIDRLostNum,
            s.uiFreezingIDRNum,
            s.uiFreezingNonIDRNum,
            s.iAvgLumaQp,
            s.iSpsReportErrorNum,
            s.iSubSpsReportErrorNum,
            s.iPpsReportErrorNum,
            s.iSpsNoExistNalNum,
            s.iSubSpsNoExistNalNum,
            s.iPpsNoExistNalNum,
            s.uiProfile,
            s.uiLevel,
            s.iCurrentActiveSpsId,
            s.iCurrentActivePpsId,
        ),
    );
}

pub fn DecoderConfigParam(pCtx: &mut SWelsDecoderContext, kpParam: &SDecodingParam) {
    pCtx.pParam = *kpParam;
    // Parse-only decoding disables concealment.
    if pCtx.pParam.bParseOnly {
        pCtx.pParam.eEcActiveIdc = ERROR_CON_DISABLE;
    }
    InitErrorCon(pCtx);
    pCtx.eVideoType = pCtx.pParam.sVideoProperty.eVideoBsType;
    WelsLog(
        pCtx.sLogCtx,
        WELS_LOG_INFO,
        &format!("eVideoType: {}", pCtx.eVideoType as i32),
    );
}

pub fn WelsOpenDecoder(pCtx: &mut SWelsDecoderContext) -> i32 {
    let mut cpu_cores = 0i32;
    pCtx.uiCpuFlag = WelsCPUFeatureDetect(&mut cpu_cores);
    WelsInitDecoderFuncs(pCtx);
    InitVlcTable(&mut pCtx.pVlcTable);
    pCtx.bParamSetsLostFlag = true;
    pCtx.bNewSeqBegin = true;
    pCtx.bPrintFrameErrorTraceFlag = true;
    pCtx.iIgnoredErrorInfoPacketCount = 0;
    pCtx.bFrameFinish = true;
    pCtx.iSeqNum = 0;
    ERR_NONE
}

/// Frees dynamically-grown decoder memory (DQ layers, FMO, reference pictures,
/// picture buffer, CABAC engine). `WelsFreeDynamicMemory` in `decoder.cpp`.
pub fn WelsFreeDynamicMemory(pCtx: &mut SWelsDecoderContext) {
    UninitialDqLayersContext(pCtx);
    ResetFmoList(pCtx);
    WelsResetRefPic(pCtx);

    if pCtx.pPicBuff.is_some() {
        // `.take()` nulls the field before the free, so `DestroyPicBuff` cannot
        // return with the context still naming a pool it has freed.
        let pool = pCtx.pPicBuff.take();
        crate::decoder::pic_queue::DestroyPicBuff(pCtx, pool);
    }

    pCtx.last_output_pic = None;

    pCtx.iImgWidthInPixel = 0;
    pCtx.iImgHeightInPixel = 0;
    pCtx.iLastImgWidthInPixel = 0;
    pCtx.iLastImgHeightInPixel = 0;
    pCtx.bFreezeOutput = true;
    pCtx.bHaveGotMemory = false;
}

/// Cleans up the decoding context and frees active decoder resources.
pub fn WelsEndDecoder(pCtx: &mut SWelsDecoderContext) {
    {
        WelsFreeDynamicMemory(pCtx);
        WelsFreeStaticMemory(pCtx);
        pCtx.bParamSetsLostFlag = false;
        pCtx.bNewSeqBegin = false;
        pCtx.bPrintFrameErrorTraceFlag = false;
        pCtx.iIgnoredErrorInfoPacketCount = 0;
        pCtx.bFrameFinish = false;
    }
}

pub fn WelsInitStaticMemory(pCtx: &mut SWelsDecoderContext) -> i32 {
    {
        WelsOpenDecoder(pCtx);
        pCtx.access_unit = Some(SAccessUnit::with_nodes(MAX_NAL_UNIT_NUM_IN_AU));
        if { InitBsBuffer(pCtx) } != 0 {
            pCtx.iErrorCode |= dsOutOfMemory;
            return ERR_INFO_OUT_OF_MEMORY;
        }
        pCtx.uiTargetDqId = 255;
        pCtx.bEndOfStreamFlag = false;
        ERR_NONE
    }
}

pub fn WelsFreeStaticMemory(pCtx: &mut SWelsDecoderContext) {
    pCtx.access_unit = None;

    pCtx.sRawData.reset();

    if pCtx.pParam.bParseOnly {
        pCtx.sSavedData.reset();
    }
    pCtx.pParserBsInfo = None;
}

pub fn UpdateDecoderStatisticsForActiveParaset(
    pDecoderStatistics: Option<&mut SDecoderStatistics>,
    pSps: Option<&SSps>,
    pPps: Option<&SPps>,
) {
    let (Some(pDecoderStatistics), Some(pSps), Some(pPps)) = (pDecoderStatistics, pSps, pPps)
    else {
        return;
    };
    pDecoderStatistics.iCurrentActiveSpsId = pSps.iSpsId;
    pDecoderStatistics.iCurrentActivePpsId = pPps.iPpsId;
    pDecoderStatistics.uiProfile = pSps.uiProfileIdc as u32;
    pDecoderStatistics.uiLevel = pSps.uiLevelIdc as u32;
}

/// The header is parsed into a scratch and written back to the NAL once, at the
/// single exit. Nothing between the two copies reads that node: the sub-parsers take
/// the scratch, and `ParseDecRefPicMarking`'s second POC write targets a different
/// NAL, the decode loop's, through `slice_hdr_nal`.
pub fn ParseSliceHeaderSyntaxs(
    pCtx: &mut SWelsDecoderContext,
    kiRbspStart: usize,
    pBs: &mut BsCursor,
    kbExtensionFlag: bool,
) -> i32 {
    // Move the boxed `SAccessUnit` out transiently so `parse_slice_header_into` writes
    // straight into the NAL node without copying the ~4.9 KiB `SSliceHeaderExt` twice.
    // `parse_slice_header_into` never touches `pCtx.access_unit`.
    let Some(mut au) = pCtx.access_unit.take() else {
        return ERR_INFO_INVALID_PTR;
    };
    if au.uiAvailUnitsNum == 0 {
        pCtx.access_unit = Some(au);
        return ERR_INFO_OUT_OF_MEMORY;
    }
    let last = (au.uiAvailUnitsNum - 1) as usize;
    let iRet = match au.node_mut(last) {
        Some(nal) => {
            nal.sNalData.sVclNal.bSliceHeaderExtFlag = kbExtensionFlag;
            parse_slice_header_into(
                pCtx,
                kiRbspStart,
                pBs,
                kbExtensionFlag,
                &mut nal.sNalData.sVclNal.sSliceHeaderExt,
                &mut nal.sNalHeaderExt,
            )
        }
        None => ERR_INFO_INVALID_PTR,
    };
    pCtx.access_unit = Some(au);
    iRet
}

fn parse_slice_header_into(
    pCtx: &mut SWelsDecoderContext,
    kiRbspStart: usize,
    pBs: &mut BsCursor,
    kbExtensionFlag: bool,
    pSliceHeadExt: &mut SSliceHeaderExt,
    pNalHeaderExt: &mut SNalUnitHeaderExt,
) -> i32 {
    {
        // The window is re-derived per read, not bound.
        macro_rules! win {
            () => {
                pCtx.sRawData.window_from(kiRbspStart)
            };
        }

        let eNalType = pNalHeaderExt.sNalUnitHeader.eNalUnitType;

        let mut uiCode: u32 = 0;
        let mut iCode: i32 = 0;

        if BsGetUe(win!(), pBs, &mut uiCode) != ERR_NONE {
            return ERR_INFO_INVALID_ACCESS;
        }
        if uiCode > 36863 {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_FIRST_MB_IN_SLICE);
        }
        pSliceHeadExt.sSliceHeader.iFirstMbInSlice = uiCode as i32;

        if BsGetUe(win!(), pBs, &mut uiCode) != ERR_NONE {
            return ERR_INFO_INVALID_ACCESS;
        }
        let mut uiSliceType = uiCode;
        if uiSliceType > 9 {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_SLICE_TYPE);
        }
        if uiSliceType > 4 {
            uiSliceType -= 5;
        }
        if eNalType == NAL_UNIT_CODED_SLICE_IDR && uiSliceType != 2 {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_SLICE_TYPE);
        }
        if kbExtensionFlag && uiSliceType > 2 {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_SLICE_TYPE);
        }

        pSliceHeadExt.sSliceHeader.eSliceType = match uiSliceType {
            0 => P_SLICE,
            1 => B_SLICE,
            2 => I_SLICE,
            3 => SP_SLICE,
            _ => SI_SLICE,
        };

        if BsGetUe(win!(), pBs, &mut uiCode) != ERR_NONE {
            return ERR_INFO_INVALID_ACCESS;
        }
        if uiCode >= MAX_PPS_COUNT as u32 {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_PPS_ID_OVERFLOW);
        }
        let iPpsId = uiCode as i32;

        if !pCtx.sSpsPpsCtx.bPpsAvailFlags[iPpsId as usize] {
            {
                let stat = &mut pCtx.pDecoderStatistics;
                stat.iPpsReportErrorNum += 1;
            }
            pCtx.iErrorCode |= dsNoParamSets;
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_PPS_ID);
        }

        let pps_idx = iPpsId as usize;
        macro_rules! pps {
            () => {
                pCtx.sSpsPpsCtx.sPpsBuffer[pps_idx]
            };
        }
        if pps!().uiNumSliceGroups == 0 {
            pCtx.iErrorCode |= dsNoParamSets;
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_NO_PARAM_SETS);
        }

        let sps_ref = Some(SpsRef {
            id: pps!().iSpsId,
            subset: kbExtensionFlag,
        });
        macro_rules! sps {
            () => {
                match sps_of(&pCtx.sSpsPpsCtx, sps_ref) {
                    Some(sps) => sps,
                    None => {
                        return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_SPS_ID)
                    }
                }
            };
        }

        if sps!().iNumRefFrames == 0
            && pSliceHeadExt.sSliceHeader.eSliceType != I_SLICE
            && pSliceHeadExt.sSliceHeader.eSliceType != SI_SLICE
        {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_SLICE_TYPE);
        }

        pSliceHeadExt.sSliceHeader.iPpsId = iPpsId;
        pSliceHeadExt.sSliceHeader.iSpsId = pps!().iSpsId;
        pSliceHeadExt.sSliceHeader.pps_id = Some(iPpsId);
        pSliceHeadExt.sSliceHeader.sps_ref = Some(SpsRef {
            id: pps!().iSpsId,
            subset: kbExtensionFlag,
        });
        if kbExtensionFlag {
            pSliceHeadExt.subset_sps_id = Some(pps!().iSpsId);
        }

        let bIdrFlag = (!kbExtensionFlag && eNalType == NAL_UNIT_CODED_SLICE_IDR)
            || (kbExtensionFlag && pNalHeaderExt.bIdrFlag);
        pSliceHeadExt.sSliceHeader.bIdrFlag = bIdrFlag;

        if sps!().uiLog2MaxFrameNum == 0 {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_NO_PARAM_SETS);
        }
        if (pSliceHeadExt.sSliceHeader.iFirstMbInSlice as u32) > sps!().uiTotalMbCount - 1 {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_FIRST_MB_IN_SLICE);
        }
        if BsGetBits(win!(), pBs, sps!().uiLog2MaxFrameNum, &mut uiCode) != ERR_NONE {
            return ERR_INFO_INVALID_ACCESS;
        }
        pSliceHeadExt.sSliceHeader.iFrameNum = uiCode as i32;
        if !sps!().bFrameMbsOnlyFlag {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_UNSUPPORTED_MBAFF);
        }
        pSliceHeadExt.sSliceHeader.iMbWidth = sps!().iMbWidth as i32;
        pSliceHeadExt.sSliceHeader.iMbHeight = sps!().iMbHeight as i32;

        if bIdrFlag {
            if pSliceHeadExt.sSliceHeader.iFrameNum != 0 {
                return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_FRAME_NUM);
            }
            if BsGetUe(win!(), pBs, &mut uiCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            if uiCode > SLICE_HEADER_IDR_PIC_ID_MAX {
                return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_IDR_PIC_ID);
            }
            pSliceHeadExt.sSliceHeader.uiIdrPicId = uiCode as u16;
            pCtx.uiCurIdrPicId = uiCode as u16;
        }

        pSliceHeadExt.sSliceHeader.iPicOrderCntLsb = 0;
        pSliceHeadExt.sSliceHeader.iPicOrderCnt = 0;
        pSliceHeadExt.sSliceHeader.iDeltaPicOrderCntBottom = 0;
        pSliceHeadExt.sSliceHeader.iDeltaPicOrderCnt[0] = 0;
        pSliceHeadExt.sSliceHeader.iDeltaPicOrderCnt[1] = 0;
        if sps!().uiPocType == 0 {
            if BsGetBits(win!(), pBs, sps!().iLog2MaxPocLsb as u32, &mut uiCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            // Store the raw `pic_order_cnt_lsb` syntax element for 7.4.1.2.4 AU
            // boundary detection; full 8.2.1 POC derivation runs once per picture in
            // `DerivePictureOrderCount`.
            pSliceHeadExt.sSliceHeader.iPicOrderCntLsb = uiCode as i32;
            if pps!().bPicOrderPresentFlag && !pSliceHeadExt.sSliceHeader.bFieldPicFlag {
                if BsGetSe(win!(), pBs, &mut iCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                pSliceHeadExt.sSliceHeader.iDeltaPicOrderCntBottom = iCode;
            }
        } else if sps!().uiPocType == 1 && !sps!().bDeltaPicOrderAlwaysZeroFlag {
            if BsGetSe(win!(), pBs, &mut iCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            pSliceHeadExt.sSliceHeader.iDeltaPicOrderCnt[0] = iCode;
            if pps!().bPicOrderPresentFlag && !pSliceHeadExt.sSliceHeader.bFieldPicFlag {
                if BsGetSe(win!(), pBs, &mut iCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                pSliceHeadExt.sSliceHeader.iDeltaPicOrderCnt[1] = iCode;
            }
        }

        pSliceHeadExt.sSliceHeader.iRedundantPicCnt = 0;
        if pps!().bRedundantPicCntPresentFlag {
            if BsGetUe(win!(), pBs, &mut uiCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            if uiCode > SLICE_HEADER_REDUNDANT_PIC_CNT_MAX {
                return GENERATE_ERROR_NO(
                    ERR_LEVEL_SLICE_HEADER,
                    ERR_INFO_INVALID_REDUNDANT_PIC_CNT,
                );
            }
            pSliceHeadExt.sSliceHeader.iRedundantPicCnt = uiCode as i32;
            if pSliceHeadExt.sSliceHeader.iRedundantPicCnt > 0 {
                return GENERATE_ERROR_NO(
                    ERR_LEVEL_SLICE_HEADER,
                    ERR_INFO_INVALID_REDUNDANT_PIC_CNT,
                );
            }
        }

        if pSliceHeadExt.sSliceHeader.eSliceType == B_SLICE {
            if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            pSliceHeadExt.sSliceHeader.iDirectSpatialMvPredFlag = uiCode as i32;
        }

        pSliceHeadExt.sSliceHeader.uiRefCount[0] = pps!().uiNumRefIdxL0Active as i32;
        pSliceHeadExt.sSliceHeader.uiRefCount[1] = pps!().uiNumRefIdxL1Active as i32;

        let mut bReadNumRefFlag = pSliceHeadExt.sSliceHeader.eSliceType == P_SLICE
            || pSliceHeadExt.sSliceHeader.eSliceType == B_SLICE;
        if kbExtensionFlag {
            bReadNumRefFlag &= pNalHeaderExt.uiQualityId == BASE_QUALITY_ID;
        }
        if bReadNumRefFlag {
            if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            pSliceHeadExt.sSliceHeader.bNumRefIdxActiveOverrideFlag = uiCode != 0;
            if pSliceHeadExt.sSliceHeader.bNumRefIdxActiveOverrideFlag {
                if BsGetUe(win!(), pBs, &mut uiCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                if uiCode > MAX_NUM_REF_IDX_L0_ACTIVE_MINUS1 {
                    return GENERATE_ERROR_NO(
                        ERR_LEVEL_SLICE_HEADER,
                        ERR_INFO_INVALID_NUM_REF_IDX_L0_ACTIVE_MINUS1,
                    );
                }
                pSliceHeadExt.sSliceHeader.uiRefCount[0] = (1 + uiCode) as i32;
                if pSliceHeadExt.sSliceHeader.eSliceType == B_SLICE {
                    if BsGetUe(win!(), pBs, &mut uiCode) != ERR_NONE {
                        return ERR_INFO_INVALID_ACCESS;
                    }
                    if uiCode > MAX_NUM_REF_IDX_L1_ACTIVE_MINUS1 {
                        return GENERATE_ERROR_NO(
                            ERR_LEVEL_SLICE_HEADER,
                            ERR_INFO_INVALID_NUM_REF_IDX_L1_ACTIVE_MINUS1,
                        );
                    }
                    pSliceHeadExt.sSliceHeader.uiRefCount[1] = (1 + uiCode) as i32;
                }
            }
        }
        if (pSliceHeadExt.sSliceHeader.uiRefCount[0] as usize) > MAX_REF_PIC_COUNT
            || (pSliceHeadExt.sSliceHeader.uiRefCount[1] as usize) > MAX_REF_PIC_COUNT
        {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_REF_COUNT_OVERFLOW);
        }

        if pNalHeaderExt.uiQualityId == BASE_QUALITY_ID {
            let iRet =
                ParseRefPicListReordering(pCtx, kiRbspStart, pBs, &mut pSliceHeadExt.sSliceHeader);
            if iRet != ERR_NONE {
                return iRet;
            }

            // pred_weight_table(): present for weighted P slices and for B slices
            // when weighted_bipred_idc == 1. Skipping it desynchronises the rest of
            // the slice header.
            if (pps!().bWeightedPredFlag && uiSliceType == P_SLICE as u32)
                || (pps!().uiWeightedBipredIdc == 1 && uiSliceType == B_SLICE as u32)
            {
                let iRet =
                    ParsePredWeightedTable(pCtx, kiRbspStart, pBs, &mut pSliceHeadExt.sSliceHeader);
                if iRet != ERR_NONE {
                    return iRet;
                }
            }

            if kbExtensionFlag {
                pSliceHeadExt.bBasePredWeightTableFlag =
                    !(pNalHeaderExt.bNoInterLayerPredFlag || pNalHeaderExt.uiQualityId > 0);
            }

            if pNalHeaderExt.sNalUnitHeader.uiNalRefIdc != 0 {
                let iRet = ParseDecRefPicMarking(
                    pCtx,
                    kiRbspStart,
                    pBs,
                    &mut pSliceHeadExt.sSliceHeader,
                    sps_ref,
                    bIdrFlag,
                );
                if iRet != ERR_NONE {
                    return iRet;
                }
                if kbExtensionFlag {
                    let subset_idx = pps!().iSpsId as usize;
                    if !pCtx.sSpsPpsCtx.sSubsetSpsBuffer[subset_idx]
                        .sSpsSvcExt
                        .bSliceHeaderRestrictionFlag
                    {
                        if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        pSliceHeadExt.bStoreRefBasePicFlag = uiCode != 0;
                        if (pNalHeaderExt.bUseRefBasePicFlag || pSliceHeadExt.bStoreRefBasePicFlag)
                            && !bIdrFlag
                        {
                            return GENERATE_ERROR_NO(
                                ERR_LEVEL_SLICE_HEADER,
                                ERR_INFO_UNSUPPORTED_ILP,
                            );
                        }
                    }
                }
            }
        }

        if pps!().bEntropyCodingModeFlag {
            if pSliceHeadExt.sSliceHeader.eSliceType != I_SLICE
                && pSliceHeadExt.sSliceHeader.eSliceType != SI_SLICE
            {
                if BsGetUe(win!(), pBs, &mut uiCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                if uiCode > SLICE_HEADER_CABAC_INIT_IDC_MAX {
                    return ERR_INFO_INVALID_CABAC_INIT_IDC;
                }
                pSliceHeadExt.sSliceHeader.iCabacInitIdc = uiCode as i32;
            } else {
                pSliceHeadExt.sSliceHeader.iCabacInitIdc = 0;
            }
        }

        if BsGetSe(win!(), pBs, &mut iCode) != ERR_NONE {
            return ERR_INFO_INVALID_ACCESS;
        }
        pSliceHeadExt.sSliceHeader.iSliceQpDelta = iCode;
        pSliceHeadExt.sSliceHeader.iSliceQp =
            pps!().iPicInitQp + pSliceHeadExt.sSliceHeader.iSliceQpDelta;
        if pSliceHeadExt.sSliceHeader.iSliceQp < 0 || pSliceHeadExt.sSliceHeader.iSliceQp > 51 {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_QP);
        }

        pSliceHeadExt.sSliceHeader.uiDisableDeblockingFilterIdc = 0;
        pSliceHeadExt.sSliceHeader.iSliceAlphaC0Offset = 0;
        pSliceHeadExt.sSliceHeader.iSliceBetaOffset = 0;
        if pps!().bDeblockingFilterControlPresentFlag {
            if BsGetUe(win!(), pBs, &mut uiCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            pSliceHeadExt.sSliceHeader.uiDisableDeblockingFilterIdc = uiCode;
            if pSliceHeadExt.sSliceHeader.uiDisableDeblockingFilterIdc > 6 {
                return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_DBLOCKING_IDC);
            }
            if pSliceHeadExt.sSliceHeader.uiDisableDeblockingFilterIdc != 1 {
                if BsGetSe(win!(), pBs, &mut iCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                pSliceHeadExt.sSliceHeader.iSliceAlphaC0Offset = iCode * 2;
                if pSliceHeadExt.sSliceHeader.iSliceAlphaC0Offset
                    < SLICE_HEADER_ALPHAC0_BETA_OFFSET_MIN
                    || pSliceHeadExt.sSliceHeader.iSliceAlphaC0Offset
                        > SLICE_HEADER_ALPHAC0_BETA_OFFSET_MAX
                {
                    return GENERATE_ERROR_NO(
                        ERR_LEVEL_SLICE_HEADER,
                        ERR_INFO_INVALID_SLICE_ALPHA_C0_OFFSET_DIV2,
                    );
                }
                if BsGetSe(win!(), pBs, &mut iCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                pSliceHeadExt.sSliceHeader.iSliceBetaOffset = iCode * 2;
                if pSliceHeadExt.sSliceHeader.iSliceBetaOffset
                    < SLICE_HEADER_ALPHAC0_BETA_OFFSET_MIN
                    || pSliceHeadExt.sSliceHeader.iSliceBetaOffset
                        > SLICE_HEADER_ALPHAC0_BETA_OFFSET_MAX
                {
                    return GENERATE_ERROR_NO(
                        ERR_LEVEL_SLICE_HEADER,
                        ERR_INFO_INVALID_SLICE_BETA_OFFSET_DIV2,
                    );
                }
            }
        }

        let mut bSgChangeCycleInvolved = pps!().uiNumSliceGroups > 1
            && pps!().uiSliceGroupMapType >= 3
            && pps!().uiSliceGroupMapType <= 5;
        if kbExtensionFlag && bSgChangeCycleInvolved {
            bSgChangeCycleInvolved =
                bSgChangeCycleInvolved && (pNalHeaderExt.uiQualityId == BASE_QUALITY_ID);
        }
        if bSgChangeCycleInvolved {
            if pps!().uiSliceGroupChangeRate > 0 {
                let kiNumBits = ((1 + pps!().uiPicSizeInMapUnits / pps!().uiSliceGroupChangeRate)
                    as f64)
                    .log2()
                    .ceil() as u32;
                if BsGetBits(win!(), pBs, kiNumBits, &mut uiCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                pSliceHeadExt.sSliceHeader.iSliceGroupChangeCycle = uiCode as i32;
            } else {
                pSliceHeadExt.sSliceHeader.iSliceGroupChangeCycle = 0;
            }
        }

        if !kbExtensionFlag {
            FillDefaultSliceHeaderExt(pSliceHeadExt, pNalHeaderExt);
        } else {
            // Extra syntax elements from G.7.3.3.4. These bits are part of the slice
            // header, so skipping them desynchronises the slice-data parse.
            pSliceHeadExt.subset_sps_id = Some(pps!().iSpsId);
            // The `None` arm is unreachable: the id is the PPS's own `iSpsId`, which
            // `ParsePps` bounds to `< MAX_SPS_COUNT` before the PPS is ever stored.
            let Some(pSubsetSps) = subset_sps_of(&pCtx.sSpsPpsCtx, pSliceHeadExt.subset_sps_id)
            else {
                return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_SPS_ID);
            };

            if !pNalHeaderExt.bNoInterLayerPredFlag && BASE_QUALITY_ID == pNalHeaderExt.uiQualityId
            {
                if BsGetUe(win!(), pBs, &mut uiCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                pSliceHeadExt.uiRefLayerDqId = uiCode as u8; //ref_layer_dq_id
                if pSubsetSps
                    .sSpsSvcExt
                    .bInterLayerDeblockingFilterCtrlPresentFlag
                {
                    if BsGetUe(win!(), pBs, &mut uiCode) != ERR_NONE {
                        return ERR_INFO_INVALID_ACCESS;
                    }
                    //disable_inter_layer_deblocking_filter_idc
                    pSliceHeadExt.uiDisableInterLayerDeblockingFilterIdc = uiCode;
                    if pSliceHeadExt.uiDisableInterLayerDeblockingFilterIdc > 6 {
                        return GENERATE_ERROR_NO(
                            ERR_LEVEL_SLICE_HEADER,
                            ERR_INFO_INVALID_DBLOCKING_IDC,
                        );
                    }
                    if pSliceHeadExt.uiDisableInterLayerDeblockingFilterIdc != 1 {
                        if BsGetSe(win!(), pBs, &mut iCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        //inter_layer_slice_alpha_c0_offset_div2
                        pSliceHeadExt.iInterLayerSliceAlphaC0Offset = iCode * 2;
                        if pSliceHeadExt.iInterLayerSliceAlphaC0Offset
                            < SLICE_HEADER_INTER_LAYER_ALPHAC0_BETA_OFFSET_MIN
                            || pSliceHeadExt.iInterLayerSliceAlphaC0Offset
                                > SLICE_HEADER_INTER_LAYER_ALPHAC0_BETA_OFFSET_MAX
                        {
                            return GENERATE_ERROR_NO(
                                ERR_LEVEL_SLICE_HEADER,
                                ERR_INFO_INVALID_SLICE_ALPHA_C0_OFFSET_DIV2,
                            );
                        }
                        if BsGetSe(win!(), pBs, &mut iCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        //inter_layer_slice_beta_offset_div2
                        pSliceHeadExt.iInterLayerSliceBetaOffset = iCode * 2;
                        if pSliceHeadExt.iInterLayerSliceBetaOffset
                            < SLICE_HEADER_INTER_LAYER_ALPHAC0_BETA_OFFSET_MIN
                            || pSliceHeadExt.iInterLayerSliceBetaOffset
                                > SLICE_HEADER_INTER_LAYER_ALPHAC0_BETA_OFFSET_MAX
                        {
                            return GENERATE_ERROR_NO(
                                ERR_LEVEL_SLICE_HEADER,
                                ERR_INFO_INVALID_SLICE_BETA_OFFSET_DIV2,
                            );
                        }
                    }
                }

                pSliceHeadExt.uiRefLayerChromaPhaseXPlus1Flag =
                    pSubsetSps.sSpsSvcExt.uiSeqRefLayerChromaPhaseXPlus1Flag;
                pSliceHeadExt.uiRefLayerChromaPhaseYPlus1 =
                    pSubsetSps.sSpsSvcExt.uiSeqRefLayerChromaPhaseYPlus1;

                if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                pSliceHeadExt.bConstrainedIntraResamplingFlag = uiCode != 0;

                {
                    let scaled = &pSubsetSps.sSpsSvcExt.sSeqScaledRefLayer;
                    let iLeftOffset = scaled.iLeftOffset;
                    let iTopOffset = scaled.iTopOffset * (2 - sps!().bFrameMbsOnlyFlag as i32);
                    let iRightOffset = scaled.iRightOffset;
                    let iBottomOffset =
                        scaled.iBottomOffset * (2 - sps!().bFrameMbsOnlyFlag as i32);
                    pSliceHeadExt.iScaledRefLayerPicWidthInSampleLuma =
                        (pSliceHeadExt.sSliceHeader.iMbWidth << 4) - (iLeftOffset + iRightOffset);
                    pSliceHeadExt.iScaledRefLayerPicHeightInSampleLuma =
                        (pSliceHeadExt.sSliceHeader.iMbHeight << 4)
                            - (iTopOffset + iBottomOffset)
                                / (1 + pSliceHeadExt.sSliceHeader.bFieldPicFlag as i32);
                }
            } else if pNalHeaderExt.uiQualityId > BASE_QUALITY_ID {
                // MGS not supported.
                return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_UNSUPPORTED_MGS);
            } else {
                pSliceHeadExt.uiRefLayerDqId = u8::MAX;
            }

            pSliceHeadExt.bSliceSkipFlag = false;
            pSliceHeadExt.bAdaptiveBaseModeFlag = false;
            pSliceHeadExt.bDefaultBaseModeFlag = false;
            pSliceHeadExt.bAdaptiveMotionPredFlag = false;
            pSliceHeadExt.bDefaultMotionPredFlag = false;
            pSliceHeadExt.bAdaptiveResidualPredFlag = false;
            pSliceHeadExt.bDefaultResidualPredFlag = false;
            pSliceHeadExt.bTCoeffLevelPredFlag = if pNalHeaderExt.bNoInterLayerPredFlag {
                false
            } else {
                pSubsetSps.sSpsSvcExt.bSeqTCoeffLevelPredFlag
            };

            if !pNalHeaderExt.bNoInterLayerPredFlag {
                if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                pSliceHeadExt.bSliceSkipFlag = uiCode != 0; //slice_skip_flag
                if pSliceHeadExt.bSliceSkipFlag {
                    return GENERATE_ERROR_NO(
                        ERR_LEVEL_SLICE_HEADER,
                        ERR_INFO_UNSUPPORTED_SLICESKIP,
                    );
                } else {
                    if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                        return ERR_INFO_INVALID_ACCESS;
                    }
                    pSliceHeadExt.bAdaptiveBaseModeFlag = uiCode != 0; //adaptive_base_mode_flag
                    if !pSliceHeadExt.bAdaptiveBaseModeFlag {
                        if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        pSliceHeadExt.bDefaultBaseModeFlag = uiCode != 0; //default_base_mode_flag
                    }
                    if !pSliceHeadExt.bDefaultBaseModeFlag {
                        if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        //adaptive_motion_prediction_flag
                        pSliceHeadExt.bAdaptiveMotionPredFlag = uiCode != 0;
                        if !pSliceHeadExt.bAdaptiveMotionPredFlag {
                            if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                                return ERR_INFO_INVALID_ACCESS;
                            }
                            //default_motion_prediction_flag
                            pSliceHeadExt.bDefaultMotionPredFlag = uiCode != 0;
                        }
                    }

                    if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                        return ERR_INFO_INVALID_ACCESS;
                    }
                    //adaptive_residual_prediction_flag
                    pSliceHeadExt.bAdaptiveResidualPredFlag = uiCode != 0;
                    if !pSliceHeadExt.bAdaptiveResidualPredFlag {
                        if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        //default_residual_prediction_flag
                        pSliceHeadExt.bDefaultResidualPredFlag = uiCode != 0;
                    }
                }
                if pSubsetSps.sSpsSvcExt.bAdaptiveTCoeffLevelPredFlag {
                    if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                        return ERR_INFO_INVALID_ACCESS;
                    }
                    //tcoeff_level_prediction_flag
                    pSliceHeadExt.bTCoeffLevelPredFlag = uiCode != 0;
                }
            }

            if !pSubsetSps.sSpsSvcExt.bSliceHeaderRestrictionFlag {
                if BsGetBits(win!(), pBs, 4, &mut uiCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                pSliceHeadExt.uiScanIdxStart = uiCode as u8; //scan_idx_start
                if BsGetBits(win!(), pBs, 4, &mut uiCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                pSliceHeadExt.uiScanIdxEnd = uiCode as u8; //scan_idx_end
                if pSliceHeadExt.uiScanIdxStart != 0 || pSliceHeadExt.uiScanIdxEnd != 15 {
                    return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_UNSUPPORTED_MGS);
                }
            } else {
                pSliceHeadExt.uiScanIdxStart = 0;
                pSliceHeadExt.uiScanIdxEnd = 15;
            }
        }

        ERR_NONE
    }
}

pub fn UpdateAccessUnit(pCtx: &mut SWelsDecoderContext) -> i32 {
    {
        let Some(pCurAu) = cur_au(&mut pCtx.access_unit) else {
            return ERR_INFO_INVALID_PTR;
        };
        let iIdx = pCurAu.uiEndPos as usize;
        let dq_id = if iIdx < pCurAu.count() as usize {
            pCurAu.node(iIdx).map(|n| n.sNalHeaderExt.uiLayerDqId)
        } else {
            None
        };
        pCurAu.uiActualUnitsNum = pCurAu.uiEndPos + 1;
        pCurAu.bCompletedAuFlag = true;
        if let Some(dq_id) = dq_id {
            pCtx.uiTargetDqId = dq_id;
        }

        // Mosaic avoidance: an access unit that arrives while the decoder is still
        // waiting for a key frame, and that contains no IDR, means the references this
        // AU predicts from are gone — `dsRefLost`. `bParamSetsLostFlag` stays true from
        // `WelsOpenDecoder` on every non-parse-only path; the only clear is inside
        // `DecodeFrameConstruction`'s `bParseOnly` arm.
        let waiting_for_key = pCtx.bParamSetsLostFlag || pCtx.bNewSeqBegin;
        if waiting_for_key {
            let mut uiActualIdx = 0u32;
            while uiActualIdx < pCurAu.uiActualUnitsNum {
                let Some(nal) = pCurAu.node(uiActualIdx as usize) else {
                    break;
                };
                let hdr = &nal.sNalHeaderExt;
                if hdr.sNalUnitHeader.eNalUnitType == NAL_UNIT_CODED_SLICE_IDR || hdr.bIdrFlag {
                    break;
                }
                uiActualIdx += 1;
            }
            if uiActualIdx == pCurAu.uiActualUnitsNum {
                // No IDR in this access unit.
                {
                    let stat = &mut pCtx.pDecoderStatistics;
                    stat.uiIDRLostNum += 1;
                }
                if !pCtx.bParamSetsLostFlag {
                    WelsLog(
                        pCtx.sLogCtx,
                        WELS_LOG_WARNING,
                        "UpdateAccessUnit():::::Key frame lost.....CAN NOT find IDR from current AU.",
                    );
                }
                pCtx.iErrorCode |= dsRefLost;
                if pCtx.pParam.eEcActiveIdc == ERROR_CON_DISABLE {
                    pCtx.iErrorCode |= dsNoParamSets;
                    return dsNoParamSets;
                }
            }
        }

        ERR_NONE
    }
}

pub fn InitialDqLayersContext(
    pCtx: &mut SWelsDecoderContext,
    kiMaxWidth: i32,
    kiMaxHeight: i32,
) -> i32 {
    {
        if kiMaxWidth <= 0 || kiMaxHeight <= 0 {
            return ERR_INFO_INVALID_PARAM;
        }

        if pCtx.bInitialDqLayersMem
            && kiMaxWidth <= pCtx.iPicWidthReq
            && kiMaxHeight <= pCtx.iPicHeightReq
        {
            return ERR_NONE;
        }

        UninitialDqLayersContext(pCtx);

        // The allocation's dimensions, from the negotiated maximum. The layer's
        // `iMbWidth`/`iMbHeight` are the current slice's and can be smaller.
        let dims = MbDims::new(
            ((kiMaxWidth + 15) >> 4) as usize,
            ((kiMaxHeight + 15) >> 4) as usize,
        );

        pCtx.pDqLayersList = Some(Box::new(DqLayerState::for_grid_row_tcoeff(dims)));

        pCtx.bInitialDqLayersMem = true;
        pCtx.iPicWidthReq = kiMaxWidth;
        pCtx.iPicHeightReq = kiMaxHeight;
        ERR_NONE
    }
}

pub fn UninitialDqLayersContext(pCtx: &mut SWelsDecoderContext) {
    pCtx.pDqLayersList = None;
    pCtx.iPicWidthReq = 0;
    pCtx.iPicHeightReq = 0;
    pCtx.bInitialDqLayersMem = false;
}

/// Swaps two access-unit nodes, carrying [`SWelsDecoderContext::slice_hdr_nal`]
/// with them: it holds a node *index*, which the swap moves even though the boxed
/// nodes stay put.
#[inline]
fn swap_au_nodes(pAu: &mut SAccessUnit, slice_hdr_nal: &mut Option<usize>, a: usize, b: usize) {
    pAu.nal_units.swap(a, b);
    match *slice_hdr_nal {
        Some(i) if i == a => *slice_hdr_nal = Some(b),
        Some(i) if i == b => *slice_hdr_nal = Some(a),
        _ => {}
    }
}

pub fn ResetCurrentAccessUnit(pCtx: &mut SWelsDecoderContext) {
    pCtx.bAuReadyFlag = false;
    let SWelsDecoderContext {
        access_unit,
        slice_hdr_nal,
        ..
    } = pCtx;
    let Some(pCurAu) = cur_au(access_unit) else {
        return;
    };
    pCurAu.uiStartPos = 0;
    pCurAu.uiEndPos = 0;
    pCurAu.bCompletedAuFlag = false;
    if pCurAu.uiActualUnitsNum > 0 {
        let kuiActualNum = pCurAu.uiActualUnitsNum;
        let kuiAvailNum = pCurAu.uiAvailUnitsNum;
        // Guard: counter mismatch after timeout-early-return can cause unsigned underflow.
        if kuiActualNum > kuiAvailNum {
            pCurAu.uiActualUnitsNum = 0;
            pCurAu.uiAvailUnitsNum = 0;
            return;
        }
        let kuiLeftNum = kuiAvailNum - kuiActualNum;
        // Guard: swap must stay within allocated list capacity.
        let kuiSwapLimit = if (kuiAvailNum as usize) <= pCurAu.nal_units.len() {
            kuiLeftNum
        } else {
            0
        };
        let cap = pCurAu.nal_units.len();
        for iIdx in 0..kuiSwapLimit as usize {
            if kuiActualNum as usize + iIdx < cap {
                swap_au_nodes(pCurAu, slice_hdr_nal, kuiActualNum as usize + iIdx, iIdx);
            }
        }
        pCurAu.uiActualUnitsNum = kuiSwapLimit;
        pCurAu.uiAvailUnitsNum = kuiSwapLimit;
    }
}

/// Takes the slice-header node index alongside the access unit, because the
/// rotation moves it (see `swap_au_nodes`).
pub fn ForceResetCurrentAccessUnit(pAu: &mut SAccessUnit, slice_hdr_nal: &mut Option<usize>) {
    let mut uiSucAuIdx = pAu.uiEndPos + 1;
    let mut uiCurAuIdx = 0;
    while uiSucAuIdx < pAu.uiAvailUnitsNum {
        swap_au_nodes(pAu, slice_hdr_nal, uiSucAuIdx as usize, uiCurAuIdx as usize);
        uiSucAuIdx += 1;
        uiCurAuIdx += 1;
    }
    if pAu.uiAvailUnitsNum > pAu.uiEndPos {
        pAu.uiAvailUnitsNum -= pAu.uiEndPos + 1;
    } else {
        pAu.uiAvailUnitsNum = 0;
    }
    pAu.uiActualUnitsNum = 0;
    pAu.uiStartPos = 0;
    pAu.uiEndPos = 0;
    pAu.bCompletedAuFlag = false;
}

pub fn CheckAvailNalUnitsListContinuity(
    pCtx: &mut SWelsDecoderContext,
    iStartIdx: i32,
    iEndIdx: i32,
) {
    {
        let Some(pCurAu) = cur_au(&mut pCtx.access_unit) else {
            return;
        };
        let Some(start_nal) = pCurAu.node(iStartIdx as usize) else {
            return;
        };
        let mut uiLastNuDependencyId = start_nal.sNalHeaderExt.uiDependencyId;
        let mut uiLastNuLayerDqId = start_nal.sNalHeaderExt.uiLayerDqId;
        let mut iCurNalUnitIdx = iStartIdx + 1;

        while iCurNalUnitIdx <= iEndIdx {
            let Some(pNal) = pCurAu.node(iCurNalUnitIdx as usize) else {
                return;
            };
            let uiCurNuDependencyId = pNal.sNalHeaderExt.uiDependencyId;
            let uiCurNuQualityId = pNal.sNalHeaderExt.uiQualityId;
            let uiCurNuLayerDqId = pNal.sNalHeaderExt.uiLayerDqId;
            let uiCurNuRefLayerDqId = pNal.sNalData.sVclNal.sSliceHeaderExt.uiRefLayerDqId;

            if uiCurNuDependencyId == uiLastNuDependencyId {
                uiLastNuLayerDqId = uiCurNuLayerDqId;
                iCurNalUnitIdx += 1;
            } else {
                if uiCurNuQualityId == 0 {
                    uiLastNuDependencyId = uiCurNuDependencyId;
                    if uiCurNuRefLayerDqId == uiLastNuLayerDqId {
                        uiLastNuLayerDqId = uiCurNuLayerDqId;
                        iCurNalUnitIdx += 1;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        iCurNalUnitIdx -= 1;
        pCurAu.uiEndPos = iCurNalUnitIdx as u32;
        let Some(cur_nal) = pCurAu.node(iCurNalUnitIdx as usize) else {
            return;
        };
        let dq_id = cur_nal.sNalHeaderExt.uiLayerDqId;
        pCtx.uiTargetDqId = dq_id;
    }
}
pub fn RefineIdxNoInterLayerPred(pCurAu: &SAccessUnit, pIdxNoInterLayerPred: &mut i32) {
    {
        let idx = *pIdxNoInterLayerPred as usize;
        let Some(pNal) = pCurAu.node(idx) else {
            return;
        };
        let iLastNalDependId = pNal.sNalHeaderExt.uiDependencyId;
        let iLastNalQualityId = pNal.sNalHeaderExt.uiQualityId;
        let uiLastNalTId = pNal.sNalHeaderExt.uiTemporalId;
        let iLastNalSh = &pNal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader;
        let iLastNalFrameNum = iLastNalSh.iFrameNum;
        let iLastNalPocSyntax = (
            iLastNalSh.iPicOrderCntLsb,
            iLastNalSh.iDeltaPicOrderCntBottom,
            iLastNalSh.iDeltaPicOrderCnt,
        );
        let iLastNalFirstMb = iLastNalSh.iFirstMbInSlice;

        let mut bMultiSliceFind = false;
        let mut iFinalIdxNoInterLayerPred = 0;
        let mut iCurIdx = (*pIdxNoInterLayerPred) - 1;

        while iCurIdx >= 0 {
            let pCurNal = pCurAu.node(iCurIdx as usize);
            if let Some(pCurNal) = pCurNal.filter(|n| n.sNalHeaderExt.bNoInterLayerPredFlag) {
                let iCurNalDependId = pCurNal.sNalHeaderExt.uiDependencyId;
                let iCurNalQualityId = pCurNal.sNalHeaderExt.uiQualityId;
                let iCurNalTId = pCurNal.sNalHeaderExt.uiTemporalId;
                let iCurNalSh = &pCurNal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader;
                let iCurNalFrameNum = iCurNalSh.iFrameNum;
                let iCurNalPocSyntax = (
                    iCurNalSh.iPicOrderCntLsb,
                    iCurNalSh.iDeltaPicOrderCntBottom,
                    iCurNalSh.iDeltaPicOrderCnt,
                );
                let iCurNalFirstMb = iCurNalSh.iFirstMbInSlice;

                if iCurNalDependId == iLastNalDependId
                    && iCurNalQualityId == iLastNalQualityId
                    && iCurNalTId == uiLastNalTId
                    && iCurNalFrameNum == iLastNalFrameNum
                    && iCurNalPocSyntax == iLastNalPocSyntax
                    && iCurNalFirstMb != iLastNalFirstMb
                {
                    bMultiSliceFind = true;
                    iFinalIdxNoInterLayerPred = iCurIdx;
                    iCurIdx -= 1;
                    continue;
                } else {
                    break;
                }
            }
            iCurIdx -= 1;
        }

        if bMultiSliceFind && *pIdxNoInterLayerPred != iFinalIdxNoInterLayerPred {
            *pIdxNoInterLayerPred = iFinalIdxNoInterLayerPred;
        }
    }
}

pub fn CheckPocOfCurValidNalUnits(pCurAu: &SAccessUnit, pIdxNoInterLayerPred: i32) -> bool {
    {
        let iEndIdx = pCurAu.uiEndPos as i32;
        let Some(iCurAuPoc) = pCurAu.node(pIdxNoInterLayerPred as usize).map(|n| {
            let sh = &n.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader;
            (
                sh.iPicOrderCntLsb,
                sh.iDeltaPicOrderCntBottom,
                sh.iDeltaPicOrderCnt,
            )
        }) else {
            return true;
        };

        for i in (pIdxNoInterLayerPred + 1)..iEndIdx {
            let Some(iTmpPoc) = pCurAu.node(i as usize).map(|n| {
                let sh = &n.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader;
                (
                    sh.iPicOrderCntLsb,
                    sh.iDeltaPicOrderCntBottom,
                    sh.iDeltaPicOrderCnt,
                )
            }) else {
                continue;
            };
            if iTmpPoc != iCurAuPoc {
                return false;
            }
        }
        true
    }
}

pub fn CheckIntegrityNalUnitsList(pCtx: &mut SWelsDecoderContext) -> bool {
    {
        let Some(pCurAu) = cur_au(&mut pCtx.access_unit) else {
            return false;
        };
        let kiEndPos = pCurAu.uiEndPos as i32;

        if !pCurAu.bCompletedAuFlag {
            return false;
        }

        // TODO: upstream `decoder_core.cpp` also has an `else` branch for non-IDR
        // multi-layer SVC P-frames that updates `au.uiStartPos` using
        // `iCurSeqIntervalTargetDependId`; currently only the `bNewSeqBegin` (IDR)
        // branch is implemented.
        if pCtx.bNewSeqBegin {
            pCurAu.uiStartPos = 0;
            let mut iIdxNoInterLayerPred = kiEndPos;
            while iIdxNoInterLayerPred >= 0 {
                let Some(nal) = pCurAu.node(iIdxNoInterLayerPred as usize) else {
                    return false;
                };
                if nal.sNalHeaderExt.bNoInterLayerPredFlag {
                    break;
                }
                iIdxNoInterLayerPred -= 1;
            }
            if iIdxNoInterLayerPred < 0 {
                return false;
            }
            RefineIdxNoInterLayerPred(pCurAu, &mut iIdxNoInterLayerPred);
            pCurAu.uiStartPos = iIdxNoInterLayerPred as u32;

            // `CheckAvailNalUnitsListContinuity` writes `uiEndPos` through its own
            // borrow of the access unit, so everything below re-derives it.
            CheckAvailNalUnitsListContinuity(pCtx, iIdxNoInterLayerPred, kiEndPos);

            let Some(pCurAu) = cur_au(&mut pCtx.access_unit) else {
                return false;
            };
            if !CheckPocOfCurValidNalUnits(pCurAu, iIdxNoInterLayerPred) {
                return false;
            }
            let endIdx = pCurAu.uiEndPos as usize;
            let Some(pEndNal) = pCurAu.node(endIdx) else {
                return false;
            };
            pCtx.iCurSeqIntervalTargetDependId = pEndNal.sNalHeaderExt.uiDependencyId as i32;
            pCtx.iCurSeqIntervalMaxPicWidth = pEndNal
                .sNalData
                .sVclNal
                .sSliceHeaderExt
                .sSliceHeader
                .iMbWidth
                << 4;
            pCtx.iCurSeqIntervalMaxPicHeight = pEndNal
                .sNalData
                .sVclNal
                .sSliceHeaderExt
                .sSliceHeader
                .iMbHeight
                << 4;
        }
        true
    }
}

pub fn CheckOnlyOneLayerInAu(pCtx: &mut SWelsDecoderContext) {
    {
        let Some(pCurAu) = cur_au(&mut pCtx.access_unit) else {
            return;
        };
        let iEndIdx = pCurAu.uiEndPos as usize;
        let mut iCurIdx = pCurAu.uiStartPos as usize;
        let Some(first_nal) = pCurAu.node(iCurIdx) else {
            return;
        };
        let uiDId = first_nal.sNalHeaderExt.uiDependencyId;
        let uiQId = first_nal.sNalHeaderExt.uiQualityId;
        let uiTId = first_nal.sNalHeaderExt.uiTemporalId;

        pCtx.bOnlyOneLayerInCurAuFlag = true;
        if iEndIdx == iCurIdx {
            return;
        }
        iCurIdx += 1;
        while iCurIdx <= iEndIdx {
            let Some(cur_nal) = pCurAu.node(iCurIdx) else {
                return;
            };
            let uiCurDId = cur_nal.sNalHeaderExt.uiDependencyId;
            let uiCurQId = cur_nal.sNalHeaderExt.uiQualityId;
            let uiCurTId = cur_nal.sNalHeaderExt.uiTemporalId;
            if uiDId != uiCurDId || uiQId != uiCurQId || uiTId != uiCurTId {
                pCtx.bOnlyOneLayerInCurAuFlag = false;
                return;
            }
            iCurIdx += 1;
        }
    }
}

pub fn WelsDecodeAccessUnitStart(pCtx: &mut SWelsDecoderContext) -> i32 {
    {
        let iRet = { UpdateAccessUnit(pCtx) };
        if iRet != ERR_NONE {
            return iRet;
        }
        if let Some(au) = cur_au(&mut pCtx.access_unit) {
            au.uiStartPos = 0;
        }
        if !pCtx.sSpsPpsCtx.bAvcBasedFlag && !{ CheckIntegrityNalUnitsList(pCtx) } {
            pCtx.iErrorCode |= dsBitstreamError;
            {
                return dsBitstreamError;
            }
        }
        if !pCtx.sSpsPpsCtx.bAvcBasedFlag {
            CheckOnlyOneLayerInAu(pCtx);
        }
        ERR_NONE
    }
}

pub fn WelsDecodeAccessUnitEnd(pCtx: &mut SWelsDecoderContext) {
    {
        let Some(pCurAu) = cur_au(&mut pCtx.access_unit) else {
            return;
        };
        let endIdx = pCurAu.uiEndPos as usize;
        if let Some(pCurNal) = pCurAu.node(endIdx) {
            let last = (
                pCurNal.sNalHeaderExt,
                pCurNal
                    .sNalData
                    .sVclNal
                    .sSliceHeaderExt
                    .sSliceHeader
                    .clone(),
            );
            {
                let info = &mut pCtx.pLastDecPicInfo;
                info.sLastNalHdrExt = last.0;
                info.sLastSliceHeader = last.1;
            }
        }
        ResetCurrentAccessUnit(pCtx);
    }
}

pub fn CheckNewSeqBeginAndUpdateActiveLayerSps(pCtx: &mut SWelsDecoderContext) -> bool {
    {
        let mut bNewSeq = false;
        let mut pTmpLayerSps: [Option<SpsRef>; MAX_LAYER_NUM] = [None; MAX_LAYER_NUM];

        let Some(pCurAu) = cur_au(&mut pCtx.access_unit) else {
            return false;
        };
        let start = pCurAu.uiStartPos as usize;
        let end = pCurAu.uiEndPos as usize;
        for i in start..=end {
            if let Some(pNal) = pCurAu.node(i) {
                let uiDid = pNal.sNalHeaderExt.uiDependencyId as usize;
                if uiDid < MAX_LAYER_NUM {
                    pTmpLayerSps[uiDid] = sps_ref_of(
                        &pCtx.sSpsPpsCtx,
                        pNal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader.sps_ref,
                    );
                }
                if pNal.sNalHeaderExt.sNalUnitHeader.eNalUnitType == NAL_UNIT_CODED_SLICE_IDR
                    || pNal.sNalHeaderExt.bIdrFlag
                {
                    bNewSeq = true;
                }
            }
        }

        let mut iMaxActiveLayer = 0;
        let mut iMaxCurrentLayer = 0;
        for i in (0..MAX_LAYER_NUM).rev() {
            if pCtx.sSpsPpsCtx.pActiveLayerSps[i].is_some() {
                iMaxActiveLayer = i;
                break;
            }
        }
        for i in (0..MAX_LAYER_NUM).rev() {
            if pTmpLayerSps[i].is_some() {
                iMaxCurrentLayer = i;
                break;
            }
        }
        if iMaxCurrentLayer != iMaxActiveLayer
            || pTmpLayerSps[iMaxCurrentLayer] != pCtx.sSpsPpsCtx.pActiveLayerSps[iMaxActiveLayer]
        {
            bNewSeq = true;
        }
        for i in 0..MAX_LAYER_NUM {
            if pCtx.sSpsPpsCtx.pActiveLayerSps[i].is_some()
                && pTmpLayerSps[i].is_some()
                && pCtx.sSpsPpsCtx.pActiveLayerSps[i] != pTmpLayerSps[i]
            {
                bNewSeq = true;
            }
            if let Some(sps) = sps_of(&pCtx.sSpsPpsCtx, pTmpLayerSps[i]) {
                let w = (sps.iMbWidth << 4) as i32;
                let h = (sps.iMbHeight << 4) as i32;
                if w > pCtx.iImgWidthInPixel
                    || h > pCtx.iImgHeightInPixel
                    || w > pCtx.iPicWidthReq
                    || h > pCtx.iPicHeightReq
                {
                    bNewSeq = true;
                }
            }
        }
        if !bNewSeq {
            for i in 0..MAX_LAYER_NUM {
                if pCtx.sSpsPpsCtx.pActiveLayerSps[i].is_none() && pTmpLayerSps[i].is_some() {
                    pCtx.sSpsPpsCtx.pActiveLayerSps[i] = pTmpLayerSps[i];
                }
            }
        } else {
            pCtx.sSpsPpsCtx
                .pActiveLayerSps
                .copy_from_slice(&pTmpLayerSps);
        }
        bNewSeq
    }
}

pub fn WriteBackActiveParameters(pCtx: &mut SWelsDecoderContext) {
    let mut updated = false;
    if (pCtx.sSpsPpsCtx.iOverwriteFlags & OVERWRITE_PPS) != 0 {
        let ppsId = pCtx.sSpsPpsCtx.sPpsBuffer[MAX_PPS_COUNT].iPpsId as usize;
        if ppsId < MAX_PPS_COUNT {
            pCtx.sSpsPpsCtx.sPpsBuffer[ppsId] = pCtx.sSpsPpsCtx.sPpsBuffer[MAX_PPS_COUNT];
            updated = true;
        }
    }
    if (pCtx.sSpsPpsCtx.iOverwriteFlags & OVERWRITE_SPS) != 0 {
        let spsId = pCtx.sSpsPpsCtx.sSpsBuffer[MAX_SPS_COUNT].iSpsId as usize;
        if spsId < MAX_SPS_COUNT {
            pCtx.sSpsPpsCtx.sSpsBuffer[spsId] = pCtx.sSpsPpsCtx.sSpsBuffer[MAX_SPS_COUNT];
            pCtx.bNewSeqBegin = true;
            updated = true;
        }
    }
    if (pCtx.sSpsPpsCtx.iOverwriteFlags & OVERWRITE_SUBSETSPS) != 0 {
        let spsId = pCtx.sSpsPpsCtx.sSubsetSpsBuffer[MAX_SPS_COUNT].sSps.iSpsId as usize;
        if spsId < MAX_SPS_COUNT {
            pCtx.sSpsPpsCtx.sSubsetSpsBuffer[spsId] =
                pCtx.sSpsPpsCtx.sSubsetSpsBuffer[MAX_SPS_COUNT];
            pCtx.bNewSeqBegin = true;
            updated = true;
        }
    }
    if updated {
        pCtx.sSpsPpsCtx.bump_generation();
    }
    pCtx.sSpsPpsCtx.iOverwriteFlags = OVERWRITE_NONE;
}

pub fn DecodeFinishUpdate(pCtx: &mut SWelsDecoderContext) {
    pCtx.bNewSeqBegin = false;
    WriteBackActiveParameters(pCtx);
    pCtx.bNewSeqBegin = pCtx.bNewSeqBegin || pCtx.bNextNewSeqBegin;
    pCtx.bNextNewSeqBegin = false;
    if pCtx.bNewSeqBegin {
        ResetActiveSPSForEachLayer(pCtx);
    }
}

pub fn WelsDecodeInitAccessUnitStart(
    pCtx: &mut SWelsDecoderContext,
    pDstInfo: &mut SBufferInfo,
) -> i32 {
    pCtx.bAuReadyFlag = false;
    {
        let info = &mut pCtx.pLastDecPicInfo;
        info.bLastHasMmco5 = false;
    }
    let bTmpNewSeqBegin = CheckNewSeqBeginAndUpdateActiveLayerSps(pCtx);
    if bTmpNewSeqBegin {
        pCtx.pStreamSeqNum += 1;
    }
    pCtx.bNewSeqBegin = pCtx.bNewSeqBegin || bTmpNewSeqBegin;
    pCtx.iSeqNum = pCtx.pStreamSeqNum;
    let iErr = WelsDecodeAccessUnitStart(pCtx);
    GetVclNalTemporalId(pCtx);

    if iErr != ERR_NONE {
        let SWelsDecoderContext {
            access_unit,
            slice_hdr_nal,
            ..
        } = &mut *pCtx;
        if let Some(au) = cur_au(access_unit) {
            ForceResetCurrentAccessUnit(au, slice_hdr_nal);
        }
        if !pCtx.pParam.bParseOnly {
            pDstInfo.iBufferStatus = 0;
        }
        pCtx.bNewSeqBegin = pCtx.bNewSeqBegin || pCtx.bNextNewSeqBegin;
        pCtx.bNextNewSeqBegin = false;
        if pCtx.bNewSeqBegin {
            ResetActiveSPSForEachLayer(pCtx);
        }
        return iErr;
    }

    // Derived here, not at the head: `WelsDecodeAccessUnitStart` moves `uiStartPos`.
    let pNal = match cur_au(&mut pCtx.access_unit) {
        Some(au) => au.node(au.uiStartPos as usize).map(|nal| {
            (
                nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader.sps_ref,
                nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader.pps_id,
            )
        }),
        _ => None,
    };
    if let Some((sps_ref, pps_id)) = pNal {
        pCtx.active_sps = sps_ref;
        pCtx.active_pps = pps_id;
    }
    iErr
}

pub fn AllocPicBuffOnNewSeqBegin(pCtx: &mut SWelsDecoderContext) -> i32 {
    {
        // The fallback scan yields the *id* of the first initialized entry.
        let active = if pCtx.active_sps.is_some() {
            pCtx.active_sps
        } else {
            pCtx.sSpsPpsCtx
                .pActiveLayerSps
                .iter()
                .rev()
                .flatten()
                .copied()
                .next()
                .or_else(|| {
                    pCtx.sSpsPpsCtx
                        .sSpsBuffer
                        .iter()
                        .position(|sps| sps.uiTotalMbCount > 0)
                        .map(|i| SpsRef {
                            id: i as i32,
                            subset: false,
                        })
                })
                .or_else(|| {
                    pCtx.sSpsPpsCtx
                        .sSubsetSpsBuffer
                        .iter()
                        .position(|sub| sub.sSps.uiTotalMbCount > 0)
                        .map(|i| SpsRef {
                            id: i as i32,
                            subset: true,
                        })
                })
        };

        let Some((mut iMbWidth, mut iMbHeight)) =
            sps_of(&pCtx.sSpsPpsCtx, active).map(|sps| (sps.iMbWidth, sps.iMbHeight))
        else {
            return ERR_INFO_INVALID_PTR;
        };
        for layer_sps in pCtx.sSpsPpsCtx.pActiveLayerSps.iter().flatten().copied() {
            if let Some(sps) = sps_of(&pCtx.sSpsPpsCtx, Some(layer_sps)) {
                iMbWidth = iMbWidth.max(sps.iMbWidth);
                iMbHeight = iMbHeight.max(sps.iMbHeight);
            }
        }
        if let Some(au) = pCtx.access_unit.as_deref() {
            let start = au.uiStartPos as usize;
            let end = au.uiEndPos as usize;
            for i in start..=end {
                if let Some(nal) = au.node(i) {
                    let sps_ref = nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader.sps_ref;
                    if let Some(sps) = sps_of(&pCtx.sSpsPpsCtx, sps_ref) {
                        iMbWidth = iMbWidth.max(sps.iMbWidth);
                        iMbHeight = iMbHeight.max(sps.iMbHeight);
                    }
                }
            }
        }
        pCtx.active_sps = active;

        if GetThreadCount(pCtx) <= 1 {
            WelsResetRefPic(pCtx);
        }

        SyncPictureResolutionExt(pCtx, iMbWidth, iMbHeight)
    }
}

pub fn InitConstructAccessUnit(pCtx: &mut SWelsDecoderContext, pDstInfo: &mut SBufferInfo) -> i32 {
    let mut iErr = { WelsDecodeInitAccessUnitStart(pCtx, pDstInfo) };
    if iErr != ERR_NONE {
        return iErr;
    }
    if pCtx.bNewSeqBegin {
        iErr = AllocPicBuffOnNewSeqBegin(pCtx);
        if iErr != ERR_NONE {
            return iErr;
        }
    }
    iErr
}

pub fn ConstructAccessUnit(
    pCtx: &mut SWelsDecoderContext,
    ppDst: &mut [*mut u8; 3],
    pDstInfo: &mut SBufferInfo,
) -> i32 {
    if GetThreadCount(pCtx) <= 1 {
        let iErr = InitConstructAccessUnit(pCtx, pDstInfo);
        if iErr != ERR_NONE {
            return iErr;
        }
    }
    let iErr = { DecodeCurrentAccessUnit(pCtx, ppDst, pDstInfo) };
    WelsDecodeAccessUnitEnd(pCtx);
    iErr
}

/// Returns false if writing `[write_start, write_start + write_len)` overlaps any
/// queued NAL's bit-reader range (`start .. start + cursor.len() + READER_SLOP`).
pub fn raw_data_write_range_is_clean(
    pCtx: &SWelsDecoderContext,
    write_start: usize,
    write_len: usize,
) -> bool {
    let Some(au) = pCtx.access_unit.as_deref() else {
        return true;
    };
    let avail = au.uiAvailUnitsNum as usize;
    if avail == 0 {
        return true;
    }
    let write_end = write_start.saturating_add(write_len);
    for nal in &au.nal_units[..avail.min(au.nal_units.len())] {
        let reader = &nal.sNalData.sVclNal.sSliceBitsRead;
        let is_active = !reader.cursor.is_empty() || reader.cursor.bits() > 0 || reader.start > 0;
        let read_end = reader
            .start
            .saturating_add(reader.cursor.len())
            .saturating_add(READER_SLOP);
        if is_active && reader.start < write_end && write_start < read_end {
            return false;
        }
    }
    true
}

/// Returns false if wrapping `sRawData` to head would overwrite bytes still referenced
/// by a queued NAL's slice bit-reader, indicating the wrap is unsafe.
/// Matches `RawDataWrapIsClean` in `decoder.cpp`.
pub fn raw_data_wrap_is_clean(pCtx: &SWelsDecoderContext, new_bytes: usize) -> bool {
    raw_data_write_range_is_clean(pCtx, 0, new_bytes)
}

/// Core decoding loop: demultiplexes Annex B NAL units and decodes them into an
/// access unit. `WelsDecodeBs` in `decoder.cpp`.
pub fn WelsDecodeBs(
    pCtx: &mut SWelsDecoderContext,
    kpBsBuf: &[u8],
    kiBsLen: i32,
    ppDst: &mut [*mut u8; 3],
    pDstInfo: &mut SBufferInfo,
    _pDstBsInfo: *mut c_void,
) -> i32 {
    pDstInfo.iBufferStatus = 0;

    if !kpBsBuf.is_empty() && kiBsLen > 0 {
        pCtx.bEndOfStreamFlag = false;
        let input_slice = &kpBsBuf[..kiBsLen as usize];
        let units = crate::split_annexb_units(input_slice);

        // A buffer with no start code is an error, not an empty loop.
        if units.is_empty() {
            pCtx.iErrorCode |= dsBitstreamError;
            return dsBitstreamError;
        }

        // The raw-data buffer can be rewound once no pending NAL units
        // reference it (slices stay queued until their access unit completes).
        if !au_has_nals(pCtx) {
            pCtx.sRawData.rewind();
        }

        let total_need = (kiBsLen as usize) + RESERVED_NAL_BYTES;
        if pCtx.sRawData.remaining() < total_need {
            if !raw_data_wrap_is_clean(pCtx, total_need) {
                pCtx.iErrorCode |= dsOutOfMemory;
                return pCtx.iErrorCode;
            }
            pCtx.sRawData.rewind();
        }

        let mut remaining_src = input_slice.len();
        for unit in units {
            let mut payload_slice = unit;
            if payload_slice.starts_with(&[0, 0, 0, 1]) {
                payload_slice = &payload_slice[4..];
            } else if payload_slice.starts_with(&[0, 0, 1]) {
                payload_slice = &payload_slice[3..];
            }
            // Parse-only expects the escaped NAL with a 3-byte start code (`sSavedData`).
            let src_nal: &[u8] = if unit.starts_with(&[0, 0, 0, 1]) {
                &unit[1..]
            } else {
                unit
            };

            // Copy the NAL into `sRawData`, stripping emulation-prevention bytes
            // (`00 00 03` -> `00 00`) and reserving 4 trailing zero guard bytes.
            let need_bytes = payload_slice.len() + RESERVED_NAL_BYTES;
            let wrap_check_bytes = need_bytes.max(remaining_src + RESERVED_NAL_BYTES);
            if pCtx.sRawData.remaining() < need_bytes {
                if !raw_data_wrap_is_clean(pCtx, wrap_check_bytes) {
                    pCtx.iErrorCode |= dsOutOfMemory;
                    return pCtx.iErrorCode;
                }
                pCtx.sRawData.rewind();
                if pCtx.sRawData.len() < need_bytes {
                    if pCtx.sRawData.grow(payload_slice.len()).is_err() {
                        pCtx.iErrorCode |= dsOutOfMemory;
                        return pCtx.iErrorCode;
                    }
                    if pCtx.pParam.bParseOnly
                        && pCtx.sSavedData.grow_to(pCtx.sRawData.len()).is_err()
                    {
                        pCtx.iErrorCode |= dsOutOfMemory;
                        return pCtx.iErrorCode;
                    }
                    pCtx.sRawData.rewind();
                }
            } else if !raw_data_write_range_is_clean(pCtx, pCtx.sRawData.cur(), need_bytes) {
                pCtx.iErrorCode |= dsOutOfMemory;
                return pCtx.iErrorCode;
            }
            remaining_src = remaining_src.saturating_sub(unit.len());
            let (payload_start, payload_len) = pCtx.sRawData.append_ebsp_stripped(payload_slice);
            pCtx.sRawData.zero_reserved();

            let mut consumed_bytes = 0i32;
            let mut nal_header = SNalUnitHeader::default();
            let p_payload = crate::decoder::nalu::ParseNalHeader(
                pCtx,
                &mut nal_header,
                payload_start,
                payload_len as i32,
                src_nal,
                &mut consumed_bytes,
            );

            if let Some(nal_start) = p_payload {
                let nal_type = nal_header.eNalUnitType;
                if IS_PARAM_SETS_NALS(nal_type) {
                    ParseNonVclNal(
                        pCtx,
                        nal_start,
                        (payload_len as i32) - consumed_bytes,
                        src_nal,
                    );
                }
                CheckAndFinishLastPic(pCtx, ppDst, pDstInfo);
                // Decode a completed access unit as soon as the parser marks the
                // boundary; `ConstructAccessUnit` runs frame construction internally.
                if pCtx.bAuReadyFlag && au_has_nals(pCtx) {
                    ConstructAccessUnit(pCtx, ppDst, pDstInfo);
                }
            }
            DecodeFinishUpdate(pCtx);
        }
    } else if pCtx.bEndOfStreamFlag {
        // End of stream: flush the pending (final) access unit. Not `mark_au_ready`
        // — the flush ends the access unit without setting `bAuReadyFlag`, since it is
        // decoded here rather than on the parser's say-so.
        let bHasPending = match cur_au(&mut pCtx.access_unit) {
            Some(au) if au.uiAvailUnitsNum > 0 => {
                au.uiEndPos = au.uiAvailUnitsNum - 1;
                true
            }
            _ => false,
        };
        if bHasPending {
            ConstructAccessUnit(pCtx, ppDst, pDstInfo);
        }
        DecodeFinishUpdate(pCtx);
    }
    pCtx.iErrorCode
}

#[cold]
#[inline(never)]
fn materialize_unwritten_128(
    pDec: &mut crate::decoder::picture::SPicture,
    dq: Option<&DqLayerState>,
    iTotalNumMbRec: i32,
) {
    if iTotalNumMbRec <= 0 {
        pDec.fill_planes_128();
    } else if let Some(dq) = dq {
        pDec.fill_unwritten_128(
            dq.grid.mb_correctly_decoded_flag.as_slice(),
            dq.iMbWidth.max(0) as usize,
            dq.iMbHeight.max(0) as usize,
        );
    } else {
        pDec.fill_planes_128();
    }
}

/// Marks `pRefPicture` dirty lists and materializes neutral gray (`128`) on a freshly
/// zero-allocated destination if a malformed slice references `pDec` itself.
#[inline(always)]
fn prepare_pic_for_slice_recon(
    pCtx: &mut SWelsDecoderContext,
    dq: Option<&DqLayerState>,
    eSliceType: crate::decoder::slice::EWelsSliceType,
) {
    let dec_id = pCtx.pDec;
    let rec = pCtx.iTotalNumMbRec;
    let needs_self_ref_check = if let Some(pDec) = dec_pic(&mut pCtx.pPicBuff, dec_id) {
        if eSliceType != I_SLICE {
            pDec.ref_pic_dirty[LIST_0] = true;
            if eSliceType == B_SLICE {
                pDec.ref_pic_dirty[LIST_1] = true;
            }
            pDec.planes_zero_init || pDec.borders_zero_init
        } else {
            false
        }
    } else {
        false
    };
    if needs_self_ref_check
        && (LIST_0..LIST_A).any(|l| {
            let cnt = (pCtx.sRefPic.uiRefCount[l] as usize).min(MAX_DPB_COUNT);
            pCtx.sRefPic.pRefList[l][..cnt].contains(&dec_id)
        })
        && let Some(pDec) = dec_pic(&mut pCtx.pPicBuff, dec_id)
    {
        materialize_unwritten_128(pDec, dq, rec);
    }
}

/// Populates `pDqLayer.sLayerInfo` and slice metadata straight from `pNalUnit`, copying
/// `sSliceHeaderExt` into `pDqLayer` once instead of through a temporary `SLayerInfo`.
fn init_dq_layer_info_from_nal(
    pCtx: &SWelsDecoderContext,
    pDqLayer: Option<&mut DqLayerState>,
    pNalUnit: Option<&SNalUnit>,
) {
    let Some(pDqLayer) = pDqLayer else {
        return;
    };
    let Some(pNalUnit) = pNalUnit else {
        return;
    };
    let pNalHdrExt = &pNalUnit.sNalHeaderExt;
    let pShExt = &pNalUnit.sNalData.sVclNal.sSliceHeaderExt;
    let pSh = &pShExt.sSliceHeader;
    let kuiQualityId = pNalHdrExt.uiQualityId;

    pDqLayer.sLayerInfo.sNalHeaderExt = *pNalHdrExt;
    pDqLayer.sLayerInfo.sps_ref = pSh.sps_ref;
    pDqLayer.sLayerInfo.pps_id = pSh.pps_id;
    pDqLayer.sLayerInfo.subset_sps_id = pShExt.subset_sps_id;
    let slice = &mut pDqLayer.sLayerInfo.sSliceInLayer;
    slice.sSliceHeaderExt = pShExt.clone();
    slice.iLastMbQp = pSh.iSliceQp;
    slice.iMbSkipRun = 0;
    slice.iTotalMbInCurSlice = 0;
    slice.bSliceHeaderExtFlag = pNalUnit.sNalData.sVclNal.bSliceHeaderExtFlag;
    slice.eSliceType = pSh.eSliceType as u8;
    slice.uiPadding = [0; 2];
    slice.iLastDeltaQp = 0;
    slice.iMvScale = [[0; MAX_DPB_COUNT]; LIST_A];

    pDqLayer.iMbWidth = pSh.iMbWidth;
    pDqLayer.iMbHeight = pSh.iMbHeight;
    pDqLayer.bUseWeightPredictionFlag = false;
    pDqLayer.bUseWeightedBiPredIdc = false;

    if kuiQualityId == BASE_QUALITY_ID {
        pDqLayer.sRefPicListReordering = Some(pSh.pRefPicListReordering.clone());
        pDqLayer.sRefPicMarking = Some(pSh.sRefMarking.clone());
        if let Some((bWeightedPredFlag, uiWeightedBipredIdc)) =
            pps_of(&pCtx.sSpsPpsCtx, pSh.pps_id)
                .map(|pps| (pps.bWeightedPredFlag, pps.uiWeightedBipredIdc))
        {
            pDqLayer.bUseWeightPredictionFlag = bWeightedPredFlag;
            pDqLayer.bUseWeightedBiPredIdc = uiWeightedBipredIdc != 0;
            if bWeightedPredFlag || uiWeightedBipredIdc != 0 {
                pDqLayer.sPredWeightTable = Some(
                    pSh.sPredWeightTable
                        .as_deref()
                        .copied()
                        .unwrap_or_default(),
                );
            }
        }
    }
    pDqLayer.uiLayerDqId = pNalHdrExt.uiLayerDqId;
}

pub fn WelsDqLayerDecodeStart(
    pCtx: &mut SWelsDecoderContext,
    nal_idx: Option<usize>,
    sps_ref: Option<SpsRef>,
    pps_id: Option<i32>,
) {
    let Some(nal_idx) = nal_idx else {
        return;
    };
    let Some((eSliceType, iFrameNum)) = pCtx
        .access_unit
        .as_deref()
        .and_then(|au| au.node(nal_idx))
        .map(|nal| {
            let sh = &nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader;
            (sh.eSliceType, sh.iFrameNum)
        })
    else {
        return;
    };
    pCtx.eSliceType = eSliceType;
    pCtx.bUsedAsRef = false;
    pCtx.iFrameNum = iFrameNum;
    pCtx.slice_hdr_nal = Some(nal_idx);
    let SWelsDecoderContext {
        pDecoderStatistics,
        sSpsPpsCtx,
        ..
    } = &mut *pCtx;
    UpdateDecoderStatisticsForActiveParaset(
        Some(pDecoderStatistics),
        sps_of(sSpsPpsCtx, sps_ref),
        pps_of(sSpsPpsCtx, pps_id),
    );
}

pub fn InitRefPicList(
    pCtx: &mut SWelsDecoderContext,
    mut pCurDqLayer: Option<&mut DqLayerState>,
    _kuiNRi: u8,
    iPoc: i32,
) -> i32 {
    {
        let mut iRet = if pCtx.eSliceType == B_SLICE {
            let ret = WelsInitBSliceRefList(pCtx, pCurDqLayer.as_deref_mut(), iPoc);
            CreateImplicitWeightTable(pCtx, pCurDqLayer.as_deref_mut());
            ret
        } else {
            WelsInitRefList(pCtx, pCurDqLayer.as_deref_mut(), iPoc)
        };
        if pCtx.eSliceType != I_SLICE && pCtx.eSliceType != SI_SLICE {
            if active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps)
                .is_some_and(|sps| sps.uiProfileIdc != 66)
                && active_pps(&pCtx.sSpsPpsCtx, pCtx.active_pps)
                    .is_some_and(|pps| pps.bEntropyCodingModeFlag)
            {
                iRet = WelsReorderRefList2(pCtx, pCurDqLayer.as_deref_mut());
            } else {
                iRet = WelsReorderRefList(pCtx, pCurDqLayer);
            }
        }
        iRet
    }
}

pub fn DecodeCurrentAccessUnit(
    pCtx: &mut SWelsDecoderContext,
    ppDst: &mut [*mut u8; 3],
    pDstInfo: &mut SBufferInfo,
) -> i32 {
    let (iIdx, iEndIdx) = match cur_au(&mut pCtx.access_unit) {
        None => return ERR_INFO_INVALID_PTR,
        Some(au) => (au.uiStartPos as i32, au.uiEndPos as i32),
    };
    let iThreadCount = GetThreadCount(pCtx);

    let kuiTargetLayerDqId = GetTargetDqId(pCtx.uiTargetDqId, &pCtx.pParam);
    let kuiDependencyIdMax = (kuiTargetLayerDqId & 0x7F) >> 4;
    pCtx.uiNalRefIdc = 0;

    if cur_au(&mut pCtx.access_unit).is_none() {
        return ERR_INFO_INVALID_PTR;
    }
    let pNalCur: Option<usize> = Some(iIdx as usize);

    // The layer is moved out of the context so the calls below can take `pCtx` beside
    // it. The labelled block guarantees the restore: every exit, including the five
    // `break 'au`s, lands on the line that puts the layer back.
    let mut owned_layer = pCtx.pDqLayersList.take();
    let mut dq_cur = owned_layer.as_deref_mut();
    let mut pNalCur = pNalCur;
    let mut iIdx = iIdx;
    let iRet = 'au: {
        let mut iRet;
        let mut bAllRefComplete = true;
        let mut iLastIdD: i16 = -1;
        let mut iLastIdQ: i16 = -1;
        let mut iLastSliceFrameNum: i32 = 0;
        let mut bFreshSliceAvailable;

        while iIdx <= iEndIdx {
            // `GetThreadCount` is 0, so this is always `true`; the condition states
            // the rule that only multi-threaded decoding reuses a started picture.
            let isNewFrame = if iThreadCount > 1 {
                pCtx.pDec.is_none()
            } else {
                true
            };

            if pCtx.pDec.is_none() || pCtx.iTotalNumMbRec == 0 {
                if let Some((sps_ref, iFrameNum, bIdr)) = pNalCur
                    .and_then(|i| pCtx.access_unit.as_deref().and_then(|au| au.node(i)))
                    .map(|nal| {
                        let sh = &nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader;
                        let idr = nal.sNalHeaderExt.bIdrFlag
                            || nal.sNalHeaderExt.sNalUnitHeader.eNalUnitType
                                == NAL_UNIT_CODED_SLICE_IDR;
                        (sh.sps_ref, sh.iFrameNum, idr)
                    })
                    && !bIdr
                {
                    let _ = crate::decoder::manage_dec_ref::WelsFillFrameNumGaps(
                        pCtx, sps_ref, iFrameNum,
                    );
                }

                // Re-prefetch when `pDec` is unset or when gap filling above claimed
                // a slot left behind by an earlier aborted picture.
                if pCtx.pDec.is_none()
                    || dec_pic(&mut pCtx.pPicBuff, pCtx.pDec)
                        .is_none_or(|p| p.bUsedAsRef || p.iRefCount > 0)
                {
                    pCtx.pDec = match pic_pool_mut(pCtx) {
                        Some(pool) => pool.prefetch_free(),
                        None => None,
                    };
                }
                // A fresh picture starts from zero recorded macroblocks; the zeroing
                // precedes the null check. Without it a count left over from a dropped
                // access unit (EC disabled, refs lost) accumulates across frames and
                // `ResetActiveSPSForEachLayer`, gated on `iTotalNumMbRec == 0`, never
                // fires again.
                if pCtx.iTotalNumMbRec != 0 {
                    pCtx.iTotalNumMbRec = 0;
                }
                if pCtx.pDec.is_none() {
                    pCtx.iErrorCode |= dsOutOfMemory;
                    break 'au ERR_INFO_REF_COUNT_OVERFLOW;
                }
                let _ = DerivePictureOrderCountForNal(pCtx, pNalCur);
                let bNewSeqBegin = pCtx.bNewSeqBegin;
                if let Some(pDec) = dec_pic(&mut pCtx.pPicBuff, pCtx.pDec) {
                    pDec.bNewSeqBegin = bNewSeqBegin;
                }
            }

            let uiTimeStamp = pNalCur
                .and_then(|i| pCtx.access_unit.as_deref().and_then(|au| au.node(i)))
                .map(|nal| nal.uiTimeStamp);
            if let Some(pDec) = dec_pic(&mut pCtx.pPicBuff, pCtx.pDec)
                && let Some(uiTimeStamp) = uiTimeStamp
            {
                pDec.uiTimeStamp = uiTimeStamp;
            }

            if pCtx.iTotalNumMbRec == 0 {
                // Picture starts to decode: reset per-picture MB state.
                let iMbCacheNum =
                    (((pCtx.iPicWidthReq + 15) >> 4) * ((pCtx.iPicHeightReq + 15) >> 4)) as usize;
                if let Some(pDq) = dq_cur.as_deref_mut() {
                    // -1 marks "no slice". `iMbCacheNum` comes from `iPicWidthReq`,
                    // which `InitialDqLayersContext` sets from the same `kiMaxWidth` the
                    // grid's dimensions come from, so the bound is an identity.
                    let slice_idc = pDq.grid.slice_idc.as_mut_slice();
                    let n = iMbCacheNum.min(slice_idc.len());
                    slice_idc[..n].fill(-1);
                }
                if let Some(iMbNum) = active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps)
                    .map(|sps| (sps.iMbWidth * sps.iMbHeight) as usize)
                {
                    if let Some(pDq) = dq_cur.as_deref_mut() {
                        let decoded = pDq.grid.mb_correctly_decoded_flag.as_mut_slice();
                        let n = iMbNum.min(decoded.len());
                        decoded[..n].fill(false);
                        // Bounded by the SPS's dimensions, the current sequence's,
                        // which can be smaller than the grid's negotiated maximum.
                        let concealed = pDq.grid.mb_ref_concealed_flag.as_mut_slice();
                        let n = iMbNum.min(concealed.len());
                        concealed[..n].fill(false);
                    }
                    if let Some(pDec) = dec_pic(&mut pCtx.pPicBuff, pCtx.pDec) {
                        pDec.iMbNum = iMbNum as i32;
                    }
                }
                if let Some(pDec) = dec_pic(&mut pCtx.pPicBuff, pCtx.pDec) {
                    pDec.pRefPic[LIST_0] = [None; MAX_DPB_COUNT];
                    pDec.pRefPic[LIST_1] = [None; MAX_DPB_COUNT];
                    // The per-8x8 reference pictures are written by
                    // `WelsRecordRefPicturesSlice` only for the macroblocks a slice
                    // actually covers, and pictures come out of a pool, so the picture
                    // starts with "no reference" everywhere rather than with the
                    // previous tenant's handles.
                    for listIdx in LIST_0..LIST_A {
                        if pDec.ref_pic_dirty[listIdx] {
                            pDec.pRefPicture[listIdx].as_mut_slice().fill([None; 4]);
                            pDec.ref_pic_dirty[listIdx] = false;
                        }
                    }
                    pDec.iMbEcedNum = 0;
                    pDec.iMbEcedPropNum = 0;
                }
            }

            pCtx.bRPLRError = false;

            if nal_hdr(pCtx, pNalCur).is_some_and(|h| h.uiLayerDqId > kuiTargetLayerDqId) {
                break;
            }

            while iIdx <= iEndIdx {
                if pNalCur.is_none() || dq_cur.is_none() {
                    break;
                }
                let iCurFramePoc = pCtx.pLastDecPicInfo.iCurFramePoc;
                if let Some(nal_mut) = pNalCur
                    .and_then(|i| cur_au(&mut pCtx.access_unit).and_then(|au| au.node_mut(i)))
                {
                    nal_mut
                        .sNalData
                        .sVclNal
                        .sSliceHeaderExt
                        .sSliceHeader
                        .iPicOrderCnt = iCurFramePoc;
                }
                let Some(nal) =
                    pNalCur.and_then(|i| pCtx.access_unit.as_deref().and_then(|au| au.node(i)))
                else {
                    break;
                };
                let hdr_ext = nal.sNalHeaderExt;
                let sh_ref = &nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader;
                let sh_frame_num = sh_ref.iFrameNum;
                let sh_poc = sh_ref.iPicOrderCnt;
                let sh_slice_type = sh_ref.eSliceType;
                let iPpsId = sh_ref.iPpsId;
                let sh_pps_id = sh_ref.pps_id;
                let sh_sps_ref = sh_ref.sps_ref;
                let sh_mb_w = sh_ref.iMbWidth;
                let sh_mb_h = sh_ref.iMbHeight;
                let sh_direct_spatial = sh_ref.iDirectSpatialMvPredFlag;

                let iCurrIdQ = hdr_ext.uiQualityId as i16;
                let iCurrIdD = hdr_ext.uiDependencyId as i16;
                // The frame_num update below wants the *last* slice header's value.
                iLastSliceFrameNum = sh_frame_num;
                pCtx.pLastDecPicInfo.iCurPicFrameNum = sh_frame_num;
                pCtx.bRPLRError = false;
                let bReconstructSlice =
                    CheckSliceNeedReconstruct(hdr_ext.uiLayerDqId, kuiTargetLayerDqId);

                if let Some(pDec) = dec_pic(&mut pCtx.pPicBuff, pCtx.pDec) {
                    pDec.iFrameNum = sh_frame_num;
                    pDec.iFramePoc = sh_poc;
                    pDec.bIdrFlag = hdr_ext.bIdrFlag;
                    pDec.eSliceType = sh_slice_type;
                }

                pCtx.uiNalRefIdc = hdr_ext.sNalUnitHeader.uiNalRefIdc;

                // FMO activation. The id indexes `sFmoList`; the slice header parse
                // has already rejected `iPpsId >= MAX_PPS_COUNT`, so the entry exists.
                // `FmoParamUpdate` rebuilds the map only when the PPS's slice-group
                // parameters changed, so the state is per-PPS and kept across access
                // units rather than per slice.
                pCtx.fmo_id = Some(iPpsId);
                let SWelsDecoderContext {
                    sFmoList,
                    sSpsPpsCtx,
                    iActiveFmoNum,
                    ..
                } = &mut *pCtx;
                iRet = FmoParamUpdate(
                    fmo_of_mut(sFmoList, Some(iPpsId)),
                    sps_of(sSpsPpsCtx, sh_sps_ref),
                    pps_of(sSpsPpsCtx, sh_pps_id),
                    iActiveFmoNum,
                );
                if iRet != ERR_NONE {
                    if iRet == ERR_INFO_OUT_OF_MEMORY {
                        pCtx.iErrorCode |= dsOutOfMemory;
                        WelsLog(
                            pCtx.sLogCtx,
                            WELS_LOG_ERROR,
                            "DecodeCurrentAccessUnit(), Fmo param alloc failed",
                        );
                    } else {
                        pCtx.iErrorCode |= dsBitstreamError;
                        WelsLog(
                            pCtx.sLogCtx,
                            WELS_LOG_WARNING,
                            "DecodeCurrentAccessUnit(), FmoParamUpdate failed",
                        );
                    }
                    break 'au GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_FMO_INIT_FAIL);
                }

                bFreshSliceAvailable = iCurrIdD != iLastIdD || iCurrIdQ != iLastIdQ;
                WelsDqLayerDecodeStart(pCtx, pNalCur, sh_sps_ref, sh_pps_id);

                if iLastIdD < 0 || iLastIdD == iCurrIdD {
                    let au_take = pCtx.access_unit.take();
                    let nal_ref = pNalCur.and_then(|i| au_take.as_deref().and_then(|au| au.node(i)));
                    init_dq_layer_info_from_nal(pCtx, dq_cur.as_deref_mut(), nal_ref);
                    pCtx.access_unit = au_take;

                    let mb_w = sh_mb_w.max(0) as usize;
                    let mb_h = sh_mb_h.max(0) as usize;
                    let mb_total = mb_w.saturating_mul(mb_h);
                    let grid_ok = dq_cur.as_deref().is_some_and(|dq| {
                        sh_mb_w > 0
                            && sh_mb_h > 0
                            && mb_w <= dq.grid.dims().mb_width()
                            && mb_h <= dq.grid.dims().mb_height()
                            && mb_total <= dq.grid.slice_idc.as_slice().len()
                    });
                    let parse_only = pCtx.pParam.bParseOnly;
                    let pic_ok = dec_pic(&mut pCtx.pPicBuff, pCtx.pDec).is_some_and(|pic| {
                        mb_total <= pic.pMbType.as_slice().len()
                            && (parse_only
                                || ((sh_mb_w << 4) <= pic.iWidthInPixel
                                    && (sh_mb_h << 4) <= pic.iHeightInPixel))
                    });
                    if !grid_ok || !pic_ok {
                        pCtx.iErrorCode |= dsBitstreamError;
                        if pCtx.iTotalNumMbRec == 0 {
                            pCtx.pDec = None;
                        }
                        break 'au ERR_INFO_INVALID_PARAM;
                    }

                    // Subclause 8.2.5.2, gaps in `frame_num`. A non-IDR slice whose
                    // `frame_num` is neither the previous one nor its successor means
                    // frames went missing in transmission, so the pictures this one
                    // predicts from are gone.
                    let dq_layer_info = dq_cur.as_deref().map(|dq| {
                        (
                            dq.sLayerInfo.sps_ref,
                            dq.sLayerInfo.sNalHeaderExt.bIdrFlag,
                            dq.sLayerInfo.sNalHeaderExt.sNalUnitHeader.eNalUnitType,
                        )
                    });
                    let dq_sps = dq_layer_info
                        .and_then(|(sps_ref, _, _)| sps_of(&pCtx.sSpsPpsCtx, sps_ref))
                        .map(|sps| (sps.bGapsInFrameNumValueAllowedFlag, sps.uiLog2MaxFrameNum));
                    if let (Some((false, uiLog2MaxFrameNum)), Some((_, bIdrFlag, eNalUnitType))) =
                        (dq_sps, dq_layer_info)
                    {
                        let kbIdrFlag = bIdrFlag || eNalUnitType == NAL_UNIT_CODED_SLICE_IDR;
                        let iPrevFrameNum = pCtx.pLastDecPicInfo.iPrevFrameNum;
                        let wrap = (1i32 << uiLog2MaxFrameNum) - 1;
                        if !kbIdrFlag
                            && sh_frame_num != iPrevFrameNum
                            && sh_frame_num != ((iPrevFrameNum + 1) & wrap)
                        {
                            WelsLog(
                                pCtx.sLogCtx,
                                WELS_LOG_WARNING,
                                "referencing pictures lost due frame gaps exist",
                            );
                            bAllRefComplete = false;
                            pCtx.iErrorCode |= dsRefLost;
                            if pCtx.pParam.eEcActiveIdc == ERROR_CON_DISABLE {
                                pCtx.bParamSetsLostFlag = true;
                                break 'au GENERATE_ERROR_NO(
                                    ERR_LEVEL_SLICE_HEADER,
                                    ERR_INFO_REFERENCE_PIC_LOST,
                                );
                            }
                        }
                    }

                    if iCurrIdD == (kuiDependencyIdMax as i16)
                        && iCurrIdQ == (BASE_QUALITY_ID as i16)
                        && isNewFrame
                    {
                        iRet = InitRefPicList(
                            pCtx,
                            dq_cur.as_deref_mut(),
                            pCtx.uiNalRefIdc,
                            sh_poc,
                        );
                        if iRet != ERR_NONE {
                            pCtx.bRPLRError = true;
                            bAllRefComplete = false;
                            HandleReferenceLost(pCtx);
                            if pCtx.sLogCtx.is_enabled(WELS_LOG_DEBUG) {
                                let h = nal_hdr(pCtx, pNalCur).copied();
                                WelsLog(
                                    pCtx.sLogCtx,
                                    WELS_LOG_DEBUG,
                                    &format!(
                                        "reference picture introduced by this frame is lost during transmission! uiTId: {}",
                                        h.map_or(0, |hdr| hdr.uiTemporalId)
                                    ),
                                );
                            }
                            if pCtx.pParam.eEcActiveIdc == ERROR_CON_DISABLE {
                                if pCtx.iTotalNumMbRec == 0 {
                                    pCtx.pDec = None;
                                }
                                break 'au iRet;
                            }
                        }
                    }

                    if sh_slice_type == B_SLICE && sh_direct_spatial == 0 {
                        ComputeColocatedTemporalScaling(pCtx, dq_cur.as_deref_mut());
                    }

                    if iThreadCount <= 1 && bReconstructSlice {
                        prepare_pic_for_slice_recon(pCtx, dq_cur.as_deref(), sh_slice_type);
                    }
                    if let Some((dec_ret, con_ret)) = if iThreadCount <= 1
                        && bReconstructSlice
                        && pCtx.pParam.eEcActiveIdc != ERROR_CON_DISABLE
                    {
                        dq_cur.as_deref_mut().and_then(|dq| {
                            crate::decoder::decode_slice::WelsDecodeAndConstructSlice(
                                pCtx, dq, pNalCur,
                            )
                        })
                    } else {
                        None
                    } {
                        if dec_ret != ERR_NONE {
                            bAllRefComplete = false;
                            HandleReferenceLostL0(pCtx);
                        }
                        if con_ret != ERR_NONE {
                            HandleReferenceLostL0(pCtx);
                            let rec = pCtx.iTotalNumMbRec;
                            if let Some(pDec) = dec_pic(&mut pCtx.pPicBuff, pCtx.pDec) {
                                pDec.bIsComplete = false;
                                if pDec.planes_zero_init || pDec.borders_zero_init {
                                    materialize_unwritten_128(pDec, dq_cur.as_deref(), rec);
                                }
                            }
                            break 'au con_ret;
                        }
                    } else {
                        iRet = WelsDecodeSlice(
                            pCtx,
                            dq_cur.as_deref_mut(),
                            bFreshSliceAvailable,
                            pNalCur,
                        );

                        if iRet != ERR_NONE {
                            bAllRefComplete = false;
                            HandleReferenceLostL0(pCtx);
                            if pCtx.pParam.eEcActiveIdc == ERROR_CON_DISABLE {
                                let rec = pCtx.iTotalNumMbRec;
                                if let Some(pDec) = dec_pic(&mut pCtx.pPicBuff, pCtx.pDec)
                                    && rec > 0
                                    && (pDec.planes_zero_init || pDec.borders_zero_init)
                                {
                                    materialize_unwritten_128(pDec, dq_cur.as_deref(), rec);
                                }
                                if pCtx.iTotalNumMbRec == 0 {
                                    pCtx.pDec = None;
                                }
                                break 'au iRet;
                            }
                        }

                        if iThreadCount <= 1 && bReconstructSlice {
                            iRet = WelsDecodeConstructSlice(pCtx, dq_cur.as_deref_mut());
                            if iRet != ERR_NONE {
                                let rec = pCtx.iTotalNumMbRec;
                                if let Some(pDec) = dec_pic(&mut pCtx.pPicBuff, pCtx.pDec) {
                                    pDec.bIsComplete = false;
                                    if pDec.planes_zero_init || pDec.borders_zero_init {
                                        materialize_unwritten_128(pDec, dq_cur.as_deref(), rec);
                                    }
                                }
                                break 'au iRet;
                            }
                        }
                    }

                    if bAllRefComplete && pCtx.eSliceType != I_SLICE {
                        if iThreadCount <= 1 {
                            if pCtx.sRefPic.uiRefCount[LIST_0] > 0 {
                                bAllRefComplete = bAllRefComplete
                                    && CheckRefPicturesComplete(pCtx, dq_cur.as_deref());
                            } else {
                                bAllRefComplete = false;
                            }
                        }
                    }
                }

                iLastIdD = iCurrIdD;
                iLastIdQ = iCurrIdQ;

                iIdx += 1;
                pNalCur = if iIdx <= iEndIdx {
                    Some(iIdx as usize)
                } else {
                    None
                };

                match nal_hdr(pCtx, pNalCur) {
                    Some(h)
                        if iLastIdD == (h.uiDependencyId as i16)
                            && iLastIdQ == (h.uiQualityId as i16) => {}
                    _ => break,
                }
            }

            // The completion/frame-construction block below still runs with all NAL
            // units consumed (`pNalCur == None`); only a missing DQ layer aborts here.
            if dq_cur.is_none() {
                break;
            }

            if let Some(pDec) = dec_pic(&mut pCtx.pPicBuff, pCtx.pDec) {
                pDec.bIsComplete = bAllRefComplete;
            }
            if pCtx.pDec.is_some() && !bAllRefComplete {
                pCtx.iErrorCode |= dsDataErrorConcealed;
            }

            if dq_cur
                .as_deref()
                .is_some_and(|dq| dq.uiLayerDqId == kuiTargetLayerDqId)
            {
                if !pCtx.bInstantDecFlag {
                    if !pCtx.pParam.bParseOnly {
                        if NeedErrorCon(pCtx, dq_cur.as_deref_mut())
                            && ec_active_idc(&pCtx.pParam) != ERROR_CON_DISABLE
                        {
                            let rec = pCtx.iTotalNumMbRec;
                            if let Some(pDec) = dec_pic(&mut pCtx.pPicBuff, pCtx.pDec)
                                && (pDec.planes_zero_init || pDec.borders_zero_init)
                            {
                                materialize_unwritten_128(pDec, dq_cur.as_deref(), rec);
                            }
                            ImplementErrorCon(pCtx, dq_cur.as_deref_mut());
                            let sps_dims_id = active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps)
                                .map(|sps| (sps.iMbWidth, sps.iMbHeight, sps.iSpsId));
                            let pps_id =
                                active_pps(&pCtx.sSpsPpsCtx, pCtx.active_pps).map(|pps| pps.iPpsId);
                            if let Some((iMbWidth, iMbHeight, iSpsId)) = sps_dims_id {
                                pCtx.iTotalNumMbRec = (iMbWidth * iMbHeight) as i32;
                                if let Some(pDec) = dec_pic(&mut pCtx.pPicBuff, pCtx.pDec) {
                                    pDec.iSpsId = iSpsId;
                                }
                            }
                            if let Some(iPpsId) = pps_id {
                                if let Some(pDec) = dec_pic(&mut pCtx.pPicBuff, pCtx.pDec) {
                                    pDec.iPpsId = iPpsId;
                                }
                            }
                        }
                    }
                }

                if !pCtx.pParam.bParseOnly {
                    let rec = pCtx.iTotalNumMbRec;
                    let mb_total = dq_cur
                        .as_deref()
                        .map_or(0, |dq| dq.iMbWidth.saturating_mul(dq.iMbHeight));
                    if let Some(pDec) = dec_pic(&mut pCtx.pPicBuff, pCtx.pDec)
                        && pDec.planes_zero_init
                    {
                        if mb_total > 0 && rec >= mb_total {
                            pDec.planes_zero_init = false;
                        } else {
                            materialize_unwritten_128(pDec, dq_cur.as_deref(), rec);
                        }
                    }
                }
                iRet = DecodeFrameConstruction(pCtx, dq_cur.as_deref(), ppDst, pDstInfo);
                if iRet != ERR_NONE {
                    break 'au iRet;
                }

                let dec = pCtx.pDec;
                {
                    let info = &mut pCtx.pLastDecPicInfo;
                    info.pPreviousDecodedPictureInDpb = dec;
                }
                pCtx.bUsedAsRef = pCtx.uiNalRefIdc > 0;
                if iThreadCount <= 1 {
                    if pCtx.bUsedAsRef {
                        // Snapshot this picture's own reference lists onto the picture.
                        // MapColToList0 reads them back off the colocated picture when a
                        // later B slice uses temporal direct mode; without this the lookup
                        // always misses and every mapped ref index collapses to 0.
                        let kpRefList = pCtx.sRefPic.pRefList;
                        if let Some(pDec) = dec_pic(&mut pCtx.pPicBuff, pCtx.pDec) {
                            for listIdx in LIST_0..LIST_A {
                                let mut i = 0usize;
                                while i < MAX_DPB_COUNT && kpRefList[listIdx][i].is_some() {
                                    pDec.pRefPic[listIdx][i] = kpRefList[listIdx][i];
                                    i += 1;
                                }
                            }
                        }
                        iRet = WelsMarkAsRef(pCtx, dq_cur.as_deref_mut());
                        if iRet != ERR_NONE {
                            if iRet == ERR_INFO_DUPLICATE_FRAME_NUM {
                                pCtx.iErrorCode |= dsBitstreamError;
                            }
                            if pCtx.pParam.eEcActiveIdc == ERROR_CON_DISABLE {
                                pCtx.pDec = None;
                                break 'au iRet;
                            }
                        }
                        if !pCtx.pParam.bParseOnly && pCtx.pDec.is_some() {
                            let sFrameCrop = pCtx.sFrameCrop;
                            let out_ref = dec_pic(&mut pCtx.pPicBuff, pCtx.pDec).and_then(|pDec| {
                                pDec.expand_as_reference();
                                stamp_dst_planes(pDec, &sFrameCrop, ppDst, pDstInfo)
                            });
                            pCtx.last_output_pic = out_ref;
                        }
                    }
                }
                pCtx.pDec = None;

                // frame_num and 8.2.1 POC state update now that the current frame is decoded.
                let bStartNalIsRef = cur_au(&mut pCtx.access_unit)
                    .and_then(|au| au.node(au.uiStartPos as usize))
                    .is_some_and(|nal| nal.sNalHeaderExt.sNalUnitHeader.uiNalRefIdc > 0);
                if bStartNalIsRef {
                    {
                        let info = &mut pCtx.pLastDecPicInfo;
                        info.iPrevFrameNum = iLastSliceFrameNum;
                    }
                }
                let has_mmco5 = {
                    let info = &mut pCtx.pLastDecPicInfo;
                    info.iCurPicFrameNum = iLastSliceFrameNum;
                    FinishPictureOrderCount(info);
                    if info.bLastHasMmco5 {
                        info.iPrevFrameNum = 0;
                    }
                    info.bLastHasMmco5
                };
                if has_mmco5 {
                    if let Some(au) = cur_au(&mut pCtx.access_unit) {
                        let start = au.uiStartPos as usize;
                        let end = au.uiEndPos as usize;
                        for idx in start..=end {
                            if let Some(nal) = au.node_mut(idx) {
                                nal.sNalData
                                    .sVclNal
                                    .sSliceHeaderExt
                                    .sSliceHeader
                                    .iPicOrderCnt = 0;
                            }
                        }
                    }
                }
            }

            if pNalCur.is_none() {
                break;
            }
        }
        ERR_NONE
    };
    pCtx.pDqLayersList = owned_layer;
    iRet
}

pub fn CheckAndFinishLastPic(
    pCtx: &mut SWelsDecoderContext,
    ppDst: &mut [*mut u8; 3],
    pDstInfo: &mut SBufferInfo,
) -> bool {
    if pCtx.access_unit.is_none() {
        return false;
    }
    let mut bAuBoundaryFlag = false;

    if IS_VCL_NAL(pCtx.sCurNalHead.eNalUnitType, 1) {
        if pCtx.iTotalNumMbRec != 0
            && let Some(pCurNal) = pCtx
                .access_unit
                .as_deref()
                .and_then(|au| au.node(au.uiEndPos as usize))
        {
            let cur_sh = &pCurNal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader;
            bAuBoundaryFlag = CheckAccessUnitBoundaryExt(
                sps_of(&pCtx.sSpsPpsCtx, cur_sh.sps_ref),
                &pCtx.pLastDecPicInfo.sLastNalHdrExt,
                &pCurNal.sNalHeaderExt,
                &pCtx.pLastDecPicInfo.sLastSliceHeader,
                cur_sh,
            );
        }
    } else {
        if pCtx.sCurNalHead.eNalUnitType == NAL_UNIT_AU_DELIMITER
            || pCtx.sCurNalHead.eNalUnitType == NAL_UNIT_SEI
        {
            bAuBoundaryFlag = true;
        } else if pCtx.sCurNalHead.eNalUnitType == NAL_UNIT_SPS {
            bAuBoundaryFlag = (pCtx.sSpsPpsCtx.iOverwriteFlags & OVERWRITE_SPS) != 0;
        } else if pCtx.sCurNalHead.eNalUnitType == NAL_UNIT_SUBSET_SPS {
            bAuBoundaryFlag = (pCtx.sSpsPpsCtx.iOverwriteFlags & OVERWRITE_SUBSETSPS) != 0;
        } else if pCtx.sCurNalHead.eNalUnitType == NAL_UNIT_PPS {
            bAuBoundaryFlag = (pCtx.sSpsPpsCtx.iOverwriteFlags & OVERWRITE_PPS) != 0;
        }
        if bAuBoundaryFlag && au_has_nals(pCtx) {
            ConstructAccessUnit(pCtx, ppDst, pDstInfo);
        }
    }

    // Error concealment runs between access units — `ConstructAccessUnit` above may
    // have just returned — so it derives the layer itself. The layer is moved out of
    // the context for the block and restored at the single exit.
    let mut owned_layer = pCtx.pDqLayersList.take();
    let mut dq_cur = owned_layer.as_deref_mut();
    let bRet = 'ec: {
        if bAuBoundaryFlag && pCtx.iTotalNumMbRec != 0 && NeedErrorCon(pCtx, dq_cur.as_deref_mut())
        {
            if pCtx.pParam.eEcActiveIdc != ERROR_CON_DISABLE {
                ImplementErrorCon(pCtx, dq_cur.as_deref_mut());
                let sps_dims_id = active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps)
                    .map(|sps| (sps.iMbWidth, sps.iMbHeight, sps.iSpsId));
                let pps_id = active_pps(&pCtx.sSpsPpsCtx, pCtx.active_pps).map(|pps| pps.iPpsId);
                if let Some((iMbWidth, iMbHeight, iSpsId)) = sps_dims_id {
                    pCtx.iTotalNumMbRec = (iMbWidth * iMbHeight) as i32;
                    if let Some(pDec) = dec_pic(&mut pCtx.pPicBuff, pCtx.pDec) {
                        pDec.iSpsId = iSpsId;
                    }
                }
                if let Some(iPpsId) = pps_id {
                    if let Some(pDec) = dec_pic(&mut pCtx.pPicBuff, pCtx.pDec) {
                        pDec.iPpsId = iPpsId;
                    }
                }
                DecodeFrameConstruction(pCtx, dq_cur.as_deref(), ppDst, pDstInfo);
                let dec = pCtx.pDec;
                {
                    let info = &mut pCtx.pLastDecPicInfo;
                    info.pPreviousDecodedPictureInDpb = dec;
                    if info.sLastNalHdrExt.sNalUnitHeader.uiNalRefIdc > 0 {
                        if MarkECFrameAsRef(pCtx, dq_cur.as_deref_mut()) == ERR_INFO_INVALID_PTR {
                            pCtx.iErrorCode |= dsRefListNullPtrs;
                            break 'ec false;
                        }
                        if !pCtx.pParam.bParseOnly {
                            let sFrameCrop = pCtx.sFrameCrop;
                            let out_ref = dec_pic(&mut pCtx.pPicBuff, dec).and_then(|pDec| {
                                stamp_dst_planes(pDec, &sFrameCrop, ppDst, pDstInfo)
                            });
                            pCtx.last_output_pic = out_ref;
                        }
                    }
                }
            } else if pCtx.pParam.bParseOnly {
                let pParser = parser_bs(&mut pCtx.pParserBsInfo);
                if let Some(pParser) = pParser {
                    pParser.iNalNum = 0;
                }
                pCtx.bFrameFinish = true;
            } else {
                if DecodeFrameConstruction(pCtx, dq_cur.as_deref(), ppDst, pDstInfo) != ERR_NONE {
                    if pCtx
                        .pLastDecPicInfo
                        .sLastNalHdrExt
                        .sNalUnitHeader
                        .uiNalRefIdc
                        > 0
                        && pCtx.pLastDecPicInfo.sLastNalHdrExt.uiTemporalId == 0
                    {
                        pCtx.iErrorCode |= dsNoParamSets;
                    } else {
                        pCtx.iErrorCode |= dsBitstreamError;
                    }
                    pCtx.pDec = None;
                    break 'ec false;
                }
            }
            pCtx.pDec = None;
            // Re-derived: `ConstructAccessUnit` ran above and decodes.
            let bStartNalIsRef = cur_au(&mut pCtx.access_unit)
                .and_then(|au| au.node(au.uiStartPos as usize))
                .is_some_and(|nal| nal.sNalHeaderExt.sNalUnitHeader.uiNalRefIdc > 0);
            if bStartNalIsRef {
                {
                    let info = &mut pCtx.pLastDecPicInfo;
                    info.iPrevFrameNum = info.sLastSliceHeader.iFrameNum;
                }
            }
            {
                let info = &mut pCtx.pLastDecPicInfo;
                FinishPictureOrderCount(info);
                if info.bLastHasMmco5 {
                    info.iPrevFrameNum = 0;
                }
            }
        }
        true
    };
    pCtx.pDqLayersList = owned_layer;
    bRet
}

pub fn CheckRefPicturesComplete(
    pCtx: &mut SWelsDecoderContext,
    pCurDqLayer: Option<&DqLayerState>,
) -> bool {
    {
        let Some(pCurDqLayer) = pCurDqLayer else {
            return true;
        };
        // This scan reads the current picture's macroblock types and reference
        // indices *while* resolving the reference-list entries those indices name,
        // and a malformed stream can put the current picture in that list.
        let (pDec, pRefs) = cur_and_refs(&mut pCtx.pPicBuff, pCtx.pDec);
        let Some(pDec) = pDec.map(|p| &*p) else {
            return true;
        };
        if pDec.pMbType.as_slice().is_empty() {
            return true;
        }
        let use_fmo = active_pps(&pCtx.sSpsPpsCtx, pCtx.active_pps)
            .is_some_and(|pps| pps.uiNumSliceGroups > 1);
        if !use_fmo {
            let all_list0_complete = (0..MAX_REF_PIC_COUNT).all(|refIdx| {
                pRefs
                    .resolve(ref_id(&pCtx.sRefPic, LIST_0, refIdx), Some(pDec))
                    .is_none_or(|pRef| pRef.bIsComplete)
            });
            if all_list0_complete {
                return true;
            }
        }
        let mut bAllRefComplete = true;
        let mut iRealMbIdx = pCurDqLayer
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .iFirstMbInSlice;
        let totalMb = pCurDqLayer.sLayerInfo.sSliceInLayer.iTotalMbInCurSlice;

        for iMbIdx in 0..totalMb {
            if iRealMbIdx < 0
                || (iRealMbIdx as usize) >= pDec.pMbType.as_slice().len()
                || (iRealMbIdx as usize) >= pDec.pRefIndex[0].as_slice().len()
            {
                break;
            }
            let mbType = *pDec.pMbType.get(iRealMbIdx as usize);
            match mbType {
                MB_TYPE_SKIP | MB_TYPE_16x16 => {
                    let refIdx = (*pDec.pRefIndex[0].get(iRealMbIdx as usize))[0] as usize;
                    if refIdx < MAX_REF_PIC_COUNT {
                        if let Some(pRef) =
                            pRefs.resolve(ref_id(&pCtx.sRefPic, LIST_0, refIdx), Some(pDec))
                        {
                            bAllRefComplete = bAllRefComplete && pRef.bIsComplete;
                        }
                    }
                }
                MB_TYPE_16x8 => {
                    let refIdx0 = (*pDec.pRefIndex[0].get(iRealMbIdx as usize))[0] as usize;
                    let refIdx1 = (*pDec.pRefIndex[0].get(iRealMbIdx as usize))[8] as usize;
                    if refIdx0 < MAX_REF_PIC_COUNT {
                        if let Some(pRef0) =
                            pRefs.resolve(ref_id(&pCtx.sRefPic, LIST_0, refIdx0), Some(pDec))
                        {
                            bAllRefComplete = bAllRefComplete && pRef0.bIsComplete;
                        }
                    }
                    if refIdx1 < MAX_REF_PIC_COUNT {
                        if let Some(pRef1) =
                            pRefs.resolve(ref_id(&pCtx.sRefPic, LIST_0, refIdx1), Some(pDec))
                        {
                            bAllRefComplete = bAllRefComplete && pRef1.bIsComplete;
                        }
                    }
                }
                MB_TYPE_8x16 => {
                    let refIdx0 = (*pDec.pRefIndex[0].get(iRealMbIdx as usize))[0] as usize;
                    let refIdx1 = (*pDec.pRefIndex[0].get(iRealMbIdx as usize))[2] as usize;
                    if refIdx0 < MAX_REF_PIC_COUNT {
                        if let Some(pRef0) =
                            pRefs.resolve(ref_id(&pCtx.sRefPic, LIST_0, refIdx0), Some(pDec))
                        {
                            bAllRefComplete = bAllRefComplete && pRef0.bIsComplete;
                        }
                    }
                    if refIdx1 < MAX_REF_PIC_COUNT {
                        if let Some(pRef1) =
                            pRefs.resolve(ref_id(&pCtx.sRefPic, LIST_0, refIdx1), Some(pDec))
                        {
                            bAllRefComplete = bAllRefComplete && pRef1.bIsComplete;
                        }
                    }
                }
                MB_TYPE_8x8 | MB_TYPE_8x8_REF0 => {
                    let indices = [0, 2, 8, 10];
                    for &sub in &indices {
                        let refIdx = (*pDec.pRefIndex[0].get(iRealMbIdx as usize))[sub] as usize;
                        if refIdx < MAX_REF_PIC_COUNT {
                            if let Some(pRef) =
                                pRefs.resolve(ref_id(&pCtx.sRefPic, LIST_0, refIdx), Some(pDec))
                            {
                                bAllRefComplete = bAllRefComplete && pRef.bIsComplete;
                            }
                        }
                    }
                }
                _ => {}
            }
            if !bAllRefComplete {
                break;
            }
            iRealMbIdx = if use_fmo {
                FmoNextMb(active_fmo(&pCtx.sFmoList, pCtx.fmo_id), iRealMbIdx)
            } else {
                pCurDqLayer
                    .sLayerInfo
                    .sSliceInLayer
                    .sSliceHeaderExt
                    .sSliceHeader
                    .iFirstMbInSlice
                    + iMbIdx
                    + 1
            };
            if iRealMbIdx == -1 {
                return false;
            }
        }
        bAllRefComplete
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safe::mb_grid::LIST_COUNT;

    /// `safe/mb_grid.rs` declares its own `LIST_COUNT`; this is the one place it and
    /// `decoder_context::LIST_A` are both in scope, so the identity is checked here.
    #[test]
    fn mb_grid_list_count_matches_list_a() {
        assert_eq!(LIST_COUNT, LIST_A);
        let g = MbGrid::new(MbDims::new(2, 2));
        assert_eq!(g.mvd.len(), LIST_A);
    }

    /// The grid is fully sized and every other field reads zero.
    #[test]
    fn for_grid_constructs_a_layer_whose_grid_is_valid_and_whose_rest_is_zero() {
        {
            let dims = MbDims::new(5, 3);
            let layer = DqLayerState::for_grid(dims);

            assert_eq!(layer.grid.dims(), dims);
            assert_eq!(layer.grid.slice_idc.as_slice().len(), dims.count());
            assert!(
                layer
                    .grid
                    .scaled_tcoeff
                    .as_slice()
                    .iter()
                    .all(|mb| mb.iter().all(|&c| c == 0))
            );

            assert_eq!(layer.iMbWidth, 0);
            assert_eq!(layer.iMbHeight, 0);
            assert!(!layer.bUseWeightPredictionFlag);
        }
    }

    /// The grid is sized from the allocation's dimensions; the layer's
    /// `iMbWidth`/`iMbHeight` are the current slice's.
    #[test]
    fn the_grid_outlives_a_narrower_slice() {
        {
            let mut layer = DqLayerState::for_grid(MbDims::from_pixels(1920, 1080));
            assert_eq!(layer.grid.dims().count(), 120 * 68);
            // a stream decoding below the negotiated maximum
            layer.iMbWidth = 11;
            layer.iMbHeight = 9;
            assert_eq!(
                layer.grid.slice_idc.as_slice().len(),
                120 * 68,
                "the grid is the allocation's, not the slice's"
            );
        }
    }

    #[test]
    fn test_update_dec_stat_null_layer() {
        {
            {
                let mut ctx = SWelsDecoderContext::new_boxed();
                UpdateDecStatNoFreezingInfo(&mut ctx, None);
                UpdateDecStat(&mut ctx, None, true);
            }
        }
    }

    #[test]
    fn test_update_dec_stat_freezing() {
        {
            {
                let mut stat = SDecoderStatistics::default();
                UpdateDecStatFreezingInfo(true, &mut stat);
                assert_eq!(stat.uiFreezingIDRNum, 1);
                assert_eq!(stat.uiFreezingNonIDRNum, 0);
                UpdateDecStatFreezingInfo(false, &mut stat);
                assert_eq!(stat.uiFreezingNonIDRNum, 1);
            }
        }
    }

    #[test]
    fn test_reset_dec_stat_nums() {
        {
            {
                let mut stat = SDecoderStatistics::default();
                stat.uiWidth = 1920;
                stat.uiHeight = 1080;
                stat.iAvgLumaQp = 26;
                stat.uiProfile = 66;
                stat.uiLevel = 31;
                stat.uiDecodedFrameCount = 100;
                stat.uiIDRCorrectNum = 5;
                ResetDecStatNums(&mut stat);
                assert_eq!(stat.uiWidth, 1920);
                assert_eq!(stat.uiHeight, 1080);
                assert_eq!(stat.iAvgLumaQp, 26);
                assert_eq!(stat.uiProfile, 66);
                assert_eq!(stat.uiLevel, 31);
                assert_eq!(stat.uiDecodedFrameCount, 0);
                assert_eq!(stat.uiIDRCorrectNum, 0);
            }
        }
    }

    #[test]
    fn test_inline_delegation_stubs_null_layer() {
        {
            {
                let mut ctx = SWelsDecoderContext::new_boxed();
                let pCtx = &mut *ctx;
                assert_eq!(WelsTargetSliceConstruction(pCtx, None), ERR_NONE);
                assert_eq!(WelsDecodeSlice(pCtx, None, true, None), ERR_NONE);
                assert_eq!(WelsInitRefList(pCtx, None, 0), ERR_NONE);
                assert_eq!(WelsInitBSliceRefList(pCtx, None, 0), ERR_NONE);
                assert_eq!(WelsReorderRefList(pCtx, None), ERR_INFO_INVALID_PTR);
                assert_eq!(WelsReorderRefList2(pCtx, None), ERR_INFO_INVALID_PTR);
                assert_eq!(WelsMarkAsRef(pCtx, None), ERR_INFO_INVALID_PTR);
                WelsResetRefPic(pCtx);
            }
        }
    }

    #[test]
    fn test_decoder_open_end_and_init_static_memory_state_flags() {
        {
            {
                let mut ctx = SWelsDecoderContext::new_boxed();
                assert_eq!(WelsOpenDecoder(&mut ctx), ERR_NONE);
                assert!(ctx.bParamSetsLostFlag);
                assert!(ctx.bNewSeqBegin);
                assert!(ctx.bPrintFrameErrorTraceFlag);
                assert_eq!(ctx.iIgnoredErrorInfoPacketCount, 0);
                assert!(ctx.bFrameFinish);
                assert_eq!(ctx.iSeqNum, 0);

                WelsEndDecoder(&mut ctx);
                assert!(!ctx.bParamSetsLostFlag);
                assert!(!ctx.bNewSeqBegin);
                assert!(!ctx.bPrintFrameErrorTraceFlag);
                assert!(!ctx.bFrameFinish);
            }
        }
    }

    #[test]
    fn test_chapter_7_frame_finalization() {
        {
            {
                let mut ppDst = [std::ptr::null_mut(); 3];
                let mut dst_info = SBufferInfo::default();
                assert!(!CheckAndFinishLastPic(
                    &mut SWelsDecoderContext::new_boxed(),
                    &mut ppDst,
                    &mut dst_info
                ));
                // The absent layer is what the function refuses on.
                assert_eq!(
                    DecodeFrameConstruction(
                        &mut SWelsDecoderContext::new_boxed(),
                        None,
                        &mut ppDst,
                        &mut dst_info
                    ),
                    ERR_INFO_INVALID_PTR
                );
                WelsDecodeAccessUnitEnd(&mut SWelsDecoderContext::new_boxed());

                let mut stat = SDecoderStatistics::default();
                let mut sps = SSps::default();
                sps.iSpsId = 3;
                sps.uiProfileIdc = 66;
                sps.uiLevelIdc = 31;
                let mut pps = SPps::default();
                pps.iPpsId = 5;

                UpdateDecoderStatisticsForActiveParaset(Some(&mut stat), Some(&sps), Some(&pps));
                assert_eq!(stat.iCurrentActiveSpsId, 3);
                assert_eq!(stat.iCurrentActivePpsId, 5);
                assert_eq!(stat.uiProfile, 66);
                assert_eq!(stat.uiLevel, 31);
            }
        }
    }

    /// `ResetCurrentAccessUnit`'s rotation moves the access unit's slots, so the node
    /// indices naming the current slice header have to move with it. Without the remap
    /// the index keeps naming slot 0, which the rotation has just filled with the next
    /// access unit's NAL, and readers get a slice header one access unit ahead of the
    /// picture it describes.
    ///
    /// The shape here is one decoded slice at slot 0, the successor AU's already-parsed
    /// NAL at slot 1, `uiActualUnitsNum` 1 and `uiAvailUnitsNum` 2.
    #[test]
    fn the_au_rotation_carries_the_two_node_indices_with_it() {
        use crate::decoder::decoder_context::slice_header_of;

        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.access_unit = Some(SAccessUnit::with_nodes(4));
        {
            let au = cur_au(&mut ctx.access_unit).unwrap();
            let decoded = &mut au
                .node_mut(0)
                .unwrap()
                .sNalData
                .sVclNal
                .sSliceHeaderExt
                .sSliceHeader;
            decoded.eSliceType = B_SLICE;
            decoded.iPicOrderCntLsb = 41;
            let successor = &mut au
                .node_mut(1)
                .unwrap()
                .sNalData
                .sVclNal
                .sSliceHeaderExt
                .sSliceHeader;
            successor.eSliceType = P_SLICE;
            successor.iPicOrderCntLsb = 99;
            au.uiActualUnitsNum = 1;
            au.uiAvailUnitsNum = 2;
        }
        ctx.slice_hdr_nal = Some(0);

        ResetCurrentAccessUnit(&mut ctx);

        assert_eq!(
            slice_header_of(&ctx).map(|sh| (sh.eSliceType, sh.iPicOrderCntLsb)),
            Some((B_SLICE, 41)),
            "the decoded slice's header, not the successor AU's"
        );
        assert_eq!(ctx.slice_hdr_nal, Some(1), "the index followed its node");
        assert_eq!(
            cur_au(&mut ctx.access_unit)
                .and_then(|au| au.node(0))
                .map(|n| n
                    .sNalData
                    .sVclNal
                    .sSliceHeaderExt
                    .sSliceHeader
                    .iPicOrderCntLsb),
            Some(99),
            "slot 0 is the successor's, which is the point of the rotation"
        );
    }

    /// The same rule for [`ForceResetCurrentAccessUnit`], the error path's rotation,
    /// driven from `uiEndPos` instead of `uiActualUnitsNum`.
    #[test]
    fn the_error_path_rotation_carries_them_too() {
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.access_unit = Some(SAccessUnit::with_nodes(4));
        {
            let au = cur_au(&mut ctx.access_unit).unwrap();
            au.node_mut(0).unwrap().uiTimeStamp = 10;
            au.node_mut(2).unwrap().uiTimeStamp = 12;
            au.uiEndPos = 1;
            au.uiAvailUnitsNum = 3;
        }
        ctx.slice_hdr_nal = Some(0);

        let SWelsDecoderContext {
            access_unit,
            slice_hdr_nal,
            ..
        } = &mut *ctx;
        ForceResetCurrentAccessUnit(cur_au(access_unit).unwrap(), slice_hdr_nal);

        // The one swap is (2, 0): `uiSucAuIdx` starts at `uiEndPos + 1` = 2 and
        // `uiCurAuIdx` at 0, and the loop stops at `uiAvailUnitsNum` = 3.
        assert_eq!(ctx.slice_hdr_nal, Some(2));
        assert_eq!(
            cur_au(&mut ctx.access_unit)
                .and_then(|au| au.node(0))
                .map(|n| n.uiTimeStamp),
            Some(12)
        );
    }

    /// `AllocPicBuffOnNewSeqBegin` takes the active SPS, or else the first initialized
    /// entry of `sSpsBuffer`. `WelsDecodeInitAccessUnitStart` writes `active_sps` from
    /// the start NAL's slice header before it runs, so in decoding the first arm is
    /// always taken; this exercises the fallback scan directly.
    #[test]
    fn the_fallback_scan_takes_the_first_initialized_sps() {
        use crate::decoder::decoder_context::SpsRef;

        let mut ctx = SWelsDecoderContext::new_boxed();
        assert!(
            ctx.active_sps.is_none(),
            "the context is born with no active SPS"
        );

        // Entries 0 and 1 are the zeroed buffer; 2 is the first one a `ParseSps` has
        // filled. `uiTotalMbCount > 0` is the initialized test.
        ctx.sSpsPpsCtx.sSpsBuffer[2].iSpsId = 2;
        ctx.sSpsPpsCtx.sSpsBuffer[2].iMbWidth = 5;
        ctx.sSpsPpsCtx.sSpsBuffer[2].iMbHeight = 3;
        ctx.sSpsPpsCtx.sSpsBuffer[2].uiTotalMbCount = 15;
        // A later entry, to show the scan stops at the first rather than the last.
        ctx.sSpsPpsCtx.sSpsBuffer[7].iSpsId = 7;
        ctx.sSpsPpsCtx.sSpsBuffer[7].uiTotalMbCount = 99;

        // `CreatePicBuff` returns `None` on a bare context with zero dimensions, so
        // `SyncPictureResolutionExt` returns 1 at its own guard — after the scan has run
        // and stored its answer, the step under test.
        let _ = AllocPicBuffOnNewSeqBegin(&mut ctx);
        assert_eq!(
            ctx.active_sps,
            Some(SpsRef {
                id: 2,
                subset: false
            })
        );

        // With nothing initialized the scan finds nothing.
        let mut empty = SWelsDecoderContext::new_boxed();
        assert_eq!(AllocPicBuffOnNewSeqBegin(&mut empty), ERR_INFO_INVALID_PTR);
        assert!(empty.active_sps.is_none());
    }

    #[test]
    fn test_parse_slice_header_syntaxs_no_access_unit() {
        {
            {
                // No access unit in flight, so no NAL to read a header out of.
                let mut cursor = BsCursor::default();
                let mut ctx = SWelsDecoderContext::new_boxed();
                let res = ParseSliceHeaderSyntaxs(&mut ctx, 0, &mut cursor, false);
                assert_eq!(res, ERR_INFO_INVALID_PTR);
            }
        }
    }

    #[test]
    fn test_raw_data_wrap_is_clean() {
        let mut ctx = SWelsDecoderContext::new_boxed();
        assert!(raw_data_wrap_is_clean(&ctx, 64), "no access unit is clean");

        let mut au = SAccessUnit::with_nodes(4);
        au.uiAvailUnitsNum = 0;
        ctx.access_unit = Some(au);
        assert!(raw_data_wrap_is_clean(&ctx, 64), "0 avail units is clean");

        let au = ctx.access_unit.as_mut().unwrap();
        au.uiAvailUnitsNum = 1;
        let buf = [0xffu8; 32];
        au.nal_units[0].sNalData.sVclNal.sSliceBitsRead.start = 8;
        au.nal_units[0].sNalData.sVclNal.sSliceBitsRead.cursor = BsCursor::init(&buf, 128).unwrap();

        // Wrap would overwrite bytes [0..16], which includes start = 8: dirty
        assert!(!raw_data_wrap_is_clean(&ctx, 16));
        // Wrap with new_bytes <= 8: start = 8 is not overwritten: clean
        assert!(raw_data_wrap_is_clean(&ctx, 8));
        assert!(raw_data_wrap_is_clean(&ctx, 4));
    }

    #[test]
    fn test_wels_decode_bs_rejects_wrap_into_queued_slice() {
        // C++ test: DecoderParseSyntaxTest.WelsDecodeBsRejectsWrapIntoQueuedSlice
        let mut ctx = SWelsDecoderContext::new_boxed();
        WelsInitStaticMemory(&mut ctx);
        assert_eq!(WelsOpenDecoder(&mut ctx), ERR_NONE);

        let mut au = SAccessUnit::with_nodes(4);
        let buf = [0x42u8; 16];
        au.nal_units[0].sNalData.sVclNal.sSliceBitsRead.start = 8;
        au.nal_units[0].sNalData.sVclNal.sSliceBitsRead.cursor = BsCursor::init(&buf, 128).unwrap();
        au.uiAvailUnitsNum = 1;
        ctx.access_unit = Some(au);

        // Position write cursor near the buffer end to force a wrap
        let mut raw = RawDataBuffer::try_new_zeroed(64).unwrap();
        let mut filler = [0u8; 62];
        filler[8..16].copy_from_slice(&[0x5a; 8]);
        raw.append_raw(&filler);
        ctx.sRawData = raw;

        let k_filler: [u8; 16] = [0, 0, 0, 1, 0x0c, 0x80, 0, 0, 0, 1, 0x0c, 0x80, 0, 0, 0, 1];
        let mut dst = [std::ptr::null_mut(); 3];
        let mut dst_info = SBufferInfo::default();
        let ret = WelsDecodeBs(
            &mut ctx,
            &k_filler,
            k_filler.len() as i32,
            &mut dst,
            &mut dst_info,
            std::ptr::null_mut(),
        );

        assert_ne!(ret & dsOutOfMemory, 0);
        // The queued slice reader start offset and its bytes in sRawData were not overwritten
        let au = ctx.access_unit.as_ref().unwrap();
        assert_eq!(au.nal_units[0].sNalData.sVclNal.sSliceBitsRead.start, 8);
        assert_eq!(&ctx.sRawData.window_from(8)[..8], &[0x5a; 8]);
    }

    #[test]
    fn test_reset_current_access_unit_bounds_guards() {
        let mut ctx = SWelsDecoderContext::new_boxed();
        let mut au = SAccessUnit::with_nodes(4);

        // Case 1: kuiActualNum > kuiAvailNum (counter mismatch)
        au.uiActualUnitsNum = 5;
        au.uiAvailUnitsNum = 3;
        ctx.access_unit = Some(au);
        ctx.bAuReadyFlag = true;

        ResetCurrentAccessUnit(&mut ctx);
        assert!(!ctx.bAuReadyFlag);
        let au = ctx.access_unit.as_ref().unwrap();
        assert_eq!(au.uiActualUnitsNum, 0);
        assert_eq!(au.uiAvailUnitsNum, 0);

        // Case 2: kuiAvailNum > nal_units.len() (capacity overflow)
        let mut au = SAccessUnit::with_nodes(4);
        au.uiActualUnitsNum = 2;
        au.uiAvailUnitsNum = 10; // > 4
        ctx.access_unit = Some(au);

        ResetCurrentAccessUnit(&mut ctx);
        let au = ctx.access_unit.as_ref().unwrap();
        assert_eq!(au.uiActualUnitsNum, 0);
        assert_eq!(au.uiAvailUnitsNum, 0);

        // Case 3: normal in-bounds swap
        let mut au = SAccessUnit::with_nodes(4);
        au.nal_units[0].sNalHeaderExt.sNalUnitHeader.uiNalRefIdc = 1;
        au.nal_units[1].sNalHeaderExt.sNalUnitHeader.uiNalRefIdc = 2;
        au.nal_units[2].sNalHeaderExt.sNalUnitHeader.uiNalRefIdc = 3;
        au.uiActualUnitsNum = 1;
        au.uiAvailUnitsNum = 3; // left = 2, total = 3 <= 4
        ctx.access_unit = Some(au);

        ResetCurrentAccessUnit(&mut ctx);
        let au = ctx.access_unit.as_ref().unwrap();
        assert_eq!(au.uiActualUnitsNum, 2);
        assert_eq!(au.uiAvailUnitsNum, 2);
        // Node 1 swapped to 0 (idc 2), Node 2 swapped to 1 (idc 3)
        assert_eq!(au.nal_units[0].sNalHeaderExt.sNalUnitHeader.uiNalRefIdc, 2);
        assert_eq!(au.nal_units[1].sNalHeaderExt.sNalUnitHeader.uiNalRefIdc, 3);
    }

    #[test]
    fn test_alloc_pic_buff_uses_max_layer_resolution() {
        let mut ctx = SWelsDecoderContext::new_boxed();
        // Base layer SPS 0: 1x1 MB (16x16)
        ctx.sSpsPpsCtx.sSpsBuffer[0].iSpsId = 0;
        ctx.sSpsPpsCtx.sSpsBuffer[0].iMbWidth = 1;
        ctx.sSpsPpsCtx.sSpsBuffer[0].iMbHeight = 1;
        ctx.sSpsPpsCtx.sSpsBuffer[0].uiTotalMbCount = 1;
        ctx.sSpsPpsCtx.bSpsAvailFlags[0] = true;

        // Spatial enhancement Subset SPS 0: 4x3 MB (64x48)
        ctx.sSpsPpsCtx.sSubsetSpsBuffer[0].sSps.iSpsId = 0;
        ctx.sSpsPpsCtx.sSubsetSpsBuffer[0].sSps.iMbWidth = 4;
        ctx.sSpsPpsCtx.sSubsetSpsBuffer[0].sSps.iMbHeight = 3;
        ctx.sSpsPpsCtx.sSubsetSpsBuffer[0].sSps.uiTotalMbCount = 12;
        ctx.sSpsPpsCtx.bSubspsAvailFlags[0] = true;

        ctx.active_sps = Some(SpsRef {
            id: 0,
            subset: false,
        });
        ctx.sSpsPpsCtx.pActiveLayerSps[0] = Some(SpsRef {
            id: 0,
            subset: false,
        });
        ctx.sSpsPpsCtx.pActiveLayerSps[1] = Some(SpsRef {
            id: 0,
            subset: true,
        });

        assert_eq!(AllocPicBuffOnNewSeqBegin(&mut ctx), ERR_NONE);
        assert_eq!(ctx.iImgWidthInPixel, 64);
        assert_eq!(ctx.iImgHeightInPixel, 48);
        let dq = ctx.pDqLayersList.as_ref().unwrap();
        assert_eq!(dq.grid.dims().mb_width(), 4);
        assert_eq!(dq.grid.dims().mb_height(), 3);
    }

    #[test]
    fn test_derive_poc_type_0_wrap_min_field_and_mmco5() {
        let mut sps = SSps::default();
        sps.uiPocType = 0;
        sps.iLog2MaxPocLsb = 4; // MaxPicOrderCntLsb = 16
        let mut info = crate::decoder::decoder_context::SWelsLastDecPicInfo::default();
        let mut sh = SSliceHeader::default();

        // IDR: POC = 0.
        sh.iPicOrderCntLsb = 0;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, true, 3, &mut info),
            (0, 0, 0)
        );
        FinishPictureOrderCount(&mut info);

        // Step within MaxPicOrderCntLsb / 2 (8): ref frame at lsb = 6 => poc = 6.
        sh.iPicOrderCntLsb = 6;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 2, &mut info),
            (6, 6, 6)
        );
        FinishPictureOrderCount(&mut info);

        // Ref frame at lsb = 12, negative delta_bottom = -1 => top = 12, bottom = 11, frame = 11.
        sh.iPicOrderCntLsb = 12;
        sh.iDeltaPicOrderCntBottom = -1;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 2, &mut info),
            (12, 11, 11)
        );
        FinishPictureOrderCount(&mut info);
        sh.iDeltaPicOrderCntBottom = 0;

        // Forward wrap across 16: prev_lsb = 12, poc_lsb = 2 => diff = 10 >= 8 => msb = 16, poc = 18.
        // Non-ref picture does NOT update prev_lsb / prev_msb.
        sh.iPicOrderCntLsb = 2;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 0, &mut info),
            (18, 18, 18)
        );
        FinishPictureOrderCount(&mut info);
        assert_eq!(
            (info.iPrevPicOrderCntMsb, info.iPrevPicOrderCntLsb),
            (0, 12)
        );

        // Commit the wrap on a ref picture at lsb = 2 => msb = 16, poc = 18.
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 2, &mut info),
            (18, 18, 18)
        );
        FinishPictureOrderCount(&mut info);
        assert_eq!(
            (info.iPrevPicOrderCntMsb, info.iPrevPicOrderCntLsb),
            (16, 2)
        );

        // Backward wrap: prev_lsb = 2, poc_lsb = 14 => (14 - 2) = 12 > 8 => msb = 0, poc = 14.
        sh.iPicOrderCntLsb = 14;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 0, &mut info),
            (14, 14, 14)
        );
        FinishPictureOrderCount(&mut info);

        // Ref picture at lsb = 6 with MMCO 5 => during decode poc = 22, after MMCO 5 prev resets to (0, 0).
        sh.iPicOrderCntLsb = 6;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 2, &mut info),
            (22, 22, 22)
        );
        info.bLastHasMmco5 = true;
        FinishPictureOrderCount(&mut info);
        info.bLastHasMmco5 = false;
        assert_eq!((info.iPrevPicOrderCntMsb, info.iPrevPicOrderCntLsb), (0, 0));

        // Non-ref B picture right after MMCO 5 at lsb = 14 => wraps below 0 to -2, and
        // preserves bPrevRefHasMmco5 for the next picture.
        sh.iPicOrderCntLsb = 14;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 0, &mut info),
            (-2, -2, -2)
        );
        FinishPictureOrderCount(&mut info);
        assert!(info.bPrevRefHasMmco5);
    }

    #[test]
    fn test_derive_poc_type_1_large_offsets_wrap_and_mmco5() {
        let mut sps = SSps::default();
        sps.uiPocType = 1;
        sps.uiLog2MaxFrameNum = 4; // MaxFrameNum = 16
        sps.iNumRefFramesInPocCycle = 2;
        sps.iOffsetForRefFrame[0] = 300; // > i8::MAX
        sps.iOffsetForRefFrame[1] = 500; // cycle delta = 800
        sps.iOffsetForNonRefPic = -150;
        sps.iOffsetForTopToBottomField = 1;

        let mut info = crate::decoder::decoder_context::SWelsLastDecPicInfo::default();
        let mut sh = SSliceHeader::default();

        // IDR (frame_num = 0): expected = 0 => top = 0, bottom = 1, frame = 0.
        sh.iFrameNum = 0;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, true, 3, &mut info),
            (0, 1, 0)
        );
        FinishPictureOrderCount(&mut info);

        // Ref frame_num = 1: abs_fn = 1 => cycle 0, idx 0 => expected = 300.
        sh.iFrameNum = 1;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 2, &mut info),
            (300, 301, 300)
        );
        FinishPictureOrderCount(&mut info);

        // Non-ref B at frame_num = 2: abs_fn = 2 - 1 = 1 => expected = 300 + (-150) = 150.
        sh.iFrameNum = 2;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 0, &mut info),
            (150, 151, 150)
        );
        FinishPictureOrderCount(&mut info);

        // Jump to frame_num = 15 (ref), then wrap to frame_num = 1 (ref => abs_fn = 17):
        // (17 - 1) / 2 = 8 cycles * 800 + offset[0] (300) = 6700.
        sh.iFrameNum = 15;
        let _ = DerivePictureOrderCount(&sps, &sh, false, 2, &mut info);
        FinishPictureOrderCount(&mut info);

        sh.iFrameNum = 1;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 2, &mut info),
            (6700, 6701, 6700)
        );
        // Apply MMCO 5 on this picture => resets FrameNumOffset and prevFrameNum to 0.
        info.bLastHasMmco5 = true;
        FinishPictureOrderCount(&mut info);
        info.bLastHasMmco5 = false;

        sh.iFrameNum = 1;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 2, &mut info),
            (300, 301, 300)
        );
    }

    #[test]
    fn test_derive_poc_type_2_wrap_and_mmco5() {
        let mut sps = SSps::default();
        sps.uiPocType = 2;
        sps.uiLog2MaxFrameNum = 4; // MaxFrameNum = 16
        let mut info = crate::decoder::decoder_context::SWelsLastDecPicInfo::default();
        let mut sh = SSliceHeader::default();

        // IDR: tempPicOrderCnt = 0.
        sh.iFrameNum = 0;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, true, 3, &mut info),
            (0, 0, 0)
        );
        FinishPictureOrderCount(&mut info);

        // Non-ref frame_num = 1 => 2*(0 + 1) - 1 = 1.
        sh.iFrameNum = 1;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 0, &mut info),
            (1, 1, 1)
        );
        FinishPictureOrderCount(&mut info);

        // Ref frame_num = 15 => 2*15 = 30.
        sh.iFrameNum = 15;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 2, &mut info),
            (30, 30, 30)
        );
        FinishPictureOrderCount(&mut info);

        // Wrap to ref frame_num = 0 => FrameNumOffset = 16 => 2*(16 + 0) = 32.
        sh.iFrameNum = 0;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 2, &mut info),
            (32, 32, 32)
        );
        info.bLastHasMmco5 = true;
        FinishPictureOrderCount(&mut info);
        info.bLastHasMmco5 = false;

        // After MMCO 5, ref frame_num = 1 => FrameNumOffset = 0 => 2*(0 + 1) = 2.
        sh.iFrameNum = 1;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 2, &mut info),
            (2, 2, 2)
        );
    }

    #[test]
    fn test_needs_picture_reordering_admits_poc_type_1() {
        let mut sps = SSps::default();
        sps.uiProfileIdc = 100; // High
        sps.uiPocType = 0;
        assert!(NeedsPictureReordering(&sps));

        sps.uiPocType = 1;
        assert!(NeedsPictureReordering(&sps));

        sps.uiPocType = 2;
        assert!(!NeedsPictureReordering(&sps));

        sps.uiPocType = 1;
        sps.uiProfileIdc = 66; // Baseline
        assert!(!NeedsPictureReordering(&sps));
    }

    #[test]
    fn test_temporal_scaling_and_implicit_weights_do_not_overflow_on_wide_pocs() {
        use crate::decoder::picture::SPicture;

        let mut pic0 = SPicture::default();
        pic0.iFramePoc = i32::MIN + 10;
        pic0.bUsedAsRef = true;

        let mut pic1 = SPicture::default();
        pic1.iFramePoc = i32::MAX - 10;
        pic1.bUsedAsRef = true;

        let pool = crate::decoder::pic_queue::PicPool::over(vec![
            Some(Box::new(pic0)),
            Some(Box::new(pic1)),
        ]);
        let (s0, s1) = (Some(pool.id(0)), Some(pool.id(1)));

        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(pool);
        ctx.sSpsPpsCtx.sPpsBuffer[0].iPpsId = 0;
        ctx.sSpsPpsCtx.sPpsBuffer[0].uiWeightedBipredIdc = 2;
        ctx.sSpsPpsCtx.bPpsAvailFlags[0] = true;
        ctx.sRefPic.pRefList[LIST_0][0] = s0;
        ctx.sRefPic.pRefList[LIST_1][0] = s1;
        ctx.sRefPic.uiRefCount = [1, 1];

        let mut dq = Box::new(DqLayerState::for_grid(MbDims::none()));
        dq.bUseWeightedBiPredIdc = true;
        dq.sPredWeightTable = Some(SPredWeightTable::default());
        {
            let sh = &mut dq.sLayerInfo.sSliceInLayer.sSliceHeaderExt.sSliceHeader;
            sh.pps_id = Some(0);
            sh.iDirectSpatialMvPredFlag = 0;
            sh.uiRefCount = [1, 1];
            sh.iPicOrderCnt = 100; // `100 - (i32::MIN + 10)` exceeds `i32::MAX`
        }

        ComputeColocatedTemporalScaling(&mut ctx, Some(&mut *dq));
        assert_eq!(dq.sLayerInfo.sSliceInLayer.iMvScale[LIST_0][0], 256);

        CreateImplicitWeightTable(&mut ctx, Some(&mut *dq));
        assert_eq!(
            dq.sPredWeightTable.as_ref().unwrap().iImplicitWeight[0][0],
            0
        );
    }

    #[test]
    fn test_derive_poc_clamps_above_reordering_empty_slot_sentinel() {
        let mut info = crate::decoder::decoder_context::SWelsLastDecPicInfo::default();

        // POC type 0: IDR with `delta_pic_order_cnt_bottom == IMinInt32` must not land on `IMinInt32`.
        let mut sps0 = SSps::default();
        sps0.uiPocType = 0;
        sps0.iLog2MaxPocLsb = 4;
        let mut sh0 = SSliceHeader::default();
        sh0.iDeltaPicOrderCntBottom = IMinInt32;
        let (top0, bottom0, poc0) = DerivePictureOrderCount(&sps0, &sh0, true, 3, &mut info);
        assert_eq!((top0, bottom0, poc0), (0, IMinInt32 + 1, IMinInt32 + 1));
        assert!(poc0 > IMinInt32);

        // POC type 1: saturating negative sum below `i32::MIN` must stay `> IMinInt32`
        // so `ReleaseBufferedReadyPictureReorder` can always emit/flush the frame.
        let mut sps1 = SSps::default();
        sps1.uiPocType = 1;
        sps1.uiLog2MaxFrameNum = 4;
        sps1.iOffsetForNonRefPic = i32::MIN;
        let mut sh1 = SSliceHeader::default();
        sh1.iDeltaPicOrderCnt = [-100, -100];
        let (top1, bottom1, poc1) = DerivePictureOrderCount(&sps1, &sh1, false, 0, &mut info);
        assert_eq!(
            (top1, bottom1, poc1),
            (IMinInt32 + 1, IMinInt32 + 1, IMinInt32 + 1)
        );
        assert!(poc1 > IMinInt32);
    }

    #[test]
    fn test_reused_prefetched_pdec_derives_poc_fills_gaps_and_reprefetches_claimed_slot() {
        let pool = CreatePicBuff(false, 4, 16, 16).unwrap();
        let (id0, id1, id2, id3) = (pool.id(0), pool.id(1), pool.id(2), pool.id(3));

        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(pool);
        ctx.pParam.bParseOnly = true;
        ctx.pParam.eEcActiveIdc = ERROR_CON_DISABLE;
        let sps_ref = Some(SpsRef {
            id: 0,
            subset: false,
        });
        ctx.active_sps = sps_ref;
        ctx.active_pps = Some(0);
        {
            let sps = &mut ctx.sSpsPpsCtx.sSpsBuffer[0];
            sps.iSpsId = 0;
            sps.uiPocType = 2;
            sps.uiLog2MaxFrameNum = 4;
            sps.bGapsInFrameNumValueAllowedFlag = true;
            sps.iNumRefFrames = 3;
            sps.iMbWidth = 1;
            sps.iMbHeight = 1;
            sps.uiTotalMbCount = 1;
        }
        ctx.sSpsPpsCtx.bSpsAvailFlags[0] = true;
        ctx.sSpsPpsCtx.sPpsBuffer[0].iPpsId = 0;
        ctx.sSpsPpsCtx.bPpsAvailFlags[0] = true;

        // Seed `id0` as short-term reference `frame_num == 0`.
        if let Some(p0) = ctx.pPicBuff.as_deref_mut().and_then(|p| p.slot_mut(id0)) {
            p0.iFrameNum = 0;
            p0.iFramePoc = 0;
        }
        crate::decoder::manage_dec_ref::AddShortTermToList(&mut ctx, false, Some(id0));
        ctx.pLastDecPicInfo.iPrevFrameNum = 0;
        ctx.pLastDecPicInfo.iPrevPocFrameNum = 0;
        // Simulate an aborted picture that left `pDec == Some(id1)` with `iTotalNumMbRec == 0`
        // and a stale `iCurFramePoc`.
        ctx.pDec = Some(id1);
        ctx.iTotalNumMbRec = 0;
        ctx.pLastDecPicInfo.iCurFramePoc = 999;

        ctx.pDqLayersList = Some(Box::new(DqLayerState::for_grid(MbDims::new(1, 1))));
        let mut au = Box::new(SAccessUnit::default());
        let mut nal = SNalUnit::default();
        nal.sNalHeaderExt.sNalUnitHeader.eNalUnitType = NAL_UNIT_CODED_SLICE;
        nal.sNalHeaderExt.sNalUnitHeader.uiNalRefIdc = 2;
        nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader.sps_ref = sps_ref;
        nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader.pps_id = Some(0);
        nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader.iFrameNum = 3;
        nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader.iMbWidth = 1;
        nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader.iMbHeight = 1;
        au.nal_units.push(Box::new(nal));
        au.uiAvailUnitsNum = 1;
        au.uiStartPos = 0;
        au.uiEndPos = 0;
        ctx.access_unit = Some(au);

        let mut dst = [std::ptr::null_mut(); 3];
        let mut dst_info = SBufferInfo::default();
        let _ = DecodeCurrentAccessUnit(&mut ctx, &mut dst, &mut dst_info);

        // Missing frames 1 and 2 must be generated into `id1` and `id2` with POCs 2 and 4,
        // and the incoming frame 3 must re-prefetch `id3` and derive POC 6 (not stale 999).
        assert_eq!(ctx.sRefPic.uiShortRefCount[LIST_0], 3);
        let pool_ref = ctx.pPicBuff.as_deref().unwrap();
        assert_eq!(pool_ref.slot(id1).unwrap().iFrameNum, 1);
        assert_eq!(pool_ref.slot(id1).unwrap().iFramePoc, 2);
        assert_eq!(pool_ref.slot(id2).unwrap().iFrameNum, 2);
        assert_eq!(pool_ref.slot(id2).unwrap().iFramePoc, 4);
        assert_eq!(pool_ref.slot(id3).unwrap().iFramePoc, 6);
        assert_ne!(ctx.pLastDecPicInfo.iCurFramePoc, 999);
    }
}
