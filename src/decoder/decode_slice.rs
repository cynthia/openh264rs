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
#![deny(unsafe_code)]
#![forbid(unsafe_code)]

use crate::decoder::bit_stream::BsReader;
use crate::decoder::decoder_context::{
    PicRefs, SRefPic, SliceCtx, active_pps, active_sps, cur_au, pps_of, ref_id, slice_split,
};
use crate::decoder::pic_queue::RefSlot;
use crate::safe::bits::BsCursor;

// ============================================================================
// Constants & Error Codes
// ============================================================================

use crate::decoder::error_code::*;

pub use crate::common::macros::{WELS_CLIP3, WELS_MIN};

// Reference List Indices
pub const LIST_0: usize = 0;
pub const LIST_1: usize = 1;
pub const LIST_A: usize = 2;
pub const MV_A: usize = 2;

// Macroblock Types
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
pub const I_PCM_MB_SIZE_IN_BYTE: usize = 16 * 16 + 2 * (8 * 8);
pub const MB_TYPE_INTRA_BL: u32 = 0x00000400;
pub const MB_TYPE_DIRECT: u32 = 0x00000800;
pub const MB_TYPE_P0L0: u32 = 0x00001000;
pub const MB_TYPE_P1L0: u32 = 0x00002000;
pub const MB_TYPE_P0L1: u32 = 0x00004000;
pub const MB_TYPE_P1L1: u32 = 0x00008000;
pub const MB_TYPE_L0: u32 = MB_TYPE_P0L0 | MB_TYPE_P1L0;
pub const MB_TYPE_L1: u32 = MB_TYPE_P0L1 | MB_TYPE_P1L1;

pub const SUB_MB_TYPE_8x8: u32 = 0x00000001;
pub const SUB_MB_TYPE_8x4: u32 = 0x00000002;
pub const SUB_MB_TYPE_4x8: u32 = 0x00000004;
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

#[inline(always)]
pub fn IS_INTRA4x4(mb_type: u32) -> bool {
    mb_type == MB_TYPE_INTRA4x4
}

#[inline(always)]
pub fn IS_INTRA8x8(mb_type: u32) -> bool {
    mb_type == MB_TYPE_INTRA8x8
}

#[inline(always)]
pub fn IS_INTRANxN(mb_type: u32) -> bool {
    mb_type == MB_TYPE_INTRA4x4 || mb_type == MB_TYPE_INTRA8x8
}

#[inline(always)]
pub fn IS_INTRA16x16(mb_type: u32) -> bool {
    mb_type == MB_TYPE_INTRA16x16
}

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
pub fn IS_INTER_16x8(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_16x8) != 0
}

#[inline(always)]
pub fn IS_INTER_8x16(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_8x16) != 0
}

#[inline(always)]
pub fn IS_DIRECT(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_DIRECT) != 0
}

#[inline(always)]
pub fn IS_Inter_8x8(mb_type: u32) -> bool {
    (mb_type & (MB_TYPE_8x8 | MB_TYPE_8x8_REF0)) != 0
}

#[inline(always)]
pub fn IS_TYPE_L0(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_L0) != 0
}

#[inline(always)]
pub fn IS_TYPE_L1(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_L1) != 0
}

#[inline(always)]
pub fn IS_DIR(a: u32, part: usize, list: usize) -> bool {
    (a & (MB_TYPE_P0L0 << (part + 2 * list))) != 0
}

#[inline(always)]
pub fn IS_SUB_8x8(sub_type: u32) -> bool {
    (sub_type & SUB_MB_TYPE_8x8) != 0
}

#[inline(always)]
pub fn IS_SUB_8x4(sub_type: u32) -> bool {
    (sub_type & SUB_MB_TYPE_8x4) != 0
}

#[inline(always)]
pub fn IS_SUB_4x8(sub_type: u32) -> bool {
    (sub_type & SUB_MB_TYPE_4x8) != 0
}

#[inline(always)]
pub fn IS_SUB_4x4(sub_type: u32) -> bool {
    (sub_type & SUB_MB_TYPE_4x4) != 0
}

// Residual Properties
pub const I16_LUMA_DC: i32 = 1;
pub const I16_LUMA_AC: i32 = 2;
#[allow(dead_code)]
pub const CHROMA_DC_U: i32 = 7;
#[allow(dead_code)]
pub const CHROMA_DC_V: i32 = 8;
pub const CHROMA_AC_U: i32 = 9;
pub const CHROMA_AC_V: i32 = 10;
pub const LUMA_DC_AC_INTRA: i32 = 11;
pub const LUMA_DC_AC_INTER: i32 = 12;
#[allow(dead_code)]
pub const CHROMA_DC_U_INTER: i32 = 13;
#[allow(dead_code)]
pub const CHROMA_DC_V_INTER: i32 = 14;
pub const CHROMA_AC_U_INTER: i32 = 15;
pub const CHROMA_AC_V_INTER: i32 = 16;
pub const LUMA_DC_AC_INTRA_8: i32 = 17;
pub const LUMA_DC_AC_INTER_8: i32 = 18;

pub const C_PRED_DC: u8 = 0;
pub const MAX_PRED_MODE_ID_CHROMA: i32 = 3;

// ============================================================================
// Lookup Tables
// ============================================================================

pub static g_kuiScan4: [u8; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

pub use crate::common::common_tables::{
    g_kuiCache30ScanIdx, g_kuiCache30ScanIdx as g_kCache30ScanIdx, g_kuiCache48CountScan4Idx,
    g_kuiCache48CountScan4Idx as g_kuiScan8, g_kuiChromaQpTable, g_kuiDequantCoeff,
    g_kuiMbCountScan4Idx,
};

pub static g_kCacheNzcScanIdx: [u8; 27] = [
    9, 10, 17, 18, 11, 12, 19, 20, 25, 26, 33, 34, 27, 28, 35, 36, 14, 15, 22, 23, 38, 39, 46, 47,
    41, 42, 43,
];

pub static g_kuiZigzagScan: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

pub static g_kuiZigzagScan8x8: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

pub static g_kuiLumaDcZigzagScan: [u8; 16] = [
    0, 16, 32, 128, 48, 64, 80, 96, 144, 160, 176, 192, 112, 208, 224, 240,
];

pub static g_kuiChromaDcScan: [u8; 4] = [0, 16, 32, 48];

pub static g_kuiI16CbpTable: [u8; 6] = [0, 16, 32, 15, 31, 47];

/// `g_kuiMatrixV` — `common_tables.cpp:64`. The 8x8 level-scale matrix (Rec.
/// Table 8-15, generated from equations 8-317/8-318) that
/// `WelsCalcDeqCoeffScalingList` multiplies a custom 8x8 scaling list by, at
/// `decode_slice.cpp:1503`.
pub static g_kuiMatrixV: [[[u8; 8]; 8]; 6] = [
    [
        [20, 19, 25, 19, 20, 19, 25, 19],
        [19, 18, 24, 18, 19, 18, 24, 18],
        [25, 24, 32, 24, 25, 24, 32, 24],
        [19, 18, 24, 18, 19, 18, 24, 18],
        [20, 19, 25, 19, 20, 19, 25, 19],
        [19, 18, 24, 18, 19, 18, 24, 18],
        [25, 24, 32, 24, 25, 24, 32, 24],
        [19, 18, 24, 18, 19, 18, 24, 18],
    ],
    [
        [22, 21, 28, 21, 22, 21, 28, 21],
        [21, 19, 26, 19, 21, 19, 26, 19],
        [28, 26, 35, 26, 28, 26, 35, 26],
        [21, 19, 26, 19, 21, 19, 26, 19],
        [22, 21, 28, 21, 22, 21, 28, 21],
        [21, 19, 26, 19, 21, 19, 26, 19],
        [28, 26, 35, 26, 28, 26, 35, 26],
        [21, 19, 26, 19, 21, 19, 26, 19],
    ],
    [
        [26, 24, 33, 24, 26, 24, 33, 24],
        [24, 23, 31, 23, 24, 23, 31, 23],
        [33, 31, 42, 31, 33, 31, 42, 31],
        [24, 23, 31, 23, 24, 23, 31, 23],
        [26, 24, 33, 24, 26, 24, 33, 24],
        [24, 23, 31, 23, 24, 23, 31, 23],
        [33, 31, 42, 31, 33, 31, 42, 31],
        [24, 23, 31, 23, 24, 23, 31, 23],
    ],
    [
        [28, 26, 35, 26, 28, 26, 35, 26],
        [26, 25, 33, 25, 26, 25, 33, 25],
        [35, 33, 45, 33, 35, 33, 45, 33],
        [26, 25, 33, 25, 26, 25, 33, 25],
        [28, 26, 35, 26, 28, 26, 35, 26],
        [26, 25, 33, 25, 26, 25, 33, 25],
        [35, 33, 45, 33, 35, 33, 45, 33],
        [26, 25, 33, 25, 26, 25, 33, 25],
    ],
    [
        [32, 30, 40, 30, 32, 30, 40, 30],
        [30, 28, 38, 28, 30, 28, 38, 28],
        [40, 38, 51, 38, 40, 38, 51, 38],
        [30, 28, 38, 28, 30, 28, 38, 28],
        [32, 30, 40, 30, 32, 30, 40, 30],
        [30, 28, 38, 28, 30, 28, 38, 28],
        [40, 38, 51, 38, 40, 38, 51, 38],
        [30, 28, 38, 28, 30, 28, 38, 28],
    ],
    [
        [36, 34, 46, 34, 36, 34, 46, 34],
        [34, 32, 43, 32, 34, 32, 43, 32],
        [46, 43, 58, 43, 46, 43, 58, 43],
        [34, 32, 43, 32, 34, 32, 43, 32],
        [36, 34, 46, 34, 36, 34, 46, 34],
        [34, 32, 43, 32, 34, 32, 43, 32],
        [46, 43, 58, 43, 46, 43, 58, 43],
        [34, 32, 43, 32, 34, 32, 43, 32],
    ],
];

/// `TagPartMbInfo` — `codec/decoder/core/inc/wels_common_basis.h:235`.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct SPartMbInfo {
    pub iType: u32,
    pub iPartCount: i8,
    pub iPartWidth: i8,
}

pub static g_ksInterPMbTypeInfo: [SPartMbInfo; 5] = [
    SPartMbInfo {
        iType: MB_TYPE_16x16,
        iPartCount: 1,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x8,
        iPartCount: 2,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x16,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x8,
        iPartCount: 4,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x8_REF0,
        iPartCount: 4,
        iPartWidth: 4,
    },
];

pub static g_ksInterBMbTypeInfo: [SPartMbInfo; 23] = [
    SPartMbInfo {
        iType: MB_TYPE_DIRECT,
        iPartCount: 1,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x16 | MB_TYPE_P0L0,
        iPartCount: 1,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x16 | MB_TYPE_P0L1,
        iPartCount: 1,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x16 | MB_TYPE_P0L0 | MB_TYPE_P0L1,
        iPartCount: 1,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x8 | MB_TYPE_P0L0 | MB_TYPE_P1L0,
        iPartCount: 2,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x16 | MB_TYPE_P0L0 | MB_TYPE_P1L0,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x8 | MB_TYPE_P0L1 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x16 | MB_TYPE_P0L1 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x8 | MB_TYPE_P0L0 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x16 | MB_TYPE_P0L0 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x8 | MB_TYPE_P0L1 | MB_TYPE_P1L0,
        iPartCount: 2,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x16 | MB_TYPE_P0L1 | MB_TYPE_P1L0,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x8 | MB_TYPE_P0L0 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x16 | MB_TYPE_P0L0 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x8 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x16 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0,
        iPartCount: 2,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x16 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x16 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x16 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        iPartCount: 4,
        iPartWidth: 4,
    },
];

/// Table 7.17 — sub-macroblock type values for P slices.
/// `codec/decoder/core/inc/wels_common_basis.h:279`.
pub static g_ksInterPSubMbTypeInfo: [SPartMbInfo; 4] = [
    SPartMbInfo {
        iType: SUB_MB_TYPE_8x8,
        iPartCount: 1,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_8x4,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_4x8,
        iPartCount: 2,
        iPartWidth: 1,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_4x4,
        iPartCount: 4,
        iPartWidth: 1,
    },
];

/// Table 7.18 — sub-macroblock type values for B slices.
/// `codec/decoder/core/inc/wels_common_basis.h:287`.
pub static g_ksInterBSubMbTypeInfo: [SPartMbInfo; 13] = [
    SPartMbInfo {
        iType: MB_TYPE_DIRECT,
        iPartCount: 1,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_8x8 | MB_TYPE_P0L0,
        iPartCount: 1,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_8x8 | MB_TYPE_P0L1,
        iPartCount: 1,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_8x8 | MB_TYPE_P0L0 | MB_TYPE_P0L1,
        iPartCount: 1,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_8x4 | MB_TYPE_P0L0,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_4x8 | MB_TYPE_P0L0,
        iPartCount: 2,
        iPartWidth: 1,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_8x4 | MB_TYPE_P0L1,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_4x8 | MB_TYPE_P0L1,
        iPartCount: 2,
        iPartWidth: 1,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_8x4 | MB_TYPE_P0L0 | MB_TYPE_P0L1,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_4x8 | MB_TYPE_P0L0 | MB_TYPE_P0L1,
        iPartCount: 2,
        iPartWidth: 1,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_4x4 | MB_TYPE_P0L0,
        iPartCount: 4,
        iPartWidth: 1,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_4x4 | MB_TYPE_P0L1,
        iPartCount: 4,
        iPartWidth: 1,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_4x4 | MB_TYPE_P0L0 | MB_TYPE_P0L1,
        iPartCount: 4,
        iPartWidth: 1,
    },
];

// ============================================================================
// Function Pointer Types & Block Structures
// ============================================================================

pub type PWelsDecMbFunc = fn(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    pNalCur: &mut SNalUnit,
    uiEosFlag: &mut u32,
) -> i32;

// ============================================================================
// Core Decoder Structures
// ============================================================================

pub use crate::decoder::parse_mb_syn_cavlc::SWelsNeighAvail;
pub use crate::decoder::slice::EWelsSliceType;

pub use crate::decoder::decoder_core::{DqLayerState, SPredWeightTable};
pub use crate::decoder::nalu::SNalUnit;

pub use crate::decoder::picture::SPicture;

pub use crate::decoder::decoder_context::SWelsDecoderContext;

// ============================================================================
// Core Utility & Scaling Functions
// ============================================================================

pub fn CheckRefPics(ctx: &SliceCtx<'_>) -> bool {
    let mut listCount = 1;
    if ctx.eSliceType == EWelsSliceType::B_SLICE {
        listCount += 1;
    }

    for list in 0..listCount {
        let shortRefCount = ctx.sRefPic.uiShortRefCount[list];
        let pShortList = &ctx.sRefPic.pShortRefList[list];
        for refIdx in 0..shortRefCount {
            if pShortList[refIdx as usize].is_none() {
                return false;
            }
        }
        let longRefCount = ctx.sRefPic.uiLongRefCount[list];
        let pLongList = &ctx.sRefPic.pLongRefList[list];
        for refIdx in 0..longRefCount {
            if pLongList[refIdx as usize].is_none() {
                return false;
            }
        }
    }
    true
}

pub fn ComputeColocatedTemporalScaling(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pRefs: PicRefs<'_>,
    pDec: Option<&SPicture>,
) -> bool {
    {
        if pCurDqLayer
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .iDirectSpatialMvPredFlag
            == 0
        {
            let uiRefCount = pCurDqLayer
                .sLayerInfo
                .sSliceInLayer
                .sSliceHeaderExt
                .sSliceHeader
                .uiRefCount[LIST_0];
            let pic1 = pRefs.resolve(pCtx.ref_id(LIST_1, 0), pDec);
            if let Some(pic1) = pic1 {
                for i in 0..uiRefCount {
                    let pic0 = pRefs.resolve(pCtx.ref_id(LIST_0, i as usize), pDec);
                    if let Some(pic0) = pic0 {
                        let poc0 = pic0.iFramePoc;
                        let poc1 = pic1.iFramePoc;
                        let poc = pCurDqLayer
                            .sLayerInfo
                            .sSliceInLayer
                            .sSliceHeaderExt
                            .sSliceHeader
                            .iPicOrderCnt;
                        let td = ((poc1 as i64) - (poc0 as i64)).clamp(-128, 127) as i32;
                        if td == 0 {
                            pCurDqLayer.sLayerInfo.sSliceInLayer.iMvScale[LIST_0][i as usize] =
                                1 << 8;
                        } else {
                            let tb = ((poc as i64) - (poc0 as i64)).clamp(-128, 127) as i32;
                            let tx = (16384 + (td.abs() >> 1)) / td;
                            pCurDqLayer.sLayerInfo.sSliceInLayer.iMvScale[LIST_0][i as usize] =
                                WELS_CLIP3((tb * tx + 32) >> 6, -1024, 1023) as i16;
                        }
                    }
                }
            }
        }
        true
    }
}

pub fn WelsCalcDeqCoeffScalingList(
    pCtx: &mut SWelsDecoderContext,
    pCurDqLayer: Option<&DqLayerState>,
) -> i32 {
    let (sps_ref, pps_id) = match pCurDqLayer.or(pCtx.pDqLayersList.as_deref()) {
        Some(dq) => (
            dq.sLayerInfo
                .sSliceInLayer
                .sSliceHeaderExt
                .sSliceHeader
                .sps_ref
                .or(pCtx.active_sps),
            dq.sLayerInfo.pps_id.or(pCtx.active_pps),
        ),
        None => (pCtx.active_sps, pCtx.active_pps),
    };
    let ps = &pCtx.sSpsPpsCtx;
    let (Some(sps), Some(pps)) = (active_sps(ps, sps_ref), active_pps(ps, pps_id)) else {
        return ERR_NONE;
    };
    let bPicScaling = pps.bPicScalingMatrixPresentFlag;
    let bAnyScaling = sps.bSeqScalingMatrixPresentFlag || bPicScaling;
    let iPpsId = pps.iPpsId;
    let cache_key = (ps.uiParamSetGeneration, iPpsId, sps_ref);
    let (kList4x4, kList8x8) = if bPicScaling {
        (pps.iScalingList4x4, pps.iScalingList8x8)
    } else {
        (sps.iScalingList4x4, sps.iScalingList8x8)
    };

    if bAnyScaling {
        pCtx.bUseScalingList = true;

        // ITU-T H.264 7.4.1.2.1 / 7.4.2.2: key the dequantization cache by parameter-set
        // generation, PPS id, and SPS ref so a PPS or SPS replaced under the same id
        // rebuilds its scaling-list tables. Departs from upstream
        // `decode_slice.cpp:1490, 1508`.
        if !pCtx.bDequantCoeff4x4Init || pCtx.dequant_cache_key != Some(cache_key) {
            for i in 0..6 {
                for q in 0..52 {
                    for x in 0..16 {
                        let scale4 = kList4x4[i][x] as u32;
                        // ITU-T H.264 8.5.9 / 8.5.12.1: keep full 32-bit product
                        // (reaches 255 * 5888 = 1,501,440 at QP 51). Departs from
                        // upstream `decoder_context.h:506` / `decode_slice.cpp:1500`.
                        pCtx.pDequant_coeff_buffer4x4[i][q][x] =
                            scale4 * (g_kuiDequantCoeff[q][x & 0x07] as u32);
                    }
                    for y in 0..64 {
                        let scale8 = kList8x8[i][y] as u32;
                        pCtx.pDequant_coeff_buffer8x8[i][q][y] =
                            (scale8 * (g_kuiMatrixV[q % 6][y / 8][y % 8] as u32)) as u16;
                    }
                }
            }
            pCtx.bDequantCoeff4x4Init = true;
            pCtx.dequant_cache_key = Some(cache_key);
        }
    } else {
        pCtx.bUseScalingList = false;
    }
    ERR_NONE
}

// ============================================================================
// Neighbor Availability Mapping
// ============================================================================

/// `bConstainedIntraPredFlag`, as a type. (The misspelling is the PPS field's, and the
/// `Constrain0`/`Constrain1` function names'.)
///
/// `Constrain0 = 0` matches the H.264 specification and C OpenH264 enum definitions.
#[repr(u8)]
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub enum IntraPredConstraint {
    /// `bConstainedIntraPredFlag == false` — `WelsFillCacheConstrain0IntraNxN`,
    /// `WelsMapNxNNeighToSampleNormal`, `WelsMap16x16NeighToSampleNormal`.
    #[default]
    Constrain0 = 0,
    /// `bConstainedIntraPredFlag == true` — the `Constrain1` trio.
    Constrain1 = 1,
}

impl IntraPredConstraint {
    /// `pPps->bConstainedIntraPredFlag`, the one `if` this type replaces.
    #[inline]
    pub fn from_flag(bConstainedIntraPredFlag: bool) -> Self {
        if bConstainedIntraPredFlag {
            IntraPredConstraint::Constrain1
        } else {
            IntraPredConstraint::Constrain0
        }
    }

    /// `pCtx->pFillInfoCacheIntraNxNFunc (…)`.
    #[inline]
    pub fn FillCacheIntraNxN(
        self,
        pNeighAvail: &SWelsNeighAvail,
        pNonZeroCount: &mut [u8; 48],
        pIntraPredMode: &mut [i8; 48],
        pCurDqLayer: &DqLayerState,
    ) {
        match self {
            IntraPredConstraint::Constrain0 => {
                crate::decoder::parse_mb_syn_cavlc::WelsFillCacheConstrain0IntraNxN(
                    pNeighAvail,
                    pNonZeroCount,
                    pIntraPredMode,
                    pCurDqLayer,
                )
            }
            IntraPredConstraint::Constrain1 => WelsFillCacheConstrain1IntraNxN(
                pNeighAvail,
                pNonZeroCount,
                pIntraPredMode,
                pCurDqLayer,
            ),
        }
    }

    /// `pCtx->pMapNxNNeighToSampleFunc (…)`.
    #[inline]
    pub fn MapNxNNeighToSample(
        self,
        pNeighAvail: &mut SWelsNeighAvail,
        pSampleAvail: &mut [i32; 30],
    ) {
        match self {
            IntraPredConstraint::Constrain0 => {
                WelsMapNxNNeighToSampleNormal(pNeighAvail, pSampleAvail)
            }
            IntraPredConstraint::Constrain1 => {
                WelsMapNxNNeighToSampleConstrain1(pNeighAvail, pSampleAvail)
            }
        }
    }

    /// `pCtx->pMap16x16NeighToSampleFunc (…)`.
    #[inline]
    pub fn Map16x16NeighToSample(self, pNeighAvail: &mut SWelsNeighAvail, pSampleAvail: &mut u8) {
        match self {
            IntraPredConstraint::Constrain0 => {
                WelsMap16x16NeighToSampleNormal(pNeighAvail, pSampleAvail)
            }
            IntraPredConstraint::Constrain1 => {
                WelsMap16x16NeighToSampleConstrain1(pNeighAvail, pSampleAvail)
            }
        }
    }
}

pub extern "C" fn WelsMapNxNNeighToSampleNormal(
    pNeighAvail: &mut SWelsNeighAvail,
    pSampleAvail: &mut [i32; 30],
) {
    let avail = &*pNeighAvail;
    if avail.iLeftAvail != 0 {
        pSampleAvail[6] = 1;
        pSampleAvail[12] = 1;
        pSampleAvail[18] = 1;
        pSampleAvail[24] = 1;
    }
    if avail.iLeftTopAvail != 0 {
        pSampleAvail[0] = 1;
    }
    if avail.iTopAvail != 0 {
        pSampleAvail[1] = 1;
        pSampleAvail[2] = 1;
        pSampleAvail[3] = 1;
        pSampleAvail[4] = 1;
    }
    if avail.iRightTopAvail != 0 {
        pSampleAvail[5] = 1;
    }
}

pub extern "C" fn WelsMapNxNNeighToSampleConstrain1(
    pNeighAvail: &mut SWelsNeighAvail,
    pSampleAvail: &mut [i32; 30],
) {
    let avail = &*pNeighAvail;
    if avail.iLeftAvail != 0 && IS_INTRA(avail.iLeftType) {
        pSampleAvail[6] = 1;
        pSampleAvail[12] = 1;
        pSampleAvail[18] = 1;
        pSampleAvail[24] = 1;
    }
    if avail.iLeftTopAvail != 0 && IS_INTRA(avail.iLeftTopType) {
        pSampleAvail[0] = 1;
    }
    if avail.iTopAvail != 0 && IS_INTRA(avail.iTopType) {
        pSampleAvail[1] = 1;
        pSampleAvail[2] = 1;
        pSampleAvail[3] = 1;
        pSampleAvail[4] = 1;
    }
    if avail.iRightTopAvail != 0 && IS_INTRA(avail.iRightTopType) {
        pSampleAvail[5] = 1;
    }
}

pub extern "C" fn WelsMap16x16NeighToSampleNormal(
    pNeighAvail: &mut SWelsNeighAvail,
    pSampleAvail: &mut u8,
) {
    let avail = &*pNeighAvail;
    let mut mask: u8 = 0;
    if avail.iLeftAvail != 0 {
        mask |= 1 << 2;
    }
    if avail.iLeftTopAvail != 0 {
        mask |= 1 << 1;
    }
    if avail.iTopAvail != 0 {
        mask |= 1;
    }
    *pSampleAvail = mask;
}

pub extern "C" fn WelsMap16x16NeighToSampleConstrain1(
    pNeighAvail: &mut SWelsNeighAvail,
    pSampleAvail: &mut u8,
) {
    let avail = &*pNeighAvail;
    let mut mask: u8 = 0;
    if avail.iLeftAvail != 0 && IS_INTRA(avail.iLeftType) {
        mask |= 1 << 2;
    }
    if avail.iLeftTopAvail != 0 && IS_INTRA(avail.iLeftTopType) {
        mask |= 1 << 1;
    }
    if avail.iTopAvail != 0 && IS_INTRA(avail.iTopType) {
        mask |= 1;
    }
    *pSampleAvail = mask;
}

// ============================================================================
// Macroblock Reconstruction Functions
// ============================================================================

#[inline]
fn slice_array<T, const N: usize>(slice: &[T], offset: usize) -> Option<&[T; N]> {
    slice.get(offset..offset.checked_add(N)?)?.try_into().ok()
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn inter_add_residual(
    dq: &DqLayerState,
    pDec: &mut SPicture,
    iMbXy: usize,
    mb_x: isize,
    mb_y: isize,
    cbp: u8,
    has_idct4: bool,
    has_idct8: bool,
) {
    let cbp_luma = cbp & 15;
    let cbp_chroma = cbp >> 4;
    let pNzc = dq.grid.nzc.get(iMbXy);
    let tcoeff_idx = if dq.tcoeff_row_reuse { mb_x as usize } else { iMbXy };
    let tcoeff: &[i16; 384] = dq.grid.scaled_tcoeff.get(tcoeff_idx);

    if cbp_luma != 0 {
        let pTransformSize8x8 = *dq.grid.transform_size8x8_flag.get(iMbXy);
        if pTransformSize8x8 {
            if has_idct8 {
                let y0 = mb_y << 4;
                let x0 = mb_x << 4;
                let active = |i: usize, nz: usize| -> bool {
                    (cbp_luma & (1 << i)) != 0
                        && (pNzc[nz] | pNzc[nz + 1] | pNzc[nz + 4] | pNzc[nz + 5]) != 0
                };
                for (row, nz0) in [(0usize, 0usize), (1, 8)] {
                    let i0 = row << 1;
                    let a0 = active(i0, nz0);
                    let a1 = active(i0 + 1, nz0 + 2);
                    if !(a0 || a1) {
                        continue;
                    }
                    let dy = (row << 3) as isize;
                    if a0 && a1 {
                        if let Some(rs2) = slice_array::<i16, 128>(tcoeff, i0 << 6) {
                            crate::decoder::decode_mb_aux::idct_two_res_add_pred8x8(
                                &mut pDec.plane_mut(0).cursor_mut(x0, y0 + dy),
                                rs2,
                            );
                        }
                    } else if a0 {
                        if let Some(rs) = slice_array::<i16, 64>(tcoeff, i0 << 6) {
                            crate::decoder::decode_mb_aux::idct_res_add_pred8x8(
                                &mut pDec.plane_mut(0).cursor_mut(x0, y0 + dy),
                                rs,
                            );
                        }
                    } else if let Some(rs) = slice_array::<i16, 64>(tcoeff, (i0 + 1) << 6) {
                        crate::decoder::decode_mb_aux::idct_res_add_pred8x8(
                            &mut pDec.plane_mut(0).cursor_mut(x0 + 8, y0 + dy),
                            rs,
                        );
                    }
                }
            }
        } else if has_idct4 {
            for (q, (dx, dy, nz)) in [(0, 0, 0usize), (8, 0, 2), (0, 8, 8), (8, 8, 10)]
                .into_iter()
                .enumerate()
            {
                if (cbp_luma & (1 << q)) != 0 {
                    let rs = tcoeff[q << 6..].first_chunk::<64>().unwrap();
                    let nzc = pNzc[nz..].first_chunk::<6>().unwrap();
                    crate::decoder::decode_mb_aux::idct_four_res_add_pred(
                        &mut pDec
                            .plane_mut(0)
                            .cursor_mut((mb_x << 4) + dx, (mb_y << 4) + dy),
                        rs,
                        nzc,
                    );
                }
            }
        }
    }

    if cbp_chroma != 0 && has_idct4 {
        for (plane, (coeff, nz)) in [(256usize, 16usize), (320, 18)].into_iter().enumerate() {
            if (pNzc[nz] | pNzc[nz + 1] | pNzc[nz + 4] | pNzc[nz + 5]) == 0
                && (tcoeff[coeff] | tcoeff[coeff + 16] | tcoeff[coeff + 32] | tcoeff[coeff + 48])
                    == 0
            {
                continue;
            }
            let rs = tcoeff[coeff..].first_chunk::<64>().unwrap();
            let nzc = pNzc[nz..].first_chunk::<6>().unwrap();
            crate::decoder::decode_mb_aux::idct_four_res_add_pred(
                &mut pDec.plane_mut(plane + 1).cursor_mut(mb_x << 3, mb_y << 3),
                rs,
                nzc,
            );
        }
    }
}

pub fn WelsMbInterSampleConstruction(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pDec: Option<&mut SPicture>,
) -> i32 {
    let Some(pDec) = pDec else {
        return ERR_NONE;
    };
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let cbp = *pCurDqLayer.grid.cbp.get(iMbXy) as u8;
    inter_add_residual(
        pCurDqLayer,
        pDec,
        iMbXy,
        pCurDqLayer.iMbX as isize,
        pCurDqLayer.iMbY as isize,
        cbp,
        pCtx.pIdctFourResAddPredFunc.is_some(),
        pCtx.pIdctResAddPredFunc8x8.is_some(),
    );
    ERR_NONE
}

use crate::common::mc::{mc_chroma_same, mc_chroma_uv, mc_luma, mc_luma_same};

// ============================================================================
// Inter prediction — `rec_mb.cpp`
// ============================================================================
//
// A malformed stream can put the picture being decoded into its own reference list,
// so `pSrcY` and `pDstY` can address one allocation. `RefSlot::Other` is a picture
// disjoint from the destination and runs the two-cursor kernels; `RefSlot::Current`
// resolves to the destination itself and runs `mc_luma_same`/`mc_chroma_same`
// (`common/mc.rs`), which read and write through the one `&mut`.

/// Where a partition's prediction lands: packed luma sample coordinates `(x, y)` in
/// one `u64` (1 integer register instead of a 32-byte stack struct). Every partition
/// coordinate in `GetInterPred` / `GetInterBPred` is a multiple of 4, so chroma is
/// `(x >> 1, y >> 1)`.
#[derive(Clone, Copy)]
struct McDst(u64);

impl McDst {
    /// The macroblock's own top-left sample.
    #[inline(always)]
    fn mb(iMbX: i32, iMbY: i32) -> Self {
        Self::xy(iMbX << 4, iMbY << 4)
    }

    #[inline(always)]
    fn xy(x: i32, y: i32) -> Self {
        Self((x as u32 as u64) | ((y as u32 as u64) << 32))
    }

    /// A sub-block step `(x, y)` in luma samples (always a multiple of 4).
    #[inline(always)]
    fn blk(self, x: isize, y: isize) -> Self {
        Self::xy(
            (self.0 as u32 as i32) + x as i32,
            ((self.0 >> 32) as u32 as i32) + y as i32,
        )
    }

    #[inline(always)]
    fn luma(self) -> (isize, isize) {
        (
            self.0 as u32 as i32 as isize,
            (self.0 >> 32) as u32 as i32 as isize,
        )
    }

    #[inline(always)]
    fn chroma(self) -> (isize, isize) {
        let (lx, ly) = self.luma();
        (lx >> 1, ly >> 1)
    }
}

/// Where motion compensation reads from — [`PicRefs::classify`]'s answer resolved
/// against *this* destination.
#[derive(Clone, Copy)]
enum McSrc<'a> {
    /// A picture disjoint from the destination: the ordinary case, and the one the
    /// two-cursor kernels are written for.
    Other(&'a SPicture),
    /// The destination picture is its own reference: one allocation, and
    /// `mc_luma_same`/`mc_chroma_same` are what run.
    Dst,
}

const SLICE_REF_SLOTS: usize = 17;

/// Reference lists resolved once per slice against `PicRefs`, avoiding repeated
/// `PicRefs::classify` and `has_planes` checks on every inter macroblock partition.
struct SliceRefs<'a> {
    list: [[Option<McSrc<'a>>; SLICE_REF_SLOTS]; LIST_A],
}

impl<'a> SliceRefs<'a> {
    #[inline]
    fn empty() -> Self {
        Self {
            list: [[None; SLICE_REF_SLOTS]; LIST_A],
        }
    }

    fn new(pRefs: &PicRefs<'a>, sRefPic: &SRefPic, is_p_slice: bool) -> Self {
        let mut out = Self::empty();
        let list_count = if is_p_slice { 1 } else { LIST_A };
        for list_idx in 0..list_count {
            for i in 0..SLICE_REF_SLOTS {
                out.list[list_idx][i] = match pRefs.classify(ref_id(sRefPic, list_idx, i)) {
                    RefSlot::Empty => None,
                    RefSlot::Current => Some(McSrc::Dst),
                    RefSlot::Other(pic) if has_planes(pic) => Some(McSrc::Other(pic)),
                    RefSlot::Other(_) => None,
                };
            }
        }
        out
    }

    #[inline(always)]
    fn get_other_only(&self, iRefIdx: i8, listIdx: usize) -> Option<&'a SPicture> {
        match self.list[listIdx].get(iRefIdx as usize).copied().flatten() {
            Some(McSrc::Other(pic)) => Some(pic),
            _ => None,
        }
    }

    #[inline(always)]
    fn get_current(&self, iRefIdx: i8, listIdx: usize) -> Result<McSrc<'a>, i32> {
        self.list[listIdx]
            .get(iRefIdx as usize)
            .copied()
            .flatten()
            .ok_or_else(ref_pic_lost)
    }

    #[inline(always)]
    fn get_other<'s>(
        &self,
        iRefIdx: i8,
        listIdx: usize,
        cur: &'s SPicture,
    ) -> Result<&'s SPicture, i32>
    where
        'a: 's,
    {
        match self.list[listIdx].get(iRefIdx as usize).copied().flatten() {
            Some(McSrc::Other(pic)) => Ok(pic),
            Some(McSrc::Dst) if has_planes(cur) => Ok(cur),
            _ => Err(ref_pic_lost()),
        }
    }
}

/// Slice-invariant inter-prediction state hoisted out of the macroblock loop.
#[derive(Clone, Copy)]
struct SliceInterMeta<'a> {
    refs: &'a SliceRefs<'a>,
    is_p_slice: bool,
    has_active_sps: bool,
    b_weighted_bipred_idc_is_1: bool,
    refs_ok: bool,
}

/// `ERR_INFO_REFERENCE_PIC_LOST`, which all three of `GetRefPic`'s failure arms
/// return.
#[inline]
fn ref_pic_lost() -> i32 {
    GENERATE_ERROR_NO(ERR_LEVEL_SLICE_DATA, ERR_INFO_REFERENCE_PIC_LOST)
}

/// `GetRefPic`'s third arm: whether the picture has all three planes allocated.
#[inline]
fn has_planes(pic: &SPicture) -> bool {
    !pic.plane(0).is_empty() && !pic.plane(1).is_empty() && !pic.plane(2).is_empty()
}

/// The reference `iRefIdx` selects in list `listIdx`, for a destination that is the
/// picture the bracket holds — the P-slice path and the B path's LIST_0 half.
/// 384-byte, 16-byte-aligned scratchpad for the LIST_1 hypothesis in B-slice bi-prediction.
///
/// Embedded by value on [`DqLayerState`] so it stays hot in L1 without per-MB zeroing or
/// the heap `SPicture` allocation (`pCtx->pTempDec`) upstream uses.
#[repr(C, align(16))]
#[derive(Debug, Clone)]
pub struct BiPredScratch {
    y: [u8; 16 * 16],
    u: [u8; 8 * 8],
    v: [u8; 8 * 8],
}

impl Default for BiPredScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl BiPredScratch {
    #[inline]
    pub const fn new() -> Self {
        Self {
            y: [0; 16 * 16],
            u: [0; 8 * 8],
            v: [0; 8 * 8],
        }
    }

    #[inline]
    fn cursor_mut(&mut self, plane: usize) -> PlaneCursorMut<'_> {
        match plane {
            0 => PlaneCursorMut::new(&mut self.y, 0, 16),
            1 => PlaneCursorMut::new(&mut self.u, 0, 8),
            _ => PlaneCursorMut::new(&mut self.v, 0, 8),
        }
    }
}

/// Packs `(iPicWidth, iPicHeight)` into one `u64` so `BaseMC` and `BaseMcToScratch` keep
/// all six arguments in integer registers on x86_64 SysV.
#[inline(always)]
fn pack_mc_geom(w: i32, h: i32) -> u64 {
    (w as u32 as u64) | ((h as u32 as u64) << 32)
}

#[inline(always)]
fn clip_mc_mv(
    geom: u64,
    iXOffset: i32,
    iYOffset: i32,
    iMVs: [i16; 2],
) -> ((isize, isize), (isize, isize), (i16, i16)) {
    const PADDING_LENGTH: i32 = 32;
    let geom_w = geom as u32 as i32;
    let geom_h = (geom >> 32) as u32 as i32;
    let mut iFullMVx = (iXOffset << 2) + iMVs[0] as i32;
    let mut iFullMVy = (iYOffset << 2) + iMVs[1] as i32;
    iFullMVx = WELS_CLIP3(
        iFullMVx,
        (-PADDING_LENGTH + 2) * 4,
        (geom_w + PADDING_LENGTH - 19) * 4,
    );
    iFullMVy = WELS_CLIP3(
        iFullMVy,
        (-PADDING_LENGTH + 2) * 4,
        (geom_h + PADDING_LENGTH - 19) * 4,
    );

    // The luma source coordinate is the quarter-pel vector's integer part. Chroma is
    // the same expression at `>> 3`, the eighth-pel vector's integer part — not half
    // the luma one, because the two shifts round differently on negatives.
    let (sy_luma, sx_luma) = ((iFullMVy >> 2) as isize, (iFullMVx >> 2) as isize);
    let (sy_chroma, sx_chroma) = ((iFullMVy >> 3) as isize, (iFullMVx >> 3) as isize);
    (
        (sx_luma, sy_luma),
        (sx_chroma, sy_chroma),
        (iFullMVx as i16, iFullMVy as i16),
    )
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn base_mc_same(
    dst: &mut SPicture,
    lx: isize,
    ly: isize,
    cx: isize,
    cy: isize,
    sx_luma: isize,
    sy_luma: isize,
    sx_chroma: isize,
    sy_chroma: isize,
    mvx: i16,
    mvy: i16,
    bw: usize,
    bh: usize,
) {
    // The source anchor is expressed *relative to* the destination's, because
    // one plane has one stride and there is only one borrow to give.
    mc_luma_same(
        &mut dst.plane_mut(0).cursor_mut(lx, ly),
        sx_luma - lx,
        sy_luma - ly,
        mvx,
        mvy,
        bw,
        bh,
    );
    let (bwc, bhc) = (bw >> 1, bh >> 1);
    for i in 1..3usize {
        mc_chroma_same(
            &mut dst.plane_mut(i).cursor_mut(cx, cy),
            sx_chroma - cx,
            sy_chroma - cy,
            mvx,
            mvy,
            bwc,
            bhc,
        );
    }
}

#[cold]
#[inline(never)]
fn base_mc_same_mv(
    geom: u64,
    dst: &mut SPicture,
    iXOffset: i32,
    iYOffset: i32,
    iMVs: [i16; 2],
    bw: usize,
    bh: usize,
) {
    let ((sx_luma, sy_luma), (sx_chroma, sy_chroma), (mvx, mvy)) =
        clip_mc_mv(geom, iXOffset, iYOffset, iMVs);
    let (lx, ly) = (iXOffset as isize, iYOffset as isize);
    base_mc_same(
        dst,
        lx,
        ly,
        lx >> 1,
        ly >> 1,
        sx_luma,
        sy_luma,
        sx_chroma,
        sy_chroma,
        mvx,
        mvy,
        bw,
        bh,
    );
}

#[inline(never)]
fn base_mc_other<const W: usize, const H: usize>(
    geom: u64,
    pic: &SPicture,
    dst: &mut SPicture,
    iXOffset: i32,
    iYOffset: i32,
    iMVs: [i16; 2],
) {
    let ((sx_luma, sy_luma), (sx_chroma, sy_chroma), (mvx, mvy)) =
        clip_mc_mv(geom, iXOffset, iYOffset, iMVs);

    let (lx, ly) = (iXOffset as isize, iYOffset as isize);
    let (cx, cy) = (lx >> 1, ly >> 1);
    let [dy, du, dv] = dst.planes_mut();
    mc_luma(
        &pic.plane(0).cursor(sx_luma, sy_luma),
        &mut dy.cursor_mut(lx, ly),
        mvx,
        mvy,
        W,
        H,
    );
    mc_chroma_uv(
        &pic.plane(1).cursor(sx_chroma, sy_chroma),
        &pic.plane(2).cursor(sx_chroma, sy_chroma),
        &mut du.cursor_mut(cx, cy),
        &mut dv.cursor_mut(cx, cy),
        mvx,
        mvy,
        W >> 1,
        H >> 1,
    );
}

#[inline(always)]
fn copy_rows_fixed<const W: usize>(mut s: &[u8], mut d: &mut [u8], ss: usize, ds: usize, h: usize) {
    for _ in 1..h {
        *d.first_chunk_mut::<W>().unwrap() = *s.first_chunk::<W>().unwrap();
        s = &s[ss..];
        d = &mut d[ds..];
    }
    *d.first_chunk_mut::<W>().unwrap() = *s.first_chunk::<W>().unwrap();
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn copy_plane_run_fallback(
    src: &crate::safe::plane::PaddedPlane,
    dst: &mut crate::safe::plane::PaddedPlane,
    sx: isize,
    sy: isize,
    lx: isize,
    ly: isize,
    w: usize,
    h: isize,
) {
    for r in 0..h {
        dst.row_mut(ly + r, lx, w)
            .copy_from_slice(src.row(sy + r, sx, w));
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn copy_plane_run(
    src: &crate::safe::plane::PaddedPlane,
    dst: &mut crate::safe::plane::PaddedPlane,
    sx: isize,
    sy: isize,
    lx: isize,
    ly: isize,
    w: usize,
    h: isize,
) {
    let hu = h as usize;
    let ss = src.stride();
    let ds = dst.stride();
    if hu > 0 && w > 0 && ss >= w && ds >= w {
        let s_rel = sy.checked_mul(ss as isize).and_then(|v| v.checked_add(sx));
        let d_rel = ly.checked_mul(ds as isize).and_then(|v| v.checked_add(lx));
        if let (Some(so), Some(do_)) = (
            s_rel.and_then(|r| src.origin().checked_add_signed(r)),
            d_rel.and_then(|r| dst.origin().checked_add_signed(r)),
        ) {
            let s_span = (hu - 1) * ss + w;
            let d_span = (hu - 1) * ds + w;
            if let (Some(mut sb), Some(mut db)) = (
                src.as_slice().get(so..so + s_span),
                dst.as_mut_slice().get_mut(do_..do_ + d_span),
            ) {
                match w {
                    16 => copy_rows_fixed::<16>(sb, db, ss, ds, hu),
                    24 => copy_rows_fixed::<24>(sb, db, ss, ds, hu),
                    32 => copy_rows_fixed::<32>(sb, db, ss, ds, hu),
                    48 => copy_rows_fixed::<48>(sb, db, ss, ds, hu),
                    64 => copy_rows_fixed::<64>(sb, db, ss, ds, hu),
                    _ => {
                        for _ in 1..hu {
                            db[..w].copy_from_slice(&sb[..w]);
                            sb = &sb[ss..];
                            db = &mut db[ds..];
                        }
                        db[..w].copy_from_slice(&sb[..w]);
                    }
                }
                return;
            }
        }
    }
    copy_plane_run_fallback(src, dst, sx, sy, lx, ly, w, h);
}

/// Copies `count` horizontally contiguous 16x16 macroblocks from `pic` to `dst` when every
/// MV in the run is an identical unclipped full-pel eighth-pel-aligned vector (`mv & 7 == 0`).
#[inline(never)]
fn copy_mb_run_full_pel(
    pic: &SPicture,
    dst: &mut SPicture,
    sx_luma: isize,
    sy_luma: isize,
    lx: isize,
    ly: isize,
    count: usize,
) {
    let (sx_c, sy_c) = (sx_luma >> 1, sy_luma >> 1);
    let (cx, cy) = (lx >> 1, ly >> 1);
    let [dy, du, dv] = dst.planes_mut();
    let sy = pic.plane(0);
    let su = pic.plane(1);
    let sv = pic.plane(2);
    if count == 1 {
        crate::common::mc::copy_rows::<16, _>(
            &sy.cursor(sx_luma, sy_luma),
            &mut dy.cursor_mut(lx, ly),
            16,
        );
        crate::common::mc::copy_rows::<8, _>(
            &su.cursor(sx_c, sy_c),
            &mut du.cursor_mut(cx, cy),
            8,
        );
        crate::common::mc::copy_rows::<8, _>(
            &sv.cursor(sx_c, sy_c),
            &mut dv.cursor_mut(cx, cy),
            8,
        );
        return;
    }
    let wy = count << 4;
    let wc = count << 3;
    copy_plane_run(sy, dy, sx_luma, sy_luma, lx, ly, wy, 16);
    copy_plane_run(su, du, sx_c, sy_c, cx, cy, wc, 8);
    copy_plane_run(sv, dv, sx_c, sy_c, cx, cy, wc, 8);
}

/// Motion-compensate one block from the reference into the destination.
/// Matches `BaseMC` in `rec_mb.cpp` (single-thread path).
///
/// `geom` is `pack_mc_geom(iPicWidth, iPicHeight)` — the MV clamp's bounds.
#[inline(always)]
fn BaseMC<const W: usize, const H: usize>(
    geom: u64,
    src: &McSrc<'_>,
    dst: &mut SPicture,
    iXOffset: i32,
    iYOffset: i32,
    iMVs: [i16; 2],
) {
    match *src {
        McSrc::Other(pic) => base_mc_other::<W, H>(geom, pic, dst, iXOffset, iYOffset, iMVs),
        McSrc::Dst => base_mc_same_mv(geom, dst, iXOffset, iYOffset, iMVs, W, H),
    }
}

/// Motion-compensate one LIST_1 block from `pic` into `(0, 0)` of `dst`.
#[inline(never)]
fn BaseMcToScratch<const W: usize, const H: usize>(
    geom: u64,
    pic: &SPicture,
    dst: &mut BiPredScratch,
    iXOffset: i32,
    iYOffset: i32,
    iMVs: [i16; 2],
) {
    let ((sx_luma, sy_luma), (sx_chroma, sy_chroma), (mvx, mvy)) =
        clip_mc_mv(geom, iXOffset, iYOffset, iMVs);

    mc_luma(
        &pic.plane(0).cursor(sx_luma, sy_luma),
        &mut dst.cursor_mut(0),
        mvx,
        mvy,
        W,
        H,
    );
    mc_chroma_uv(
        &pic.plane(1).cursor(sx_chroma, sy_chroma),
        &pic.plane(2).cursor(sx_chroma, sy_chroma),
        &mut PlaneCursorMut::new(&mut dst.u, 0, 8),
        &mut PlaneCursorMut::new(&mut dst.v, 0, 8),
        mvx,
        mvy,
        W >> 1,
        H >> 1,
    );
}

use crate::safe::plane::PlaneCursorMut;

#[inline(always)]
fn avg_row<const W: usize>(out: &mut [u8; W], src: &[u8]) {
    let t: &[u8; W] = src[..W].try_into().unwrap();
    for i in 0..W {
        out[i] = ((out[i] as u16 + t[i] as u16 + 1) >> 1) as u8;
    }
}

#[cold]
#[inline(never)]
fn avg_scratch_narrow(
    dst: &mut PlaneCursorMut<'_>,
    src: &[u8],
    w: usize,
    h: usize,
    src_stride: usize,
) {
    for (y, srow) in src.chunks_exact(src_stride).take(h).enumerate() {
        let out = dst.row_mut(y as isize, 0, w);
        for (o, &s) in out.iter_mut().zip(&srow[..w]) {
            *o = ((*o as u16 + s as u16 + 1) >> 1) as u8;
        }
    }
}

#[inline(never)]
fn avg_scratch_w<const W: usize>(
    dst: &mut PlaneCursorMut<'_>,
    src: &[u8],
    h: usize,
    src_stride: usize,
) {
    if h == 0 {
        return;
    }
    let (mut db, stride_u32) = dst.span_mut_parts_rt(0, 0, W, h);
    let stride = stride_u32 as usize;
    if stride < W || src_stride < W || src.len() < (h - 1) * src_stride + W {
        avg_scratch_narrow(dst, src, W, h, src_stride);
        return;
    }
    let mut sb = src;
    for _ in 1..h {
        avg_row(db.first_chunk_mut::<W>().unwrap(), sb);
        db = &mut db[stride..];
        sb = &sb[src_stride..];
    }
    avg_row(db.first_chunk_mut::<W>().unwrap(), sb);
}

#[inline(always)]
fn weight_row_i16<const W: usize>(out: &mut [u8; W], w: i16, round: i16, shift: u32, off: i16) {
    for p in out.iter_mut() {
        let v = (((*p as i16).wrapping_mul(w).wrapping_add(round)) >> shift).wrapping_add(off);
        *p = v.clamp(0, 255) as u8;
    }
}

#[cold]
#[inline(never)]
fn weight_span_slow(
    dst: &mut PlaneCursorMut<'_>,
    w: usize,
    h: usize,
    iLog2denom: i32,
    iWoc: i32,
    iOoc: i32,
) {
    let (round, shift) = if iLog2denom >= 1 {
        (1i32 << (iLog2denom - 1), iLog2denom)
    } else {
        (0, 0)
    };
    for y in 0..h {
        let out = dst.row_mut(y as isize, 0, w);
        for p in out.iter_mut() {
            let iPredTemp = ((*p as i32 * iWoc + round) >> shift) + iOoc;
            *p = iPredTemp.clamp(0, 255) as u8;
        }
    }
}

#[inline(never)]
fn weight_span_i16<const W: usize>(
    dst: &mut PlaneCursorMut<'_>,
    h: usize,
    w: i16,
    round: i16,
    shift: u32,
    off: i16,
) {
    for y in 0..h {
        let out = dst.row_mut(y as isize, 0, W).first_chunk_mut::<W>().unwrap();
        weight_row_i16(out, w, round, shift, off);
    }
}

fn weight_span(
    dst: &mut PlaneCursorMut<'_>,
    bw: usize,
    bh: usize,
    iLog2denom: i32,
    iWoc: i32,
    iOoc: i32,
) {
    if iWoc == (1 << iLog2denom) && iOoc == 0 {
        return;
    }
    if (-128..=127).contains(&iWoc)
        && (-128..=127).contains(&iOoc)
        && (0..=7).contains(&iLog2denom)
    {
        let round = if iLog2denom >= 1 {
            1i16 << (iLog2denom - 1)
        } else {
            0
        };
        let (w, s, o) = (iWoc as i16, iLog2denom as u32, iOoc as i16);
        match bw {
            16 => weight_span_i16::<16>(dst, bh, w, round, s, o),
            8 => weight_span_i16::<8>(dst, bh, w, round, s, o),
            4 => weight_span_i16::<4>(dst, bh, w, round, s, o),
            _ => weight_span_slow(dst, bw, bh, iLog2denom, iWoc, iOoc),
        }
    } else {
        weight_span_slow(dst, bw, bh, iLog2denom, iWoc, iOoc);
    }
}

/// Matches `WeightPrediction` in `rec_mb.cpp`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn WeightPrediction(
    pwt: Option<&SPredWeightTable>,
    dst: &mut SPicture,
    at: McDst,
    listIdx: usize,
    iRefIdx: i32,
    w: usize,
    h: usize,
) {
    let Some(pwt) = pwt.filter(|_| iRefIdx >= 0) else {
        return;
    };
    let ref_idx = iRefIdx as usize;
    let (lx, ly) = at.luma();
    let (cx, cy) = (lx >> 1, ly >> 1);
    weight_span(
        &mut dst.plane_mut(0).cursor_mut(lx, ly),
        w,
        h,
        pwt.uiLumaLog2WeightDenom as i32,
        pwt.sPredList[listIdx].iLumaWeight[ref_idx],
        pwt.sPredList[listIdx].iLumaOffset[ref_idx],
    );
    let iLog2denom = pwt.uiChromaLog2WeightDenom as i32;
    let (cw, ch) = (w >> 1, h >> 1);
    for plane in 0..2usize {
        weight_span(
            &mut dst.plane_mut(plane + 1).cursor_mut(cx, cy),
            cw,
            ch,
            iLog2denom,
            pwt.sPredList[listIdx].iChromaWeight[ref_idx][plane],
            pwt.sPredList[listIdx].iChromaOffset[ref_idx][plane],
        );
    }
}

#[inline(always)]
fn bi_weight_row_u16_s6<const W: usize>(out: &mut [u8; W], src: &[u8], w1: u16, w2: u16) {
    let t: &[u8; W] = src[..W].try_into().unwrap();
    for i in 0..W {
        out[i] = ((out[i] as u16 * w1 + t[i] as u16 * w2 + 32) >> 6) as u8;
    }
}

#[inline(never)]
fn bi_weight_scratch_u16_s6_rt<const W: usize>(
    dst: &mut PlaneCursorMut<'_>,
    src: &[u8],
    h: usize,
    src_stride: usize,
    w1: u16,
    w2: u16,
) {
    for y in 0..h {
        let out = dst.row_mut(y as isize, 0, W).first_chunk_mut::<W>().unwrap();
        bi_weight_row_u16_s6(out, &src[y * src_stride..], w1, w2);
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn bi_weight_scratch_slow(
    dst: &mut PlaneCursorMut<'_>,
    src: &[u8],
    w: usize,
    h: usize,
    src_stride: usize,
    one: i32,
    shift: i32,
    iWoc1: i32,
    iWoc2: i32,
    offset: i32,
) {
    for (y, srow) in src.chunks_exact(src_stride).take(h).enumerate() {
        let out = dst.row_mut(y as isize, 0, w);
        for (o, &s) in out.iter_mut().zip(&srow[..w]) {
            let v = ((*o as i32 * iWoc1 + s as i32 * iWoc2 + one) >> shift) + offset;
            *o = v.clamp(0, 255) as u8;
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn bi_weight_plane(
    dst: &mut PlaneCursorMut<'_>,
    src: &[u8],
    bw: usize,
    bh: usize,
    src_stride: usize,
    log2: i32,
    w1: i32,
    o1: i32,
    w2: i32,
    o2: i32,
) {
    let offset = (o1 + o2 + 1) >> 1;
    let one = 1i32 << log2;
    if w1 == one && w2 == one && offset == 0 {
        match bw {
            16 => avg_scratch_w::<16>(dst, src, bh, src_stride),
            8 => avg_scratch_w::<8>(dst, src, bh, src_stride),
            4 => avg_scratch_w::<4>(dst, src, bh, src_stride),
            _ => avg_scratch_narrow(dst, src, bw, bh, src_stride),
        }
    } else if log2 == 5 && offset == 0 && w1 >= 0 && w2 >= 0 && w1 + w2 == 64 {
        let (u1, u2) = (w1 as u16, w2 as u16);
        match bw {
            16 => bi_weight_scratch_u16_s6_rt::<16>(dst, src, bh, src_stride, u1, u2),
            8 => bi_weight_scratch_u16_s6_rt::<8>(dst, src, bh, src_stride, u1, u2),
            4 => bi_weight_scratch_u16_s6_rt::<4>(dst, src, bh, src_stride, u1, u2),
            _ => bi_weight_scratch_slow(dst, src, bw, bh, src_stride, one, log2 + 1, w1, w2, offset),
        }
    } else {
        bi_weight_scratch_slow(dst, src, bw, bh, src_stride, one, log2 + 1, w1, w2, offset);
    }
}

/// Matches `BiWeightPrediction` in `rec_mb.cpp`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn BiWeightPrediction(
    pwt: Option<&SPredWeightTable>,
    dst: &mut SPicture,
    at: McDst,
    tmp: &BiPredScratch,
    iRefIdx1: i32,
    iRefIdx2: i32,
    bWeightedBipredIdcIs1: bool,
    w: usize,
    h: usize,
) {
    let Some(pwt) = pwt else {
        return;
    };
    let (mut iWoc1, mut iOoc1, mut iWoc2, mut iOoc2);
    let r1 = iRefIdx1 as usize;
    let r2 = iRefIdx2 as usize;

    // luma
    let mut iLog2denom = pwt.uiLumaLog2WeightDenom as i32;
    if bWeightedBipredIdcIs1 {
        iWoc1 = pwt.sPredList[LIST_0].iLumaWeight[r1];
        iOoc1 = pwt.sPredList[LIST_0].iLumaOffset[r1];
        iWoc2 = pwt.sPredList[LIST_1].iLumaWeight[r2];
        iOoc2 = pwt.sPredList[LIST_1].iLumaOffset[r2];
    } else {
        iWoc1 = pwt.iImplicitWeight[r1][r2];
        iOoc1 = 0;
        iWoc2 = 64 - iWoc1;
        iOoc2 = 0;
    }

    let (lx, ly) = at.luma();
    let (cx, cy) = at.chroma();
    bi_weight_plane(
        &mut dst.plane_mut(0).cursor_mut(lx, ly), &tmp.y, w, h, 16, iLog2denom, iWoc1, iOoc1,
        iWoc2, iOoc2,
    );

    // UV
    iLog2denom = pwt.uiChromaLog2WeightDenom as i32;
    let (cw, ch) = (w >> 1, h >> 1);
    for (k, src_uv) in [(0usize, &tmp.u), (1usize, &tmp.v)] {
        if bWeightedBipredIdcIs1 {
            iWoc1 = pwt.sPredList[LIST_0].iChromaWeight[r1][k];
            iOoc1 = pwt.sPredList[LIST_0].iChromaOffset[r1][k];
            iWoc2 = pwt.sPredList[LIST_1].iChromaWeight[r2][k];
            iOoc2 = pwt.sPredList[LIST_1].iChromaOffset[r2][k];
        }
        bi_weight_plane(
            &mut dst.plane_mut(k + 1).cursor_mut(cx, cy), src_uv, cw, ch, 8, iLog2denom, iWoc1,
            iOoc1, iWoc2, iOoc2,
        );
    }
}

/// Matches `BiPrediction` in `rec_mb.cpp`.
#[inline(never)]
fn BiPrediction(dst: &mut SPicture, at: McDst, tmp: &BiPredScratch, w: usize, h: usize) {
    let (lx, ly) = at.luma();
    let (cx, cy) = (lx >> 1, ly >> 1);
    let ch = h >> 1;
    let [dy, du, dv] = dst.planes_mut();
    let (mut yd, mut ud, mut vd) = (dy.cursor_mut(lx, ly), du.cursor_mut(cx, cy), dv.cursor_mut(cx, cy));
    match w {
        16 => {
            avg_scratch_w::<16>(&mut yd, &tmp.y, h, 16);
            avg_scratch_w::<8>(&mut ud, &tmp.u, ch, 8);
            avg_scratch_w::<8>(&mut vd, &tmp.v, ch, 8);
        }
        8 => {
            avg_scratch_w::<8>(&mut yd, &tmp.y, h, 16);
            avg_scratch_w::<4>(&mut ud, &tmp.u, ch, 8);
            avg_scratch_w::<4>(&mut vd, &tmp.v, ch, 8);
        }
        _ => {
            avg_scratch_w::<4>(&mut yd, &tmp.y, h, 16);
            avg_scratch_narrow(&mut ud, &tmp.u, 2, ch, 8);
            avg_scratch_narrow(&mut vd, &tmp.v, 2, ch, 8);
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn pred_p_block<const W: usize, const H: usize>(
    slice_refs: &SliceRefs<'_>,
    pDec: &mut SPicture,
    geom: u64,
    pwt: Option<&SPredWeightTable>,
    bWeight: bool,
    at: McDst,
    iref: i8,
    x: i32,
    y: i32,
    mvs: [i16; 2],
) -> i32 {
    let src = match slice_refs.get_current(iref, LIST_0) {
        Ok(src) => src,
        Err(ret) => return ret,
    };
    BaseMC::<W, H>(geom, &src, pDec, x, y, mvs);
    if bWeight {
        WeightPrediction(pwt, pDec, at, LIST_0, iref as i32, W, H);
    }
    ERR_NONE
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn get_inter_pred_sub8x8(
    slice_refs: &SliceRefs<'_>,
    pDec: &mut SPicture,
    pSubMbType: &[u32; 4],
    iMBXY: usize,
    geom: u64,
    pwt: Option<&SPredWeightTable>,
    bWeight: bool,
    mb: McDst,
    iMBOffsetX: i32,
    iMBOffsetY: i32,
) -> i32 {
    let mv_mb = *pDec.pMv[0].get(iMBXY);
    let ref_mb = *pDec.pRefIndex[0].get(iMBXY);
    let sub_types = *pSubMbType;
    macro_rules! mc {
        ($at:expr, $iref:expr, $x:expr, $y:expr, $w:literal, $h:literal, $mvs:expr) => {{
            let ret = pred_p_block::<$w, $h>(
                slice_refs, pDec, geom, pwt, bWeight, $at, $iref, $x, $y, $mvs,
            );
            if ret != ERR_NONE {
                return ret;
            }
        }};
    }
    for (i, &iSubMBType) in sub_types.iter().enumerate() {
        let iBlk8X = ((i & 1) << 3) as i32;
        let iBlk8Y = ((i >> 1) << 3) as i32;
        let iXOffset = iMBOffsetX + iBlk8X;
        let iYOffset = iMBOffsetY + iBlk8Y;
        let iIIdx = ((i >> 1) << 3) + ((i & 1) << 1);
        let iRefIndex = ref_mb[iIIdx];
        let blk8 = mb.blk(iBlk8X as isize, iBlk8Y as isize);

        match iSubMBType {
            SUB_MB_TYPE_8x8 => {
                mc!(blk8, iRefIndex, iXOffset, iYOffset, 8, 8, mv_mb[iIIdx]);
            }
            SUB_MB_TYPE_8x4 => {
                for j in 0..2usize {
                    let dy = (j as i32) << 2;
                    mc!(
                        blk8.blk(0, dy as isize),
                        iRefIndex,
                        iXOffset,
                        iYOffset + dy,
                        8,
                        4,
                        mv_mb[iIIdx + (j << 2)]
                    );
                }
            }
            SUB_MB_TYPE_4x8 => {
                for j in 0..2usize {
                    let dx = (j as i32) << 2;
                    mc!(
                        blk8.blk(dx as isize, 0),
                        iRefIndex,
                        iXOffset + dx,
                        iYOffset,
                        4,
                        8,
                        mv_mb[iIIdx + j]
                    );
                }
            }
            SUB_MB_TYPE_4x4 => {
                for j in 0..4usize {
                    let iJIdx = ((j >> 1) << 2) + (j & 1);
                    let dx = ((j & 1) << 2) as i32;
                    let dy = ((j >> 1) << 2) as i32;
                    mc!(
                        blk8.blk(dx as isize, dy as isize),
                        iRefIndex,
                        iXOffset + dx,
                        iYOffset + dy,
                        4,
                        4,
                        mv_mb[iIIdx + iJIdx]
                    );
                }
            }
            _ => {}
        }
    }
    ERR_NONE
}

/// Inter (motion-compensated) prediction of one P-slice macroblock.
/// Matches `GetInterPred` in `rec_mb.cpp`.
#[inline(never)]
fn GetInterPred(
    slice_refs: &SliceRefs<'_>,
    pDec: &mut SPicture,
    pCurDqLayer: &mut DqLayerState,
) -> i32 {
    let iMBXY = pCurDqLayer.iMbXyIndex as usize;
    let iMBType = *pDec.pMbType.get(iMBXY);
    let iMBOffsetX = pCurDqLayer.iMbX << 4;
    let iMBOffsetY = pCurDqLayer.iMbY << 4;
    let sh = &pCurDqLayer
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader;
    let geom = pack_mc_geom(sh.iMbWidth << 4, sh.iMbHeight << 4);
    let pwt = pCurDqLayer.sPredWeightTable.as_ref();
    let bWeight = pCurDqLayer.bUseWeightPredictionFlag;
    let mb = McDst::mb(pCurDqLayer.iMbX, pCurDqLayer.iMbY);

    macro_rules! mc {
        ($at:expr, $iref:expr, $x:expr, $y:expr, $w:literal, $h:literal, $mvs:expr) => {{
            let ret = pred_p_block::<$w, $h>(
                slice_refs, pDec, geom, pwt, bWeight, $at, $iref, $x, $y, $mvs,
            );
            if ret != ERR_NONE {
                return ret;
            }
        }};
    }

    match iMBType {
        MB_TYPE_SKIP | MB_TYPE_16x16 => {
            let mv0 = pDec.pMv[0].get(iMBXY)[0];
            let r0 = pDec.pRefIndex[0].get(iMBXY)[0];
            mc!(mb, r0, iMBOffsetX, iMBOffsetY, 16, 16, mv0);
        }
        MB_TYPE_16x8 => {
            let mv_row = pDec.pMv[0].get(iMBXY);
            let rf_row = pDec.pRefIndex[0].get(iMBXY);
            let (mv0, mv8) = (mv_row[0], mv_row[8]);
            let (r0, r8) = (rf_row[0], rf_row[8]);
            mc!(mb, r0, iMBOffsetX, iMBOffsetY, 16, 8, mv0);
            mc!(mb.blk(0, 8), r8, iMBOffsetX, iMBOffsetY + 8, 16, 8, mv8);
        }
        MB_TYPE_8x16 => {
            let mv_row = pDec.pMv[0].get(iMBXY);
            let rf_row = pDec.pRefIndex[0].get(iMBXY);
            let (mv0, mv2) = (mv_row[0], mv_row[2]);
            let (r0, r2) = (rf_row[0], rf_row[2]);
            mc!(mb, r0, iMBOffsetX, iMBOffsetY, 8, 16, mv0);
            mc!(mb.blk(8, 0), r2, iMBOffsetX + 8, iMBOffsetY, 8, 16, mv2);
        }
        MB_TYPE_8x8 | MB_TYPE_8x8_REF0 => {
            return get_inter_pred_sub8x8(
                slice_refs,
                pDec,
                pCurDqLayer.grid.sub_mb_type.get(iMBXY),
                iMBXY,
                geom,
                pwt,
                bWeight,
                mb,
                iMBOffsetX,
                iMBOffsetY,
            );
        }
        _ => {}
    }
    ERR_NONE
}

#[derive(Clone, Copy)]
struct BPredCfg<'a> {
    geom: u64,
    pwt: Option<&'a SPredWeightTable>,
    weighted_bi: bool,
    weighted_bi_idc1: bool,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn pred_b_uni<const W: usize, const H: usize>(
    cfg: BPredCfg<'_>,
    slice_refs: &SliceRefs<'_>,
    pDec: &mut SPicture,
    at: McDst,
    list: usize,
    iref: i8,
    x: i32,
    y: i32,
    mv: [i16; 2],
) -> i32 {
    let src = match slice_refs.get_current(iref, list) {
        Ok(src) => src,
        Err(ret) => return ret,
    };
    BaseMC::<W, H>(cfg.geom, &src, pDec, x, y, mv);
    if cfg.weighted_bi_idc1 {
        WeightPrediction(cfg.pwt, pDec, at, list, iref as i32, W, H);
    }
    ERR_NONE
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn pred_b_bi<const W: usize, const H: usize, const CW: usize, const CH: usize>(
    cfg: BPredCfg<'_>,
    slice_refs: &SliceRefs<'_>,
    pDec: &mut SPicture,
    scratch: &mut BiPredScratch,
    at: McDst,
    r0: i8,
    r1: i8,
    x: i32,
    y: i32,
    mv0: [i16; 2],
    mv1: [i16; 2],
) -> i32 {
    let src0 = match slice_refs.get_current(r0, LIST_0) {
        Ok(src) => src,
        Err(ret) => return ret,
    };
    BaseMC::<W, H>(cfg.geom, &src0, pDec, x, y, mv0);
    let pic1 = match slice_refs.get_other(r1, LIST_1, &*pDec) {
        Ok(pic) => pic,
        Err(ret) => return ret,
    };
    BaseMcToScratch::<W, H>(cfg.geom, pic1, scratch, x, y, mv1);
    if cfg.weighted_bi {
        BiWeightPrediction(
            cfg.pwt,
            pDec,
            at,
            scratch,
            r0 as i32,
            r1 as i32,
            cfg.weighted_bi_idc1,
            W,
            H,
        );
    } else {
        BiPrediction(pDec, at, scratch, W, H);
    }
    ERR_NONE
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn get_inter_b_pred_sub8x8(
    cfg: BPredCfg<'_>,
    slice_refs: &SliceRefs<'_>,
    pDec: &mut SPicture,
    scratch: &mut BiPredScratch,
    pSubMbType: &[u32; 4],
    iMBXY: usize,
    mb: McDst,
    iMBOffsetX: i32,
    iMBOffsetY: i32,
) -> i32 {
    let mv = [*pDec.pMv[LIST_0].get(iMBXY), *pDec.pMv[LIST_1].get(iMBXY)];
    let rf = [
        *pDec.pRefIndex[LIST_0].get(iMBXY),
        *pDec.pRefIndex[LIST_1].get(iMBXY),
    ];
    let sub_types = *pSubMbType;
    for (i, &iSubMBType) in sub_types.iter().enumerate() {
        let (bx, by) = (((i & 1) << 3) as i32, ((i >> 1) << 3) as i32);
        let (ox, oy) = (iMBOffsetX + bx, iMBOffsetY + by);
        let base = ((i >> 1) << 3) + ((i & 1) << 1);
        let blk8 = mb.blk(bx as isize, by as isize);
        let is_bi = IS_TYPE_L0(iSubMBType) && IS_TYPE_L1(iSubMBType);
        let (r0, r1) = if is_bi { (rf[LIST_0][base], rf[LIST_1][base]) } else { (0, 0) };
        let uni_list = if IS_TYPE_L0(iSubMBType) { LIST_0 } else { LIST_1 };
        let r_uni = rf[uni_list][base];

        // 8.4.2.3 applies weighted prediction per sub-partition (`rec_mb.cpp:940-998`).
        macro_rules! run_sub {
            ($w:literal, $h:literal, $cw:literal, $ch:literal, $dx:expr, $dy:expr, $idx:expr) => {{
                let (dx, dy, idx) = ($dx, $dy, $idx);
                let at = blk8.blk(dx as isize, dy as isize);
                let ret = if is_bi {
                    pred_b_bi::<$w, $h, $cw, $ch>(
                        cfg, slice_refs, pDec, scratch, at, r0, r1, ox + dx, oy + dy,
                        mv[LIST_0][idx], mv[LIST_1][idx],
                    )
                } else {
                    pred_b_uni::<$w, $h>(
                        cfg, slice_refs, pDec, at, uni_list, r_uni, ox + dx, oy + dy,
                        mv[uni_list][idx],
                    )
                };
                if ret != ERR_NONE {
                    return ret;
                }
            }};
        }

        if IS_SUB_8x8(iSubMBType) {
            run_sub!(8, 8, 4, 4, 0, 0, base);
        } else if IS_SUB_8x4(iSubMBType) {
            for j in 0..2usize {
                run_sub!(8, 4, 4, 2, 0, (j as i32) << 2, base + (j << 2));
            }
        } else if IS_SUB_4x8(iSubMBType) {
            for j in 0..2usize {
                run_sub!(4, 8, 2, 4, (j as i32) << 2, 0, base + j);
            }
        } else if IS_SUB_4x4(iSubMBType) {
            for j in 0..4usize {
                run_sub!(
                    4, 4, 2, 2, ((j & 1) << 2) as i32, ((j >> 1) << 2) as i32,
                    base + ((j >> 1) << 2) + (j & 1)
                );
            }
        }
    }
    ERR_NONE
}

/// Inter (motion-compensated) prediction of one B-slice macroblock.
/// Matches `GetInterBPred` in `rec_mb.cpp`.
#[inline(never)]
fn GetInterBPred(
    slice_refs: &SliceRefs<'_>,
    pDec: &mut SPicture,
    pCurDqLayer: &mut DqLayerState,
    bWeightedBipredIdcIs1: bool,
) -> i32 {
    let iMBXY = pCurDqLayer.iMbXyIndex as usize;
    let iMBType = *pDec.pMbType.get(iMBXY);
    let (ox, oy) = (pCurDqLayer.iMbX << 4, pCurDqLayer.iMbY << 4);
    let sh = &pCurDqLayer.sLayerInfo.sSliceInLayer.sSliceHeaderExt.sSliceHeader;
    let cfg = BPredCfg {
        geom: pack_mc_geom(sh.iMbWidth << 4, sh.iMbHeight << 4),
        pwt: pCurDqLayer.sPredWeightTable.as_ref(),
        weighted_bi: pCurDqLayer.bUseWeightedBiPredIdc,
        weighted_bi_idc1: bWeightedBipredIdcIs1,
    };
    let mb = McDst::mb(pCurDqLayer.iMbX, pCurDqLayer.iMbY);
    let scratch = &mut pCurDqLayer.bi_pred_scratch;

    if IS_INTER_16x16(iMBType) {
        if IS_TYPE_L0(iMBType) && IS_TYPE_L1(iMBType) {
            let mv0 = pDec.pMv[LIST_0].get(iMBXY)[0];
            let r0 = pDec.pRefIndex[LIST_0].get(iMBXY)[0];
            let mv1 = pDec.pMv[LIST_1].get(iMBXY)[0];
            let r1 = pDec.pRefIndex[LIST_1].get(iMBXY)[0];
            return pred_b_bi::<16, 16, 8, 8>(
                cfg, slice_refs, pDec, scratch, mb, r0, r1, ox, oy, mv0, mv1,
            );
        }
        let list = if (iMBType & MB_TYPE_P0L0) != 0 { LIST_0 } else { LIST_1 };
        let mv0 = pDec.pMv[list].get(iMBXY)[0];
        let r0 = pDec.pRefIndex[list].get(iMBXY)[0];
        return pred_b_uni::<16, 16>(cfg, slice_refs, pDec, mb, list, r0, ox, oy, mv0);
    }

    macro_rules! pred_b_pair {
        ($idx1:literal, $horiz:expr, $w:literal, $h:literal, $cw:literal, $ch:literal) => {{
            let (mv0, rf0) = if IS_TYPE_L0(iMBType) {
                let (m, r) = (pDec.pMv[LIST_0].get(iMBXY), pDec.pRefIndex[LIST_0].get(iMBXY));
                ([m[0], m[$idx1]], [r[0], r[$idx1]])
            } else {
                ([[0; 2]; 2], [0; 2])
            };
            let (mv1, rf1) = if IS_TYPE_L1(iMBType) {
                let (m, r) = (pDec.pMv[LIST_1].get(iMBXY), pDec.pRefIndex[LIST_1].get(iMBXY));
                ([m[0], m[$idx1]], [r[0], r[$idx1]])
            } else {
                ([[0; 2]; 2], [0; 2])
            };
            for i in 0..2usize {
                let off = (i as i32) << 3;
                let (dx, dy) = if $horiz { (off, 0) } else { (0, off) };
                let at = mb.blk(dx as isize, dy as isize);
                let (bL0, bL1) = (IS_DIR(iMBType, i, LIST_0), IS_DIR(iMBType, i, LIST_1));
                let ret = if bL0 && bL1 {
                    pred_b_bi::<$w, $h, $cw, $ch>(
                        cfg, slice_refs, pDec, scratch, at, rf0[i], rf1[i], ox + dx, oy + dy,
                        mv0[i], mv1[i],
                    )
                } else if bL0 {
                    pred_b_uni::<$w, $h>(cfg, slice_refs, pDec, at, LIST_0, rf0[i], ox + dx, oy + dy, mv0[i])
                } else if bL1 {
                    pred_b_uni::<$w, $h>(cfg, slice_refs, pDec, at, LIST_1, rf1[i], ox + dx, oy + dy, mv1[i])
                } else {
                    ERR_NONE
                };
                if ret != ERR_NONE {
                    return ret;
                }
            }
            return ERR_NONE;
        }};
    }

    if IS_INTER_16x8(iMBType) {
        pred_b_pair!(8, false, 16, 8, 8, 4);
    }
    if IS_INTER_8x16(iMBType) {
        pred_b_pair!(2, true, 8, 16, 4, 8);
    }
    if IS_Inter_8x8(iMBType) {
        return get_inter_b_pred_sub8x8(
            cfg, slice_refs, pDec, scratch, pCurDqLayer.grid.sub_mb_type.get(iMBXY), iMBXY, mb,
            ox, oy,
        );
    }
    ERR_NONE
}

fn wels_mb_inter_construction_inner(
    pCtx: &mut SliceCtx<'_>,
    pDec: &mut SPicture,
    meta: &SliceInterMeta<'_>,
    pCurDqLayer: &mut DqLayerState,
    normalize_nzc: bool,
) -> bool {
    let ret = inter_pred(pDec, meta, pCurDqLayer);
    if ret != ERR_NONE {
        return false;
    }

    WelsMbInterSampleConstruction(pCtx, pCurDqLayer, Some(pDec));

    // `decode_slice.cpp:240`. Guarded by `GetThreadCount (pCtx) <= 1` in C++, which
    // `GetThreadCount`'s hard-coded 0 makes always true.
    if normalize_nzc {
        nonzero_count(
            pCurDqLayer
                .grid
                .nzc
                .get_mut(pCurDqLayer.iMbXyIndex as usize),
        );
    }

    true
}

/// MC-only reconstruction for inter macroblocks with cbp == 0 (incl. skip).
/// Matches `WelsMbInterPrediction` in `decode_slice.cpp`.
#[inline(always)]
fn WelsMbInterPrediction(
    pDec: &mut SPicture,
    meta: &SliceInterMeta<'_>,
    pCurDqLayer: &mut DqLayerState,
) -> i32 {
    inter_pred(pDec, meta, pCurDqLayer)
}

/// The prediction step both of the two above open with, and the one place the
/// P-slice and B-slice paths are told apart.
#[inline(always)]
fn inter_pred(
    pDec: &mut SPicture,
    meta: &SliceInterMeta<'_>,
    pCurDqLayer: &mut DqLayerState,
) -> i32 {
    if meta.is_p_slice {
        return GetInterPred(meta.refs, pDec, pCurDqLayer);
    }
    if !meta.has_active_sps {
        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_MB_RECON_FAIL);
    }
    GetInterBPred(meta.refs, pDec, pCurDqLayer, meta.b_weighted_bipred_idc_is_1)
}

/// Sample coordinates of 4x4 block `i` inside its macroblock — `iDecBlockOffsetArray`
/// with the stride factored out (`i4_luma_ichroma_addr_table`'s `(x, y)` before it
/// multiplied `y` by the stride and shifted).
#[inline]
pub(crate) fn blk4_xy(i: usize) -> (isize, isize) {
    let a = g_kuiScan8[i] as usize - g_kuiScan8[0] as usize;
    (((a & 0x07) << 2) as isize, ((a >> 3) << 2) as isize)
}

pub fn RecChroma(
    iMBXY: i32,
    pCtx: &mut SliceCtx<'_>,
    pDec: &mut SPicture,
    pDqLayer: &mut DqLayerState,
) -> i32 {
    let pIdctFourResAddPredFunc = pCtx.pIdctFourResAddPredFunc;
    let (mb_x, mb_y) = (pDqLayer.iMbX as isize, pDqLayer.iMbY as isize);
    let uiCbpC = if pCtx.uiChromaFormatIdc() != 0 {
        ((*pDqLayer.grid.cbp.get(iMBXY as usize)) as u8) >> 4
    } else {
        0
    };

    if uiCbpC == 1 || uiCbpC == 2 {
        if pIdctFourResAddPredFunc.is_some() {
            let pNzc = pDqLayer.grid.nzc.get(iMBXY as usize);
            let tcoeff: &[i16; 384] = pDqLayer
                .grid
                .scaled_tcoeff
                .get(pDqLayer.tcoeff_index(iMBXY as usize));
            for i in 0..2 {
                if let (Some(rs), Some(nzc)) = (
                    slice_array::<i16, 64>(tcoeff, 256 + (i << 6)),
                    slice_array::<i8, 6>(pNzc, 16 + 2 * i),
                ) {
                    crate::decoder::decode_mb_aux::idct_four_res_add_pred(
                        &mut pDec.plane_mut(i + 1).cursor_mut(mb_x << 3, mb_y << 3),
                        rs,
                        nzc,
                    );
                }
            }
        }
    }
    ERR_NONE
}

pub fn RecI4x4Luma(
    iMBXY: i32,
    pCtx: &mut SliceCtx<'_>,
    pDec: &mut SPicture,
    pDqLayer: &mut DqLayerState,
) -> i32 {
    let pIntra4x4PredMode = *pDqLayer.grid.intra4x4_final_mode.get(iMBXY as usize);
    let pNzc = *pDqLayer.grid.nzc.get(iMBXY as usize);
    let (mb_x, mb_y) = (pDqLayer.iMbX as isize, pDqLayer.iMbY as isize);
    let tcoeff: &[i16; 384] = pDqLayer
        .grid
        .scaled_tcoeff
        .get(pDqLayer.tcoeff_index(iMBXY as usize));
    let pIdctResAddPredFunc = pCtx.pIdctResAddPredFunc;

    for i in 0..16 {
        let (dx, dy) = blk4_xy(i);
        let (x, y) = ((mb_x << 4) + dx, (mb_y << 4) + dy);
        let uiMode = pIntra4x4PredMode[g_kuiMbCountScan4Idx[i] as usize] as usize;

        if let Some(func) = pCtx.pGetI4x4LumaPredFunc[uiMode] {
            func(&mut pDec.plane_mut(0).cursor_mut(x, y));
        }

        let nzc_idx = g_kuiMbCountScan4Idx[i] as usize;
        if pNzc[nzc_idx] != 0 {
            if let Some(idct_func) = pIdctResAddPredFunc {
                if let Some(rs) = slice_array::<i16, 16>(tcoeff, i << 4) {
                    idct_func(&mut pDec.plane_mut(0).cursor_mut(x, y), rs);
                }
            }
        }
    }
    ERR_NONE
}

pub fn RecI4x4Chroma(
    iMBXY: i32,
    pCtx: &mut SliceCtx<'_>,
    pDec: &mut SPicture,
    pDqLayer: &mut DqLayerState,
) -> i32 {
    let iChromaPredMode = *pDqLayer.grid.chroma_pred_mode.get(iMBXY as usize) as usize;
    let (mb_x, mb_y) = (pDqLayer.iMbX as isize, pDqLayer.iMbY as isize);

    if let Some(func) = pCtx.pGetIChromaPredFunc[iChromaPredMode] {
        func(&mut pDec.plane_mut(1).cursor_mut(mb_x << 3, mb_y << 3));
        func(&mut pDec.plane_mut(2).cursor_mut(mb_x << 3, mb_y << 3));
    }

    RecChroma(iMBXY, pCtx, &mut *pDec, pDqLayer)
}

pub fn RecI4x4Mb(
    iMBXY: i32,
    pCtx: &mut SliceCtx<'_>,
    pDec: &mut SPicture,
    pDqLayer: &mut DqLayerState,
) -> i32 {
    RecI4x4Luma(iMBXY, pCtx, &mut *pDec, pDqLayer);
    RecI4x4Chroma(iMBXY, pCtx, &mut *pDec, pDqLayer);
    ERR_NONE
}

pub fn RecI8x8Luma(
    iMbXy: i32,
    pCtx: &mut SliceCtx<'_>,
    pDec: &mut SPicture,
    pDqLayer: &mut DqLayerState,
) -> i32 {
    let pIntra8x8PredMode = pDqLayer.grid.intra4x4_final_mode.get(iMbXy as usize);
    let pNzc = pDqLayer.grid.nzc.get(iMbXy as usize);
    let (mb_x, mb_y) = (pDqLayer.iMbX as isize, pDqLayer.iMbY as isize);
    let tcoeff: &[i16; 384] = pDqLayer
        .grid
        .scaled_tcoeff
        .get(pDqLayer.tcoeff_index(iMbXy as usize));
    let pIdctResAddPredFunc = pCtx.pIdctResAddPredFunc8x8;

    let avail = *pDqLayer.grid.intra_nxn_avail_flag.get(iMbXy as usize);
    let bTLAvail: [bool; 4] = [
        (avail & 0x02) != 0,
        (avail & 0x01) != 0,
        (avail & 0x04) != 0,
        true,
    ];
    let bTRAvail: [bool; 4] = [(avail & 0x01) != 0, (avail & 0x08) != 0, true, false];

    for i in 0..4 {
        let (dx, dy) = blk4_xy(i << 2);
        let (x, y) = ((mb_x << 4) + dx, (mb_y << 4) + dy);
        let uiMode = pIntra8x8PredMode[g_kuiMbCountScan4Idx[i << 2] as usize] as usize;

        if let Some(func) = pCtx.pGetI8x8LumaPredFunc[uiMode] {
            func(
                &mut pDec.plane_mut(0).cursor_mut(x, y),
                bTLAvail[i],
                bTRAvail[i],
            );
        }

        let iIndex = g_kuiMbCountScan4Idx[i << 2] as usize;
        if pNzc[iIndex] != 0
            || pNzc[iIndex + 1] != 0
            || pNzc[iIndex + 4] != 0
            || pNzc[iIndex + 5] != 0
        {
            if pIdctResAddPredFunc.is_some() {
                if let Some(rs) = slice_array::<i16, 64>(tcoeff, i << 6) {
                    crate::decoder::decode_mb_aux::idct_res_add_pred8x8(
                        &mut pDec.plane_mut(0).cursor_mut(x, y),
                        rs,
                    );
                }
            }
        }
    }
    ERR_NONE
}

pub fn RecI8x8Mb(
    iMbXy: i32,
    pCtx: &mut SliceCtx<'_>,
    pDec: &mut SPicture,
    pDqLayer: &mut DqLayerState,
) -> i32 {
    RecI8x8Luma(iMbXy, pCtx, &mut *pDec, pDqLayer);
    RecI4x4Chroma(iMbXy, pCtx, &mut *pDec, pDqLayer);
    ERR_NONE
}

pub fn RecI16x16Mb(
    iMBXY: i32,
    pCtx: &mut SliceCtx<'_>,
    pDec: &mut SPicture,
    pDqLayer: &mut DqLayerState,
) -> i32 {
    let iI16x16PredMode = pDqLayer.grid.intra_pred_mode.get(iMBXY as usize)[7] as usize;
    let iChromaPredMode = *pDqLayer.grid.chroma_pred_mode.get(iMBXY as usize) as usize;
    let (mb_x, mb_y) = (pDqLayer.iMbX as isize, pDqLayer.iMbY as isize);
    let pIdctFourResAddPredFunc = pCtx.pIdctFourResAddPredFunc;

    if let Some(func) = pCtx.pGetI16x16LumaPredFunc[iI16x16PredMode] {
        func(&mut pDec.plane_mut(0).cursor_mut(mb_x << 4, mb_y << 4));
    }

    if pIdctFourResAddPredFunc.is_some() {
        let pNzc = pDqLayer.grid.nzc.get(iMBXY as usize);
        let tcoeff: &[i16; 384] = pDqLayer
            .grid
            .scaled_tcoeff
            .get(pDqLayer.tcoeff_index(iMBXY as usize));
        for (q, (dx, dy, nz)) in [(0isize, 0isize, 0usize), (8, 0, 2), (0, 8, 8), (8, 8, 10)]
            .into_iter()
            .enumerate()
        {
            if let (Some(rs), Some(nzc)) = (
                slice_array::<i16, 64>(tcoeff, q << 6),
                slice_array::<i8, 6>(pNzc, nz),
            ) {
                crate::decoder::decode_mb_aux::idct_four_res_add_pred(
                    &mut pDec
                        .plane_mut(0)
                        .cursor_mut((mb_x << 4) + dx, (mb_y << 4) + dy),
                    rs,
                    nzc,
                );
            }
        }
    }

    if let Some(chroma_func) = pCtx.pGetIChromaPredFunc[iChromaPredMode] {
        chroma_func(&mut pDec.plane_mut(1).cursor_mut(mb_x << 3, mb_y << 3));
        chroma_func(&mut pDec.plane_mut(2).cursor_mut(mb_x << 3, mb_y << 3));
    }

    RecChroma(iMBXY, pCtx, &mut *pDec, pDqLayer);
    ERR_NONE
}

pub fn WelsMbIntraPredictionConstruction(
    pCtx: &mut SliceCtx<'_>,
    pDec: Option<&mut SPicture>,
    pCurDqLayer: &mut DqLayerState,
    _bOutput: bool,
) -> i32 {
    let iMbXy = pCurDqLayer.iMbXyIndex;

    let Some(pDec) = pDec else {
        return ERR_NONE;
    };
    if pDec.pMbType.as_slice().is_empty() {
        return ERR_NONE;
    }
    let mb_type = *pDec.pMbType.get(iMbXy as usize);

    if IS_INTRA16x16(mb_type) {
        RecI16x16Mb(iMbXy, pCtx, &mut *pDec, pCurDqLayer);
    } else if IS_INTRA8x8(mb_type) {
        RecI8x8Mb(iMbXy, pCtx, &mut *pDec, pCurDqLayer);
    } else if IS_INTRA4x4(mb_type) {
        RecI4x4Mb(iMbXy, pCtx, &mut *pDec, pCurDqLayer);
    }
    ERR_NONE
}

#[inline(always)]
fn wels_target_mb_construction_inner(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    meta: &SliceInterMeta<'_>,
    normalize_nzc: bool,
) -> (i32, bool) {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let mb_type = *pDec.pMbType.get(iMbXy);

    if mb_type == MB_TYPE_INTRA_PCM {
        (ERR_NONE, false)
    } else if IS_INTRA(mb_type) {
        WelsMbIntraPredictionConstruction(pCtx, Some(pDec), pCurDqLayer, true);
        (ERR_NONE, false)
    } else if IS_INTER(mb_type) {
        let cbp = *pCurDqLayer.grid.cbp.get(iMbXy);
        if cbp == 0 {
            if !meta.refs_ok {
                return (ERR_INFO_MB_RECON_FAIL, false);
            }
            (WelsMbInterPrediction(pDec, meta, pCurDqLayer), false)
        } else {
            let ran_inter_recon =
                wels_mb_inter_construction_inner(pCtx, pDec, meta, pCurDqLayer, normalize_nzc);
            (ERR_NONE, !ran_inter_recon)
        }
    } else {
        (ERR_INFO_MB_RECON_FAIL, false)
    }
}

#[inline(always)]
fn WelsTargetMbConstruction(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pDec: Option<&mut SPicture>,
    meta: &SliceInterMeta<'_>,
) -> i32 {
    // The `pDec == NULL` arm, as the `Option`.
    let Some(pDec) = pDec else {
        return ERR_NONE;
    };
    if pDec.pMbType.as_slice().is_empty() {
        return ERR_NONE;
    }
    wels_target_mb_construction_inner(pCtx, pCurDqLayer, pDec, meta, true).0
}

pub fn WelsTargetSliceConstruction(
    pCtx: &mut SWelsDecoderContext,
    pCurDqLayer: &mut DqLayerState,
) -> i32 {
    {
        let dq: &mut DqLayerState = pCurDqLayer;

        if dq
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .sps_ref
            .is_none()
        {
            return ERR_NONE;
        }
        let (pDec, pRefs, mut view, _nal) = slice_split(pCtx, None);
        let mut pDec = pDec;
        // The view's scope is the macroblock loop; the deblocking tail below it still
        // takes the context.
        let (iCurLayerWidth, iCurLayerHeight) = {
            let pCtx = &mut view;
            let iTotalMbTargetLayer = pCtx
                .sps_of(
                    dq.sLayerInfo
                        .sSliceInLayer
                        .sSliceHeaderExt
                        .sSliceHeader
                        .sps_ref,
                )
                .map_or(0, |sps| sps.uiTotalMbCount as i32);

            let iCurLayerWidth = dq.iMbWidth << 4;
            let iCurLayerHeight = dq.iMbHeight << 4;

            let mut iNextMbXyIndex = dq
                .sLayerInfo
                .sSliceInLayer
                .sSliceHeaderExt
                .sSliceHeader
                .iFirstMbInSlice;
            let iTotalNumMb = dq.sLayerInfo.sSliceInLayer.iTotalMbInCurSlice;
            let mut iCountNumMb = 0;

            if !pCtx.sSpsPpsCtx.bAvcBasedFlag && iCurLayerWidth != pCtx.iCurSeqIntervalMaxPicWidth {
                return ERR_INFO_WIDTH_MISMATCH;
            }

            if dq.iMbWidth > 0 {
                dq.iMbX = iNextMbXyIndex % dq.iMbWidth;
                dq.iMbY = iNextMbXyIndex / dq.iMbWidth;
            }
            dq.iMbXyIndex = iNextMbXyIndex;

            if iNextMbXyIndex == 0 {
                if let Some(pDec) = pDec.as_deref_mut() {
                    if let Some(sps) = pCtx.active_sps() {
                        pDec.iSpsId = sps.iSpsId;
                    }
                    if let Some(pps) = pCtx.active_pps() {
                        pDec.iPpsId = pps.iPpsId;
                    }
                    pDec.uiQualityId = dq.sLayerInfo.sNalHeaderExt.uiQualityId;
                }
            }

            let use_fmo = pCtx
                .pps_of(
                    dq.sLayerInfo
                        .sSliceInLayer
                        .sSliceHeaderExt
                        .sSliceHeader
                        .pps_id,
                )
                .is_some_and(|pps| pps.uiNumSliceGroups > 1);
            let bParseOnly = pCtx.bParseOnly;
            let is_p_slice = pCtx.eSliceType == EWelsSliceType::P_SLICE;
            let slice_refs = if !bParseOnly
                && pDec.is_some()
                && pCtx.eSliceType != EWelsSliceType::I_SLICE
            {
                SliceRefs::new(&pRefs, pCtx.sRefPic, is_p_slice)
            } else {
                SliceRefs::empty()
            };
            let slice_meta = SliceInterMeta {
                refs: &slice_refs,
                is_p_slice,
                has_active_sps: pCtx.active_sps().is_some(),
                b_weighted_bipred_idc_is_1: pCtx
                    .pps_of(dq.sLayerInfo.pps_id)
                    .is_some_and(|p| p.uiWeightedBipredIdc == 1),
                refs_ok: CheckRefPics(pCtx),
            };

            loop {
                if iCountNumMb >= iTotalNumMb {
                    break;
                }

                if !bParseOnly {
                    let ret =
                        WelsTargetMbConstruction(pCtx, dq, pDec.as_deref_mut(), &slice_meta);
                    if ret != ERR_NONE {
                        return ERR_INFO_MB_RECON_FAIL;
                    }
                }

                iCountNumMb += 1;
                let idx = iNextMbXyIndex as usize;
                if !*dq.grid.mb_correctly_decoded_flag.get(idx) {
                    *dq.grid.mb_correctly_decoded_flag.get_mut(idx) = true;
                    if *dq.grid.mb_ref_concealed_flag.get(idx) {
                        if let Some(pDec) = pDec.as_deref_mut() {
                            pDec.iMbEcedPropNum += 1;
                        }
                    }
                    *pCtx.iTotalNumMbRec += 1;
                }

                if *pCtx.iTotalNumMbRec > iTotalMbTargetLayer {
                    return ERR_INFO_MB_NUM_EXCEED_FAIL;
                }

                if use_fmo {
                    iNextMbXyIndex = FmoNextMb(pCtx.active_fmo(), iNextMbXyIndex);
                    if iNextMbXyIndex == -1 || iNextMbXyIndex >= iTotalMbTargetLayer {
                        break;
                    }
                    if dq.iMbWidth > 0 {
                        dq.iMbX = iNextMbXyIndex % dq.iMbWidth;
                        dq.iMbY = iNextMbXyIndex / dq.iMbWidth;
                    }
                } else {
                    iNextMbXyIndex += 1;
                    if iNextMbXyIndex >= iTotalMbTargetLayer {
                        break;
                    }
                    if dq.iMbWidth > 0 {
                        dq.iMbX += 1;
                        if dq.iMbX >= dq.iMbWidth {
                            dq.iMbX = 0;
                            dq.iMbY += 1;
                        }
                    }
                }
                dq.iMbXyIndex = iNextMbXyIndex;
            }
            (iCurLayerWidth, iCurLayerHeight)
        };

        if let Some(pDec) = pDec {
            pDec.iWidthInPixel = iCurLayerWidth;
            pDec.iHeightInPixel = iCurLayerHeight;
        }

        if dq.sLayerInfo.sSliceInLayer.eSliceType != EWelsSliceType::I_SLICE as u8
            && dq.sLayerInfo.sSliceInLayer.eSliceType != EWelsSliceType::P_SLICE as u8
            && dq.sLayerInfo.sSliceInLayer.eSliceType != EWelsSliceType::B_SLICE as u8
        {
            return ERR_NONE;
        }

        if parse_only(&pCtx.pParam) {
            return ERR_NONE;
        }

        // This slice's per-8x8 reference pictures are recorded before the filter-idc
        // test below, so that a slice which does not filter its own edges still leaves
        // behind what a neighbouring slice's boundary-strength derivation reads across
        // the boundary (8.7.2.1).
        {
            let (pDec, view) = pic_split(pCtx);
            if let Some(pDec) = pDec {
                WelsRecordRefPicturesSlice(&view, dq, &mut *pDec);
            }
        }

        if dq
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .uiDisableDeblockingFilterIdc
            == 1
            || dq.sLayerInfo.sSliceInLayer.iTotalMbInCurSlice <= 0
        {
            return ERR_NONE;
        } else {
            // `None` is no pool or no current picture, and the family below has
            // nothing to filter then.
            let (pDec, view) = pic_split(pCtx);
            if let Some(pDec) = pDec {
                WelsDeblockingFilterSlice(&view, dq, &mut *pDec, Some(WelsDeblockingMb));
            }
        }

        ERR_NONE
    }
}

// ============================================================================
// Entropy Slice Decoding (CAVLC / CABAC Dispatch)
// ============================================================================

/// Copy an I_PCM macroblock's raw samples from the bitstream into the decoded
/// picture and update QP/NZC state. Shared by the I- and P-slice CAVLC paths.
/// Matches the `25 == uiMbType` branch of `WelsActualDecodeMbCavlcISlice` /
/// `WelsActualDecodeMbCavlcPSlice` in `decode_slice.cpp`.
fn DecodeMbCavlcPcm(
    pCtx: &mut SliceCtx<'_>,
    buf: &[u8],
    pBs: &mut BsCursor,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
) -> i32 {
    {
        let iMbX = dq.iMbX;
        let iMbY = dq.iMbY;
        let iMbXy = dq.iMbXyIndex as usize;

        // The macroblock's top-left in plane coordinates: `x = iMbX * 16`,
        // `y = iMbY * 16`.
        let (iPcmX, iPcmY) = ((iMbX as isize) << 4, (iMbY as isize) << 4);
        let (iPcmXC, iPcmYC) = ((iMbX as isize) << 3, (iMbY as isize) << 3);

        let iIndex = ((-pBs.left_bits()) >> 3) + 2;

        *pDec.pMbType.get_mut(iMbXy) = MB_TYPE_INTRA_PCM;

        // step 1: locate the bit-stream position (must align to an integer byte).
        let pcm_start = pBs.pos() as isize - iIndex as isize;

        // bounds check: I_PCM copies I_PCM_MB_SIZE_IN_BYTE (256 luma + 128 chroma) bytes
        // directly from the bitstream buffer; reject when fewer bytes remain to avoid
        // an out-of-bounds read (mirrors ParseIPCMInfoCabac).
        if pcm_start < 0 || (pBs.len() as isize - pcm_start) < I_PCM_MB_SIZE_IN_BYTE as isize {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_BS_INCOMPLETE);
        }

        let iPcmStart = pcm_start as usize;
        pBs.set_pos(iPcmStart);

        // step 2: copy pixels from the bit-stream into the decoded picture.
        let bParseOnly = pCtx.bParseOnly;
        if !bParseOnly {
            if let Some(pcm) = buf.get(iPcmStart..iPcmStart + 384) {
                for r in 0..16 {
                    pDec.plane_mut(0)
                        .row_mut(iPcmY + r as isize, iPcmX, 16)
                        .copy_from_slice(&pcm[r * 16..][..16]);
                }
                for r in 0..8 {
                    pDec.plane_mut(1)
                        .row_mut(iPcmYC + r as isize, iPcmXC, 8)
                        .copy_from_slice(&pcm[256 + r * 8..][..8]);
                }
                for r in 0..8 {
                    pDec.plane_mut(2)
                        .row_mut(iPcmYC + r as isize, iPcmXC, 8)
                        .copy_from_slice(&pcm[320 + r * 8..][..8]);
                }
            }
        }

        pBs.set_pos(iPcmStart + 384);

        // step 3: update QP and non-zero counts (Rec. 9.2.1: for PCM, nzc = 16)
        *dq.grid.luma_qp.get_mut(iMbXy) = 0;
        dq.grid.chroma_qp.get_mut(iMbXy)[0] = 0;
        dq.grid.chroma_qp.get_mut(iMbXy)[1] = 0;
        let pNzc = dq.grid.nzc.get_mut(iMbXy);
        pNzc.fill(16);
        let ret = crate::decoder::bit_stream::InitReadBits(buf, pBs, 0);
        if ret != 0 {
            return ret;
        }
        ERR_NONE
    }
}

/// Resets the per-macroblock 8x8 partition and transform flags to their H.264 7.3.5
/// defaults (`noSubMbPartSizeLessThan8x8Flag = 1`, `transform_size_8x8_flag = 0`).
///
/// Both arrays persist across pictures in `DqLayerState::grid`, so every macroblock
/// entry point resets them before parsing or skipping the macroblock
/// (`decode_slice.cpp:2470-2471`).
#[inline]
fn reset_mb_8x8_flags(dq: &mut DqLayerState, iMbXy: usize) {
    *dq.grid.no_sub_mb_part_size_less_than8x8_flag.get_mut(iMbXy) = true;
    *dq.grid.transform_size8x8_flag.get_mut(iMbXy) = false;
}

/// ITU-T H.264 7.3.5: whether `transform_size_8x8_flag` is present in the macroblock
/// residual header after `coded_block_pattern` is parsed.
///
/// Departs from upstream (`decode_slice.cpp:950, 1190, 2292, 2846`), which omits the
/// `mb_type != B_Direct_16x16 || direct_8x8_inference_flag` term and uses numeric
/// comparisons on bitmask `mb_type` values in CAVLC.
#[inline]
fn should_parse_transform_size_8x8_flag(
    transform_8x8_mode_flag: bool,
    cbp_luma: u32,
    mb_type: u32,
    no_sub_mb_part_size_less_than_8x8: bool,
    direct_8x8_inference_flag: bool,
) -> bool {
    transform_8x8_mode_flag
        && cbp_luma > 0
        && !IS_INTRANxN(mb_type)
        && !IS_INTRA16x16(mb_type)
        && mb_type != MB_TYPE_INTRA_PCM
        && no_sub_mb_part_size_less_than_8x8
        && (!IS_DIRECT(mb_type) || direct_8x8_inference_flag)
}

/// Strip-hoisted CAVLC slice metadata and cached chroma QP pair, avoiding per-MB
/// `pps_of`, `active_sps`, `pRefs.resolve` (on `B_SKIP`), and `g_kuiChromaQpTable`
/// lookups when `iQpDelta == 0`. Self-contained so CABAC and CAVLC stay decoupled.
#[derive(Clone, Copy)]
struct CavlcSliceMeta {
    chroma_qp_off: [i32; 2],
    last_chroma_qp: [i8; 2],
    scan_start: usize,
    scan_end: usize,
    transform8x8: bool,
    has_chroma: bool,
    direct_8x8_inf: bool,
    direct_spatial: bool,
    b_skip_ref_lost: bool,
    b_skip_update_qp: bool,
    has_svc_base_mode: bool,
    has_svc_motion_pred: bool,
    has_svc_res_pred: bool,
}

impl CavlcSliceMeta {
    #[inline(always)]
    fn calc_chroma_qp(luma_qp: i32, off: [i32; 2]) -> [i8; 2] {
        [
            g_kuiChromaQpTable[WELS_CLIP3(luma_qp + off[0], 0, 51) as usize] as i8,
            g_kuiChromaQpTable[WELS_CLIP3(luma_qp + off[1], 0, 51) as usize] as i8,
        ]
    }

    #[inline(never)]
    fn new(
        pCtx: &SliceCtx<'_>,
        dq: &DqLayerState,
        b_skip_ref_lost: bool,
        pNalCur: Option<&SNalUnit>,
    ) -> Self {
        let sh_ext = &dq.sLayerInfo.sSliceInLayer.sSliceHeaderExt;
        let sh = &sh_ext.sSliceHeader;
        let chroma_qp_off = pCtx
            .pps_of(sh.pps_id)
            .map_or([0i32; 2], |p| p.iChromaQpIndexOffset);
        let active_sps = pCtx.active_sps();
        let last_chroma_qp =
            Self::calc_chroma_qp(dq.sLayerInfo.sSliceInLayer.iLastMbQp, chroma_qp_off);
        let b_skip_update_qp = !sh_ext.bDefaultResidualPredFlag
            || pNalCur.is_some_and(|n| {
                n.sNalHeaderExt.uiQualityId == 0 && n.sNalHeaderExt.uiDependencyId == 0
            });
        Self {
            chroma_qp_off,
            last_chroma_qp,
            scan_start: sh_ext.uiScanIdxStart as usize,
            scan_end: sh_ext.uiScanIdxEnd as usize,
            transform8x8: pCtx.bTransform8x8ModeFlag(),
            has_chroma: active_sps.is_some_and(|sps| sps.uiChromaFormatIdc != 0),
            direct_8x8_inf: active_sps.is_some_and(|sps| sps.bDirect8x8InferenceFlag),
            direct_spatial: sh.iDirectSpatialMvPredFlag != 0,
            b_skip_ref_lost,
            b_skip_update_qp,
            has_svc_base_mode: sh_ext.bAdaptiveBaseModeFlag || sh_ext.bDefaultBaseModeFlag,
            has_svc_motion_pred: sh_ext.bAdaptiveMotionPredFlag || sh_ext.bDefaultMotionPredFlag,
            has_svc_res_pred: sh_ext.bAdaptiveResidualPredFlag || sh_ext.bDefaultResidualPredFlag,
        }
    }

    #[inline(never)]
    fn for_strip(
        pCtx: &SliceCtx<'_>,
        dq: &DqLayerState,
        pDec: &SPicture,
        pRefs: PicRefs<'_>,
        pNalCur: &SNalUnit,
    ) -> Self {
        let b_skip_ref_lost = if pCtx.eSliceType == EWelsSliceType::B_SLICE {
            let is_pending = pCtx.iThreadCount > 1;
            let c0 = pRefs
                .resolve(pCtx.ref_id(LIST_0, 0), Some(pDec))
                .is_some_and(|p| p.bIsComplete || is_pending);
            let c1 = pRefs
                .resolve(pCtx.ref_id(LIST_1, 0), Some(pDec))
                .is_some_and(|p| p.bIsComplete || is_pending);
            pCtx.bRPLRError || !c0 || !c1
        } else {
            false
        };
        Self::new(pCtx, dq, b_skip_ref_lost, Some(pNalCur))
    }

    #[inline(always)]
    fn store_unchanged_qp(&self, dq: &mut DqLayerState, iMbXy: usize) {
        *dq.grid.luma_qp.get_mut(iMbXy) = dq.sLayerInfo.sSliceInLayer.iLastMbQp as i8;
        *dq.grid.chroma_qp.get_mut(iMbXy) = self.last_chroma_qp;
    }

    #[inline(always)]
    fn parse_and_apply_qp(
        &mut self,
        buf: &[u8],
        pBs: &mut BsCursor,
        dq: &mut DqLayerState,
        iMbXy: usize,
    ) -> i32 {
        let mut i_code = 0i32;
        let ret = BsGetSe(buf, pBs, &mut i_code);
        if ret != 0 {
            return ret;
        }
        let last_qp = dq.sLayerInfo.sSliceInLayer.iLastMbQp;
        if i_code == 0 {
            *dq.grid.luma_qp.get_mut(iMbXy) = last_qp as i8;
            *dq.grid.chroma_qp.get_mut(iMbXy) = self.last_chroma_qp;
            return ERR_NONE;
        }
        if !(-26..=25).contains(&i_code) {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_QP);
        }
        let new_qp = (last_qp + i_code + 52) % 52;
        dq.sLayerInfo.sSliceInLayer.iLastMbQp = new_qp;
        let cqp = Self::calc_chroma_qp(new_qp, self.chroma_qp_off);
        self.last_chroma_qp = cqp;
        *dq.grid.luma_qp.get_mut(iMbXy) = new_qp as i8;
        *dq.grid.chroma_qp.get_mut(iMbXy) = cqp;
        ERR_NONE
    }
}

#[cold]
#[inline(never)]
fn check_cavlc_base_mode_slow(buf: &[u8], pBs: &mut BsCursor, dq: &DqLayerState) -> i32 {
    let sh_ext = &dq.sLayerInfo.sSliceInLayer.sSliceHeaderExt;
    let base_mode = if sh_ext.bAdaptiveBaseModeFlag {
        let mut ui_code = 0u32;
        if BsGetOneBit(buf, pBs, &mut ui_code) != 0 {
            return ERR_INFO_INVALID_ACCESS;
        }
        ui_code != 0
    } else {
        sh_ext.bDefaultBaseModeFlag
    };
    if base_mode {
        GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_UNSUPPORTED_ILP)
    } else {
        ERR_NONE
    }
}

#[cold]
#[inline(never)]
fn check_cavlc_res_pred_slow(buf: &[u8], pBs: &mut BsCursor, dq: &DqLayerState) -> i32 {
    let sh_ext = &dq.sLayerInfo.sSliceInLayer.sSliceHeaderExt;
    let res_pred = if sh_ext.bAdaptiveResidualPredFlag {
        let mut ui_code = 0u32;
        let ret = BsGetOneBit(buf, pBs, &mut ui_code);
        if ret != 0 {
            return ret as i32;
        }
        ui_code != 0
    } else {
        sh_ext.bDefaultResidualPredFlag
    };
    if res_pred {
        GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_UNSUPPORTED_ILP)
    } else {
        ERR_NONE
    }
}

#[inline(always)]
fn check_cavlc_eos(pBs: &BsCursor, skip_run: i32, ui_eos_flag: &mut u32) -> i32 {
    let used = (pBs.pos() as i32) * 8 - (16 - pBs.left_bits());
    let limit = pBs.bits() - 1;
    if used >= limit {
        if used == limit {
            if skip_run <= 0 {
                *ui_eos_flag = 1;
            }
        } else {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_BS_INCOMPLETE);
        }
    }
    ERR_NONE
}

/// Shared cold handler for intra macroblocks inside CAVLC P and B slices.
/// Returns `Ok(None)` when `I_PCM` completed directly, or `Ok(Some((mb_type, cbp_l, cbp_c)))`
/// with `pNonZeroCount` already populated.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_cavlc_intra_in_inter(
    pCtx: &mut SliceCtx<'_>,
    buf: &[u8],
    pBs: &mut BsCursor,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    sNeighAvail: &mut SWelsNeighAvail,
    pNonZeroCount: &mut [u8; 48],
    meta: &CavlcSliceMeta,
    intra_idx: u32,
) -> Result<Option<(u32, u32, u32)>, i32> {
    if intra_idx > 25 {
        return Err(GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_MB_TYPE));
    }
    if !meta.has_chroma
        && ((intra_idx >= 5 && intra_idx <= 12) || (intra_idx >= 17 && intra_idx <= 24))
    {
        return Err(GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_MB_TYPE));
    }
    let iMbXy = dq.iMbXyIndex as usize;
    if intra_idx == 25 {
        let ret = DecodeMbCavlcPcm(pCtx, buf, pBs, dq, pDec);
        return if ret == ERR_NONE { Ok(None) } else { Err(ret) };
    }
    if intra_idx == 0 {
        let mut pIntraPredMode = [0i8; 48];
        let mut intra_type = MB_TYPE_INTRA4x4;
        *pDec.pMbType.get_mut(iMbXy) = intra_type;
        if meta.transform8x8 {
            let mut ui_code = 0u32;
            let ret = BsGetOneBit(buf, pBs, &mut ui_code);
            if ret != 0 {
                return Err(ret as i32);
            }
            *dq.grid.transform_size8x8_flag.get_mut(iMbXy) = ui_code != 0;
            if ui_code != 0 {
                intra_type = MB_TYPE_INTRA8x8;
                *pDec.pMbType.get_mut(iMbXy) = intra_type;
            }
        }
        pCtx.eIntraPredConstraint
            .FillCacheIntraNxN(sNeighAvail, pNonZeroCount, &mut pIntraPredMode, dq);
        let ret = if intra_type == MB_TYPE_INTRA4x4 {
            ParseIntra4x4Mode(pCtx, pDec, sNeighAvail, &mut pIntraPredMode, buf, pBs, dq)
        } else {
            ParseIntra8x8Mode(pCtx, pDec, sNeighAvail, &mut pIntraPredMode, buf, pBs, dq)
        };
        if ret != ERR_NONE {
            return Err(ret);
        }
        Ok(Some((intra_type, 0, 0)))
    } else {
        *pDec.pMbType.get_mut(iMbXy) = MB_TYPE_INTRA16x16;
        *dq.grid.transform_size8x8_flag.get_mut(iMbXy) = false;
        *dq.grid.no_sub_mb_part_size_less_than8x8_flag.get_mut(iMbXy) = true;
        dq.grid.intra_pred_mode.get_mut(iMbXy)[7] = ((intra_idx - 1) & 3) as i8;
        let i16_cbp = g_kuiI16CbpTable[((intra_idx - 1) >> 2) as usize];
        *dq.grid.cbp.get_mut(iMbXy) = i16_cbp as i8;
        let cbp_c = if meta.has_chroma {
            (i16_cbp as u32) >> 4
        } else {
            0
        };
        let cbp_l = (i16_cbp as u32) & 15;
        WelsFillCacheNonZeroCount(sNeighAvail, pNonZeroCount, Some(&*dq));
        let ret = ParseIntra16x16Mode(pCtx, pDec, sNeighAvail, buf, pBs, dq);
        if ret != ERR_NONE {
            return Err(ret);
        }
        Ok(Some((MB_TYPE_INTRA16x16, cbp_l, cbp_c)))
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn finish_cavlc_inter_mb(
    pCtx: &mut SliceCtx<'_>,
    buf: &[u8],
    pBs: &mut BsCursor,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    sNeighAvail: &SWelsNeighAvail,
    pNonZeroCount: &mut [u8; 48],
    meta: &mut CavlcSliceMeta,
    iMbXy: usize,
    mb_type: u32,
    mut uiCbpL: u32,
    mut uiCbpC: u32,
    nzc_filled: bool,
) -> i32 {
    let has_chroma = meta.has_chroma;
    let has_residual = if MB_TYPE_INTRA16x16 != mb_type {
        let mut uiCode = 0u32;
        let ret = BsGetUe(buf, pBs, &mut uiCode);
        if ret != 0 {
            return ret as i32;
        }
        let raw_cbp = uiCode;
        let max_cbp = if has_chroma { 47 } else { 15 };
        if raw_cbp > max_cbp {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_CBP);
        }
        let uiCbp = if MB_TYPE_INTRA4x4 == mb_type || MB_TYPE_INTRA8x8 == mb_type {
            if has_chroma {
                g_kuiIntra4x4CbpTable[raw_cbp as usize] as u32
            } else {
                g_kuiIntra4x4CbpTable400[raw_cbp as usize] as u32
            }
        } else if has_chroma {
            g_kuiInterCbpTable[raw_cbp as usize] as u32
        } else {
            g_kuiInterCbpTable400[raw_cbp as usize] as u32
        };
        *dq.grid.cbp.get_mut(iMbXy) = uiCbp as i8;
        uiCbpC = uiCbp >> 4;
        uiCbpL = uiCbp & 15;
        if meta.transform8x8
            && should_parse_transform_size_8x8_flag(
                true,
                uiCbpL,
                mb_type,
                *dq.grid.no_sub_mb_part_size_less_than8x8_flag.get(iMbXy),
                meta.direct_8x8_inf,
            )
        {
            let ret = BsGetOneBit(buf, pBs, &mut uiCode);
            if ret != 0 {
                return ret as i32;
            }
            *dq.grid.transform_size8x8_flag.get_mut(iMbXy) = uiCode != 0;
        }
        uiCbp != 0
    } else {
        true
    };

    dq.grid.nzc.get_mut(iMbXy).fill(0);
    if !has_residual {
        if mb_type != MB_TYPE_INTRA_BL {
            meta.store_unchanged_qp(dq, iMbXy);
        }
        return ERR_NONE;
    }

    let ret = meta.parse_and_apply_qp(buf, pBs, dq, iMbXy);
    if ret != ERR_NONE {
        return ret;
    }
    if !nzc_filled {
        WelsFillCacheNonZeroCount(sNeighAvail, pNonZeroCount, Some(&*dq));
    }
    pBs.start_cavlc();
    let pVlcTable = pCtx.pVlcTable;
    let ret = WelsDecodeMbCavlcResidual(
        pCtx,
        buf,
        pBs,
        dq,
        pDec,
        pVlcTable,
        pNonZeroCount,
        meta.scan_start,
        meta.scan_end,
        uiCbpL,
        uiCbpC,
    );
    pBs.end_cavlc(buf);
    ret
}

#[inline(never)]
fn decode_cavlc_i_actual(
    pCtx: &mut SliceCtx<'_>,
    buf: &[u8],
    pBs: &mut BsCursor,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    meta: &mut CavlcSliceMeta,
) -> i32 {
    let iMbXy = dq.iMbXyIndex as usize;
    let mut uiCode = 0u32;
    let mut sNeighAvail = SWelsNeighAvail::default();
    let mut pNonZeroCount = [0u8; 48];
    GetNeighborAvailMbType(&mut sNeighAvail, Some(&*dq), &*pDec);
    reset_mb_8x8_flags(dq, iMbXy);

    let ret = BsGetUe(buf, pBs, &mut uiCode);
    if ret != 0 {
        return ret as i32;
    }
    let uiMbType = uiCode;
    if uiMbType > 25 {
        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_MB_TYPE);
    }
    let has_chroma = meta.has_chroma;
    if !has_chroma && ((uiMbType >= 5 && uiMbType <= 12) || (uiMbType >= 17 && uiMbType <= 24)) {
        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_MB_TYPE);
    }

    let (mb_type, uiCbpL, uiCbpC, has_residual) = if 25 == uiMbType {
        return DecodeMbCavlcPcm(pCtx, buf, pBs, dq, pDec);
    } else if 0 == uiMbType {
        let mut pIntraPredMode = [0i8; 48];
        let mut intra_type = MB_TYPE_INTRA4x4;
        *pDec.pMbType.get_mut(iMbXy) = intra_type;
        if meta.transform8x8 {
            let ret = BsGetOneBit(buf, pBs, &mut uiCode);
            if ret != 0 {
                return ret as i32;
            }
            *dq.grid.transform_size8x8_flag.get_mut(iMbXy) = uiCode != 0;
            if uiCode != 0 {
                intra_type = MB_TYPE_INTRA8x8;
                *pDec.pMbType.get_mut(iMbXy) = intra_type;
            }
        }
        pCtx.eIntraPredConstraint.FillCacheIntraNxN(
            &sNeighAvail,
            &mut pNonZeroCount,
            &mut pIntraPredMode,
            dq,
        );
        let ret = if intra_type == MB_TYPE_INTRA4x4 {
            ParseIntra4x4Mode(pCtx, pDec, &mut sNeighAvail, &mut pIntraPredMode, buf, pBs, dq)
        } else {
            ParseIntra8x8Mode(pCtx, pDec, &mut sNeighAvail, &mut pIntraPredMode, buf, pBs, dq)
        };
        if ret != ERR_NONE {
            return ret;
        }
        let ret = BsGetUe(buf, pBs, &mut uiCode);
        if ret != 0 {
            return ret as i32;
        }
        let max_cbp = if has_chroma { 47 } else { 15 };
        if uiCode > max_cbp {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_CBP);
        }
        let uiCbp = if has_chroma {
            g_kuiIntra4x4CbpTable[uiCode as usize] as u32
        } else {
            g_kuiIntra4x4CbpTable400[uiCode as usize] as u32
        };
        *dq.grid.cbp.get_mut(iMbXy) = uiCbp as i8;
        (intra_type, uiCbp & 15, uiCbp >> 4, uiCbp != 0)
    } else {
        *pDec.pMbType.get_mut(iMbXy) = MB_TYPE_INTRA16x16;
        *dq.grid.transform_size8x8_flag.get_mut(iMbXy) = false;
        *dq.grid.no_sub_mb_part_size_less_than8x8_flag.get_mut(iMbXy) = true;
        dq.grid.intra_pred_mode.get_mut(iMbXy)[7] = ((uiMbType - 1) & 3) as i8;
        let i16_cbp = g_kuiI16CbpTable[((uiMbType - 1) >> 2) as usize];
        *dq.grid.cbp.get_mut(iMbXy) = i16_cbp as i8;
        let cbp_c = if has_chroma { (i16_cbp as u32) >> 4 } else { 0 };
        let cbp_l = (i16_cbp as u32) & 15;
        WelsFillCacheNonZeroCount(&sNeighAvail, &mut pNonZeroCount, Some(&*dq));
        let ret = ParseIntra16x16Mode(pCtx, pDec, &mut sNeighAvail, buf, pBs, dq);
        if ret != ERR_NONE {
            return ret;
        }
        (MB_TYPE_INTRA16x16, cbp_l, cbp_c, true)
    };

    dq.grid.nzc.get_mut(iMbXy).fill(0);
    if !has_residual {
        if IS_INTRANxN(mb_type) {
            meta.store_unchanged_qp(dq, iMbXy);
        }
        return ERR_NONE;
    }

    let ret = meta.parse_and_apply_qp(buf, pBs, dq, iMbXy);
    if ret != ERR_NONE {
        return ret;
    }
    pBs.start_cavlc();
    let pVlcTable = pCtx.pVlcTable;
    let ret = WelsDecodeMbCavlcResidual(
        pCtx,
        buf,
        pBs,
        dq,
        pDec,
        pVlcTable,
        &mut pNonZeroCount,
        meta.scan_start,
        meta.scan_end,
        uiCbpL,
        uiCbpC,
    );
    pBs.end_cavlc(buf);
    ret
}

/// Matches `WelsActualDecodeMbCavlcISlice` in `decode_slice.cpp`.
#[cold]
#[inline(never)]
#[allow(dead_code)]
pub fn WelsActualDecodeMbCavlcISlice(
    pCtx: &mut SliceCtx<'_>,
    buf: &[u8],
    pBs: &mut BsCursor,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
) -> i32 {
    let mut meta = CavlcSliceMeta::new(pCtx, dq, false, None);
    decode_cavlc_i_actual(pCtx, buf, pBs, dq, pDec, &mut meta)
}

/// Shared CAVLC residual decode for luma + chroma blocks of one macroblock.
/// Matches the residual sections of `WelsActualDecodeMbCavlcISlice` /
/// `WelsActualDecodeMbCavlcPSlice` in `decode_slice.cpp` (after `BsStartCavlc`,
/// up to `BsEndCavlc`).
fn WelsDecodeMbCavlcResidual(
    pCtx: &mut SliceCtx<'_>,
    buf: &[u8],
    pBs: &mut BsCursor,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pVlcTable: &SVlcTable,
    pNonZeroCount: &mut [u8; 48],
    iScanIdxStart: usize,
    iScanIdxEnd: usize,
    uiCbpL: u32,
    uiCbpC: u32,
) -> i32 {
    crate::decoder::parse_mb_syn_cavlc::decode_mb_cavlc_residual(
        pCtx,
        buf,
        pBs,
        dq,
        pDec,
        pVlcTable,
        pNonZeroCount,
        iScanIdxStart,
        iScanIdxEnd,
        uiCbpL,
        uiCbpC,
    )
}
#[inline(never)]
fn decode_cavlc_i_mb(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    _pRefs: PicRefs<'_>,
    pNalCur: &mut SNalUnit,
    uiEosFlag: &mut u32,
    meta: &mut CavlcSliceMeta,
) -> i32 {
    let (buf, pBs) = pNalCur.sNalData.sVclNal.sSliceBitsRead.split(pCtx.sRawData);
    if meta.has_svc_base_mode {
        let ret = check_cavlc_base_mode_slow(buf, pBs, dq);
        if ret != ERR_NONE {
            return ret;
        }
    }
    let ret = decode_cavlc_i_actual(pCtx, buf, pBs, dq, pDec, meta);
    if ret != ERR_NONE {
        return ret;
    }
    check_cavlc_eos(pBs, dq.sLayerInfo.sSliceInLayer.iMbSkipRun, uiEosFlag)
}

#[cold]
#[inline(never)]
pub fn WelsDecodeMbCavlcISlice(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    pNalCur: &mut SNalUnit,
    uiEosFlag: &mut u32,
) -> i32 {
    let mut meta = CavlcSliceMeta::new(pCtx, dq, false, Some(pNalCur));
    decode_cavlc_i_mb(pCtx, dq, pDec, pRefs, pNalCur, uiEosFlag, &mut meta)
}

#[inline(never)]
fn decode_cavlc_p_inter_sub16(
    pCtx: &mut SliceCtx<'_>,
    sNeighAvail: &SWelsNeighAvail,
    pNonZeroCount: &mut [u8; 48],
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    buf: &[u8],
    pBs: &mut BsCursor,
) -> i32 {
    let mut iMotionVector = [[[0i16; 2]; 30]; 2];
    let mut iRefIndex = [[0i8; 30]; 2];
    WelsFillCacheInter(
        sNeighAvail,
        pNonZeroCount,
        &mut iMotionVector,
        &mut iRefIndex,
        dq,
        pDec,
    );
    ParseInterInfo(
        pCtx,
        dq,
        pDec,
        pRefs,
        &mut iMotionVector,
        &mut iRefIndex,
        buf,
        pBs,
    )
}

#[inline(always)]
fn decode_cavlc_p_actual(
    pCtx: &mut SliceCtx<'_>,
    buf: &[u8],
    pBs: &mut BsCursor,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    meta: &mut CavlcSliceMeta,
) -> i32 {
    let iMbXy = dq.iMbXyIndex as usize;
    let mut uiCode = 0u32;
    let mut sNeighAvail = SWelsNeighAvail::default();
    let mut pNonZeroCount = [0u8; 48];
    GetNeighborAvailMbType(&mut sNeighAvail, Some(&*dq), &*pDec);

    let ret = BsGetUe(buf, pBs, &mut uiCode);
    if ret != 0 {
        return ret as i32;
    }
    let (mb_type, uiCbpL, uiCbpC, nzc_filled) = if uiCode < 5 {
        let mb_type = g_ksInterPMbTypeInfo[uiCode as usize].iType;
        *pDec.pMbType.get_mut(iMbXy) = mb_type;
        let (ret, filled) = if uiCode == 0 && !meta.has_svc_motion_pred {
            (
                parse_inter_p_16x16_cavlc(pCtx, dq, pDec, pRefs, &sNeighAvail, buf, pBs),
                false,
            )
        } else {
            (
                decode_cavlc_p_inter_sub16(
                    pCtx,
                    &sNeighAvail,
                    &mut pNonZeroCount,
                    dq,
                    pDec,
                    pRefs,
                    buf,
                    pBs,
                ),
                true,
            )
        };
        if ret != ERR_NONE {
            return ret;
        }
        if meta.has_svc_res_pred {
            let ret = check_cavlc_res_pred_slow(buf, pBs, dq);
            if ret != ERR_NONE {
                return ret;
            }
        }
        (mb_type, 0, 0, filled)
    } else {
        match decode_cavlc_intra_in_inter(
            pCtx,
            buf,
            pBs,
            dq,
            pDec,
            &mut sNeighAvail,
            &mut pNonZeroCount,
            meta,
            uiCode - 5,
        ) {
            Ok(Some((mt, cl, cc))) => (mt, cl, cc, true),
            Ok(None) => return ERR_NONE,
            Err(r) => return r,
        }
    };
    finish_cavlc_inter_mb(
        pCtx,
        buf,
        pBs,
        dq,
        pDec,
        &sNeighAvail,
        &mut pNonZeroCount,
        meta,
        iMbXy,
        mb_type,
        uiCbpL,
        uiCbpC,
        nzc_filled,
    )
}

/// Matches `WelsActualDecodeMbCavlcPSlice` in `decode_slice.cpp`.
#[cold]
#[inline(never)]
#[allow(dead_code)]
pub fn WelsActualDecodeMbCavlcPSlice(
    pCtx: &mut SliceCtx<'_>,
    buf: &[u8],
    pBs: &mut BsCursor,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
) -> i32 {
    let mut meta = CavlcSliceMeta::new(pCtx, dq, false, None);
    decode_cavlc_p_actual(pCtx, buf, pBs, dq, pDec, pRefs, &mut meta)
}

#[inline(never)]
fn decode_cavlc_p_mb(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    pNalCur: &mut SNalUnit,
    uiEosFlag: &mut u32,
    meta: &mut CavlcSliceMeta,
) -> i32 {
    let (buf, pBs) = pNalCur.sNalData.sVclNal.sSliceBitsRead.split(pCtx.sRawData);
    let iMbXy = dq.iMbXyIndex as usize;
    reset_mb_8x8_flags(dq, iMbXy);

    if !pDec.bList1Clean {
        pDec.pRefIndex[LIST_1].get_mut(iMbXy).fill(REF_NOT_IN_LIST);
        pDec.pMv[LIST_1].get_mut(iMbXy).fill([0; MV_A]);
    }

    let mut skip_run = dq.sLayerInfo.sSliceInLayer.iMbSkipRun;
    if skip_run == -1 {
        let mut uiCode = 0u32;
        if BsGetUe(buf, pBs, &mut uiCode) != 0 {
            return ERR_INFO_INVALID_ACCESS;
        }
        skip_run = uiCode as i32;
        dq.sLayerInfo.sSliceInLayer.iMbSkipRun = skip_run;
        if skip_run == -1 {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_PARAM);
        }
    }

    let bSkip = skip_run != 0;
    skip_run -= 1;
    dq.sLayerInfo.sSliceInLayer.iMbSkipRun = skip_run;
    if bSkip {
        let mut iMv = [0i16; 2];
        *pDec.pMbType.get_mut(iMbXy) = MB_TYPE_SKIP;
        dq.grid.nzc.get_mut(iMbXy).fill(0);
        pDec.pRefIndex[0].get_mut(iMbXy).fill(0);
        PredPSkipMvFromNeighbor(dq, pDec, &mut iMv);
        pDec.pMv[0].get_mut(iMbXy).fill(iMv);
        meta.store_unchanged_qp(dq, iMbXy);
        *dq.grid.cbp.get_mut(iMbXy) = 0;
    } else {
        if meta.has_svc_base_mode {
            let ret = check_cavlc_base_mode_slow(buf, pBs, dq);
            if ret != ERR_NONE {
                return ret;
            }
        }
        let ret = decode_cavlc_p_actual(pCtx, buf, pBs, dq, pDec, pRefs, meta);
        if ret != ERR_NONE {
            return ret;
        }
    }
    check_cavlc_eos(pBs, skip_run, uiEosFlag)
}

#[cold]
#[inline(never)]
pub fn WelsDecodeMbCavlcPSlice(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    pNalCur: &mut SNalUnit,
    uiEosFlag: &mut u32,
) -> i32 {
    let mut meta = CavlcSliceMeta::for_strip(pCtx, dq, pDec, pRefs, pNalCur);
    decode_cavlc_p_mb(pCtx, dq, pDec, pRefs, pNalCur, uiEosFlag, &mut meta)
}

/// Matches `WelsActualDecodeMbCavlcBSlice` in `decode_slice.cpp`.
///
#[inline(never)]
fn decode_cavlc_b_inter_sub16(
    pCtx: &mut SliceCtx<'_>,
    sNeighAvail: &SWelsNeighAvail,
    pNonZeroCount: &mut [u8; 48],
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    buf: &[u8],
    pBs: &mut BsCursor,
) -> i32 {
    let mut iMotionVector = [[[0i16; 2]; 30]; 2];
    let mut iRefIndex = [[0i8; 30]; 2];
    WelsFillCacheInter(
        sNeighAvail,
        pNonZeroCount,
        &mut iMotionVector,
        &mut iRefIndex,
        dq,
        pDec,
    );
    ParseInterBInfo(
        pCtx,
        dq,
        pDec,
        pRefs,
        &mut iMotionVector,
        &mut iRefIndex,
        buf,
        pBs,
    )
}

/// Identical to [`WelsActualDecodeMbCavlcPSlice`] apart from the inter/intra
/// `mb_type` split (23 instead of 5), the mb-type table and the motion parser,
/// so the residual half is shared through [`WelsDecodeMbCavlcResidual`].
#[inline(always)]
fn decode_cavlc_b_actual(
    pCtx: &mut SliceCtx<'_>,
    buf: &[u8],
    pBs: &mut BsCursor,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    meta: &mut CavlcSliceMeta,
) -> i32 {
    let iMbXy = dq.iMbXyIndex as usize;
    let mut uiCode = 0u32;
    let mut sNeighAvail = SWelsNeighAvail::default();
    let mut pNonZeroCount = [0u8; 48];
    GetNeighborAvailMbType(&mut sNeighAvail, Some(&*dq), &*pDec);

    let ret = BsGetUe(buf, pBs, &mut uiCode);
    if ret != 0 {
        return ret as i32;
    }
    let (mb_type, uiCbpL, uiCbpC, nzc_filled) = if uiCode < 23 {
        let init_mb_type = g_ksInterBMbTypeInfo[uiCode as usize].iType;
        *pDec.pMbType.get_mut(iMbXy) = init_mb_type;
        let (ret, filled) = if uiCode == 0 {
            let mut pMvDirect = [[0i16; 2]; LIST_A];
            let mut iRef = [0i8; LIST_A];
            let mut subMbType: SubMbType = 0;
            let r = if meta.direct_spatial {
                PredMvBDirectSpatial(pCtx, dq, pDec, pRefs, &mut pMvDirect, &mut iRef, &mut subMbType)
            } else {
                PredBDirectTemporal(pCtx, dq, pDec, pRefs, &mut pMvDirect, &mut iRef, &mut subMbType)
            };
            (r, false)
        } else if uiCode <= 3 && !meta.has_svc_motion_pred {
            (
                parse_inter_b_16x16_cavlc(
                    pCtx,
                    dq,
                    pDec,
                    pRefs,
                    &sNeighAvail,
                    init_mb_type,
                    buf,
                    pBs,
                ),
                false,
            )
        } else {
            (
                decode_cavlc_b_inter_sub16(
                    pCtx,
                    &sNeighAvail,
                    &mut pNonZeroCount,
                    dq,
                    pDec,
                    pRefs,
                    buf,
                    pBs,
                ),
                true,
            )
        };
        if ret != ERR_NONE {
            return ret;
        }
        if meta.has_svc_res_pred {
            let ret = check_cavlc_res_pred_slow(buf, pBs, dq);
            if ret != ERR_NONE {
                return ret;
            }
        }
        // Reload once because `PredMvBDirectSpatial` / `PredBDirectTemporal` update `pMbType`.
        (*pDec.pMbType.get(iMbXy), 0, 0, filled)
    } else {
        match decode_cavlc_intra_in_inter(
            pCtx,
            buf,
            pBs,
            dq,
            pDec,
            &mut sNeighAvail,
            &mut pNonZeroCount,
            meta,
            uiCode - 23,
        ) {
            Ok(Some((mt, cl, cc))) => (mt, cl, cc, true),
            Ok(None) => return ERR_NONE,
            Err(r) => return r,
        }
    };
    finish_cavlc_inter_mb(
        pCtx,
        buf,
        pBs,
        dq,
        pDec,
        &sNeighAvail,
        &mut pNonZeroCount,
        meta,
        iMbXy,
        mb_type,
        uiCbpL,
        uiCbpC,
        nzc_filled,
    )
}

#[cold]
#[inline(never)]
#[allow(dead_code)]
pub fn WelsActualDecodeMbCavlcBSlice(
    pCtx: &mut SliceCtx<'_>,
    buf: &[u8],
    pBs: &mut BsCursor,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
) -> i32 {
    let mut meta = CavlcSliceMeta::new(pCtx, dq, false, None);
    decode_cavlc_b_actual(pCtx, buf, pBs, dq, pDec, pRefs, &mut meta)
}

#[inline(never)]
fn decode_cavlc_b_mb(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    pNalCur: &mut SNalUnit,
    uiEosFlag: &mut u32,
    meta: &mut CavlcSliceMeta,
) -> i32 {
    let (buf, pBs) = pNalCur.sNalData.sVclNal.sSliceBitsRead.split(pCtx.sRawData);
    let iMbXy = dq.iMbXyIndex as usize;
    reset_mb_8x8_flags(dq, iMbXy);

    let mut skip_run = dq.sLayerInfo.sSliceInLayer.iMbSkipRun;
    if skip_run == -1 {
        let mut uiCode = 0u32;
        if BsGetUe(buf, pBs, &mut uiCode) != 0 {
            return ERR_INFO_INVALID_ACCESS;
        }
        skip_run = uiCode as i32;
        dq.sLayerInfo.sSliceInLayer.iMbSkipRun = skip_run;
        if skip_run == -1 || uiCode > ((dq.iMbWidth * dq.iMbHeight - iMbXy as i32) as u32) {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_MB_SKIP_RUN);
        }
    }

    let bSkip = skip_run != 0;
    skip_run -= 1;
    dq.sLayerInfo.sSliceInLayer.iMbSkipRun = skip_run;
    if bSkip {
        let mut iMv = [[0i16; 2]; LIST_A];
        let mut iRef = [0i8; LIST_A];
        *pDec.pMbType.get_mut(iMbXy) = MB_TYPE_SKIP | MB_TYPE_DIRECT;
        dq.grid.nzc.get_mut(iMbXy).fill(0);
        pDec.pRefIndex[LIST_0].get_mut(iMbXy).fill(0);
        pDec.pRefIndex[LIST_1].get_mut(iMbXy).fill(0);
        if meta.b_skip_ref_lost {
            *pCtx.bMbRefConcealed = true;
        }
        let mut subMbType: SubMbType = 0;
        let ret = if meta.direct_spatial {
            PredMvBDirectSpatial(pCtx, dq, pDec, pRefs, &mut iMv, &mut iRef, &mut subMbType)
        } else {
            PredBDirectTemporal(pCtx, dq, pDec, pRefs, &mut iMv, &mut iRef, &mut subMbType)
        };
        if ret != ERR_NONE {
            return ret;
        }
        if meta.b_skip_update_qp {
            meta.store_unchanged_qp(dq, iMbXy);
        }
        *dq.grid.cbp.get_mut(iMbXy) = 0;
    } else {
        if meta.has_svc_base_mode {
            let ret = check_cavlc_base_mode_slow(buf, pBs, dq);
            if ret != ERR_NONE {
                return ret;
            }
        }
        let ret = decode_cavlc_b_actual(pCtx, buf, pBs, dq, pDec, pRefs, meta);
        if ret != ERR_NONE {
            return ret;
        }
    }
    check_cavlc_eos(pBs, skip_run, uiEosFlag)
}

/// Matches `WelsDecodeMbCavlcBSlice` in `decode_slice.cpp`.
#[cold]
#[inline(never)]
pub fn WelsDecodeMbCavlcBSlice(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    pNalCur: &mut SNalUnit,
    uiEosFlag: &mut u32,
) -> i32 {
    let mut meta = CavlcSliceMeta::for_strip(pCtx, dq, pDec, pRefs, pNalCur);
    decode_cavlc_b_mb(pCtx, dq, pDec, pRefs, pNalCur, uiEosFlag, &mut meta)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn decode_cavlc_strip_loop<F>(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    pNalCur: &mut SNalUnit,
    span: StripSpan,
    ui_eos_flag: &mut u32,
    meta: &mut CavlcSliceMeta,
    mut dec_mb: F,
) -> StripDecodeOut
where
    F: FnMut(
        &mut SliceCtx<'_>,
        &mut DqLayerState,
        &mut SPicture,
        PicRefs<'_>,
        &mut SNalUnit,
        &mut u32,
        &mut CavlcSliceMeta,
    ) -> i32,
{
    dq.iMbY = span.y0;
    let mut mb = span.start;
    let mut x = span.x0;
    let mut any_concealed = false;
    let mut ret_out = ERR_NONE;
    let mut done = false;
    *pCtx.bMbRefConcealed = false;
    while mb < span.end {
        dq.iMbXyIndex = mb;
        dq.iMbX = x;
        *dq.grid.slice_idc.get_mut(mb as usize) = span.slice_idc;
        let ret = dec_mb(pCtx, dq, pDec, pRefs, pNalCur, ui_eos_flag, meta);
        let concealed = *pCtx.bMbRefConcealed;
        if concealed || any_concealed {
            *pCtx.bMbRefConcealed = false;
            record_strip_concealed(
                dq.grid.mb_ref_concealed_flag.as_mut_slice(),
                span.start as usize,
                mb as usize,
                concealed,
                &mut any_concealed,
            );
        }
        if ret != ERR_NONE {
            ret_out = ret;
            done = true;
            break;
        }
        mb += 1;
        x += 1;
        if *ui_eos_flag != 0 {
            done = true;
            break;
        }
    }
    if !any_concealed {
        let written_end = if ret_out != ERR_NONE { mb + 1 } else { mb };
        dq.grid.mb_ref_concealed_flag.as_mut_slice()[span.start as usize..written_end as usize]
            .fill(false);
    }
    dq.sLayerInfo.sSliceInLayer.iTotalMbInCurSlice += mb - span.start;
    StripDecodeOut {
        end: mb,
        ret: ret_out,
        any_concealed,
        done,
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_cavlc_strip_p1(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    pNalCur: &mut SNalUnit,
    span: StripSpan,
    ui_eos_flag: &mut u32,
) -> StripDecodeOut {
    let mut meta = CavlcSliceMeta::for_strip(pCtx, dq, pDec, pRefs, pNalCur);
    match pCtx.eSliceType {
        EWelsSliceType::P_SLICE => decode_cavlc_strip_loop(
            pCtx, dq, pDec, pRefs, pNalCur, span, ui_eos_flag, &mut meta, decode_cavlc_p_mb,
        ),
        EWelsSliceType::B_SLICE => decode_cavlc_strip_loop(
            pCtx, dq, pDec, pRefs, pNalCur, span, ui_eos_flag, &mut meta, decode_cavlc_b_mb,
        ),
        _ => decode_cavlc_strip_loop(
            pCtx, dq, pDec, pRefs, pNalCur, span, ui_eos_flag, &mut meta, decode_cavlc_i_mb,
        ),
    }
}

#[cfg(test)]
mod cavlc_slice_meta_tests {
    use super::*;
    use crate::safe::bits::BsWriter;
    use crate::safe::mb_grid::MbDims;

    #[test]
    fn exp22a_cavlc_slice_meta_qp_eos_and_svc_helpers() {
        let off = [-6, 12];
        assert_eq!(CavlcSliceMeta::calc_chroma_qp(0, off), [0, 12]);
        assert_eq!(CavlcSliceMeta::calc_chroma_qp(51, off), [38, 39]);

        let mut dq = DqLayerState::for_grid(MbDims::new(1, 1));
        dq.sLayerInfo.sSliceInLayer.iLastMbQp = 20;
        let mut meta = CavlcSliceMeta {
            chroma_qp_off: off,
            last_chroma_qp: CavlcSliceMeta::calc_chroma_qp(20, off),
            scan_start: 0,
            scan_end: 15,
            transform8x8: false,
            has_chroma: true,
            direct_8x8_inf: false,
            direct_spatial: true,
            b_skip_ref_lost: false,
            b_skip_update_qp: true,
            has_svc_base_mode: false,
            has_svc_motion_pred: false,
            has_svc_res_pred: false,
        };

        meta.store_unchanged_qp(&mut dq, 0);
        assert_eq!(*dq.grid.luma_qp.get(0), 20);
        assert_eq!(
            *dq.grid.chroma_qp.get(0),
            CavlcSliceMeta::calc_chroma_qp(20, off)
        );

        let mut w = BsWriter::new();
        let mut enc = [0u8; 32];
        for d in [0i32, 20, 25, -26, -27, 26] {
            w.write_se(&mut enc, d);
        }
        w.flush(&mut enc);
        let mut bs = BsCursor::init(&enc, 200).unwrap();
        for expected_qp in [20i32, 40, 13, 39] {
            assert_eq!(meta.parse_and_apply_qp(&enc, &mut bs, &mut dq, 0), ERR_NONE);
            assert_eq!(dq.sLayerInfo.sSliceInLayer.iLastMbQp, expected_qp);
            assert_eq!(*dq.grid.luma_qp.get(0), expected_qp as i8);
            assert_eq!(
                meta.last_chroma_qp,
                CavlcSliceMeta::calc_chroma_qp(expected_qp, off)
            );
            assert_eq!(*dq.grid.chroma_qp.get(0), meta.last_chroma_qp);
        }
        let inv_qp = GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_QP);
        assert_eq!(meta.parse_and_apply_qp(&enc, &mut bs, &mut dq, 0), inv_qp);
        assert_eq!(meta.parse_and_apply_qp(&enc, &mut bs, &mut dq, 0), inv_qp);

        // check_cavlc_eos across used < limit, == limit (skip_run 1 vs 0), and > limit.
        let buf = [0x80u8, 0, 0, 0, 0, 0];
        let mut bs_eos = BsCursor::init(&buf, 8).unwrap();
        let mut eos = 0u32;
        assert_eq!(check_cavlc_eos(&bs_eos, 0, &mut eos), ERR_NONE);
        assert_eq!(eos, 0);
        assert_eq!(bs_eos.get_bits(&buf, 7), Ok(0x40));
        assert_eq!(check_cavlc_eos(&bs_eos, 1, &mut eos), ERR_NONE);
        assert_eq!(eos, 0);
        assert_eq!(check_cavlc_eos(&bs_eos, 0, &mut eos), ERR_NONE);
        assert_eq!(eos, 1);
        assert_eq!(bs_eos.get_one_bit(&buf), Ok(0));
        assert_eq!(
            check_cavlc_eos(&bs_eos, 0, &mut eos),
            GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_BS_INCOMPLETE)
        );

        // Cold SVC base-mode and residual-pred helpers preserve exact error levels.
        let sh_ext = &mut dq.sLayerInfo.sSliceInLayer.sSliceHeaderExt;
        sh_ext.bDefaultBaseModeFlag = true;
        sh_ext.bAdaptiveBaseModeFlag = false;
        let svc_buf = [0b0101_0000u8, 0, 0, 0, 0];
        let mut bs_svc = BsCursor::init(&svc_buf, 8).unwrap();
        assert_eq!(
            check_cavlc_base_mode_slow(&svc_buf, &mut bs_svc, &dq),
            GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_UNSUPPORTED_ILP)
        );
        dq.sLayerInfo.sSliceInLayer.sSliceHeaderExt.bAdaptiveBaseModeFlag = true;
        assert_eq!(
            check_cavlc_base_mode_slow(&svc_buf, &mut bs_svc, &dq),
            ERR_NONE
        );
        assert_eq!(
            check_cavlc_base_mode_slow(&svc_buf, &mut bs_svc, &dq),
            GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_UNSUPPORTED_ILP)
        );
        dq.sLayerInfo.sSliceInLayer.sSliceHeaderExt.bDefaultResidualPredFlag = true;
        dq.sLayerInfo.sSliceInLayer.sSliceHeaderExt.bAdaptiveResidualPredFlag = false;
        assert_eq!(
            check_cavlc_res_pred_slow(&svc_buf, &mut bs_svc, &dq),
            GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_UNSUPPORTED_ILP)
        );
        dq.sLayerInfo.sSliceInLayer.sSliceHeaderExt.bAdaptiveResidualPredFlag = true;
        assert_eq!(
            check_cavlc_res_pred_slow(&svc_buf, &mut bs_svc, &dq),
            ERR_NONE
        );
        assert_eq!(
            check_cavlc_res_pred_slow(&svc_buf, &mut bs_svc, &dq),
            GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_UNSUPPORTED_ILP)
        );
    }
}

pub fn ParseIntra4x4Mode(
    pCtx: &mut SliceCtx<'_>,
    pDec: &mut SPicture,
    pNeighAvail: &mut SWelsNeighAvail,
    pIntraPredMode: &mut [i8; 48],
    buf: &[u8],
    pBsAux: &mut BsCursor,
    pCurDqLayer: &mut DqLayerState,
) -> i32 {
    parse_intra_nxn_mode(pCtx, pDec, pNeighAvail, pIntraPredMode, buf, pBsAux, pCurDqLayer, false)
}

pub fn ParseIntra8x8Mode(
    pCtx: &mut SliceCtx<'_>,
    pDec: &mut SPicture,
    pNeighAvail: &mut SWelsNeighAvail,
    pIntraPredMode: &mut [i8; 48],
    buf: &[u8],
    pBsAux: &mut BsCursor,
    pCurDqLayer: &mut DqLayerState,
) -> i32 {
    parse_intra_nxn_mode(pCtx, pDec, pNeighAvail, pIntraPredMode, buf, pBsAux, pCurDqLayer, true)
}

/// Copies the bottom-row and right-column intra modes into `dq.grid.intra_pred_mode[iMbXy]`.
/// Entries `1..3` feed the left-neighbour cache of the next macroblock
/// (`WelsFillCacheConstrain0IntraNxN` reads `[3]`).
#[inline(always)]
fn store_intra_pred_mode_border(dq: &mut DqLayerState, iMbXy: usize, pIntraPredMode: &[i8; 48]) {
    let dst_modes = dq.grid.intra_pred_mode.get_mut(iMbXy);
    dst_modes[0] = pIntraPredMode[1 + 8 * 4];
    dst_modes[1] = pIntraPredMode[2 + 8 * 4];
    dst_modes[2] = pIntraPredMode[3 + 8 * 4];
    dst_modes[3] = pIntraPredMode[4 + 8 * 4];
    dst_modes[4] = pIntraPredMode[4 + 8 * 1];
    dst_modes[5] = pIntraPredMode[4 + 8 * 2];
    dst_modes[6] = pIntraPredMode[4 + 8 * 3];
}

/// Packs per-block 4-bit neighbor availability `(rt << 3) | (left << 2) | (top << 1) | lt`
/// into 4-bit nibbles of a `u64` (block `i` in bits `4*i..4*i+4`) for every 4-bit macroblock
/// availability mask `avail4 = (rt << 3) | (left << 2) | (lt << 1) | top`.
const fn build_intra_avail_nibbles(is_8x8: bool) -> [u64; 16] {
    let mut out = [0u64; 16];
    let mut avail4 = 0usize;
    while avail4 < 16 {
        let mut mask: u32 = 0;
        if (avail4 & 0x01) != 0 {
            mask |= 0x0000_001e; // top: 1, 2, 3, 4
        }
        if (avail4 & 0x02) != 0 {
            mask |= 0x0000_0001; // left_top: 0
        }
        if (avail4 & 0x04) != 0 {
            mask |= 0x0104_1040; // left: 6, 12, 18, 24
        }
        if (avail4 & 0x08) != 0 {
            mask |= 0x0000_0020; // right_top: 5
        }
        let mut packed: u64 = 0;
        let count = if is_8x8 { 4 } else { 16 };
        let rt_off = if is_8x8 { 4 } else { 5 };
        let mut i = 0usize;
        while i < count {
            let blk = if is_8x8 { i << 2 } else { i };
            let c = g_kuiCache30ScanIdx[blk] as u32;
            let nib = (((mask >> (c - rt_off)) & 1) << 3)
                | (((mask >> (c - 1)) & 1) << 2)
                | (((mask >> (c - 6)) & 1) << 1)
                | ((mask >> (c - 7)) & 1);
            packed |= (nib as u64) << (i * 4);
            mask |= (if is_8x8 { 0xc3u32 } else { 1u32 }) << c;
            i += 1;
        }
        out[avail4] = packed;
        avail4 += 1;
    }
    out
}

/// Maps `[mode][bits]` (`mode in 0..=8`, `bits = (rt << 3) | (left << 2) | (top << 1) | lt`)
/// to the exact `CheckIntraNxNPredMode` final mode (`0..=13`), or `-1` if unavailable.
const fn build_intra_nxn_mode_lut() -> [[i8; 16]; 9] {
    let mut lut = [[-1i8; 16]; 9];
    let mut mode = 0usize;
    while mode < 9 {
        let mut bits = 0usize;
        while bits < 16 {
            let lt = (bits & 1) != 0;
            let top = (bits & 2) != 0;
            let left = (bits & 4) != 0;
            let rt = (bits & 8) != 0;
            lut[mode][bits] = match mode {
                2 => {
                    if left && top {
                        2
                    } else if left {
                        crate::decoder::parse_mb_syn_cavlc::I4_PRED_DC_L
                    } else if top {
                        crate::decoder::parse_mb_syn_cavlc::I4_PRED_DC_T
                    } else {
                        crate::decoder::parse_mb_syn_cavlc::I4_PRED_DC_128
                    }
                }
                0 => {
                    if top {
                        0
                    } else {
                        -1
                    }
                }
                1 | 8 => {
                    if left {
                        mode as i8
                    } else {
                        -1
                    }
                }
                3 => {
                    if !top {
                        -1
                    } else if rt {
                        3
                    } else {
                        crate::decoder::parse_mb_syn_cavlc::I4_PRED_DDL_TOP
                    }
                }
                7 => {
                    if !top {
                        -1
                    } else if rt {
                        7
                    } else {
                        crate::decoder::parse_mb_syn_cavlc::I4_PRED_VL_TOP
                    }
                }
                4..=6 => {
                    if left && top && lt {
                        mode as i8
                    } else {
                        -1
                    }
                }
                _ => -1,
            };
            bits += 1;
        }
        mode += 1;
    }
    lut
}

const INTRA_4X4_AVAIL_NIBBLES: [u64; 16] = build_intra_avail_nibbles(false);
const INTRA_8X8_AVAIL_NIBBLES: [u64; 16] = build_intra_avail_nibbles(true);
const INTRA_NXN_MODE_LUT: [[i8; 16]; 9] = build_intra_nxn_mode_lut();

#[inline(always)]
fn intra_nxn_avail4(constraint: IntraPredConstraint, avail: &SWelsNeighAvail) -> u8 {
    match constraint {
        IntraPredConstraint::Constrain0 => {
            (((avail.iRightTopAvail != 0) as u8) << 3)
                | (((avail.iLeftAvail != 0) as u8) << 2)
                | (((avail.iLeftTopAvail != 0) as u8) << 1)
                | ((avail.iTopAvail != 0) as u8)
        }
        IntraPredConstraint::Constrain1 => {
            (((avail.iRightTopAvail != 0 && IS_INTRA(avail.iRightTopType)) as u8) << 3)
                | (((avail.iLeftAvail != 0 && IS_INTRA(avail.iLeftType)) as u8) << 2)
                | (((avail.iLeftTopAvail != 0 && IS_INTRA(avail.iLeftTopType)) as u8) << 1)
                | ((avail.iTopAvail != 0 && IS_INTRA(avail.iTopType)) as u8)
        }
    }
}

#[inline(always)]
fn pred_intra_4x4_mode_at(pIntraPredMode: &[i8; 48], scan8: usize) -> i32 {
    let top = pIntraPredMode[scan8 - 8];
    let left = pIntraPredMode[scan8 - 1];
    if left == -1 || top == -1 {
        2
    } else {
        left.min(top) as i32
    }
}

#[inline(always)]
fn check_intra_nxn_lut(best: i8, bits: usize) -> i8 {
    let bu = best as u8;
    if bu > 8 {
        -1
    } else {
        INTRA_NXN_MODE_LUT[bu as usize][bits & 0x0f]
    }
}

/// Cold fallback when `ParseIntra{4x4,8x8}Mode` is invoked directly on a CABAC slice
/// (normal CABAC MB parsing calls `parse_intra_nxn_mode_cabac` directly).
#[cold]
#[inline(never)]
fn parse_intra_nxn_mode_entropy_cold(
    pCtx: &mut SliceCtx<'_>,
    pDec: &SPicture,
    pNeighAvail: &mut SWelsNeighAvail,
    pIntraPredMode: &mut [i8; 48],
    dq: &mut DqLayerState,
    is_8x8: bool,
) -> i32 {
    let iMbXy = dq.iMbXyIndex as usize;
    let mut iSampleAvail = [0i32; 30];
    let mut iCode = 0i32;
    pCtx.eIntraPredConstraint
        .MapNxNNeighToSample(pNeighAvail, &mut iSampleAvail);
    let mut uiNeighAvail = ((iSampleAvail[6] << 2) | (iSampleAvail[0] << 1) | iSampleAvail[1]) as u8;
    if is_8x8 {
        uiNeighAvail |= (iSampleAvail[5] << 3) as u8;
        *dq.grid.intra_nxn_avail_flag.get_mut(iMbXy) = uiNeighAvail;
    }
    let count = if is_8x8 { 4usize } else { 16usize };
    let span = if is_8x8 { 4usize } else { 1usize };
    for i in 0..count {
        let ret = ParseIntraPredModeLumaCabac(pCtx, &mut iCode);
        if ret != ERR_NONE {
            return ret;
        }
        let blk_idx = if is_8x8 { i << 2 } else { i };
        let kiPredMode = PredIntra4x4Mode(pIntraPredMode, blk_idx as i32);
        let mut iBestMode = if iCode == -1 {
            kiPredMode as i8
        } else {
            (iCode + (iCode >= kiPredMode) as i32) as i8
        };
        let iFinalMode = CheckIntraNxNPredMode(&iSampleAvail, &mut iBestMode, blk_idx as i32, is_8x8);
        if iFinalMode == GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INVALID_INTRA4X4_MODE) {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_I4x4_PRED_MODE);
        }
        let pIntra4x4FinalMode = dq.grid.intra4x4_final_mode.get_mut(iMbXy);
        for j in 0..span {
            pIntra4x4FinalMode[g_kuiScan4[blk_idx + j] as usize] = iFinalMode as i8;
            pIntraPredMode[g_kuiScan8[blk_idx + j] as usize] = iBestMode;
            iSampleAvail[g_kCache30ScanIdx[blk_idx + j] as usize] = 1;
        }
    }
    store_intra_pred_mode_border(dq, iMbXy, pIntraPredMode);
    if pCtx.uiChromaFormatIdc() == 0 {
        return ERR_NONE;
    }
    finish_intra_chroma_cabac(pCtx, dq, pDec, iMbXy, uiNeighAvail, (uiNeighAvail & 0x07) == 0x07)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn parse_intra_nxn_mode(
    pCtx: &mut SliceCtx<'_>,
    pDec: &mut SPicture,
    pNeighAvail: &mut SWelsNeighAvail,
    pIntraPredMode: &mut [i8; 48],
    buf: &[u8],
    pBsAux: &mut BsCursor,
    dq: &mut DqLayerState,
    is_8x8: bool,
) -> i32 {
    let pps_entropy = pCtx
        .pps_of(dq.sLayerInfo.pps_id)
        .is_some_and(|p| p.bEntropyCodingModeFlag);
    if pps_entropy {
        return parse_intra_nxn_mode_entropy_cold(
            pCtx,
            &*pDec,
            pNeighAvail,
            pIntraPredMode,
            dq,
            is_8x8,
        );
    }

    let iMbXy = dq.iMbXyIndex as usize;
    let avail4 = intra_nxn_avail4(pCtx.eIntraPredConstraint, pNeighAvail);
    let uiNeighAvail = if is_8x8 { avail4 } else { avail4 & 0x07 };
    if is_8x8 {
        *dq.grid.intra_nxn_avail_flag.get_mut(iMbXy) = uiNeighAvail;
    }

    let mut avail_nibbles = if is_8x8 {
        INTRA_8X8_AVAIL_NIBBLES[avail4 as usize]
    } else {
        INTRA_4X4_AVAIL_NIBBLES[avail4 as usize]
    };
    let chroma_idc = pCtx.uiChromaFormatIdc();
    let mut bs = *pBsAux;
    let pIntra4x4FinalMode = dq.grid.intra4x4_final_mode.get_mut(iMbXy);
    let count = if is_8x8 { 4usize } else { 16usize };
    for i in 0..count {
        let prev = match bs.get_one_bit(buf) {
            Ok(v) => v,
            Err(err) => {
                *pBsAux = bs;
                return i32::from(err);
            }
        };
        let blk_idx = if is_8x8 { i << 2 } else { i };
        let scan8 = g_kuiScan8[blk_idx] as usize;
        let kiPredMode = pred_intra_4x4_mode_at(pIntraPredMode, scan8);
        let iBestMode = if prev != 0 {
            kiPredMode as i8
        } else {
            let rem = match bs.get_bits(buf, 3) {
                Ok(v) => v as i32,
                Err(err) => {
                    *pBsAux = bs;
                    return i32::from(err);
                }
            };
            (rem + (rem >= kiPredMode) as i32) as i8
        };
        let bits = (avail_nibbles & 0x0f) as usize;
        avail_nibbles >>= 4;
        let iFinalMode = check_intra_nxn_lut(iBestMode, bits);
        if iFinalMode < 0 {
            *pBsAux = bs;
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_I4x4_PRED_MODE);
        }
        if is_8x8 {
            for j in 0..4usize {
                pIntra4x4FinalMode[g_kuiScan4[blk_idx + j] as usize] = iFinalMode;
                pIntraPredMode[g_kuiScan8[blk_idx + j] as usize] = iBestMode;
            }
        } else {
            pIntra4x4FinalMode[g_kuiScan4[i] as usize] = iFinalMode;
            pIntraPredMode[scan8] = iBestMode;
        }
    }

    store_intra_pred_mode_border(dq, iMbXy, pIntraPredMode);
    if chroma_idc == 0 {
        *pBsAux = bs;
        return ERR_NONE;
    }
    let uiCode = match bs.get_ue(buf) {
        Ok(v) => v,
        Err(err) => {
            *pBsAux = bs;
            return i32::from(err);
        }
    };
    *pBsAux = bs;
    if uiCode > MAX_PRED_MODE_ID_CHROMA as u32 {
        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_I_CHROMA_PRED_MODE);
    }
    let pChromaPredMode = dq.grid.chroma_pred_mode.get_mut(iMbXy);
    *pChromaPredMode = uiCode as i8;
    if (avail4 & 0x07) != 0x07 && CheckIntraChromaPredMode(uiNeighAvail, pChromaPredMode) != 0 {
        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_I_CHROMA_PRED_MODE);
    }
    ERR_NONE
}

pub fn ParseIntra16x16Mode(
    pCtx: &mut SliceCtx<'_>,
    pDec: &mut SPicture,
    pNeighAvail: &mut SWelsNeighAvail,
    buf: &[u8],
    pBsAux: &mut BsCursor,
    pCurDqLayer: &mut DqLayerState,
) -> i32 {
    let dq: &mut DqLayerState = pCurDqLayer;
    let iMbXy = dq.iMbXyIndex as usize;
    let mut uiNeighAvail = 0u8;
    let mut uiCode = 0u32;
    let mut iCode = 0i32;

    pCtx.eIntraPredConstraint
        .Map16x16NeighToSample(pNeighAvail, &mut uiNeighAvail);

    let pMode = &mut dq.grid.intra_pred_mode.get_mut(iMbXy)[7];
    if CheckIntra16x16PredMode(uiNeighAvail, pMode) != 0 {
        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_I16x16_PRED_MODE);
    }
    if pCtx.uiChromaFormatIdc() == 0 {
        return ERR_NONE;
    }

    let pps_entropy = pCtx
        .pps_of(dq.sLayerInfo.pps_id)
        .is_some_and(|p| p.bEntropyCodingModeFlag);

    if pps_entropy {
        let ret = ParseIntraPredModeChromaCabac(pCtx, dq, &*pDec, uiNeighAvail, &mut iCode);
        if ret != ERR_NONE {
            return ret;
        }
        if iCode > MAX_PRED_MODE_ID_CHROMA {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_I_CHROMA_PRED_MODE);
        }
        *dq.grid.chroma_pred_mode.get_mut(iMbXy) = iCode as i8;
    } else {
        let ret = BsGetUe(buf, &mut *pBsAux, &mut uiCode);
        if ret != 0 {
            return ret as i32;
        }
        if uiCode > MAX_PRED_MODE_ID_CHROMA as u32 {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_I_CHROMA_PRED_MODE);
        }
        *dq.grid.chroma_pred_mode.get_mut(iMbXy) = uiCode as i8;
    }

    let pChromaPredMode = dq.grid.chroma_pred_mode.get_mut(iMbXy);
    if *pChromaPredMode == -1 || CheckIntraChromaPredMode(uiNeighAvail, pChromaPredMode) != 0 {
        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_I_CHROMA_PRED_MODE);
    }
    ERR_NONE
}

#[inline(never)]
fn finish_intra_chroma_cabac(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &SPicture,
    iMbXy: usize,
    uiNeighAvail: u8,
    interior: bool,
) -> i32 {
    let cabac_win = pCtx.rbsp;
    let ctxs = &mut *pCtx.pCabacCtx;
    let engine = &mut *pCtx.sCabacDecEngine;
    let mut st = CabacState::load(engine);
    let mut pos_val = engine.pos;
    let iCode = match parse_intra_chroma_mode_with_st(
        &mut st,
        cabac_win,
        &mut pos_val,
        ctxs,
        dq,
        pDec,
        uiNeighAvail,
    ) {
        Ok(v) => v,
        Err(err) => {
            engine.pos = pos_val;
            st.store(engine);
            return err;
        }
    };
    engine.pos = pos_val;
    st.store(engine);
    if (iCode as u32) > MAX_PRED_MODE_ID_CHROMA as u32 {
        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_I_CHROMA_PRED_MODE);
    }
    let pChromaPredMode = dq.grid.chroma_pred_mode.get_mut(iMbXy);
    *pChromaPredMode = iCode as i8;
    if !interior && CheckIntraChromaPredMode(uiNeighAvail, pChromaPredMode) != 0 {
        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_I_CHROMA_PRED_MODE);
    }
    ERR_NONE
}

#[inline(never)]
fn parse_intra_nxn_mode_cabac<const IS_8X8: bool>(
    pCtx: &mut SliceCtx<'_>,
    pDec: &SPicture,
    pNeighAvail: &mut SWelsNeighAvail,
    pIntraPredMode: &mut [i8; 48],
    dq: &mut DqLayerState,
) -> i32 {
    let iMbXy = dq.iMbXyIndex as usize;
    let avail4 = intra_nxn_avail4(pCtx.eIntraPredConstraint, pNeighAvail);
    let uiNeighAvail = if IS_8X8 { avail4 } else { avail4 & 0x07 };
    if IS_8X8 {
        *dq.grid.intra_nxn_avail_flag.get_mut(iMbXy) = uiNeighAvail;
    }
    let mut avail_nibbles = if IS_8X8 {
        INTRA_8X8_AVAIL_NIBBLES[avail4 as usize]
    } else {
        INTRA_4X4_AVAIL_NIBBLES[avail4 as usize]
    };
    let chroma_idc = pCtx.uiChromaFormatIdc();
    let cabac_win = pCtx.rbsp;
    let ctxs = &mut *pCtx.pCabacCtx;
    let ipr_base = NEW_CTX_OFFSET_IPR as usize;
    let mut c0 = ctxs[ipr_base];
    let mut c1 = ctxs[ipr_base + 1];
    let engine = &mut *pCtx.sCabacDecEngine;
    let mut st = CabacState::load(engine);
    let mut pos_val = engine.pos;

    let pIntra4x4FinalMode = dq.grid.intra4x4_final_mode.get_mut(iMbXy);
    let count = if IS_8X8 { 4usize } else { 16usize };
    for i in 0..count {
        let prev =
            match parse_intra_luma_mode_step(&mut st, cabac_win, &mut pos_val, &mut c0, &mut c1) {
                Ok(v) => v,
                Err(err) => {
                    ctxs[ipr_base] = c0;
                    ctxs[ipr_base + 1] = c1;
                    engine.pos = pos_val;
                    st.store(engine);
                    return err;
                }
            };
        let blk_idx = if IS_8X8 { i << 2 } else { i };
        let scan8 = g_kuiScan8[blk_idx] as usize;
        let kiPredMode = pred_intra_4x4_mode_at(pIntraPredMode, scan8);
        let iBestMode = if prev == -1 {
            kiPredMode as i8
        } else {
            (prev + (prev >= kiPredMode) as i32) as i8
        };
        let bits = (avail_nibbles & 0x0f) as usize;
        avail_nibbles >>= 4;
        let iFinalMode = check_intra_nxn_lut(iBestMode, bits);
        if iFinalMode < 0 {
            ctxs[ipr_base] = c0;
            ctxs[ipr_base + 1] = c1;
            engine.pos = pos_val;
            st.store(engine);
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_I4x4_PRED_MODE);
        }
        if IS_8X8 {
            for j in 0..4usize {
                pIntra4x4FinalMode[g_kuiScan4[blk_idx + j] as usize] = iFinalMode;
                pIntraPredMode[g_kuiScan8[blk_idx + j] as usize] = iBestMode;
            }
        } else {
            pIntra4x4FinalMode[g_kuiScan4[i] as usize] = iFinalMode;
            pIntraPredMode[scan8] = iBestMode;
        }
    }
    ctxs[ipr_base] = c0;
    ctxs[ipr_base + 1] = c1;
    engine.pos = pos_val;
    st.store(engine);

    store_intra_pred_mode_border(dq, iMbXy, pIntraPredMode);

    if chroma_idc == 0 {
        return ERR_NONE;
    }
    finish_intra_chroma_cabac(pCtx, dq, pDec, iMbXy, uiNeighAvail, (avail4 & 0x07) == 0x07)
}

fn WelsDecodeMbCabacIntraModeHelper(
    pCtx: &mut SliceCtx<'_>,
    pNalCur: &mut SNalUnit,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pNeighAvail: &mut SWelsNeighAvail,
    pNonZeroCount: &mut [u8; 48],
    pIntraPredMode: &mut [i8; 48],
    uiMbType: u32,
) -> i32 {
    {
        let pBsRd: &mut BsReader = &mut pNalCur.sNalData.sVclNal.sSliceBitsRead;
        let buf = pCtx.sRawData.window_from(pBsRd.start);
        let pBsAux: &mut BsCursor = &mut pBsRd.cursor;
        let iMbXy = dq.iMbXyIndex as usize;

        if uiMbType == 0 {
            *pDec.pMbType.get_mut(iMbXy) = MB_TYPE_INTRA4x4;
            let pps = pCtx.pps_of(dq.sLayerInfo.pps_id);
            let pps_transform8x8 = pps.is_some_and(|p| p.bTransform8x8ModeFlag);
            let pps_entropy = pps.is_some_and(|p| p.bEntropyCodingModeFlag);
            let mut is_8x8 = false;
            if pps_transform8x8 {
                let mut bTransformSize8x8Flag = false;
                let ret = ParseTransformSize8x8FlagCabac(
                    pCtx,
                    &mut *dq,
                    pNeighAvail,
                    &mut bTransformSize8x8Flag,
                );
                if ret != ERR_NONE {
                    return ret;
                }
                *dq.grid.transform_size8x8_flag.get_mut(iMbXy) = bTransformSize8x8Flag;
                is_8x8 = bTransformSize8x8Flag;
            }
            pCtx.eIntraPredConstraint.FillCacheIntraNxN(
                pNeighAvail,
                pNonZeroCount,
                pIntraPredMode,
                dq,
            );

            if is_8x8 {
                *pDec.pMbType.get_mut(iMbXy) = MB_TYPE_INTRA8x8;
                if pps_entropy {
                    parse_intra_nxn_mode_cabac::<true>(pCtx, &*pDec, pNeighAvail, pIntraPredMode, dq)
                } else {
                    ParseIntra8x8Mode(
                        pCtx,
                        &mut *pDec,
                        pNeighAvail,
                        pIntraPredMode,
                        buf,
                        pBsAux,
                        dq,
                    )
                }
            } else if pps_entropy {
                parse_intra_nxn_mode_cabac::<false>(pCtx, &*pDec, pNeighAvail, pIntraPredMode, dq)
            } else {
                ParseIntra4x4Mode(
                    pCtx,
                    &mut *pDec,
                    pNeighAvail,
                    pIntraPredMode,
                    buf,
                    pBsAux,
                    dq,
                )
            }
        } else {
            *pDec.pMbType.get_mut(iMbXy) = MB_TYPE_INTRA16x16;
            *dq.grid.transform_size8x8_flag.get_mut(iMbXy) = false;
            *dq.grid.no_sub_mb_part_size_less_than8x8_flag.get_mut(iMbXy) = true;
            dq.grid.intra_pred_mode.get_mut(iMbXy)[7] = ((uiMbType as i32 - 1) & 3) as i8;
            *dq.grid.cbp.get_mut(iMbXy) = g_kuiI16CbpTable[((uiMbType - 1) >> 2) as usize] as i8;
            WelsFillCacheNonZeroCount(pNeighAvail, pNonZeroCount, Some(&*dq));
            ParseIntra16x16Mode(pCtx, &mut *pDec, pNeighAvail, buf, pBsAux, dq)
        }
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn parse_chroma_ac_split_cold(
    pNeighAvail: &SWelsNeighAvail,
    pNonZeroCount: &mut [u8; 48],
    is_intra: bool,
    chroma_dc_mask: u8,
    max_idx: usize,
    chroma_coeffs: &mut [i16],
    chroma_qp_pair: [i8; 2],
    mb_type: u32,
    pCtx: &mut SliceCtx<'_>,
    iMbXyIndex: i32,
    iMbWidth: i32,
    cbf_dc: &mut crate::safe::mb_grid::MbArray<u16>,
    dec_mb_type: &crate::safe::mb_grid::MbArray<u32>,
) -> i32 {
    for i in 0..2usize {
        let res_prop = if is_intra {
            if i != 0 { CHROMA_AC_V } else { CHROMA_AC_U }
        } else if i != 0 {
            CHROMA_AC_V_INTER
        } else {
            CHROMA_AC_U_INTER
        };
        let zero_mask = ((chroma_dc_mask & (1 << i)) == 0) as u32;
        let quad_cfg = ((16 + i * 4) as u32) | (1 << 8) | (0x01 << 16) | (zero_mask << 24);
        let prop_qp = ((res_prop as u32) & 0xffff) | (((chroma_qp_pair[i] as u8) as u32) << 16);
        let ret = ParseResidualBlocksCabacAc(
            pNeighAvail,
            pNonZeroCount,
            quad_cfg,
            max_idx,
            prop_qp,
            &mut chroma_coeffs[i * 64..(i + 1) * 64],
            mb_type,
            pCtx,
            iMbXyIndex,
            iMbWidth,
            cbf_dc,
            dec_mb_type,
        );
        if ret != ERR_NONE {
            return ret;
        }
    }
    ERR_NONE
}

/// Strip-hoisted CABAC slice metadata and cached chroma QP pair, avoiding per-MB
/// `pps_of`, `active_sps`, `pRefs.resolve` (on P/B-skip and 16x16 inter), and
/// `g_kuiChromaQpTable` lookups when `iQpDelta == 0`.
#[derive(Clone, Copy)]
struct CabacSliceMeta {
    ref_ok_masks: u64,
    chroma_qp_off: [i32; 2],
    scan_start: usize,
    last_chroma_qp: [i8; 2],
    transform8x8: bool,
    is_mono: bool,
    has_chroma: bool,
    direct_8x8_inf: bool,
    direct_spatial: bool,
    p_skip_ref_lost: bool,
    b_skip_ref_lost: bool,
    same_slice_row: bool,
    need_nzc_fill: bool,
}

impl CabacSliceMeta {
    #[inline(always)]
    fn calc_chroma_qp(luma_qp: i32, off: [i32; 2]) -> [i8; 2] {
        [
            g_kuiChromaQpTable[WELS_CLIP3(luma_qp + off[0], 0, 51) as usize] as i8,
            g_kuiChromaQpTable[WELS_CLIP3(luma_qp + off[1], 0, 51) as usize] as i8,
        ]
    }

    #[inline(never)]
    fn new(
        pCtx: &SliceCtx<'_>,
        dq: &DqLayerState,
        pDec: &SPicture,
        pRefs: PicRefs<'_>,
        slice_type: EWelsSliceType,
        span: Option<StripSpan>,
    ) -> Self {
        let sh_ext = &dq.sLayerInfo.sSliceInLayer.sSliceHeaderExt;
        let sh = &sh_ext.sSliceHeader;
        let sh_pps = pCtx.pps_of(sh.pps_id);
        let chroma_qp_off = sh_pps.map_or([0i32; 2], |p| p.iChromaQpIndexOffset);
        let transform8x8 = if dq.sLayerInfo.pps_id == sh.pps_id {
            sh_pps.is_some_and(|p| p.bTransform8x8ModeFlag)
        } else {
            pCtx.pps_of(dq.sLayerInfo.pps_id)
                .is_some_and(|p| p.bTransform8x8ModeFlag)
        };
        let active_sps = pCtx.active_sps();
        let is_mono = active_sps.is_some_and(|sps| sps.uiChromaFormatIdc == 0);
        let has_chroma = active_sps.is_some_and(|sps| sps.uiChromaFormatIdc != 0);
        let direct_8x8_inf = active_sps.is_some_and(|sps| sps.bDirect8x8InferenceFlag);
        let direct_spatial = sh.iDirectSpatialMvPredFlag != 0;
        let last_chroma_qp =
            Self::calc_chroma_qp(dq.sLayerInfo.sSliceInLayer.iLastMbQp, chroma_qp_off);
        let is_pending = pCtx.iThreadCount > 1;
        let (ref_ok_masks, p_skip_ref_lost, b_skip_ref_lost) = match slice_type {
            EWelsSliceType::P_SLICE => {
                let m0 = compute_ref_ok_mask(pCtx, pDec, pRefs, LIST_0, sh.uiRefCount[0], false);
                let lost0 = pCtx.bRPLRError
                    || !pRefs
                        .resolve(pCtx.ref_id(LIST_0, 0), Some(pDec))
                        .is_some_and(|p| p.bIsComplete || is_pending);
                (m0 as u64, lost0, false)
            }
            EWelsSliceType::B_SLICE => {
                let m0 = compute_ref_ok_mask(pCtx, pDec, pRefs, LIST_0, sh.uiRefCount[0], true);
                let m1 = compute_ref_ok_mask(pCtx, pDec, pRefs, LIST_1, sh.uiRefCount[1], true);
                let lost0 = if sh.uiRefCount[0] > 0 {
                    (m0 & 1) == 0
                } else {
                    pCtx.bRPLRError
                        || !pRefs
                            .resolve(pCtx.ref_id(LIST_0, 0), Some(pDec))
                            .is_some_and(|p| p.bIsComplete || is_pending)
                };
                let lost1 = if sh.uiRefCount[1] > 0 {
                    (m1 & 1) == 0
                } else {
                    pCtx.bRPLRError
                        || !pRefs
                            .resolve(pCtx.ref_id(LIST_1, 0), Some(pDec))
                            .is_some_and(|p| p.bIsComplete || is_pending)
                };
                ((m0 as u64) | ((m1 as u64) << 32), false, lost0 || lost1)
            }
            _ => (0, false, false),
        };
        let same_slice_row = if let Some(sp) = span {
            let mb_w = dq.iMbWidth as usize;
            if sp.y0 > 0 && sp.x0 == 0 && mb_w >= 3 {
                let start = sp.start as usize;
                let expected = (sp.y0 as usize).checked_mul(mb_w);
                expected == Some(start)
                    && dq
                        .grid
                        .slice_idc
                        .as_slice()
                        .get(start - mb_w..start)
                        .is_some_and(|row| row.iter().all(|&s| s == sp.slice_idc))
            } else {
                false
            }
        } else {
            false
        };
        Self {
            ref_ok_masks,
            chroma_qp_off,
            scan_start: sh_ext.uiScanIdxStart as usize,
            last_chroma_qp,
            transform8x8,
            is_mono,
            has_chroma,
            direct_8x8_inf,
            direct_spatial,
            p_skip_ref_lost,
            b_skip_ref_lost,
            same_slice_row,
            need_nzc_fill: false,
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn WelsDecodeMbCabacResidualHelper(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pNeighAvail: &mut SWelsNeighAvail,
    pNonZeroCount: &mut [u8; 48],
    meta: &mut CabacSliceMeta,
) -> i32 {
    {
        let iScanIdxStart = meta.scan_start;
        let pps_layer_transform8x8 = meta.transform8x8;
        let iMbXy = dq.iMbXyIndex as usize;
        let iMbXyIndex = dq.iMbXyIndex;
        let iMbWidth = dq.iMbWidth;
        let mb_type = *pDec.pMbType.get(iMbXy);
        let mut uiCbp = 0u32;
        let uiCbpLuma;
        let uiCbpChroma;

        // The cache is a `[u8; 48]` and the grid's row is an `[i8; 24]`, so a store is
        // a four- or two-element copy between arrays that differ only in signedness.
        let copy4 = |dst: &mut [i8], at: usize, src: &[u8; 48], from: usize| {
            for k in 0..4 {
                dst[at + k] = src[from + k] as i8;
            }
        };
        let copy2 = |dst: &mut [i8], at: usize, src: &[u8; 48], from: usize| {
            for k in 0..2 {
                dst[at + k] = src[from + k] as i8;
            }
        };

        let has_chroma = meta.has_chroma;
        let is_mono = meta.is_mono;
        let direct_8x8_inf = meta.direct_8x8_inf;

        let mut is_ts8x8 = false;
        let mut iQpDelta = 0i32;
        {
            let cabac_win = pCtx.rbsp;
            let ctxs = &mut *pCtx.pCabacCtx;
            let engine = &mut *pCtx.sCabacDecEngine;
            let mut st = CabacState::load(engine);
            let pos = &mut engine.pos;

            if mb_type != MB_TYPE_INTRA16x16 {
                let ret = parse_cbp_info_cabac_with_st(
                    &mut st,
                    cabac_win,
                    pos,
                    ctxs,
                    pNeighAvail,
                    is_mono,
                    &mut uiCbp,
                );
                if ret != ERR_NONE {
                    st.store(engine);
                    return ret;
                }
                *dq.grid.cbp.get_mut(iMbXy) = uiCbp as i8;
                if uiCbp == 0 {
                    dq.sLayerInfo.sSliceInLayer.iLastDeltaQp = 0;
                } else if should_parse_transform_size_8x8_flag(
                    pps_layer_transform8x8,
                    uiCbp & 0x0F,
                    mb_type,
                    *dq.grid.no_sub_mb_part_size_less_than8x8_flag.get(iMbXy),
                    direct_8x8_inf,
                ) {
                    match parse_transform_size_8x8_flag_with_st(
                        &mut st,
                        cabac_win,
                        pos,
                        ctxs,
                        dq,
                        pNeighAvail,
                    ) {
                        Ok(flag) => {
                            *dq.grid.transform_size8x8_flag.get_mut(iMbXy) = flag;
                            is_ts8x8 = flag;
                        }
                        Err(ret) => {
                            st.store(engine);
                            return ret;
                        }
                    }
                } else {
                    is_ts8x8 = *dq.grid.transform_size8x8_flag.get(iMbXy);
                }
            } else {
                uiCbp = *dq.grid.cbp.get(iMbXy) as u32;
            }
            if uiCbp != 0 || mb_type == MB_TYPE_INTRA16x16 {
                let dqp = parse_delta_qp_with_st(
                    &mut st,
                    cabac_win,
                    pos,
                    ctxs,
                    &mut dq.sLayerInfo.sSliceInLayer.iLastDeltaQp,
                );
                st.store(engine);
                iQpDelta = match dqp {
                    Ok(d) => d,
                    Err(ret) => return ret,
                };
            } else {
                st.store(engine);
            }
            uiCbpChroma = if has_chroma {
                uiCbp >> 4
            } else {
                0
            };
            uiCbpLuma = uiCbp & 15;
        }

        if uiCbp != 0 || mb_type == MB_TYPE_INTRA16x16 {
            if iQpDelta > 25 || iQpDelta < -26 {
                return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_QP);
            }
            if meta.need_nzc_fill {
                WelsFillCacheNonZeroCount(pNeighAvail, pNonZeroCount, Some(&*dq));
            }
            let scaled_tcoeff_mb = dq.grid.scaled_tcoeff.get_mut(dq.tcoeff_index(iMbXy));
            let last_qp = dq.sLayerInfo.sSliceInLayer.iLastMbQp;
            let (new_qp, chroma_qp_pair) = if iQpDelta == 0 {
                (last_qp, meta.last_chroma_qp)
            } else {
                let q = (last_qp + iQpDelta + 52) % 52;
                dq.sLayerInfo.sSliceInLayer.iLastMbQp = q;
                let cqp = CabacSliceMeta::calc_chroma_qp(q, meta.chroma_qp_off);
                meta.last_chroma_qp = cqp;
                (q, cqp)
            };
            let iLumaQp = dq.grid.luma_qp.get_mut(iMbXy);
            *iLumaQp = new_qp as i8;
            *dq.grid.chroma_qp.get_mut(iMbXy) = chroma_qp_pair;

            if mb_type == MB_TYPE_INTRA16x16 {
                scaled_tcoeff_mb[..256].fill(0);
                let ret = ParseResidualBlockCabac(
                    pNeighAvail,
                    pNonZeroCount,
                    0,
                    16,
                    &g_kuiLumaDcZigzagScan,
                    I16_LUMA_DC,
                    &mut scaled_tcoeff_mb[..],
                    *iLumaQp as u8,
                    pCtx,
                    iMbXyIndex,
                    iMbWidth,
                    &mut dq.grid.cbf_dc,
                    &pDec.pMbType,
                );
                if ret != ERR_NONE {
                    return ret;
                }
                if uiCbpLuma != 0 {
                    let max_idx = std::cmp::max(iScanIdxStart, 1);
                    let ret = ParseResidualBlocksCabacAc(
                        pNeighAvail,
                        pNonZeroCount,
                        (4 << 8) | (0x0f << 16),
                        max_idx,
                        ((I16_LUMA_AC as u32) & 0xffff) | (((*iLumaQp as u8) as u32) << 16),
                        &mut scaled_tcoeff_mb[..256],
                        mb_type,
                        pCtx,
                        iMbXyIndex,
                        iMbWidth,
                        &mut dq.grid.cbf_dc,
                        &pDec.pMbType,
                    );
                    if ret != ERR_NONE {
                        return ret;
                    }
                    // `ST32 (&pNzc[iMbXy][n], LD32 (&pNonZeroCount[1 + 8 * k]))`: each store
                    // copies a whole row of four 4x4 counts, not a single one.
                    let nzc_mb = dq.grid.nzc.get_mut(iMbXy);
                    copy4(nzc_mb, 0, pNonZeroCount, 1 + 8);
                    copy4(nzc_mb, 4, pNonZeroCount, 1 + 8 * 2);
                    copy4(nzc_mb, 8, pNonZeroCount, 1 + 8 * 3);
                    copy4(nzc_mb, 12, pNonZeroCount, 1 + 8 * 4);
                } else {
                    // `ST32 (&pNzc[iMbXy][n], 0)` clears four counts per store.
                    let nzc_mb = dq.grid.nzc.get_mut(iMbXy);
                    nzc_mb[0..16].fill(0);
                }
            } else if uiCbpLuma == 0 {
                dq.grid.nzc.get_mut(iMbXy)[0..16].fill(0);
            } else {
                let is_intra = IS_INTRA(mb_type);
                if is_ts8x8 {
                    let res_prop = if is_intra {
                        LUMA_DC_AC_INTRA_8
                    } else {
                        LUMA_DC_AC_INTER_8
                    };
                    let ret = ParseResidualBlocksCabac8x8(
                        pNeighAvail,
                        pNonZeroCount,
                        uiCbpLuma as u8,
                        &g_kuiZigzagScan8x8[iScanIdxStart..],
                        res_prop,
                        &mut scaled_tcoeff_mb[..256],
                        *iLumaQp as u8,
                        pCtx,
                    );
                    if ret != ERR_NONE {
                        return ret;
                    }
                    // `ST32 (&pNzc[iMbXy][n], LD32 (&pNonZeroCount[1 + 8 * k]))`: each store
                    // copies a whole row of four 4x4 counts, not a single one.
                    let nzc_mb = dq.grid.nzc.get_mut(iMbXy);
                    copy4(nzc_mb, 0, pNonZeroCount, 1 + 8);
                    copy4(nzc_mb, 4, pNonZeroCount, 1 + 8 * 2);
                    copy4(nzc_mb, 8, pNonZeroCount, 1 + 8 * 3);
                    copy4(nzc_mb, 12, pNonZeroCount, 1 + 8 * 4);
                } else {
                    let res_prop = if is_intra {
                        LUMA_DC_AC_INTRA
                    } else {
                        LUMA_DC_AC_INTER
                    };
                    let ret = ParseResidualBlocksCabacAc(
                        pNeighAvail,
                        pNonZeroCount,
                        (4 << 8) | (((uiCbpLuma as u8) as u32) << 16) | (0x0f << 24),
                        iScanIdxStart,
                        ((res_prop as u32) & 0xffff) | (((*iLumaQp as u8) as u32) << 16),
                        &mut scaled_tcoeff_mb[..256],
                        mb_type,
                        pCtx,
                        iMbXyIndex,
                        iMbWidth,
                        &mut dq.grid.cbf_dc,
                        &pDec.pMbType,
                    );
                    if ret != ERR_NONE {
                        return ret;
                    }
                    // `ST32 (&pNzc[iMbXy][n], LD32 (&pNonZeroCount[1 + 8 * k]))`: each store
                    // copies a whole row of four 4x4 counts, not a single one.
                    let nzc_mb = dq.grid.nzc.get_mut(iMbXy);
                    copy4(nzc_mb, 0, pNonZeroCount, 1 + 8);
                    copy4(nzc_mb, 4, pNonZeroCount, 1 + 8 * 2);
                    copy4(nzc_mb, 8, pNonZeroCount, 1 + 8 * 3);
                    copy4(nzc_mb, 12, pNonZeroCount, 1 + 8 * 4);
                }
            }

            let chroma_dc_mask = if uiCbpChroma == 1 || uiCbpChroma == 2 {
                let chroma_coeffs: &mut [i16; 128] =
                    (&mut scaled_tcoeff_mb[256..384]).try_into().unwrap();
                match ParseResidualBlocksCabacChromaDc(
                    pNeighAvail,
                    pNonZeroCount,
                    IS_INTRA(mb_type),
                    [chroma_qp_pair[0] as u8, chroma_qp_pair[1] as u8],
                    chroma_coeffs,
                    pCtx,
                    iMbXyIndex,
                    iMbWidth,
                    &mut dq.grid.cbf_dc,
                ) {
                    Ok(mask) => mask,
                    Err(ret) => return ret,
                }
            } else {
                0
            };

            if uiCbpChroma == 2 {
                let max_idx = std::cmp::max(iScanIdxStart, 1);
                let is_intra = IS_INTRA(mb_type);
                if !pCtx.bUseScalingList && chroma_qp_pair[0] == chroma_qp_pair[1] {
                    let res_prop = if is_intra {
                        CHROMA_AC_U
                    } else {
                        CHROMA_AC_U_INTER
                    };
                    let zero_mask = ((!chroma_dc_mask) & 0x03) as u32;
                    let ret = ParseResidualBlocksCabacAc(
                        pNeighAvail,
                        pNonZeroCount,
                        16 | (2 << 8) | (0x03 << 16) | (zero_mask << 24),
                        max_idx,
                        ((res_prop as u32) & 0xffff) | (((chroma_qp_pair[0] as u8) as u32) << 16),
                        &mut scaled_tcoeff_mb[256..384],
                        mb_type,
                        pCtx,
                        iMbXyIndex,
                        iMbWidth,
                        &mut dq.grid.cbf_dc,
                        &pDec.pMbType,
                    );
                    if ret != ERR_NONE {
                        return ret;
                    }
                } else {
                    let ret = parse_chroma_ac_split_cold(
                        pNeighAvail,
                        pNonZeroCount,
                        is_intra,
                        chroma_dc_mask,
                        max_idx,
                        &mut scaled_tcoeff_mb[256..384],
                        chroma_qp_pair,
                        mb_type,
                        pCtx,
                        iMbXyIndex,
                        iMbWidth,
                        &mut dq.grid.cbf_dc,
                        &pDec.pMbType,
                    );
                    if ret != ERR_NONE {
                        return ret;
                    }
                }
                // `ST16 (&pNzc[iMbXy][n], LD16 (&pNonZeroCount[6 + 8 * k]))`: two counts each.
                let nzc_mb = dq.grid.nzc.get_mut(iMbXy);
                copy2(nzc_mb, 16, pNonZeroCount, 6 + 8);
                copy2(nzc_mb, 20, pNonZeroCount, 6 + 8 * 2);
                copy2(nzc_mb, 18, pNonZeroCount, 6 + 8 * 4);
                copy2(nzc_mb, 22, pNonZeroCount, 6 + 8 * 5);
            } else {
                // `ST16 (&pNzc[iMbXy][n], 0)` clears two counts per store.
                let nzc_mb = dq.grid.nzc.get_mut(iMbXy);
                nzc_mb[16..24].fill(0);
            }
        } else {
            dq.grid.nzc.get_mut(iMbXy).fill(0);
            *dq.grid.luma_qp.get_mut(iMbXy) = dq.sLayerInfo.sSliceInLayer.iLastMbQp as i8;
            *dq.grid.chroma_qp.get_mut(iMbXy) = meta.last_chroma_qp;
        }

        ERR_NONE
    }
}
#[inline(always)]
fn WelsDecodeMbCabacISliceBaseMode0(
    pCtx: &mut SliceCtx<'_>,
    pNalCur: &mut SNalUnit,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    uiEosFlag: &mut u32,
    meta: &mut CabacSliceMeta,
) -> i32 {
    {
        let iMbXy = dq.iMbXyIndex as usize;
        let mut sNeighAvail = SWelsNeighAvail::default();
        let mut pNonZeroCount = [0u8; 48];
        let mut pIntraPredMode = [0i8; 48];
        let mut uiMbType = 0u32;

        reset_mb_8x8_flags(dq, iMbXy);

        GetNeighborAvailMbType(&mut sNeighAvail, Some(&*dq), &*pDec);
        let mut ret = ParseMBTypeISliceCabac(pCtx, &sNeighAvail, &mut uiMbType);
        if ret != ERR_NONE {
            return ret;
        }

        if uiMbType > 25 {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_MB_TYPE);
        } else if !meta.has_chroma
            && ((uiMbType >= 5 && uiMbType <= 12) || (uiMbType >= 17 && uiMbType <= 24))
        {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_MB_TYPE);
        } else if uiMbType == 25 {
            ret = ParseIPCMInfoCabac(
                pCtx,
                &mut pNalCur.sNalData.sVclNal.sSliceBitsRead,
                &mut *dq,
                &mut *pDec,
            );
            if ret != ERR_NONE {
                return ret;
            }
            dq.sLayerInfo.sSliceInLayer.iLastDeltaQp = 0;
            ret = ParseEndOfSliceCabac(pCtx, uiEosFlag);
            if ret != ERR_NONE {
                return ret;
            }
            if *uiEosFlag != 0 {
                RestoreCabacDecEngineToBS(
                    &mut *pCtx.sCabacDecEngine,
                    &mut pNalCur.sNalData.sVclNal.sSliceBitsRead,
                );
            }
            return ERR_NONE;
        }

        ret = WelsDecodeMbCabacIntraModeHelper(
            pCtx,
            pNalCur,
            dq,
            &mut *pDec,
            &mut sNeighAvail,
            &mut pNonZeroCount,
            &mut pIntraPredMode,
            uiMbType,
        );
        if ret != ERR_NONE {
            return ret;
        }

        *dq.grid.cbf_dc.get_mut(iMbXy) = 0;

        meta.need_nzc_fill = false;
        ret = WelsDecodeMbCabacResidualHelper(
            pCtx,
            dq,
            &mut *pDec,
            &mut sNeighAvail,
            &mut pNonZeroCount,
            meta,
        );
        if ret != ERR_NONE {
            dq.grid.nzc.get_mut(iMbXy).fill(0);
            return ret;
        }

        ret = ParseEndOfSliceCabac(pCtx, uiEosFlag);
        if ret != ERR_NONE {
            return ret;
        }
        if *uiEosFlag != 0 {
            RestoreCabacDecEngineToBS(
                &mut *pCtx.sCabacDecEngine,
                &mut pNalCur.sNalData.sVclNal.sSliceBitsRead,
            );
        }
        ERR_NONE
    }
}
#[inline(never)]
fn decode_cabac_i_mb(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pNalCur: &mut SNalUnit,
    uiEosFlag: &mut u32,
    meta: &mut CabacSliceMeta,
) -> i32 {
    WelsDecodeMbCabacISliceBaseMode0(pCtx, pNalCur, dq, pDec, uiEosFlag, meta)
}

#[cold]
#[inline(never)]
pub fn WelsDecodeMbCabacISlice(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    pNalCur: &mut SNalUnit,
    uiEosFlag: &mut u32,
) -> i32 {
    let mut meta = CabacSliceMeta::new(pCtx, dq, pDec, pRefs, EWelsSliceType::I_SLICE, None);
    decode_cabac_i_mb(pCtx, dq, pDec, pNalCur, uiEosFlag, &mut meta)
}
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_cabac_inter_intra_cold(
    pCtx: &mut SliceCtx<'_>,
    pNalCur: &mut SNalUnit,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pNeighAvail: &mut SWelsNeighAvail,
    pNonZeroCount: &mut [u8; 48],
    uiEosFlag: &mut u32,
    intra_type: u32,
) -> Result<bool, i32> {
    if intra_type > 25 {
        return Err(GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_MB_TYPE));
    }
    if pCtx.uiChromaFormatIdc() == 0
        && ((intra_type >= 5 && intra_type <= 12) || (intra_type >= 17 && intra_type <= 24))
    {
        return Err(GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_MB_TYPE));
    }
    if intra_type == 25 {
        let ret = ParseIPCMInfoCabac(
            pCtx,
            &mut pNalCur.sNalData.sVclNal.sSliceBitsRead,
            &mut *dq,
            &mut *pDec,
        );
        if ret != ERR_NONE {
            return Err(ret);
        }
        dq.sLayerInfo.sSliceInLayer.iLastDeltaQp = 0;
        let ret = ParseEndOfSliceCabac(pCtx, uiEosFlag);
        if ret != ERR_NONE {
            return Err(ret);
        }
        if *uiEosFlag != 0 {
            RestoreCabacDecEngineToBS(
                &mut *pCtx.sCabacDecEngine,
                &mut pNalCur.sNalData.sVclNal.sSliceBitsRead,
            );
        }
        return Ok(true);
    }

    let mut pIntraPredMode = [0i8; 48];
    let ret = WelsDecodeMbCabacIntraModeHelper(
        pCtx,
        pNalCur,
        dq,
        &mut *pDec,
        pNeighAvail,
        pNonZeroCount,
        &mut pIntraPredMode,
        intra_type,
    );
    if ret != ERR_NONE {
        return Err(ret);
    }
    Ok(false)
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_cabac_p_inter_sub16(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    pNeighAvail: &SWelsNeighAvail,
    pNonZeroCount: &mut [u8; 48],
    iMbXy: usize,
    uiMbType: u32,
) -> i32 {
    let mut pMotionVector = [[[0i16; 2]; 30]; LIST_A];
    let mut pMvdCache = [[[0i16; 2]; 30]; LIST_A];
    let mut pRefIndex = [[0i8; 30]; LIST_A];
    *pDec.pMbType.get_mut(iMbXy) = g_ksInterPMbTypeInfo[uiMbType as usize].iType;
    WelsFillCacheInterCabac(
        pNeighAvail,
        pNonZeroCount,
        &mut pMotionVector,
        &mut pMvdCache,
        &mut pRefIndex,
        &*dq,
        &*pDec,
    );
    ParseInterPMotionInfoCabac(
        pCtx,
        &mut *dq,
        &mut *pDec,
        pRefs,
        pNeighAvail,
        pNonZeroCount,
        &mut pMotionVector,
        &mut pMvdCache,
        &mut pRefIndex,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn WelsDecodeMbCabacPSliceBaseMode0(
    pCtx: &mut SliceCtx<'_>,
    pNalCur: &mut SNalUnit,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    pNeighAvail: &mut SWelsNeighAvail,
    uiEosFlag: &mut u32,
    meta: &mut CabacSliceMeta,
) -> i32 {
    {
        let iMbXy = dq.iMbXyIndex as usize;
        let mut pNonZeroCount = [0u8; 48];
        let mut uiMbType = 0u32;

        let mut ret = ParseMBTypePSliceCabac(pCtx, pNeighAvail, &mut uiMbType);
        if ret != ERR_NONE {
            return ret;
        }

        let mut need_nzc_fill = false;
        if uiMbType <= 2 {
            let mb_type = g_ksInterPMbTypeInfo[uiMbType as usize].iType;
            *pDec.pMbType.get_mut(iMbXy) = mb_type;
            ret = if uiMbType == 0 {
                parse_inter_p_16x16_cabac(pCtx, dq, pDec, meta.ref_ok_masks as u32, pNeighAvail)
            } else {
                super::parse_mb_syn_cabac::parse_inter_2part_cabac(
                    pCtx,
                    dq,
                    pDec,
                    meta.ref_ok_masks,
                    pNeighAvail,
                    mb_type,
                    false,
                )
            };
            if ret != ERR_NONE {
                return ret;
            }
            need_nzc_fill = true;
        } else if uiMbType < 4 {
            ret = decode_cabac_p_inter_sub16(
                pCtx,
                dq,
                pDec,
                pRefs,
                pNeighAvail,
                &mut pNonZeroCount,
                iMbXy,
                uiMbType,
            );
            if ret != ERR_NONE {
                return ret;
            }
        } else {
            match decode_cabac_inter_intra_cold(
                pCtx,
                pNalCur,
                dq,
                pDec,
                pNeighAvail,
                &mut pNonZeroCount,
                uiEosFlag,
                uiMbType - 5,
            ) {
                Ok(true) => return ERR_NONE,
                Ok(false) => {}
                Err(err) => return err,
            }
        }

        // `dq.grid.cbf_dc[iMbXy]` is already cleared at entry to `WelsDecodeMbCabacPSlice`
        // (our only caller) and untouched until `WelsDecodeMbCabacResidualHelper`.
        meta.need_nzc_fill = need_nzc_fill;
        ret = WelsDecodeMbCabacResidualHelper(
            pCtx,
            dq,
            &mut *pDec,
            pNeighAvail,
            &mut pNonZeroCount,
            meta,
        );
        if ret != ERR_NONE {
            dq.grid.nzc.get_mut(iMbXy).fill(0);
            return ret;
        }

        ret = ParseEndOfSliceCabac(pCtx, uiEosFlag);
        if ret != ERR_NONE {
            return ret;
        }
        if *uiEosFlag != 0 {
            RestoreCabacDecEngineToBS(
                &mut *pCtx.sCabacDecEngine,
                &mut pNalCur.sNalData.sVclNal.sSliceBitsRead,
            );
        }
        ERR_NONE
    }
}
#[cold]
#[inline(never)]
fn fill_skip_neigh_avail_slow(
    na: &mut SWelsNeighAvail,
    dq: &DqLayerState,
    pDec: &SPicture,
    mb_xy: usize,
) {
    let mb_w = dq.iMbWidth as usize;
    let slice_idc = dq.grid.slice_idc.as_slice();
    let mb_type = pDec.pMbType.as_slice();
    assert!(mb_xy < slice_idc.len() && mb_xy < mb_type.len());
    let si = &slice_idc[..=mb_xy];
    let mt = &mb_type[..=mb_xy];
    let cur_slice = si[mb_xy];
    if dq.iMbX != 0 {
        if let Some(left_xy) = mb_xy.checked_sub(1) {
            if si[left_xy] == cur_slice {
                na.iLeftAvail = 1;
                na.iLeftType = mt[left_xy];
            }
        }
    }
    if dq.iMbY != 0 {
        if let Some(top_xy) = mb_xy.checked_sub(mb_w) {
            if si[top_xy] == cur_slice {
                na.iTopAvail = 1;
                na.iTopType = mt[top_xy];
            }
        }
    }
}

#[inline(always)]
fn fill_skip_neigh_avail(
    na: &mut SWelsNeighAvail,
    dq: &DqLayerState,
    pDec: &SPicture,
    mb_xy: usize,
    interior_same_slice: bool,
) {
    if interior_same_slice {
        let mb_w = dq.iMbWidth as usize;
        let mb_type = pDec.pMbType.as_slice();
        assert!(mb_xy < mb_type.len() && mb_w >= 1 && mb_xy >= mb_w);
        na.iLeftAvail = 1;
        na.iLeftType = mb_type[mb_xy - 1];
        na.iTopAvail = 1;
        na.iTopType = mb_type[mb_xy - mb_w];
    } else {
        fill_skip_neigh_avail_slow(na, dq, pDec, mb_xy);
    }
}

#[cold]
#[inline(never)]
fn fill_rest_neigh_avail_slow(
    na: &mut SWelsNeighAvail,
    dq: &DqLayerState,
    pDec: &SPicture,
    mb_xy: usize,
) {
    let mb_w = dq.iMbWidth as usize;
    let slice_idc = dq.grid.slice_idc.as_slice();
    let mb_type = pDec.pMbType.as_slice();
    let cbp = dq.grid.cbp.as_slice();
    assert!(mb_xy < slice_idc.len() && mb_xy < mb_type.len() && mb_xy < cbp.len());
    let si = &slice_idc[..=mb_xy];
    let mt = &mb_type[..=mb_xy];
    let cb = &cbp[..=mb_xy];
    let cur_slice = si[mb_xy];
    if na.iLeftAvail != 0 {
        if let Some(left_xy) = mb_xy.checked_sub(1) {
            na.iLeftCbp = cb[left_xy] as u8;
        }
    }
    if na.iTopAvail != 0 {
        if let Some(top_xy) = mb_xy.checked_sub(mb_w) {
            na.iTopCbp = cb[top_xy] as u8;
        }
    }
    if dq.iMbY != 0 {
        if let Some(top_xy) = mb_xy.checked_sub(mb_w) {
            if dq.iMbX != 0 {
                if let Some(lt_xy) = top_xy.checked_sub(1) {
                    if si[lt_xy] == cur_slice {
                        na.iLeftTopAvail = 1;
                        na.iLeftTopType = mt[lt_xy];
                    }
                }
            }
            if dq.iMbX != dq.iMbWidth - 1 && mb_w >= 2 {
                if let Some(rt_xy) = mb_xy.checked_sub(mb_w - 1) {
                    if si[rt_xy] == cur_slice {
                        na.iRightTopAvail = 1;
                        na.iRightTopType = mt[rt_xy];
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn fill_rest_neigh_avail(
    na: &mut SWelsNeighAvail,
    dq: &DqLayerState,
    pDec: &SPicture,
    mb_xy: usize,
    interior_same_slice: bool,
) {
    if interior_same_slice {
        let mb_w = dq.iMbWidth as usize;
        let mb_type = pDec.pMbType.as_slice();
        let cbp = dq.grid.cbp.as_slice();
        assert!(mb_xy < mb_type.len() && mb_xy < cbp.len() && mb_w >= 2 && mb_xy > mb_w);
        na.iLeftCbp = cbp[mb_xy - 1] as u8;
        na.iTopCbp = cbp[mb_xy - mb_w] as u8;
        na.iLeftTopAvail = 1;
        na.iLeftTopType = mb_type[mb_xy - mb_w - 1];
        na.iRightTopAvail = 1;
        na.iRightTopType = mb_type[mb_xy - mb_w + 1];
    } else {
        fill_rest_neigh_avail_slow(na, dq, pDec, mb_xy);
    }
}

#[inline(always)]
fn reset_inter_mb_header(dq: &mut DqLayerState, mb_xy: usize) {
    let cbp = dq.grid.cbp.as_mut_slice();
    let cbf_dc = dq.grid.cbf_dc.as_mut_slice();
    let cpred = dq.grid.chroma_pred_mode.as_mut_slice();
    let no_sub = dq.grid.no_sub_mb_part_size_less_than8x8_flag.as_mut_slice();
    let ts8 = dq.grid.transform_size8x8_flag.as_mut_slice();
    assert!(
        mb_xy < cbp.len()
            && mb_xy < cbf_dc.len()
            && mb_xy < cpred.len()
            && mb_xy < no_sub.len()
            && mb_xy < ts8.len()
    );
    cbp[mb_xy] = 0;
    cbf_dc[mb_xy] = 0;
    cpred[mb_xy] = C_PRED_DC as i8;
    no_sub[mb_xy] = true;
    ts8[mb_xy] = false;
}

#[inline(never)]
fn decode_cabac_p_mb(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    pNalCur: &mut SNalUnit,
    uiEosFlag: &mut u32,
    meta: &mut CabacSliceMeta,
) -> i32 {
    {
        let iMbXy = dq.iMbXyIndex as usize;
        let mut sNeighAvail = SWelsNeighAvail::default();
        let mut uiCode = 0u32;

        reset_inter_mb_header(dq, iMbXy);

        // 8.4.2.1 gives a P macroblock no list-1 prediction, and neither the skip
        // short-cut below nor the inter paths write `pRefIndex[LIST_1]` or
        // `pMv[LIST_1]`, so they would hold whatever this pooled picture carried from
        // its previous use. A B slice below or right of this one compares list-1 motion
        // whenever the reference pictures match, so the unused list gets its defined
        // value: "no reference" and a zero vector.
        if !pDec.bList1Clean {
            pDec.pRefIndex[LIST_1].get_mut(iMbXy).fill(REF_NOT_IN_LIST);
            pDec.pMv[LIST_1].get_mut(iMbXy).fill([0; MV_A]);
        }

        let interior = meta.same_slice_row && dq.iMbX > 0 && dq.iMbX < dq.iMbWidth - 1;
        fill_skip_neigh_avail(&mut sNeighAvail, &*dq, &*pDec, iMbXy, interior);
        let mut ret = parse_skip_flag_cabac::<false>(pCtx, &sNeighAvail, &mut uiCode);
        if ret != ERR_NONE {
            return ret;
        }

        if uiCode != 0 {
            let mut pMv = [0i16; 2];
            {
                let mt = pDec.pMbType.as_mut_slice();
                let nzc = dq.grid.nzc.as_mut_slice();
                let r0 = pDec.pRefIndex[LIST_0].as_mut_slice();
                assert!(iMbXy < mt.len() && iMbXy < nzc.len() && iMbXy < r0.len());
                mt[iMbXy] = MB_TYPE_SKIP;
                nzc[iMbXy].fill(0);
                r0[iMbXy].fill(0);
            }

            *pCtx.bMbRefConcealed |= meta.p_skip_ref_lost;

            PredPSkipMvFromNeighbor(&mut *dq, &*pDec, &mut pMv);
            {
                let mv0 = pDec.pMv[LIST_0].as_mut_slice();
                let mvd0 = dq.grid.mvd[LIST_0].as_mut_slice();
                let lqp = dq.grid.luma_qp.as_mut_slice();
                let cqp = dq.grid.chroma_qp.as_mut_slice();
                assert!(
                    iMbXy < mv0.len()
                        && iMbXy < mvd0.len()
                        && iMbXy < lqp.len()
                        && iMbXy < cqp.len()
                );
                mv0[iMbXy] = [pMv; 16];
                mvd0[iMbXy] = [[0, 0]; 16];
                lqp[iMbXy] = dq.sLayerInfo.sSliceInLayer.iLastMbQp as i8;
                cqp[iMbXy] = meta.last_chroma_qp;
            }

            dq.sLayerInfo.sSliceInLayer.iLastDeltaQp = 0;

            ret = ParseEndOfSliceCabac(pCtx, uiEosFlag);
            if ret != ERR_NONE {
                return ret;
            }
            return ERR_NONE;
        }

        fill_rest_neigh_avail(&mut sNeighAvail, &*dq, &*pDec, iMbXy, interior);
        WelsDecodeMbCabacPSliceBaseMode0(
            pCtx,
            pNalCur,
            dq,
            pDec,
            pRefs,
            &mut sNeighAvail,
            uiEosFlag,
            meta,
        )
    }
}

#[cold]
#[inline(never)]
pub fn WelsDecodeMbCabacPSlice(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    pNalCur: &mut SNalUnit,
    uiEosFlag: &mut u32,
) -> i32 {
    let mut meta = CabacSliceMeta::new(pCtx, dq, pDec, pRefs, EWelsSliceType::P_SLICE, None);
    decode_cabac_p_mb(pCtx, dq, pDec, pRefs, pNalCur, uiEosFlag, &mut meta)
}
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_cabac_b_inter_sub16(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    pNeighAvail: &SWelsNeighAvail,
    pNonZeroCount: &mut [u8; 48],
    iMbXy: usize,
    uiMbType: u32,
) -> i32 {
    let mut pMotionVector = [[[0i16; 2]; 30]; LIST_A];
    let mut pMvdCache = [[[0i16; 2]; 30]; LIST_A];
    let mut pRefIndex = [[0i8; 30]; LIST_A];
    let mut pDirect = [0i8; 30];
    *pDec.pMbType.get_mut(iMbXy) = g_ksInterBMbTypeInfo[uiMbType as usize].iType;
    WelsFillCacheInterCabac(
        pNeighAvail,
        pNonZeroCount,
        &mut pMotionVector,
        &mut pMvdCache,
        &mut pRefIndex,
        &*dq,
        &*pDec,
    );
    WelsFillDirectCacheCabac(pNeighAvail, &mut pDirect, &*dq);
    ParseInterBMotionInfoCabac(
        pCtx,
        &mut *dq,
        &mut *pDec,
        pRefs,
        pNeighAvail,
        pNonZeroCount,
        &mut pMotionVector,
        &mut pMvdCache,
        &mut pRefIndex,
        &mut pDirect,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn WelsDecodeMbCabacBSliceBaseMode0(
    pCtx: &mut SliceCtx<'_>,
    pNalCur: &mut SNalUnit,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    pNeighAvail: &mut SWelsNeighAvail,
    uiEosFlag: &mut u32,
    meta: &mut CabacSliceMeta,
) -> i32 {
    {
        let iMbXy = dq.iMbXyIndex as usize;
        let mut pNonZeroCount = [0u8; 48];
        let mut uiMbType = 0u32;

        let mut ret = ParseMBTypeBSliceCabac(pCtx, pNeighAvail, &mut uiMbType);
        if ret != ERR_NONE {
            return ret;
        }

        let mut need_nzc_fill = false;
        if uiMbType == 0 {
            *pDec.pMbType.get_mut(iMbXy) = MB_TYPE_DIRECT;
            need_nzc_fill = true;
            let mut pMvDirect = [[0i16; 2]; LIST_A];
            let mut iRef = [0i8; LIST_A];
            let mut subMbType: SubMbType = 0;
            ret = if meta.direct_spatial {
                PredMvBDirectSpatial(
                    pCtx,
                    &mut *dq,
                    &mut *pDec,
                    pRefs,
                    &mut pMvDirect,
                    &mut iRef,
                    &mut subMbType,
                )
            } else {
                PredBDirectTemporal(
                    pCtx,
                    &mut *dq,
                    pDec,
                    pRefs,
                    &mut pMvDirect,
                    &mut iRef,
                    &mut subMbType,
                )
            };
            if ret != ERR_NONE {
                return ret;
            }
        } else if uiMbType < 22 {
            let mb_type = g_ksInterBMbTypeInfo[uiMbType as usize].iType;
            *pDec.pMbType.get_mut(iMbXy) = mb_type;
            ret = if uiMbType <= 3 {
                parse_inter_b_16x16_cabac(pCtx, dq, pDec, meta.ref_ok_masks, pNeighAvail, mb_type)
            } else {
                super::parse_mb_syn_cabac::parse_inter_2part_cabac(
                    pCtx,
                    dq,
                    pDec,
                    meta.ref_ok_masks,
                    pNeighAvail,
                    mb_type,
                    true,
                )
            };
            if ret != ERR_NONE {
                return ret;
            }
            need_nzc_fill = true;
        } else if uiMbType < 23 {
            ret = decode_cabac_b_inter_sub16(
                pCtx,
                dq,
                pDec,
                pRefs,
                pNeighAvail,
                &mut pNonZeroCount,
                iMbXy,
                uiMbType,
            );
            if ret != ERR_NONE {
                return ret;
            }
        } else {
            match decode_cabac_inter_intra_cold(
                pCtx,
                pNalCur,
                dq,
                pDec,
                pNeighAvail,
                &mut pNonZeroCount,
                uiEosFlag,
                uiMbType - 23,
            ) {
                Ok(true) => return ERR_NONE,
                Ok(false) => {}
                Err(err) => return err,
            }
        }

        // `dq.grid.cbf_dc[iMbXy]` is already cleared at entry to `WelsDecodeMbCabacBSlice`
        // (our only caller) and untouched until `WelsDecodeMbCabacResidualHelper`.
        meta.need_nzc_fill = need_nzc_fill;
        ret = WelsDecodeMbCabacResidualHelper(
            pCtx,
            dq,
            &mut *pDec,
            pNeighAvail,
            &mut pNonZeroCount,
            meta,
        );
        if ret != ERR_NONE {
            dq.grid.nzc.get_mut(iMbXy).fill(0);
            return ret;
        }

        ret = ParseEndOfSliceCabac(pCtx, uiEosFlag);
        if ret != ERR_NONE {
            return ret;
        }
        if *uiEosFlag != 0 {
            RestoreCabacDecEngineToBS(
                &mut *pCtx.sCabacDecEngine,
                &mut pNalCur.sNalData.sVclNal.sSliceBitsRead,
            );
        }
        ERR_NONE
    }
}
#[inline(never)]
fn decode_cabac_b_mb(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    pNalCur: &mut SNalUnit,
    uiEosFlag: &mut u32,
    meta: &mut CabacSliceMeta,
) -> i32 {
    {
        let iMbXy = dq.iMbXyIndex as usize;
        let mut sNeighAvail = SWelsNeighAvail::default();
        let mut uiCode = 0u32;

        reset_inter_mb_header(dq, iMbXy);

        let interior = meta.same_slice_row && dq.iMbX > 0 && dq.iMbX < dq.iMbWidth - 1;
        fill_skip_neigh_avail(&mut sNeighAvail, &*dq, &*pDec, iMbXy, interior);
        let mut ret = parse_skip_flag_cabac::<true>(pCtx, &sNeighAvail, &mut uiCode);
        if ret != ERR_NONE {
            return ret;
        }

        // `pDirect` is `*mut [i8; 16]`, so the row index is `iMbXy`: scaling it by 16
        // would walk 16 rows per macroblock and write past the allocation.
        dq.grid.direct.get_mut(iMbXy).fill(0);

        if uiCode != 0 {
            let mut pMv = [[0i16; 2]; 2];
            let mut ref_idx = [0i8; 2];
            let mut subMbType = 0u32;

            {
                let mt = pDec.pMbType.as_mut_slice();
                let nzc = dq.grid.nzc.as_mut_slice();
                let [ref0, ref1] = &mut pDec.pRefIndex;
                let r0 = ref0.as_mut_slice();
                let r1 = ref1.as_mut_slice();
                assert!(
                    iMbXy < mt.len()
                        && iMbXy < nzc.len()
                        && iMbXy < r0.len()
                        && iMbXy < r1.len()
                );
                mt[iMbXy] = MB_TYPE_SKIP | MB_TYPE_DIRECT;
                nzc[iMbXy].fill(0);
                r0[iMbXy].fill(0);
                r1[iMbXy].fill(0);
            }

            let concealed = *pCtx.bMbRefConcealed || meta.b_skip_ref_lost;
            *pCtx.bMbRefConcealed = concealed;
            if concealed {
                return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_DATA, ERR_INFO_REFERENCE_PIC_LOST);
            }

            if meta.direct_spatial {
                ret = PredMvBDirectSpatial(
                    pCtx,
                    &mut *dq,
                    &mut *pDec,
                    pRefs,
                    &mut pMv,
                    &mut ref_idx,
                    &mut subMbType,
                );
                if ret != ERR_NONE {
                    return ret;
                }
            } else {
                ret = PredBDirectTemporal(
                    pCtx,
                    &mut *dq,
                    pDec,
                    pRefs,
                    &mut pMv,
                    &mut ref_idx,
                    &mut subMbType,
                );
                if ret != ERR_NONE {
                    return ret;
                }
            }

            {
                let lqp = dq.grid.luma_qp.as_mut_slice();
                let cqp = dq.grid.chroma_qp.as_mut_slice();
                assert!(iMbXy < lqp.len() && iMbXy < cqp.len());
                lqp[iMbXy] = dq.sLayerInfo.sSliceInLayer.iLastMbQp as i8;
                cqp[iMbXy] = meta.last_chroma_qp;
            }

            dq.sLayerInfo.sSliceInLayer.iLastDeltaQp = 0;

            ret = ParseEndOfSliceCabac(pCtx, uiEosFlag);
            if ret != ERR_NONE {
                return ret;
            }
            return ERR_NONE;
        }

        fill_rest_neigh_avail(&mut sNeighAvail, &*dq, &*pDec, iMbXy, interior);
        WelsDecodeMbCabacBSliceBaseMode0(
            pCtx,
            pNalCur,
            dq,
            pDec,
            pRefs,
            &mut sNeighAvail,
            uiEosFlag,
            meta,
        )
    }
}

#[cold]
#[inline(never)]
pub fn WelsDecodeMbCabacBSlice(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    pNalCur: &mut SNalUnit,
    uiEosFlag: &mut u32,
) -> i32 {
    let mut meta = CabacSliceMeta::new(pCtx, dq, pDec, pRefs, EWelsSliceType::B_SLICE, None);
    decode_cabac_b_mb(pCtx, dq, pDec, pRefs, pNalCur, uiEosFlag, &mut meta)
}

// ============================================================================
// Top-Level Slice Decoding Orchestrators
// ============================================================================

pub fn WelsDecodeSlice(
    pCtx: &mut SWelsDecoderContext,
    pCurDqLayer: &mut DqLayerState,
    _bFirstSliceInLayer: bool,
    nal_idx: Option<usize>,
) -> i32 {
    pCurDqLayer.sLayerInfo.sSliceInLayer.iTotalMbInCurSlice = 0;

    let pDecMbFunc: PWelsDecMbFunc = if active_pps(&pCtx.sSpsPpsCtx, pCtx.active_pps)
        .is_some_and(|pps| pps.bEntropyCodingModeFlag)
    {
        if pCurDqLayer
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .eSliceType
            == EWelsSliceType::P_SLICE
        {
            WelsDecodeMbCabacPSlice
        } else if pCurDqLayer
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .eSliceType
            == EWelsSliceType::B_SLICE
        {
            WelsDecodeMbCabacBSlice
        } else {
            WelsDecodeMbCabacISlice
        }
    } else {
        if pCurDqLayer
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .eSliceType
            == EWelsSliceType::P_SLICE
        {
            WelsDecodeMbCavlcPSlice
        } else if pCurDqLayer
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .eSliceType
            == EWelsSliceType::B_SLICE
        {
            WelsDecodeMbCavlcBSlice
        } else {
            WelsDecodeMbCavlcISlice
        }
    };

    // `pSliceHeader->pPps` in decode_slice.cpp; the slice header stores it opaquely.
    let bConstrainedIntra = pps_of(
        &pCtx.sSpsPpsCtx,
        pCurDqLayer
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .pps_id,
    )
    .is_some_and(|pps| pps.bConstainedIntraPredFlag);
    pCtx.eIntraPredConstraint = IntraPredConstraint::from_flag(bConstrainedIntra);

    pCtx.eSliceType = pCurDqLayer
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader
        .eSliceType;
    if pps_of(&pCtx.sSpsPpsCtx, pCurDqLayer.sLayerInfo.pps_id)
        .is_some_and(|pps| pps.bEntropyCodingModeFlag)
    {
        let iQp = pCurDqLayer
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .iSliceQp;
        let iCabacInitIdc = pCurDqLayer
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .iCabacInitIdc;
        WelsCabacContextInit(
            &mut pCtx.pCabacCtx,
            pCurDqLayer.sLayerInfo.sSliceInLayer.eSliceType,
            iCabacInitIdc,
            iQp,
        );
        pCurDqLayer.sLayerInfo.sSliceInLayer.iLastDeltaQp = 0;
        let err = match nal_idx
            .and_then(|i| cur_au(&mut pCtx.access_unit).and_then(|au| au.node_mut(i)))
        {
            Some(nal) => {
                let reader = &mut nal.sNalData.sVclNal.sSliceBitsRead;
                InitCabacDecEngineFromBS(&mut pCtx.sCabacDecEngine, reader, &pCtx.sRawData)
            }
            None => return ERR_NONE,
        };
        if err != ERR_NONE {
            return err;
        }
    }
    WelsCalcDeqCoeffScalingList(pCtx, Some(&*pCurDqLayer));

    let (pDec, pRefs, mut view, nal) = slice_split(pCtx, nal_idx);
    let Some(pNalCur) = nal else {
        return ERR_NONE;
    };
    let Some(pDec) = pDec else {
        return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_DATA, ERR_INFO_REF_COUNT_OVERFLOW);
    };
    let pCtx = &mut view;

    if pCtx.eSliceType == EWelsSliceType::B_SLICE {
        pDec.bList1Clean = false;
        pDec.bList1WrittenCurPic = true;
    } else if pCtx.eSliceType == EWelsSliceType::P_SLICE
        && !pDec.bList1Clean
        && !pDec.bList1WrittenCurPic
    {
        pDec.pRefIndex[LIST_1]
            .as_mut_slice()
            .fill([REF_NOT_IN_LIST; 16]);
        pDec.pMv[LIST_1].as_mut_slice().fill([[0; MV_A]; 16]);
        pDec.bList1Clean = true;
    }

    let mut iNextMbXyIndex = pCurDqLayer
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader
        .iFirstMbInSlice;
    if pCurDqLayer.iMbWidth > 0 {
        pCurDqLayer.iMbX = iNextMbXyIndex % pCurDqLayer.iMbWidth;
        pCurDqLayer.iMbY = iNextMbXyIndex / pCurDqLayer.iMbWidth;
    }
    pCurDqLayer.iMbXyIndex = iNextMbXyIndex;
    pCurDqLayer.sLayerInfo.sSliceInLayer.iMbSkipRun = -1;
    let iSliceIdc = (pCurDqLayer
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader
        .iFirstMbInSlice
        << 7)
        + pCurDqLayer.uiLayerDqId as i32;

    let kiCountNumMb = pCtx
        .sps_of(
            pCurDqLayer
                .sLayerInfo
                .sSliceInLayer
                .sSliceHeaderExt
                .sSliceHeader
                .sps_ref,
        )
        .map_or(0, |sps| sps.uiTotalMbCount as i32);

    let use_fmo = pCtx
        .active_pps()
        .is_some_and(|pps| pps.uiNumSliceGroups > 1);
    let mut uiEosFlag: u32 = 0;

    loop {
        if iNextMbXyIndex < 0 || iNextMbXyIndex >= kiCountNumMb {
            break;
        }

        *pCurDqLayer.grid.slice_idc.get_mut(iNextMbXyIndex as usize) = iSliceIdc;
        *pCtx.bMbRefConcealed = false;
        let iRet = pDecMbFunc(
            pCtx,
            pCurDqLayer,
            &mut *pDec,
            pRefs,
            pNalCur,
            &mut uiEosFlag,
        );
        *pCurDqLayer
            .grid
            .mb_ref_concealed_flag
            .get_mut(iNextMbXyIndex as usize) = *pCtx.bMbRefConcealed;
        if iRet != ERR_NONE {
            return iRet;
        }

        pCurDqLayer.sLayerInfo.sSliceInLayer.iTotalMbInCurSlice += 1;
        if uiEosFlag != 0 {
            break;
        }

        if use_fmo {
            iNextMbXyIndex = FmoNextMb(pCtx.active_fmo(), iNextMbXyIndex);
            if pCurDqLayer.iMbWidth > 0 {
                pCurDqLayer.iMbX = iNextMbXyIndex % pCurDqLayer.iMbWidth;
                pCurDqLayer.iMbY = iNextMbXyIndex / pCurDqLayer.iMbWidth;
            }
        } else {
            iNextMbXyIndex += 1;
            if pCurDqLayer.iMbWidth > 0 {
                pCurDqLayer.iMbX += 1;
                if pCurDqLayer.iMbX >= pCurDqLayer.iMbWidth {
                    pCurDqLayer.iMbX = 0;
                    pCurDqLayer.iMbY += 1;
                }
            }
        }
        pCurDqLayer.iMbXyIndex = iNextMbXyIndex;
    }

    ERR_NONE
}

#[derive(Clone, Copy)]
struct StripSpan {
    start: i32,
    end: i32,
    x0: i32,
    y0: i32,
    slice_idc: i32,
}

#[derive(Clone, Copy)]
struct StripDecodeOut {
    end: i32,
    ret: i32,
    any_concealed: bool,
    done: bool,
}

#[cold]
#[inline(never)]
fn record_strip_concealed(
    flags: &mut [bool],
    start: usize,
    mb: usize,
    concealed: bool,
    any_concealed: &mut bool,
) {
    if concealed && !*any_concealed {
        flags[start..mb].fill(false);
        *any_concealed = true;
    }
    flags[mb] = concealed;
}

#[cold]
#[inline(never)]
fn finish_strip_recon_err(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    r0: usize,
    mb_xy: usize,
    rmb: i32,
    rx: i32,
    total_rec: i32,
) -> i32 {
    dq.grid.mb_correctly_decoded_flag.as_mut_slice()[r0..mb_xy].fill(true);
    *pCtx.iTotalNumMbRec = total_rec + (mb_xy - r0) as i32;
    dq.iMbXyIndex = rmb;
    dq.iMbX = rx;
    ERR_INFO_MB_RECON_FAIL
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn decode_cabac_strip_loop<F>(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    pNalCur: &mut SNalUnit,
    span: StripSpan,
    ui_eos_flag: &mut u32,
    meta: &mut CabacSliceMeta,
    mut dec_mb: F,
) -> StripDecodeOut
where
    F: FnMut(
        &mut SliceCtx<'_>,
        &mut DqLayerState,
        &mut SPicture,
        PicRefs<'_>,
        &mut SNalUnit,
        &mut u32,
        &mut CabacSliceMeta,
    ) -> i32,
{
    dq.iMbY = span.y0;
    let mut mb = span.start;
    let mut x = span.x0;
    let mut any_concealed = false;
    let mut ret_out = ERR_NONE;
    let mut done = false;
    *pCtx.bMbRefConcealed = false;
    while mb < span.end {
        dq.iMbXyIndex = mb;
        dq.iMbX = x;
        *dq.grid.slice_idc.get_mut(mb as usize) = span.slice_idc;
        let ret = dec_mb(pCtx, dq, pDec, pRefs, pNalCur, ui_eos_flag, meta);
        let concealed = *pCtx.bMbRefConcealed;
        if concealed || any_concealed {
            *pCtx.bMbRefConcealed = false;
            record_strip_concealed(
                dq.grid.mb_ref_concealed_flag.as_mut_slice(),
                span.start as usize,
                mb as usize,
                concealed,
                &mut any_concealed,
            );
        }
        if ret != ERR_NONE {
            ret_out = ret;
            done = true;
            break;
        }
        mb += 1;
        x += 1;
        if *ui_eos_flag != 0 {
            done = true;
            break;
        }
    }
    if !any_concealed {
        let written_end = if ret_out != ERR_NONE { mb + 1 } else { mb };
        dq.grid.mb_ref_concealed_flag.as_mut_slice()[span.start as usize..written_end as usize]
            .fill(false);
    }
    dq.sLayerInfo.sSliceInLayer.iTotalMbInCurSlice += mb - span.start;
    StripDecodeOut {
        end: mb,
        ret: ret_out,
        any_concealed,
        done,
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_cabac_strip_p1(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    pNalCur: &mut SNalUnit,
    span: StripSpan,
    ui_eos_flag: &mut u32,
) -> StripDecodeOut {
    let mut meta = CabacSliceMeta::new(pCtx, dq, pDec, pRefs, pCtx.eSliceType, Some(span));
    match pCtx.eSliceType {
        EWelsSliceType::P_SLICE => decode_cabac_strip_loop(
            pCtx, dq, pDec, pRefs, pNalCur, span, ui_eos_flag, &mut meta, decode_cabac_p_mb,
        ),
        EWelsSliceType::B_SLICE => decode_cabac_strip_loop(
            pCtx, dq, pDec, pRefs, pNalCur, span, ui_eos_flag, &mut meta, decode_cabac_b_mb,
        ),
        _ => decode_cabac_strip_loop(
            pCtx,
            dq,
            pDec,
            pRefs,
            pNalCur,
            span,
            ui_eos_flag,
            &mut meta,
            |c, d, dec, _, nal, eos, m| decode_cabac_i_mb(c, d, dec, nal, eos, m),
        ),
    }
}

#[inline(never)]
fn decode_slice_strip_p1(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    pNalCur: &mut SNalUnit,
    dec_mb_func: PWelsDecMbFunc,
    span: StripSpan,
    ui_eos_flag: &mut u32,
) -> StripDecodeOut {
    if pCtx.active_pps().is_some_and(|p| p.bEntropyCodingModeFlag) {
        return decode_cabac_strip_p1(pCtx, dq, pDec, pRefs, pNalCur, span, ui_eos_flag);
    }
    let _ = dec_mb_func;
    decode_cavlc_strip_p1(pCtx, dq, pDec, pRefs, pNalCur, span, ui_eos_flag)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn reconstruct_p_strip_fast(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    slice_refs: &SliceRefs<'_>,
    strip_start: i32,
    strip_end: i32,
    strip_x0: i32,
    strip_y0: i32,
    total_rec: i32,
    skipped_nzc_mbs: &mut Vec<i32>,
) -> i32 {
    let r0 = strip_start as usize;
    let len = (strip_end - strip_start) as usize;
    if len == 0 {
        return ERR_NONE;
    }
    let sh = &dq.sLayerInfo.sSliceInLayer.sSliceHeaderExt.sSliceHeader;
    let geom_w = sh.iMbWidth << 4;
    let geom_h = sh.iMbHeight << 4;
    let geom = pack_mc_geom(geom_w, geom_h);
    let ly = strip_y0 << 4;
    let max_sx = geom_w + 13;
    let max_sy = geom_h + 13;
    let ref0_pic = slice_refs.get_other_only(0, LIST_0);
    let has_idct4 = pCtx.pIdctFourResAddPredFunc.is_some();
    let has_idct8 = pCtx.pIdctResAddPredFunc8x8.is_some();
    let mut off = 0usize;
    while off < len {
        let mb_xy = r0 + off;
        let rmb = strip_start + off as i32;
        let rx = strip_x0 + off as i32;
        let mb_type = pDec.pMbType.as_slice()[mb_xy];
        if mb_type == MB_TYPE_SKIP || mb_type == MB_TYPE_16x16 {
            let cbp = dq.grid.cbp.as_slice()[mb_xy] as u8;
            let ref_idx = pDec.pRefIndex[LIST_0].as_slice()[mb_xy][0];
            let mv0 = pDec.pMv[LIST_0].as_slice()[mb_xy][0];
            let pic = if ref_idx == 0 {
                ref0_pic
            } else {
                slice_refs.get_other_only(ref_idx, LIST_0)
            };
            let Some(pic) = pic else {
                if matches!(slice_refs.get_current(ref_idx, LIST_0), Ok(McSrc::Dst))
                    && has_planes(pDec)
                {
                    let lx = rx << 4;
                    base_mc_same_mv(geom, pDec, lx, ly, mv0, 16, 16);
                    if cbp != 0 {
                        inter_add_residual(
                            dq,
                            pDec,
                            mb_xy,
                            rx as isize,
                            strip_y0 as isize,
                            cbp,
                            has_idct4,
                            has_idct8,
                        );
                    }
                    off += 1;
                    continue;
                }
                if cbp == 0 {
                    return finish_strip_recon_err(pCtx, dq, r0, mb_xy, rmb, rx, total_rec);
                }
                skipped_nzc_mbs.push(rmb);
                off += 1;
                continue;
            };
            let lx = rx << 4;
            if ((mv0[0] | mv0[1]) & 7) == 0 {
                let sx = lx + (mv0[0] >> 2) as i32;
                let sy = ly + (mv0[1] >> 2) as i32;
                if (-30..=max_sy).contains(&sy) && (-30..=max_sx).contains(&sx) {
                    let mut run = 1usize;
                    if cbp == 0 {
                        let mb_types = &pDec.pMbType.as_slice()[mb_xy..r0 + len];
                        let cbps = &dq.grid.cbp.as_slice()[mb_xy..r0 + len];
                        let refs = &pDec.pRefIndex[LIST_0].as_slice()[mb_xy..r0 + len];
                        let mvs = &pDec.pMv[LIST_0].as_slice()[mb_xy..r0 + len];
                        while run < mb_types.len()
                            && (mb_types[run] == MB_TYPE_SKIP || mb_types[run] == MB_TYPE_16x16)
                            && cbps[run] == 0
                            && refs[run][0] == ref_idx
                            && mvs[run][0] == mv0
                            && sx + ((run as i32) << 4) <= max_sx
                        {
                            run += 1;
                        }
                    }
                    copy_mb_run_full_pel(
                        pic,
                        pDec,
                        sx as isize,
                        sy as isize,
                        lx as isize,
                        ly as isize,
                        run,
                    );
                    if cbp != 0 {
                        inter_add_residual(
                            dq,
                            pDec,
                            mb_xy,
                            rx as isize,
                            strip_y0 as isize,
                            cbp,
                            has_idct4,
                            has_idct8,
                        );
                    }
                    off += run;
                    continue;
                }
            }
            base_mc_other::<16, 16>(geom, pic, pDec, lx, ly, mv0);
            if cbp != 0 {
                inter_add_residual(
                    dq,
                    pDec,
                    mb_xy,
                    rx as isize,
                    strip_y0 as isize,
                    cbp,
                    has_idct4,
                    has_idct8,
                );
            }
        } else if IS_INTER(mb_type) {
            dq.iMbXyIndex = rmb;
            dq.iMbX = rx;
            let cbp = dq.grid.cbp.as_slice()[mb_xy] as u8;
            let ret = GetInterPred(slice_refs, pDec, dq);
            if ret != ERR_NONE {
                if cbp == 0 {
                    return finish_strip_recon_err(pCtx, dq, r0, mb_xy, rmb, rx, total_rec);
                }
                skipped_nzc_mbs.push(rmb);
            } else if cbp != 0 {
                inter_add_residual(
                    dq,
                    pDec,
                    mb_xy,
                    rx as isize,
                    strip_y0 as isize,
                    cbp,
                    has_idct4,
                    has_idct8,
                );
            }
        } else if mb_type == MB_TYPE_INTRA_PCM {
        } else if IS_INTRA(mb_type) {
            dq.iMbXyIndex = rmb;
            dq.iMbX = rx;
            WelsMbIntraPredictionConstruction(pCtx, Some(pDec), dq, true);
        } else {
            return finish_strip_recon_err(pCtx, dq, r0, mb_xy, rmb, rx, total_rec);
        }
        off += 1;
    }
    dq.grid.mb_correctly_decoded_flag.as_mut_slice()[r0..r0 + len].fill(true);
    *pCtx.iTotalNumMbRec = total_rec + len as i32;
    dq.iMbXyIndex = strip_end - 1;
    dq.iMbX = strip_x0 + len as i32 - 1;
    ERR_NONE
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn reconstruct_slice_strip_p2(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    slice_meta: &SliceInterMeta<'_>,
    strip_start: i32,
    strip_end: i32,
    strip_x0: i32,
    strip_y0: i32,
    any_concealed: bool,
    fresh_decoded: bool,
    total_mb_count: i32,
    skipped_nzc_mbs: &mut Vec<i32>,
) -> i32 {
    dq.iMbY = strip_y0;
    let mut rx = strip_x0;
    let mut total_rec = *pCtx.iTotalNumMbRec;
    let check_exceed = total_rec.saturating_add(strip_end - strip_start) > total_mb_count;
    if fresh_decoded && !any_concealed && !check_exceed {
        if slice_meta.is_p_slice && !dq.bUseWeightPredictionFlag {
            return reconstruct_p_strip_fast(
                pCtx,
                dq,
                pDec,
                slice_meta.refs,
                strip_start,
                strip_end,
                strip_x0,
                strip_y0,
                total_rec,
                skipped_nzc_mbs,
            );
        }
        for rmb in strip_start..strip_end {
            dq.iMbXyIndex = rmb;
            dq.iMbX = rx;
            rx += 1;
            let (ret, skipped_nzc) =
                wels_target_mb_construction_inner(pCtx, dq, pDec, slice_meta, false);
            if ret != ERR_NONE {
                dq.grid.mb_correctly_decoded_flag.as_mut_slice()[strip_start as usize..rmb as usize]
                    .fill(true);
                *pCtx.iTotalNumMbRec = total_rec + (rmb - strip_start);
                return ERR_INFO_MB_RECON_FAIL;
            }
            if skipped_nzc {
                skipped_nzc_mbs.push(rmb);
            }
        }
        if strip_end > strip_start {
            dq.grid.mb_correctly_decoded_flag.as_mut_slice()
                [strip_start as usize..strip_end as usize]
                .fill(true);
            *pCtx.iTotalNumMbRec = total_rec + (strip_end - strip_start);
        }
        return ERR_NONE;
    }
    for rmb in strip_start..strip_end {
        dq.iMbXyIndex = rmb;
        dq.iMbX = rx;
        rx += 1;
        let (ret, skipped_nzc) =
            wels_target_mb_construction_inner(pCtx, dq, pDec, slice_meta, false);
        if ret != ERR_NONE {
            *pCtx.iTotalNumMbRec = total_rec;
            return ERR_INFO_MB_RECON_FAIL;
        }
        if skipped_nzc {
            skipped_nzc_mbs.push(rmb);
        }
        let idx = rmb as usize;
        let flag = dq.grid.mb_correctly_decoded_flag.get_mut(idx);
        if !*flag {
            *flag = true;
            if any_concealed && *dq.grid.mb_ref_concealed_flag.get(idx) {
                pDec.iMbEcedPropNum += 1;
            }
            total_rec += 1;
            if check_exceed && total_rec > total_mb_count {
                *pCtx.iTotalNumMbRec = total_rec;
                return ERR_INFO_MB_NUM_EXCEED_FAIL;
            }
        }
    }
    *pCtx.iTotalNumMbRec = total_rec;
    ERR_NONE
}

static EMPTY_REF_LUT: [Option<crate::decoder::pic_queue::PicId>; 256] = [None; 256];

#[inline(always)]
fn make_ref_lut(
    ref_list: &[Option<crate::decoder::pic_queue::PicId>],
) -> [Option<crate::decoder::pic_queue::PicId>; 256] {
    let mut lut = [None; 256];
    let n = ref_list.len().min(256);
    lut[..n].copy_from_slice(&ref_list[..n]);
    lut
}

#[inline(always)]
fn nonzero_count_luma(nzc: &mut [i8; 24]) {
    for v in &mut nzc[..16] {
        *v = (*v as u8).min(1) as i8;
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn record_ref_p_and_nzc_row(
    mb_types: &[u32],
    ref_indices: &[[i8; 16]],
    ref_pics: &mut [[Option<crate::decoder::pic_queue::PicId>; 4]],
    lut: &[Option<crate::decoder::pic_queue::PicId>; 256],
    cbps: &[i8],
    nzcs: &mut [[i8; 24]],
) {
    for ((((&mb_type, ri), dst), &cbp), nzc) in mb_types
        .iter()
        .zip(ref_indices.iter())
        .zip(ref_pics.iter_mut())
        .zip(cbps.iter())
        .zip(nzcs.iter_mut())
    {
        if IS_INTRA(mb_type) {
            *dst = [None; 4];
        } else if (mb_type & (MB_TYPE_16x16 | MB_TYPE_SKIP)) != 0 {
            *dst = [lut[ri[0] as u8 as usize]; 4];
            if (cbp & 0x0f) != 0 {
                nonzero_count_luma(nzc);
            }
        } else {
            *dst = [
                lut[ri[0] as u8 as usize],
                lut[ri[2] as u8 as usize],
                lut[ri[8] as u8 as usize],
                lut[ri[10] as u8 as usize],
            ];
            if (cbp & 0x0f) != 0 && IS_INTER(mb_type) {
                nonzero_count_luma(nzc);
            }
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn record_ref_b_and_nzc_row(
    mb_types: &[u32],
    ref_idx0: &[[i8; 16]],
    ref_idx1: &[[i8; 16]],
    ref_pics0: &mut [[Option<crate::decoder::pic_queue::PicId>; 4]],
    ref_pics1: &mut [[Option<crate::decoder::pic_queue::PicId>; 4]],
    lut0: &[Option<crate::decoder::pic_queue::PicId>; 256],
    lut1: &[Option<crate::decoder::pic_queue::PicId>; 256],
    cbps: &[i8],
    nzcs: &mut [[i8; 24]],
) {
    let n = mb_types
        .len()
        .min(ref_idx0.len())
        .min(ref_idx1.len())
        .min(ref_pics0.len())
        .min(ref_pics1.len())
        .min(cbps.len())
        .min(nzcs.len());
    for i in 0..n {
        let mb_type = mb_types[i];
        if IS_INTRA(mb_type) {
            ref_pics0[i] = [None; 4];
            ref_pics1[i] = [None; 4];
        } else {
            let ri0 = &ref_idx0[i];
            let ri1 = &ref_idx1[i];
            if IS_INTER_16x16(mb_type) {
                ref_pics0[i] = [lut0[ri0[0] as u8 as usize]; 4];
                ref_pics1[i] = [lut1[ri1[0] as u8 as usize]; 4];
                if (cbps[i] & 0x0f) != 0 {
                    nonzero_count_luma(&mut nzcs[i]);
                }
            } else {
                ref_pics0[i] = [
                    lut0[ri0[0] as u8 as usize],
                    lut0[ri0[2] as u8 as usize],
                    lut0[ri0[8] as u8 as usize],
                    lut0[ri0[10] as u8 as usize],
                ];
                ref_pics1[i] = [
                    lut1[ri1[0] as u8 as usize],
                    lut1[ri1[2] as u8 as usize],
                    lut1[ri1[8] as u8 as usize],
                    lut1[ri1[10] as u8 as usize],
                ];
                if (cbps[i] & 0x0f) != 0 && IS_INTER(mb_type) {
                    nonzero_count_luma(&mut nzcs[i]);
                }
            }
        }
    }
}

#[cold]
#[inline(never)]
fn record_ref_list_row(
    mb_types: &[u32],
    ref_indices: &[[i8; 16]],
    ref_pics: &mut [[Option<crate::decoder::pic_queue::PicId>; 4]],
    lut: &[Option<crate::decoder::pic_queue::PicId>; 256],
    is_p_slice: bool,
) {
    let mask = if is_p_slice {
        MB_TYPE_16x16 | MB_TYPE_SKIP
    } else {
        MB_TYPE_16x16
    };
    for ((&mb_type, ri), dst) in mb_types
        .iter()
        .zip(ref_indices.iter())
        .zip(ref_pics.iter_mut())
    {
        if IS_INTRA(mb_type) {
            *dst = [None; 4];
        } else if (mb_type & mask) != 0 {
            *dst = [lut[ri[0] as u8 as usize]; 4];
        } else {
            *dst = [
                lut[ri[0] as u8 as usize],
                lut[ri[2] as u8 as usize],
                lut[ri[8] as u8 as usize],
                lut[ri[10] as u8 as usize],
            ];
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn finish_slice_pass3(
    ref_pic: &SRefPic,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    filter: &mut crate::decoder::decoder_context::SDeblockingFilter,
    first_mb: i32,
    end_mb: i32,
    mb_w: i32,
    slice_type: EWelsSliceType,
    filter_idc: i32,
    same_slice_p_base: i32,
    fresh_pic: bool,
    skipped_nzc_mbs: &[i32],
) {
    use crate::decoder::deblocking::{
        DeblockingAvailableNoInterlayer, deblock_slice_row_filter0, wels_deblocking_mb_inner,
    };

    let is_i_slice = slice_type == EWelsSliceType::I_SLICE;
    let is_p_slice = slice_type == EWelsSliceType::P_SLICE;
    let is_b_slice = slice_type == EWelsSliceType::B_SLICE;
    let do_deblock = filter_idc == 0 || filter_idc == 2;
    let has_skipped = !skipped_nzc_mbs.is_empty();
    let list1_already_none = fresh_pic && !pDec.bList1WrittenCurPic;
    if first_mb >= end_mb {
        return;
    }
    let lut0_buf;
    let lut0 = if is_p_slice || is_b_slice {
        lut0_buf = make_ref_lut(&ref_pic.pRefList[LIST_0]);
        &lut0_buf
    } else {
        &EMPTY_REF_LUT
    };
    let lut1_buf;
    let lut1 = if is_b_slice {
        lut1_buf = make_ref_lut(&ref_pic.pRefList[LIST_1]);
        &lut1_buf
    } else {
        &EMPTY_REF_LUT
    };

    let mut row_start = first_mb;
    let mut rx0 = first_mb % mb_w;
    let mut fy = first_mb / mb_w;
    while row_start < end_mb {
        let row_end = (row_start + mb_w - rx0).min(end_mb);
        let r0 = row_start as usize;
        let r1 = row_end as usize;

        // 1 & 2. Batch-record per-8x8 reference pictures and normalize luma `nzc[..16]`
        // (deblocking strictly reads `nzc[0..16]`, never chroma `16..24`).
        {
            let mb_types = &pDec.pMbType.as_slice()[r0..r1];
            let [rp0_arr, rp1_arr] = &mut pDec.pRefPicture;
            if is_i_slice {
                if !fresh_pic {
                    rp0_arr.as_mut_slice()[r0..r1].fill([None; 4]);
                    rp1_arr.as_mut_slice()[r0..r1].fill([None; 4]);
                }
            } else if is_p_slice {
                let ri0 = &pDec.pRefIndex[LIST_0].as_slice()[r0..r1];
                if !has_skipped {
                    record_ref_p_and_nzc_row(
                        mb_types,
                        ri0,
                        &mut rp0_arr.as_mut_slice()[r0..r1],
                        lut0,
                        &dq.grid.cbp.as_slice()[r0..r1],
                        &mut dq.grid.nzc.as_mut_slice()[r0..r1],
                    );
                } else {
                    record_ref_list_row(
                        mb_types,
                        ri0,
                        &mut rp0_arr.as_mut_slice()[r0..r1],
                        lut0,
                        true,
                    );
                }
                if !list1_already_none {
                    rp1_arr.as_mut_slice()[r0..r1].fill([None; 4]);
                }
            } else if is_b_slice {
                let ri0 = &pDec.pRefIndex[LIST_0].as_slice()[r0..r1];
                let ri1 = &pDec.pRefIndex[LIST_1].as_slice()[r0..r1];
                if !has_skipped {
                    record_ref_b_and_nzc_row(
                        mb_types,
                        ri0,
                        ri1,
                        &mut rp0_arr.as_mut_slice()[r0..r1],
                        &mut rp1_arr.as_mut_slice()[r0..r1],
                        lut0,
                        lut1,
                        &dq.grid.cbp.as_slice()[r0..r1],
                        &mut dq.grid.nzc.as_mut_slice()[r0..r1],
                    );
                } else {
                    record_ref_list_row(
                        mb_types,
                        ri0,
                        &mut rp0_arr.as_mut_slice()[r0..r1],
                        lut0,
                        false,
                    );
                    record_ref_list_row(
                        mb_types,
                        ri1,
                        &mut rp1_arr.as_mut_slice()[r0..r1],
                        lut1,
                        false,
                    );
                }
            }
        }

        if !is_i_slice && has_skipped {
            let mb_types = &pDec.pMbType.as_slice()[r0..r1];
            let cbps = &dq.grid.cbp.as_slice()[r0..r1];
            let nzcs = &mut dq.grid.nzc.as_mut_slice()[r0..r1];
            for (off, ((&mb_type, &cbp), nzc)) in mb_types
                .iter()
                .zip(cbps.iter())
                .zip(nzcs.iter_mut())
                .enumerate()
            {
                let mb = row_start + off as i32;
                if IS_INTER(mb_type) && cbp != 0 && !skipped_nzc_mbs.contains(&mb) {
                    nonzero_count(nzc);
                }
            }
        }

        // 3. Deblock this row with `iMbY` and `filter_idc` hoisted outside the inner loop.
        if do_deblock {
            dq.iMbY = fy;
            let mut fx = rx0;
            if filter_idc == 0 {
                deblock_slice_row_filter0(
                    dq,
                    pDec,
                    filter,
                    row_start,
                    row_end,
                    rx0,
                    fy,
                    first_mb,
                    same_slice_p_base,
                    is_i_slice,
                    is_b_slice,
                    has_skipped,
                );
            } else {
                for mb in row_start..row_end {
                    dq.iMbXyIndex = mb;
                    dq.iMbX = fx;
                    let boundary_flag = DeblockingAvailableNoInterlayer(dq, filter_idc);
                    wels_deblocking_mb_inner(
                        dq,
                        pDec,
                        filter,
                        boundary_flag,
                        same_slice_p_base,
                        true,
                    );
                    fx += 1;
                }
            }
        }

        row_start = row_end;
        rx0 = 0;
        fy += 1;
    }
}

/// Row-pipelined slice decode and reconstruction (reusing the first row of
/// `scaled_tcoeff` so active coefficients stay L2-resident and trailing rows stay
/// untouched) followed by a single fused pass for reference-picture recording,
/// deferred `nonzero_count` normalization (preserving raw CAVLC neighbor counts
/// across rows), and in-loop deblocking.
///
/// Returns `None` without mutating decoder state when a slice falls outside the fast
/// invariants so the caller runs the unmodified `WelsDecodeSlice` +
/// `WelsDecodeConstructSlice` pair.
#[inline(never)]
pub(crate) fn WelsDecodeAndConstructSlice(
    pCtx: &mut SWelsDecoderContext,
    dq: &mut DqLayerState,
    nal_idx: Option<usize>,
) -> Option<(i32, i32)> {
    use crate::decoder::deblocking::snapshot_ref_ids;
    use crate::decoder::decoder_context::{SDeblockingFilter, dec_pic, sps_of};

    if pCtx.pParam.bParseOnly || parse_only(&pCtx.pParam) {
        return None;
    }
    let sh = &dq.sLayerInfo.sSliceInLayer.sSliceHeaderExt.sSliceHeader;
    let sps_ref = sh.sps_ref?;
    let sh_pps_id = sh.pps_id;
    let dq_pps_id = dq.sLayerInfo.pps_id;
    let slice_type = sh.eSliceType;
    if dq.sLayerInfo.sSliceInLayer.eSliceType != slice_type as u8
        || (slice_type != EWelsSliceType::I_SLICE
            && slice_type != EWelsSliceType::P_SLICE
            && slice_type != EWelsSliceType::B_SLICE)
    {
        return None;
    }
    let mb_w = dq.iMbWidth;
    let mb_h = dq.iMbHeight;
    if mb_w <= 0 || mb_w > 1024 || mb_h <= 0 {
        return None;
    }
    if !pCtx.sSpsPpsCtx.bAvcBasedFlag && (mb_w << 4) != pCtx.iCurSeqIntervalMaxPicWidth {
        return None;
    }
    let total_mb_count = sps_of(&pCtx.sSpsPpsCtx, Some(sps_ref))?.uiTotalMbCount as i32;
    let first_mb = sh.iFirstMbInSlice;
    if total_mb_count <= 0 || first_mb < 0 || first_mb >= total_mb_count {
        return None;
    }
    if active_pps(&pCtx.sSpsPpsCtx, pCtx.active_pps).is_some_and(|p| p.uiNumSliceGroups > 1)
        || pps_of(&pCtx.sSpsPpsCtx, sh_pps_id).is_some_and(|p| p.uiNumSliceGroups > 1)
    {
        return None;
    }
    let dec_id = pCtx.pDec?;
    let is_cabac =
        active_pps(&pCtx.sSpsPpsCtx, pCtx.active_pps).is_some_and(|p| p.bEntropyCodingModeFlag);
    let init_cabac =
        pps_of(&pCtx.sSpsPpsCtx, dq_pps_id).is_some_and(|p| p.bEntropyCodingModeFlag);
    let constrained_intra =
        pps_of(&pCtx.sSpsPpsCtx, sh_pps_id).is_some_and(|p| p.bConstainedIntraPredFlag);
    let b_weighted_bipred_idc_is_1 =
        pps_of(&pCtx.sSpsPpsCtx, dq_pps_id).is_some_and(|p| p.uiWeightedBipredIdc == 1);
    let has_active_sps = active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps).is_some();
    let active_sps_mb_num =
        active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps).map(|s| (s.iMbWidth * s.iMbHeight) as usize);
    let active_sps_id = active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps).map(|s| s.iSpsId);
    let active_pps_id = active_pps(&pCtx.sSpsPpsCtx, pCtx.active_pps).map(|p| p.iPpsId);
    let quality_id = dq.sLayerInfo.sNalHeaderExt.uiQualityId;
    let slice_qp = sh.iSliceQp;
    let cabac_init_idc = sh.iCabacInitIdc;
    let filter_idc = sh.uiDisableDeblockingFilterIdc as i32;
    let alpha_off = sh.iSliceAlphaC0Offset as i8;
    let beta_off = sh.iSliceBetaOffset as i8;
    let slice_idc = (first_mb << 7) + dq.uiLayerDqId as i32;

    if nal_idx
        .and_then(|i| pCtx.access_unit.as_deref().and_then(|au| au.node(i)))
        .is_none()
    {
        return None;
    }
    let is_i_slice = slice_type == EWelsSliceType::I_SLICE;
    let is_p_slice = slice_type == EWelsSliceType::P_SLICE;
    let list_count = if slice_type == EWelsSliceType::B_SLICE {
        LIST_A
    } else {
        1
    };
    if !is_i_slice {
        for list_idx in 0..list_count {
            for i in 0..SLICE_REF_SLOTS {
                if ref_id(&pCtx.sRefPic, list_idx, i) == Some(dec_id) {
                    return None;
                }
            }
        }
    }
    for list in 0..list_count {
        let short_cnt = pCtx.sRefPic.uiShortRefCount[list] as usize;
        if pCtx.sRefPic.pShortRefList[list][..short_cnt]
            .iter()
            .any(|r| r.is_none())
        {
            return None;
        }
        let long_cnt = pCtx.sRefPic.uiLongRefCount[list] as usize;
        if pCtx.sRefPic.pLongRefList[list][..long_cnt]
            .iter()
            .any(|r| r.is_none())
        {
            return None;
        }
    }
    {
        let pDec = dec_pic(&mut pCtx.pPicBuff, Some(dec_id))?;
        if pDec.pMbType.as_slice().is_empty() {
            return None;
        }
    }

    // All preconditions passed; initialize slice state identically to `WelsDecodeSlice`.
    dq.sLayerInfo.sSliceInLayer.iTotalMbInCurSlice = 0;
    let dec_mb_func: PWelsDecMbFunc = if is_cabac {
        match slice_type {
            EWelsSliceType::P_SLICE => WelsDecodeMbCabacPSlice,
            EWelsSliceType::B_SLICE => WelsDecodeMbCabacBSlice,
            _ => WelsDecodeMbCabacISlice,
        }
    } else {
        match slice_type {
            EWelsSliceType::P_SLICE => WelsDecodeMbCavlcPSlice,
            EWelsSliceType::B_SLICE => WelsDecodeMbCavlcBSlice,
            _ => WelsDecodeMbCavlcISlice,
        }
    };
    pCtx.eIntraPredConstraint = IntraPredConstraint::from_flag(constrained_intra);
    pCtx.eSliceType = slice_type;
    if init_cabac {
        WelsCabacContextInit(
            &mut pCtx.pCabacCtx,
            slice_type as u8,
            cabac_init_idc,
            slice_qp,
        );
        dq.sLayerInfo.sSliceInLayer.iLastDeltaQp = 0;
        let nal = nal_idx
            .and_then(|i| cur_au(&mut pCtx.access_unit).and_then(|au| au.node_mut(i)))
            .unwrap();
        let reader = &mut nal.sNalData.sVclNal.sSliceBitsRead;
        let err = InitCabacDecEngineFromBS(&mut pCtx.sCabacDecEngine, reader, &pCtx.sRawData);
        if err != ERR_NONE {
            dq.grid.ensure_full_tcoeff();
            let con_ret = WelsTargetSliceConstruction(pCtx, dq);
            return Some((err, con_ret));
        }
    }
    WelsCalcDeqCoeffScalingList(pCtx, Some(&*dq));

    let (pDec, pRefs, mut view, nal) = slice_split(pCtx, nal_idx);
    let pNalCur = nal.unwrap();
    let pDec = pDec.unwrap();
    let pCtx = &mut view;

    if slice_type == EWelsSliceType::B_SLICE {
        pDec.bList1Clean = false;
        pDec.bList1WrittenCurPic = true;
    } else if is_p_slice && !pDec.bList1Clean && !pDec.bList1WrittenCurPic {
        pDec.pRefIndex[LIST_1]
            .as_mut_slice()
            .fill([REF_NOT_IN_LIST; 16]);
        pDec.pMv[LIST_1].as_mut_slice().fill([[0; MV_A]; 16]);
        pDec.bList1Clean = true;
    }

    if first_mb == 0 {
        if let Some(id) = active_sps_id {
            pDec.iSpsId = id;
        }
        if let Some(id) = active_pps_id {
            pDec.iPpsId = id;
        }
        pDec.uiQualityId = quality_id;
    }

    let slice_refs = if !is_i_slice {
        SliceRefs::new(&pRefs, pCtx.sRefPic, is_p_slice)
    } else {
        SliceRefs::empty()
    };
    let slice_meta = SliceInterMeta {
        refs: &slice_refs,
        is_p_slice,
        has_active_sps,
        b_weighted_bipred_idc_is_1,
        refs_ok: true,
    };

    let same_slice_p_base = if slice_type != EWelsSliceType::B_SLICE {
        first_mb
    } else {
        i32::MAX
    };
    let fresh_pic = first_mb == 0 && *pCtx.iTotalNumMbRec == 0;
    let fresh_decoded =
        fresh_pic && active_sps_mb_num.is_some_and(|n| n >= total_mb_count as usize);
    let mut filter = SDeblockingFilter::default();
    filter.eSliceType = slice_type as i32;
    filter.iSliceAlphaC0Offset = alpha_off;
    filter.iSliceBetaOffset = beta_off;
    filter.ref_ids = snapshot_ref_ids(pCtx.sRefPic);

    dq.sLayerInfo.sSliceInLayer.iMbSkipRun = -1;
    dq.tcoeff_row_reuse = true;
    let mut next_mb = first_mb;
    let mut cur_x = first_mb % mb_w;
    let mut cur_y = first_mb / mb_w;
    let mut uiEosFlag: u32 = 0;
    let mut decode_ret = ERR_NONE;
    let mut skipped_nzc_mbs: Vec<i32> = Vec::new();

    while next_mb < total_mb_count {
        let strip_start = next_mb;
        let strip_x0 = cur_x;
        let strip_y0 = cur_y;
        let strip_limit = (strip_start + mb_w - strip_x0).min(total_mb_count);

        // Pass 1: entropy-decode one 1-row strip into `dq.grid` (reuses first-row `scaled_tcoeff` in L2).
        let p1 = decode_slice_strip_p1(
            pCtx,
            dq,
            pDec,
            pRefs,
            pNalCur,
            dec_mb_func,
            StripSpan {
                start: strip_start,
                end: strip_limit,
                x0: strip_x0,
                y0: strip_y0,
                slice_idc,
            },
            &mut uiEosFlag,
        );
        if p1.ret != ERR_NONE {
            decode_ret = p1.ret;
        }
        let strip_end = p1.end;
        next_mb = strip_end;
        cur_x = strip_x0 + (strip_end - strip_start);
        if cur_x >= mb_w {
            cur_x = 0;
            cur_y = strip_y0 + 1;
        }

        // Pass 2: reconstruct the just-decoded 1-row strip while `scaled_tcoeff` is hot in L2.
        let rec_ret = reconstruct_slice_strip_p2(
            pCtx,
            dq,
            pDec,
            &slice_meta,
            strip_start,
            strip_end,
            strip_x0,
            strip_y0,
            p1.any_concealed,
            fresh_decoded,
            total_mb_count,
            &mut skipped_nzc_mbs,
        );
        if rec_ret != ERR_NONE {
            dq.tcoeff_row_reuse = false;
            return Some((decode_ret, rec_ret));
        }

        if p1.done {
            break;
        }
    }

    dq.tcoeff_row_reuse = false;
    pDec.iWidthInPixel = mb_w << 4;
    pDec.iHeightInPixel = mb_h << 4;
    let total_decoded = dq.sLayerInfo.sSliceInLayer.iTotalMbInCurSlice;
    let end_mb = (first_mb + total_decoded).min(total_mb_count);
    finish_slice_pass3(
        pCtx.sRefPic,
        dq,
        pDec,
        &mut filter,
        first_mb,
        end_mb,
        mb_w,
        slice_type,
        filter_idc,
        same_slice_p_base,
        fresh_pic,
        &skipped_nzc_mbs,
    );
    Some((decode_ret, ERR_NONE))
}

use crate::common::deblocking_common::nonzero_count;
use crate::decoder::cabac_decoder::{
    CabacState, InitCabacDecEngineFromBS, RestoreCabacDecEngineToBS, WelsCabacContextInit,
};
use crate::decoder::deblocking::{
    WelsDeblockingFilterSlice, WelsDeblockingMb, WelsRecordRefPicturesSlice,
};
use crate::decoder::dec_golomb::{
    BsGetOneBit, BsGetSe, BsGetUe, g_kuiInterCbpTable, g_kuiInterCbpTable400,
};
pub use crate::decoder::dec_golomb::{g_kuiIntra4x4CbpTable, g_kuiIntra4x4CbpTable400};
use crate::decoder::decoder_context::{parse_only, pic_split};
use crate::decoder::fmo::FmoNextMb;
use crate::decoder::mv_pred::{
    PredBDirectTemporal, PredMvBDirectSpatial, PredPSkipMvFromNeighbor, REF_NOT_IN_LIST, SubMbType,
};
use crate::decoder::parse_mb_syn_cabac::{
    NEW_CTX_OFFSET_IPR, ParseEndOfSliceCabac, ParseIPCMInfoCabac,
    ParseInterBMotionInfoCabac, ParseInterPMotionInfoCabac, ParseIntraPredModeChromaCabac,
    ParseIntraPredModeLumaCabac, ParseMBTypeBSliceCabac, ParseMBTypeISliceCabac,
    ParseMBTypePSliceCabac, ParseResidualBlockCabac, ParseResidualBlocksCabac8x8,
    ParseResidualBlocksCabacAc, ParseResidualBlocksCabacChromaDc,
    ParseTransformSize8x8FlagCabac, compute_ref_ok_mask, parse_cbp_info_cabac_with_st,
    parse_delta_qp_with_st, parse_intra_chroma_mode_with_st, parse_intra_luma_mode_step,
    parse_inter_b_16x16_cabac, parse_inter_p_16x16_cabac, parse_skip_flag_cabac,
    parse_transform_size_8x8_flag_with_st,
};
use crate::decoder::parse_mb_syn_cavlc::{
    CheckIntra16x16PredMode, CheckIntraChromaPredMode, CheckIntraNxNPredMode,
    GetNeighborAvailMbType, ParseInterBInfo, ParseInterInfo, PredIntra4x4Mode, SVlcTable,
    WelsFillCacheConstrain1IntraNxN, WelsFillCacheInter, WelsFillCacheInterCabac,
    WelsFillCacheNonZeroCount, WelsFillDirectCacheCabac, parse_inter_b_16x16_cavlc,
    parse_inter_p_16x16_cavlc,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::decoder_context::SpsRef;

    #[test]
    fn test_wels_target_slice_construction_null_layer() {
        {
            {
                let mut ctx = SWelsDecoderContext::new_boxed();
                assert_eq!(
                    crate::decoder::decoder_core::WelsTargetSliceConstruction(&mut ctx, None),
                    ERR_NONE
                );
                assert_eq!(
                    crate::decoder::decoder_core::WelsDecodeSlice(&mut ctx, None, false, None),
                    ERR_NONE
                );
            }
        }
    }

    #[test]
    fn test_intra_nxn_nibble_and_mode_lut_parity() {
        let invalid = GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INVALID_INTRA4X4_MODE);
        for constraint in [
            IntraPredConstraint::Constrain0,
            IntraPredConstraint::Constrain1,
        ] {
            for avail_bits in 0u8..16 {
                for type_bits in 0u8..16 {
                    let mut na = SWelsNeighAvail::default();
                    na.iTopAvail = (avail_bits & 1) as i32;
                    na.iLeftTopAvail = ((avail_bits >> 1) & 1) as i32;
                    na.iLeftAvail = ((avail_bits >> 2) & 1) as i32;
                    na.iRightTopAvail = ((avail_bits >> 3) & 1) as i32;
                    na.iTopType = if (type_bits & 1) != 0 {
                        MB_TYPE_INTRA4x4
                    } else {
                        MB_TYPE_16x16
                    };
                    na.iLeftTopType = if (type_bits & 2) != 0 {
                        MB_TYPE_INTRA4x4
                    } else {
                        MB_TYPE_16x16
                    };
                    na.iLeftType = if (type_bits & 4) != 0 {
                        MB_TYPE_INTRA4x4
                    } else {
                        MB_TYPE_16x16
                    };
                    na.iRightTopType = if (type_bits & 8) != 0 {
                        MB_TYPE_INTRA4x4
                    } else {
                        MB_TYPE_16x16
                    };

                    let mut sa_ref = [0i32; 30];
                    constraint.MapNxNNeighToSample(&mut na, &mut sa_ref);
                    let got_avail4 = intra_nxn_avail4(constraint, &na);
                    let want_avail4 = ((sa_ref[5] << 3)
                        | (sa_ref[6] << 2)
                        | (sa_ref[0] << 1)
                        | sa_ref[1]) as u8;
                    assert_eq!(got_avail4, want_avail4);
                }
            }
        }

        for avail4 in 0u8..16 {
            let mut na = SWelsNeighAvail::default();
            na.iTopAvail = (avail4 & 1) as i32;
            na.iLeftTopAvail = ((avail4 >> 1) & 1) as i32;
            na.iLeftAvail = ((avail4 >> 2) & 1) as i32;
            na.iRightTopAvail = ((avail4 >> 3) & 1) as i32;
            for is_8x8 in [false, true] {
                let mut sa = [0i32; 30];
                IntraPredConstraint::Constrain0.MapNxNNeighToSample(&mut na, &mut sa);
                let mut nibs = if is_8x8 {
                    INTRA_8X8_AVAIL_NIBBLES[avail4 as usize]
                } else {
                    INTRA_4X4_AVAIL_NIBBLES[avail4 as usize]
                };
                let count = if is_8x8 { 4 } else { 16 };
                let span = if is_8x8 { 4 } else { 1 };
                for i in 0..count {
                    let blk = if is_8x8 { i << 2 } else { i };
                    let bits = (nibs & 0x0f) as usize;
                    nibs >>= 4;
                    for mode in -2i8..=12 {
                        let mut m = mode;
                        let want = CheckIntraNxNPredMode(&sa, &mut m, blk as i32, is_8x8);
                        assert_eq!(m, mode);
                        let got = check_intra_nxn_lut(mode, bits);
                        if want == invalid {
                            assert!(got < 0, "avail4={avail4} is_8x8={is_8x8} i={i} mode={mode}");
                        } else {
                            assert_eq!(
                                got as i32, want,
                                "avail4={avail4} is_8x8={is_8x8} i={i} mode={mode}"
                            );
                        }
                    }
                    for j in 0..span {
                        sa[g_kCache30ScanIdx[blk + j] as usize] = 1;
                    }
                }
            }
            if (avail4 & 0x07) == 0x07 {
                for cm in 0i8..=3 {
                    let mut m = cm;
                    assert_eq!(CheckIntraChromaPredMode(avail4, &mut m), ERR_NONE);
                    assert_eq!(m, cm);
                }
            }
        }
    }

    #[test]
    fn test_wels_calc_deq_coeff_scaling_list() {
        {
            {
                let mut ctx = SWelsDecoderContext::new_boxed();
                ctx.sSpsPpsCtx.sSpsBuffer[0].bSeqScalingMatrixPresentFlag = true;
                ctx.sSpsPpsCtx.sSpsBuffer[0].iScalingList4x4[0][0] = 16;
                ctx.sSpsPpsCtx.sSpsBuffer[0].iScalingList8x8[0][0] = 16;
                ctx.sSpsPpsCtx.sPpsBuffer[1].iPpsId = 1;
                ctx.active_sps = Some(SpsRef {
                    id: 0,
                    subset: false,
                });
                ctx.active_pps = Some(1);
                let res = WelsCalcDeqCoeffScalingList(&mut ctx, None);
                assert_eq!(res, ERR_NONE);
                assert!(ctx.bUseScalingList);
                assert!(ctx.bDequantCoeff4x4Init);
                assert_eq!(
                    ctx.pDequant_coeff_buffer4x4[0][51][0],
                    16 * g_kuiDequantCoeff[51][0] as u32
                );
                assert_eq!(
                    ctx.pDequant_coeff_buffer8x8[0][51][0],
                    16 * g_kuiMatrixV[51 % 6][0][0] as u16
                );
            }
        }
    }

    #[test]
    fn test_dequant_4x4_scaling_list_max_entries_no_u16_truncation() {
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.sSpsPpsCtx.sSpsBuffer[0].bSeqScalingMatrixPresentFlag = true;
        ctx.sSpsPpsCtx.sSpsBuffer[0].iScalingList4x4 = [[255u8; 16]; 6];
        ctx.sSpsPpsCtx.sPpsBuffer[0].iPpsId = 0;
        ctx.active_sps = Some(SpsRef {
            id: 0,
            subset: false,
        });
        ctx.active_pps = Some(0);

        assert_eq!(WelsCalcDeqCoeffScalingList(&mut ctx, None), ERR_NONE);
        for list in 0..6 {
            for qp in 0..52 {
                for x in 0..16 {
                    let expected = 255u32 * (g_kuiDequantCoeff[qp][x & 0x07] as u32);
                    assert_eq!(
                        ctx.pDequant_coeff_buffer4x4[list][qp][x], expected,
                        "mismatch at list={list}, qp={qp}, x={x}"
                    );
                }
            }
        }
        assert!(ctx.pDequant_coeff_buffer4x4[0][51][0] > u16::MAX as u32);
    }

    #[test]
    fn test_dequant_tables_rebuild_when_same_pps_id_changes_scaling_lists() {
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.sSpsPpsCtx.sPpsBuffer[0].iPpsId = 0;
        ctx.sSpsPpsCtx.sPpsBuffer[0].bPicScalingMatrixPresentFlag = true;
        ctx.sSpsPpsCtx.sPpsBuffer[0].iScalingList4x4 = [[20u8; 16]; 6];
        ctx.sSpsPpsCtx.sPpsBuffer[0].iScalingList8x8 = [[25u8; 64]; 6];
        ctx.active_sps = Some(SpsRef {
            id: 0,
            subset: false,
        });
        ctx.active_pps = Some(0);

        assert_eq!(WelsCalcDeqCoeffScalingList(&mut ctx, None), ERR_NONE);
        assert_eq!(
            ctx.pDequant_coeff_buffer4x4[0][26][0],
            20u32 * g_kuiDequantCoeff[26][0] as u32
        );
        assert_eq!(
            ctx.pDequant_coeff_buffer8x8[0][26][0],
            25u16 * g_kuiMatrixV[26 % 6][0][0] as u16
        );

        // Simulate replacing active PPS 0 via the parked slot + WriteBackActiveParameters.
        let mut replacement = ctx.sSpsPpsCtx.sPpsBuffer[0];
        replacement.iScalingList4x4 = [[40u8; 16]; 6];
        replacement.iScalingList8x8 = [[50u8; 64]; 6];
        ctx.sSpsPpsCtx.sPpsBuffer[crate::decoder::parameter_sets::MAX_PPS_COUNT] = replacement;
        ctx.sSpsPpsCtx.iOverwriteFlags = crate::decoder::decoder_core::OVERWRITE_PPS;
        crate::decoder::decoder_core::WriteBackActiveParameters(&mut ctx);

        assert_eq!(WelsCalcDeqCoeffScalingList(&mut ctx, None), ERR_NONE);
        assert_eq!(
            ctx.pDequant_coeff_buffer4x4[0][26][0],
            40u32 * g_kuiDequantCoeff[26][0] as u32
        );
        assert_eq!(
            ctx.pDequant_coeff_buffer8x8[0][26][0],
            50u16 * g_kuiMatrixV[26 % 6][0][0] as u16
        );
    }

    #[test]
    fn test_dequant_tables_use_passed_dq_layer_when_context_layer_is_taken() {
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.sSpsPpsCtx.sPpsBuffer[0].iPpsId = 0;
        ctx.sSpsPpsCtx.sPpsBuffer[0].bPicScalingMatrixPresentFlag = true;
        ctx.sSpsPpsCtx.sPpsBuffer[0].iScalingList4x4 = [[16u8; 16]; 6];
        ctx.sSpsPpsCtx.sPpsBuffer[1].iPpsId = 1;
        ctx.sSpsPpsCtx.sPpsBuffer[1].bPicScalingMatrixPresentFlag = true;
        ctx.sSpsPpsCtx.sPpsBuffer[1].iScalingList4x4 = [[32u8; 16]; 6];
        let sps_ref = Some(SpsRef {
            id: 0,
            subset: false,
        });
        ctx.active_sps = sps_ref;
        ctx.active_pps = Some(0);
        // Mirror `DecodeCurrentAccessUnit`: `pDqLayersList` is taken out of `ctx`.
        assert!(ctx.pDqLayersList.is_none());

        let mut dq = DqLayerState::for_grid(crate::safe::mb_grid::MbDims::none());
        dq.sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .sps_ref = sps_ref;
        dq.sLayerInfo.pps_id = Some(1);

        assert_eq!(WelsCalcDeqCoeffScalingList(&mut ctx, Some(&dq)), ERR_NONE);
        assert_eq!(
            ctx.pDequant_coeff_buffer4x4[0][26][0],
            32u32 * g_kuiDequantCoeff[26][0] as u32
        );
    }

    /// A stream that has neighbours.
    ///
    /// `grid_48x32.264` is 3x2 macroblocks, so MB(1,1) has all four neighbours,
    /// MB(0,1) is missing only its left and MB(2,1) only its top-right: every
    /// availability combination the neighbour paths branch on. It is CABAC, High
    /// profile with `transform_8x8_mode_flag` set, carries I, P and B slices, and its
    /// source window pans, so the MVs are non-zero.
    ///
    /// The dimension assertion guards the coverage: an asset that came out 16x16 would
    /// still pass "a frame came out".
    fn load_test_asset(name: &str) -> Vec<u8> {
        let dir = std::env::var_os("OPENH264_TEST_DATA_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data"));
        let path = dir.join(name);
        std::fs::read(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
    }

    #[test]
    #[cfg_attr(not(has_test_data), ignore = "test input files not found")]
    fn decode_slice_loop_runs_over_a_macroblock_grid_under_the_aliasing_checker() {
        let grid_48x32 = load_test_asset("grid_48x32.264");
        let (frames, dims, states) = drive_decoder_over(&grid_48x32);
        assert!(
            frames > 0,
            "no frame came out of grid_48x32.264 — the slice loop was never entered, \
             so this test is not measuring what it claims to (states = {states:#x})"
        );
        assert_eq!(
            dims,
            Some((48, 32)),
            "grid_48x32.264 must decode as a 3x2 macroblock grid; a stream without \
             neighbours covers nothing this test exists for"
        );
    }

    use crate::api::codec_api::test_driver::drive_decoder_over;

    /// The error-concealment probe.
    ///
    /// `narrow_16x16_idr_lost.264` is 827 bytes and one macroblock per frame, which
    /// keeps a full `Initialize` plus 30-frame decode tractable under an interpreter.
    /// Its second sequence has no IDR to open it, so the first P slice finds the
    /// reference lists empty and the concealment path runs. The assertion is that
    /// `dsDataErrorConcealed` comes back set, not what the samples are.
    #[test]
    #[cfg_attr(not(has_test_data), ignore = "test input files not found")]
    fn error_concealment_runs_under_the_aliasing_checker() {
        let idr_lost = load_test_asset("narrow_16x16_idr_lost.264");
        let (frames, dims, states) = drive_decoder_over(&idr_lost);
        assert!(frames > 0, "no frame came out of narrow_16x16_idr_lost.264");
        assert_eq!(
            dims,
            Some((16, 16)),
            "this stream is one macroblock per frame"
        );
        assert_ne!(
            states & 0x20,
            0,
            "dsDataErrorConcealed never set: concealment did not run, so this test is \
             not measuring what it claims to (states = {states:#x})"
        );
    }

    /// The FMO probe.
    ///
    /// `fmo_2groups_64x64.264` is 16 macroblocks over two interleaved slice groups, all
    /// I_PCM, one frame — the cheapest stream that makes the slice-group map decide
    /// anything.
    #[test]
    #[cfg_attr(not(has_test_data), ignore = "test input files not found")]
    fn fmo_slice_group_walk_runs_under_the_aliasing_checker() {
        let fmo = load_test_asset("fmo_2groups_64x64.264");
        let (frames, dims, states) = drive_decoder_over(&fmo);
        assert_eq!(
            frames, 1,
            "fmo_2groups_64x64.264 is one frame (states = {states:#x})"
        );
        assert_eq!(dims, Some((64, 64)));
    }

    #[test]
    #[cfg_attr(not(has_test_data), ignore = "test input files not found")]
    fn test_cavlc_ipcm_truncated_fails_closed() {
        // C++ test: DecoderParseSyntaxTest.TestIPcmCavlcTruncated
        // Truncate an all-IPCM CAVLC stream by 384 bytes so that the final I_PCM macroblock
        // is short of a full 384-byte payload. The decoder must fail closed rather than
        // crashing or reading out of bounds.
        let data = load_test_asset("QCIF_2P_I_allIPCM.264");
        assert!(data.len() > 384);
        let truncated = &data[..data.len() - 384];
        let (_frames, _dims, states) = drive_decoder_over(truncated);
        // Truncated I_PCM must not be reported as a clean decode.
        assert_ne!(states, 0, "truncated I_PCM must report error states");
    }

    #[test]
    fn test_should_parse_transform_size_8x8_flag_truth_table() {
        // Requires transform_8x8_mode_flag and cbp_luma > 0.
        assert!(!should_parse_transform_size_8x8_flag(
            false,
            0x0F,
            MB_TYPE_16x16 | MB_TYPE_P0L0,
            true,
            true
        ));
        assert!(!should_parse_transform_size_8x8_flag(
            true,
            0,
            MB_TYPE_16x16 | MB_TYPE_P0L0,
            true,
            true
        ));

        // Never parsed after CBP for Intra NxN, Intra 16x16, or I_PCM.
        for intra in [
            MB_TYPE_INTRA4x4,
            MB_TYPE_INTRA8x8,
            MB_TYPE_INTRA16x16,
            MB_TYPE_INTRA_PCM,
        ] {
            assert!(!should_parse_transform_size_8x8_flag(
                true, 0x0F, intra, true, true
            ));
        }

        // Standard inter partitions (16x16, 16x8, 8x16) with no sub-MB < 8x8.
        for inter in [
            MB_TYPE_16x16 | MB_TYPE_P0L0,
            MB_TYPE_16x8 | MB_TYPE_P0L0 | MB_TYPE_P1L1,
            MB_TYPE_8x16 | MB_TYPE_P0L1 | MB_TYPE_P1L0,
        ] {
            assert!(should_parse_transform_size_8x8_flag(
                true, 1, inter, true, false
            ));
        }

        // P_8x8 / B_8x8 depend on no_sub_mb_part_size_less_than_8x8, not direct_8x8_inference_flag
        // directly (for B_8x8, B_Direct_8x8 clears no_sub_mb_part_size_less_than_8x8 in the sub-MB loop).
        let b_8x8 = g_ksInterBMbTypeInfo[22].iType;
        assert!(!IS_DIRECT(b_8x8));
        assert!(should_parse_transform_size_8x8_flag(
            true, 1, b_8x8, true, false
        ));
        assert!(!should_parse_transform_size_8x8_flag(
            true, 1, b_8x8, false, true
        ));

        // B_Direct_16x16 (including after GetColocatedMb ORs shape/list bits into mb_type)
        // requires direct_8x8_inference_flag == true.
        for direct in [
            MB_TYPE_DIRECT,
            MB_TYPE_DIRECT | MB_TYPE_16x16 | MB_TYPE_L0 | MB_TYPE_L1,
            MB_TYPE_DIRECT | MB_TYPE_8x8 | MB_TYPE_L0 | MB_TYPE_L1,
        ] {
            assert!(!should_parse_transform_size_8x8_flag(
                true, 1, direct, true, false
            ));
            assert!(should_parse_transform_size_8x8_flag(
                true, 1, direct, true, true
            ));
        }
    }

    #[test]
    fn test_record_ref_lut_row_parity() {
        let pool = crate::safe::pool::Pool::new(vec![(), (), ()]);
        let (a, b, c) = (Some(pool.id(0)), Some(pool.id(1)), Some(pool.id(2)));
        let rl0 = [a, None, b];
        let rl1 = [c, a];
        let lut0 = make_ref_lut(&rl0);
        let lut1 = make_ref_lut(&rl1);
        assert_eq!(lut0[0], a);
        assert_eq!(lut0[1], None);
        assert_eq!(lut0[2], b);
        assert_eq!(lut0[3], None);
        assert_eq!(lut0[0xff], None);
        assert_eq!(EMPTY_REF_LUT, [None; 256]);

        let mb_types = [
            MB_TYPE_INTRA4x4,
            MB_TYPE_INTRA_PCM,
            MB_TYPE_16x16 | MB_TYPE_P0L0,
            MB_TYPE_SKIP,
            MB_TYPE_8x8,
            MB_TYPE_16x8 | MB_TYPE_L0 | MB_TYPE_L1,
            MB_TYPE_INTRA_BL,
            0,
        ];
        let ri0 = [
            [0i8; 16],
            [2; 16],
            [2, 9, 0, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0],
            [0, 9, 2, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0],
            [0, 9, -1, 9, 9, 9, 9, 9, 2, 9, 5, 9, 9, 9, 9, 9],
            [1, 0, 0, 0, 0, 0, 0, 0, -1, 0, 2, 0, 0, 0, 0, 0],
            [0; 16],
            [2, 0, -1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        ];
        let ri1 = [
            [1i8; 16],
            [0; 16],
            [-1; 16],
            [1, 0, 0, 0, 0, 0, 0, 0, -1, 0, 2, 0, 0, 0, 0, 0],
            [-1, 0, 1, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0],
            [0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            [1; 16],
            [0; 16],
        ];
        let cbps = [0x1fi8, 0x0f, 0x01, 0x10, 0x08, 0x00, 0x0f, 0x0f];
        let init_nzc: [[i8; 24]; 8] = core::array::from_fn(|i| {
            core::array::from_fn(|j| ((i + j) % 5) as i8)
        });
        let resolve = |rl: &[Option<crate::decoder::pic_queue::PicId>], idx: i8| {
            rl.get(idx as u8 as usize).copied().flatten()
        };

        // P-slice parity (with and without nzc normalization).
        let mut p_rp = [[c; 4]; 8];
        let mut p_nzc = init_nzc;
        record_ref_p_and_nzc_row(&mb_types, &ri0, &mut p_rp, &lut0, &cbps, &mut p_nzc);
        let mut p_rp_only = [[c; 4]; 8];
        record_ref_list_row(&mb_types, &ri0, &mut p_rp_only, &lut0, true);
        assert_eq!(p_rp, p_rp_only);

        // B-slice fused parity (with and without nzc normalization).
        let mut b_rp0 = [[c; 4]; 8];
        let mut b_rp1 = [[c; 4]; 8];
        let mut b_nzc = init_nzc;
        record_ref_b_and_nzc_row(
            &mb_types, &ri0, &ri1, &mut b_rp0, &mut b_rp1, &lut0, &lut1, &cbps, &mut b_nzc,
        );
        let mut b_rp0_only = [[c; 4]; 8];
        let mut b_rp1_only = [[c; 4]; 8];
        record_ref_list_row(&mb_types, &ri0, &mut b_rp0_only, &lut0, false);
        record_ref_list_row(&mb_types, &ri1, &mut b_rp1_only, &lut1, false);
        assert_eq!(b_rp0, b_rp0_only);
        assert_eq!(b_rp1, b_rp1_only);

        for i in 0..8 {
            let t = mb_types[i];
            let want = |rl: &[Option<crate::decoder::pic_queue::PicId>], ri: &[i8; 16], is_p: bool| {
                if IS_INTRA(t) {
                    [None; 4]
                } else if IS_INTER_16x16(t) || (is_p && (t & MB_TYPE_SKIP) != 0) {
                    [resolve(rl, ri[0]); 4]
                } else {
                    [resolve(rl, ri[0]), resolve(rl, ri[2]), resolve(rl, ri[8]), resolve(rl, ri[10])]
                }
            };
            assert_eq!(p_rp[i], want(&rl0, &ri0[i], true), "P mb {i}");
            assert_eq!(b_rp0[i], want(&rl0, &ri0[i], false), "B0 mb {i}");
            assert_eq!(b_rp1[i], want(&rl1, &ri1[i], false), "B1 mb {i}");
            let mut wn = init_nzc[i];
            if !IS_INTRA(t) && (cbps[i] & 0x0f) != 0 && IS_INTER(t) {
                for v in &mut wn[..16] {
                    *v = (*v as u8).min(1) as i8;
                }
            }
            assert_eq!(p_nzc[i], wn, "P nzc {i}");
            assert_eq!(b_nzc[i], wn, "B nzc {i}");
        }
    }
}
