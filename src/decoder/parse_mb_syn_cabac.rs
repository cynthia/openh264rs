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

//! # CABAC Macroblock Syntax Parsing Engine
//!
//! `codec/decoder/core/src/parse_mb_syn_cabac.cpp`,
//! `codec/decoder/core/inc/parse_mb_syn_cabac.h`.
//!
//! Macroblock and sub-macroblock layer entropy parsing for CABAC, per
//! ISO/IEC 14496-10 (ITU-T H.264) Section 7.3.5 and Section 9.3.

#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![deny(unsafe_code)]
#![forbid(unsafe_code)]

use crate::decoder::decoder_context::{PicRefs, SliceCtx};

use super::bit_stream::InitReadBits;
use super::cabac_decoder::{
    CabacState, InitCabacDecEngineFromBS, RestoreCabacDecEngineToBS, SWelsCabacCtx,
    WELS_CONTEXT_COUNT,
};
use crate::decoder::bit_stream::BsReader;

// ============================================================================
// Constants, Macros & Error Codes
// ============================================================================

pub const IDX_UNUSED: i16 = -1;

pub const NEW_CTX_OFFSET_MB_TYPE_I: i32 = 3;
pub const NEW_CTX_OFFSET_SKIP: i32 = 11;
pub const NEW_CTX_OFFSET_SUBMB_TYPE: i32 = 21;
pub const NEW_CTX_OFFSET_B_SUBMB_TYPE: i32 = 36;
pub const NEW_CTX_OFFSET_MVD: i32 = 40;
pub const NEW_CTX_OFFSET_REF_NO: i32 = 54;
pub const NEW_CTX_OFFSET_DELTA_QP: i32 = 60;
pub const NEW_CTX_OFFSET_CIPR: i32 = 64;
pub const NEW_CTX_OFFSET_IPR: i32 = 68;
pub const NEW_CTX_OFFSET_CBP: i32 = 73;
pub const NEW_CTX_OFFSET_CBF: i32 = 85;
pub const NEW_CTX_OFFSET_MAP: i32 = 105;
pub const NEW_CTX_OFFSET_LAST: i32 = 166;
pub const NEW_CTX_OFFSET_ONE: i32 = 227;
pub const NEW_CTX_OFFSET_ABS: i32 = 232;
pub const NEW_CTX_OFFSET_TS_8x8_FLAG: i32 = 399;
pub const NEW_CTX_OFFSET_MAP_8x8: i32 = 402;
pub const NEW_CTX_OFFSET_LAST_8x8: i32 = 417;
pub const NEW_CTX_OFFSET_ONE_8x8: i32 = 426;
pub const NEW_CTX_OFFSET_ABS_8x8: i32 = 431;

pub const CTX_NUM_MVD: i32 = 7;
pub const CTX_NUM_CBP: i32 = 4;

pub const LIST_0: usize = 0;
pub const LIST_1: usize = 1;
pub const LIST_A: usize = 2;

pub const REF_NOT_IN_LIST: i8 = -1;

use crate::decoder::error_code::{
    ERR_CABAC_NO_BS_TO_READ, ERR_INFO_INVALID_REF_INDEX, ERR_INFO_INVALID_SUB_MB_TYPE,
    ERR_INFO_REFERENCE_PIC_LOST, ERR_LEVEL_MB_DATA, ERR_LEVEL_SLICE_DATA, ERR_NONE,
    GENERATE_ERROR_NO,
};

pub const dsBitstreamError: i32 = 0x04;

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
pub const MB_TYPE_DIRECT: u32 = 0x00000800;
pub const MB_TYPE_P0L0: u32 = 0x00001000;

pub const SUB_MB_TYPE_8x8: u32 = 0x00000001;
pub const SUB_MB_TYPE_8x4: u32 = 0x00000002;
pub const SUB_MB_TYPE_4x8: u32 = 0x00000004;
pub const SUB_MB_TYPE_4x4: u32 = 0x00000008;

pub const MB_TYPE_INTRA: u32 =
    MB_TYPE_INTRA4x4 | MB_TYPE_INTRA16x16 | MB_TYPE_INTRA8x8 | MB_TYPE_INTRA_PCM;

#[inline(always)]
pub const fn IS_INTRA(t: u32) -> bool {
    (t & MB_TYPE_INTRA) != 0
}
#[inline(always)]
pub const fn IS_SKIP(t: u32) -> bool {
    (t & MB_TYPE_SKIP) != 0
}
#[inline(always)]
pub const fn IS_DIRECT(t: u32) -> bool {
    (t & MB_TYPE_DIRECT) != 0
}
#[inline(always)]
pub const fn IS_INTER_16x16(t: u32) -> bool {
    (t & MB_TYPE_16x16) != 0
}
#[inline(always)]
pub const fn IS_INTER_16x8(t: u32) -> bool {
    (t & MB_TYPE_16x8) != 0
}
#[inline(always)]
pub const fn IS_INTER_8x16(t: u32) -> bool {
    (t & MB_TYPE_8x16) != 0
}
#[inline(always)]
pub const fn IS_Inter_8x8(t: u32) -> bool {
    (t & MB_TYPE_8x8) != 0
}
#[inline(always)]
pub const fn IS_SUB_8x8(t: u32) -> bool {
    (t & SUB_MB_TYPE_8x8) != 0
}
#[inline(always)]
pub const fn IS_SUB_4x8(t: u32) -> bool {
    (t & SUB_MB_TYPE_4x8) != 0
}
#[inline(always)]
pub const fn IS_SUB_4x4(t: u32) -> bool {
    (t & SUB_MB_TYPE_4x4) != 0
}
#[inline(always)]
pub const fn IS_DIR(a: u32, part: usize, list: usize) -> bool {
    (a & (MB_TYPE_P0L0 << (part + 2 * list))) != 0
}

pub const I16_LUMA_DC: i32 = 1;
pub const I16_LUMA_AC: i32 = 2;
pub const LUMA_DC_AC: i32 = 3;
pub const CHROMA_DC: i32 = 4;
pub const CHROMA_AC: i32 = 5;
pub const LUMA_DC_AC_8: i32 = 6;
pub const CHROMA_DC_U: i32 = 7;
pub const CHROMA_DC_V: i32 = 8;
pub const CHROMA_AC_U: i32 = 9;
pub const CHROMA_AC_V: i32 = 10;
pub const LUMA_DC_AC_INTRA: i32 = 11;
pub const LUMA_DC_AC_INTER: i32 = 12;
pub const CHROMA_DC_U_INTER: i32 = 13;
pub const CHROMA_DC_V_INTER: i32 = 14;
pub const CHROMA_AC_U_INTER: i32 = 15;
pub const CHROMA_AC_V_INTER: i32 = 16;
pub const LUMA_DC_AC_INTRA_8: i32 = 17;
pub const LUMA_DC_AC_INTER_8: i32 = 18;

// ============================================================================
// Global Lookup Tables
// ============================================================================

pub const g_kMaxPos: [i16; 11] = [IDX_UNUSED, 15, 14, 15, 3, 14, 63, 3, 3, 14, 14];
pub const g_kMaxC2: [i16; 11] = [IDX_UNUSED, 4, 4, 4, 3, 4, 4, 3, 3, 4, 4];
pub const g_kBlockCat2CtxOffsetCBF: [i16; 11] = [IDX_UNUSED, 0, 4, 8, 12, 16, 0, 12, 12, 16, 16];
pub const g_kBlockCat2CtxOffsetMap: [i16; 11] = [IDX_UNUSED, 0, 15, 29, 44, 47, 0, 44, 44, 47, 47];
pub const g_kBlockCat2CtxOffsetLast: [i16; 11] = [IDX_UNUSED, 0, 15, 29, 44, 47, 0, 44, 44, 47, 47];
pub const g_kBlockCat2CtxOffsetOne: [i16; 11] = [IDX_UNUSED, 0, 10, 20, 30, 39, 0, 30, 30, 39, 39];
pub const g_kBlockCat2CtxOffsetAbs: [i16; 11] = [IDX_UNUSED, 0, 10, 20, 30, 39, 0, 30, 30, 39, 39];

pub const g_kTopBlkInsideMb: [u8; 24] = [
    0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1,
];

pub const g_kLeftBlkInsideMb: [u8; 24] = [
    0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1,
];

pub const g_kuiIdx2CtxSignificantCoeffFlag8x8: [u8; 64] = [
    0, 1, 2, 3, 4, 5, 5, 4, 4, 3, 3, 4, 4, 4, 5, 5, 4, 4, 4, 4, 3, 3, 6, 7, 7, 7, 8, 9, 10, 9, 8,
    7, 7, 6, 11, 12, 13, 11, 6, 7, 8, 9, 14, 10, 9, 8, 6, 11, 12, 13, 11, 6, 9, 14, 10, 9, 11, 12,
    13, 11, 14, 10, 12, 14,
];

pub const g_kuiIdx2CtxLastSignificantCoeffFlag8x8: [u8; 64] = [
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8,
];

/// `g_kuiDequantCoeff8x8` from `common_tables.cpp`. Each QP has its own 64-entry
/// matrix: the six `qp % 6` phases differ, so the table cannot be derived by
/// scaling a single base matrix.
pub const g_kuiDequantCoeff8x8: [[u16; 64]; 52] = [
    /* QP  0 */
    [
        320, 304, 400, 304, 320, 304, 400, 304, 304, 288, 384, 288, 304, 288, 384, 288, 400, 384,
        512, 384, 400, 384, 512, 384, 304, 288, 384, 288, 304, 288, 384, 288, 320, 304, 400, 304,
        320, 304, 400, 304, 304, 288, 384, 288, 304, 288, 384, 288, 400, 384, 512, 384, 400, 384,
        512, 384, 304, 288, 384, 288, 304, 288, 384, 288,
    ],
    /* QP  1 */
    [
        352, 336, 448, 336, 352, 336, 448, 336, 336, 304, 416, 304, 336, 304, 416, 304, 448, 416,
        560, 416, 448, 416, 560, 416, 336, 304, 416, 304, 336, 304, 416, 304, 352, 336, 448, 336,
        352, 336, 448, 336, 336, 304, 416, 304, 336, 304, 416, 304, 448, 416, 560, 416, 448, 416,
        560, 416, 336, 304, 416, 304, 336, 304, 416, 304,
    ],
    /* QP  2 */
    [
        416, 384, 528, 384, 416, 384, 528, 384, 384, 368, 496, 368, 384, 368, 496, 368, 528, 496,
        672, 496, 528, 496, 672, 496, 384, 368, 496, 368, 384, 368, 496, 368, 416, 384, 528, 384,
        416, 384, 528, 384, 384, 368, 496, 368, 384, 368, 496, 368, 528, 496, 672, 496, 528, 496,
        672, 496, 384, 368, 496, 368, 384, 368, 496, 368,
    ],
    /* QP  3 */
    [
        448, 416, 560, 416, 448, 416, 560, 416, 416, 400, 528, 400, 416, 400, 528, 400, 560, 528,
        720, 528, 560, 528, 720, 528, 416, 400, 528, 400, 416, 400, 528, 400, 448, 416, 560, 416,
        448, 416, 560, 416, 416, 400, 528, 400, 416, 400, 528, 400, 560, 528, 720, 528, 560, 528,
        720, 528, 416, 400, 528, 400, 416, 400, 528, 400,
    ],
    /* QP  4 */
    [
        512, 480, 640, 480, 512, 480, 640, 480, 480, 448, 608, 448, 480, 448, 608, 448, 640, 608,
        816, 608, 640, 608, 816, 608, 480, 448, 608, 448, 480, 448, 608, 448, 512, 480, 640, 480,
        512, 480, 640, 480, 480, 448, 608, 448, 480, 448, 608, 448, 640, 608, 816, 608, 640, 608,
        816, 608, 480, 448, 608, 448, 480, 448, 608, 448,
    ],
    /* QP  5 */
    [
        576, 544, 736, 544, 576, 544, 736, 544, 544, 512, 688, 512, 544, 512, 688, 512, 736, 688,
        928, 688, 736, 688, 928, 688, 544, 512, 688, 512, 544, 512, 688, 512, 576, 544, 736, 544,
        576, 544, 736, 544, 544, 512, 688, 512, 544, 512, 688, 512, 736, 688, 928, 688, 736, 688,
        928, 688, 544, 512, 688, 512, 544, 512, 688, 512,
    ],
    /* QP  6 */
    [
        320, 304, 400, 304, 320, 304, 400, 304, 304, 288, 384, 288, 304, 288, 384, 288, 400, 384,
        512, 384, 400, 384, 512, 384, 304, 288, 384, 288, 304, 288, 384, 288, 320, 304, 400, 304,
        320, 304, 400, 304, 304, 288, 384, 288, 304, 288, 384, 288, 400, 384, 512, 384, 400, 384,
        512, 384, 304, 288, 384, 288, 304, 288, 384, 288,
    ],
    /* QP  7 */
    [
        352, 336, 448, 336, 352, 336, 448, 336, 336, 304, 416, 304, 336, 304, 416, 304, 448, 416,
        560, 416, 448, 416, 560, 416, 336, 304, 416, 304, 336, 304, 416, 304, 352, 336, 448, 336,
        352, 336, 448, 336, 336, 304, 416, 304, 336, 304, 416, 304, 448, 416, 560, 416, 448, 416,
        560, 416, 336, 304, 416, 304, 336, 304, 416, 304,
    ],
    /* QP  8 */
    [
        416, 384, 528, 384, 416, 384, 528, 384, 384, 368, 496, 368, 384, 368, 496, 368, 528, 496,
        672, 496, 528, 496, 672, 496, 384, 368, 496, 368, 384, 368, 496, 368, 416, 384, 528, 384,
        416, 384, 528, 384, 384, 368, 496, 368, 384, 368, 496, 368, 528, 496, 672, 496, 528, 496,
        672, 496, 384, 368, 496, 368, 384, 368, 496, 368,
    ],
    /* QP  9 */
    [
        448, 416, 560, 416, 448, 416, 560, 416, 416, 400, 528, 400, 416, 400, 528, 400, 560, 528,
        720, 528, 560, 528, 720, 528, 416, 400, 528, 400, 416, 400, 528, 400, 448, 416, 560, 416,
        448, 416, 560, 416, 416, 400, 528, 400, 416, 400, 528, 400, 560, 528, 720, 528, 560, 528,
        720, 528, 416, 400, 528, 400, 416, 400, 528, 400,
    ],
    /* QP 10 */
    [
        512, 480, 640, 480, 512, 480, 640, 480, 480, 448, 608, 448, 480, 448, 608, 448, 640, 608,
        816, 608, 640, 608, 816, 608, 480, 448, 608, 448, 480, 448, 608, 448, 512, 480, 640, 480,
        512, 480, 640, 480, 480, 448, 608, 448, 480, 448, 608, 448, 640, 608, 816, 608, 640, 608,
        816, 608, 480, 448, 608, 448, 480, 448, 608, 448,
    ],
    /* QP 11 */
    [
        576, 544, 736, 544, 576, 544, 736, 544, 544, 512, 688, 512, 544, 512, 688, 512, 736, 688,
        928, 688, 736, 688, 928, 688, 544, 512, 688, 512, 544, 512, 688, 512, 576, 544, 736, 544,
        576, 544, 736, 544, 544, 512, 688, 512, 544, 512, 688, 512, 736, 688, 928, 688, 736, 688,
        928, 688, 544, 512, 688, 512, 544, 512, 688, 512,
    ],
    /* QP 12 */
    [
        320, 304, 400, 304, 320, 304, 400, 304, 304, 288, 384, 288, 304, 288, 384, 288, 400, 384,
        512, 384, 400, 384, 512, 384, 304, 288, 384, 288, 304, 288, 384, 288, 320, 304, 400, 304,
        320, 304, 400, 304, 304, 288, 384, 288, 304, 288, 384, 288, 400, 384, 512, 384, 400, 384,
        512, 384, 304, 288, 384, 288, 304, 288, 384, 288,
    ],
    /* QP 13 */
    [
        352, 336, 448, 336, 352, 336, 448, 336, 336, 304, 416, 304, 336, 304, 416, 304, 448, 416,
        560, 416, 448, 416, 560, 416, 336, 304, 416, 304, 336, 304, 416, 304, 352, 336, 448, 336,
        352, 336, 448, 336, 336, 304, 416, 304, 336, 304, 416, 304, 448, 416, 560, 416, 448, 416,
        560, 416, 336, 304, 416, 304, 336, 304, 416, 304,
    ],
    /* QP 14 */
    [
        416, 384, 528, 384, 416, 384, 528, 384, 384, 368, 496, 368, 384, 368, 496, 368, 528, 496,
        672, 496, 528, 496, 672, 496, 384, 368, 496, 368, 384, 368, 496, 368, 416, 384, 528, 384,
        416, 384, 528, 384, 384, 368, 496, 368, 384, 368, 496, 368, 528, 496, 672, 496, 528, 496,
        672, 496, 384, 368, 496, 368, 384, 368, 496, 368,
    ],
    /* QP 15 */
    [
        448, 416, 560, 416, 448, 416, 560, 416, 416, 400, 528, 400, 416, 400, 528, 400, 560, 528,
        720, 528, 560, 528, 720, 528, 416, 400, 528, 400, 416, 400, 528, 400, 448, 416, 560, 416,
        448, 416, 560, 416, 416, 400, 528, 400, 416, 400, 528, 400, 560, 528, 720, 528, 560, 528,
        720, 528, 416, 400, 528, 400, 416, 400, 528, 400,
    ],
    /* QP 16 */
    [
        512, 480, 640, 480, 512, 480, 640, 480, 480, 448, 608, 448, 480, 448, 608, 448, 640, 608,
        816, 608, 640, 608, 816, 608, 480, 448, 608, 448, 480, 448, 608, 448, 512, 480, 640, 480,
        512, 480, 640, 480, 480, 448, 608, 448, 480, 448, 608, 448, 640, 608, 816, 608, 640, 608,
        816, 608, 480, 448, 608, 448, 480, 448, 608, 448,
    ],
    /* QP 17 */
    [
        576, 544, 736, 544, 576, 544, 736, 544, 544, 512, 688, 512, 544, 512, 688, 512, 736, 688,
        928, 688, 736, 688, 928, 688, 544, 512, 688, 512, 544, 512, 688, 512, 576, 544, 736, 544,
        576, 544, 736, 544, 544, 512, 688, 512, 544, 512, 688, 512, 736, 688, 928, 688, 736, 688,
        928, 688, 544, 512, 688, 512, 544, 512, 688, 512,
    ],
    /* QP 18 */
    [
        320, 304, 400, 304, 320, 304, 400, 304, 304, 288, 384, 288, 304, 288, 384, 288, 400, 384,
        512, 384, 400, 384, 512, 384, 304, 288, 384, 288, 304, 288, 384, 288, 320, 304, 400, 304,
        320, 304, 400, 304, 304, 288, 384, 288, 304, 288, 384, 288, 400, 384, 512, 384, 400, 384,
        512, 384, 304, 288, 384, 288, 304, 288, 384, 288,
    ],
    /* QP 19 */
    [
        352, 336, 448, 336, 352, 336, 448, 336, 336, 304, 416, 304, 336, 304, 416, 304, 448, 416,
        560, 416, 448, 416, 560, 416, 336, 304, 416, 304, 336, 304, 416, 304, 352, 336, 448, 336,
        352, 336, 448, 336, 336, 304, 416, 304, 336, 304, 416, 304, 448, 416, 560, 416, 448, 416,
        560, 416, 336, 304, 416, 304, 336, 304, 416, 304,
    ],
    /* QP 20 */
    [
        416, 384, 528, 384, 416, 384, 528, 384, 384, 368, 496, 368, 384, 368, 496, 368, 528, 496,
        672, 496, 528, 496, 672, 496, 384, 368, 496, 368, 384, 368, 496, 368, 416, 384, 528, 384,
        416, 384, 528, 384, 384, 368, 496, 368, 384, 368, 496, 368, 528, 496, 672, 496, 528, 496,
        672, 496, 384, 368, 496, 368, 384, 368, 496, 368,
    ],
    /* QP 21 */
    [
        448, 416, 560, 416, 448, 416, 560, 416, 416, 400, 528, 400, 416, 400, 528, 400, 560, 528,
        720, 528, 560, 528, 720, 528, 416, 400, 528, 400, 416, 400, 528, 400, 448, 416, 560, 416,
        448, 416, 560, 416, 416, 400, 528, 400, 416, 400, 528, 400, 560, 528, 720, 528, 560, 528,
        720, 528, 416, 400, 528, 400, 416, 400, 528, 400,
    ],
    /* QP 22 */
    [
        512, 480, 640, 480, 512, 480, 640, 480, 480, 448, 608, 448, 480, 448, 608, 448, 640, 608,
        816, 608, 640, 608, 816, 608, 480, 448, 608, 448, 480, 448, 608, 448, 512, 480, 640, 480,
        512, 480, 640, 480, 480, 448, 608, 448, 480, 448, 608, 448, 640, 608, 816, 608, 640, 608,
        816, 608, 480, 448, 608, 448, 480, 448, 608, 448,
    ],
    /* QP 23 */
    [
        576, 544, 736, 544, 576, 544, 736, 544, 544, 512, 688, 512, 544, 512, 688, 512, 736, 688,
        928, 688, 736, 688, 928, 688, 544, 512, 688, 512, 544, 512, 688, 512, 576, 544, 736, 544,
        576, 544, 736, 544, 544, 512, 688, 512, 544, 512, 688, 512, 736, 688, 928, 688, 736, 688,
        928, 688, 544, 512, 688, 512, 544, 512, 688, 512,
    ],
    /* QP 24 */
    [
        320, 304, 400, 304, 320, 304, 400, 304, 304, 288, 384, 288, 304, 288, 384, 288, 400, 384,
        512, 384, 400, 384, 512, 384, 304, 288, 384, 288, 304, 288, 384, 288, 320, 304, 400, 304,
        320, 304, 400, 304, 304, 288, 384, 288, 304, 288, 384, 288, 400, 384, 512, 384, 400, 384,
        512, 384, 304, 288, 384, 288, 304, 288, 384, 288,
    ],
    /* QP 25 */
    [
        352, 336, 448, 336, 352, 336, 448, 336, 336, 304, 416, 304, 336, 304, 416, 304, 448, 416,
        560, 416, 448, 416, 560, 416, 336, 304, 416, 304, 336, 304, 416, 304, 352, 336, 448, 336,
        352, 336, 448, 336, 336, 304, 416, 304, 336, 304, 416, 304, 448, 416, 560, 416, 448, 416,
        560, 416, 336, 304, 416, 304, 336, 304, 416, 304,
    ],
    /* QP 26 */
    [
        416, 384, 528, 384, 416, 384, 528, 384, 384, 368, 496, 368, 384, 368, 496, 368, 528, 496,
        672, 496, 528, 496, 672, 496, 384, 368, 496, 368, 384, 368, 496, 368, 416, 384, 528, 384,
        416, 384, 528, 384, 384, 368, 496, 368, 384, 368, 496, 368, 528, 496, 672, 496, 528, 496,
        672, 496, 384, 368, 496, 368, 384, 368, 496, 368,
    ],
    /* QP 27 */
    [
        448, 416, 560, 416, 448, 416, 560, 416, 416, 400, 528, 400, 416, 400, 528, 400, 560, 528,
        720, 528, 560, 528, 720, 528, 416, 400, 528, 400, 416, 400, 528, 400, 448, 416, 560, 416,
        448, 416, 560, 416, 416, 400, 528, 400, 416, 400, 528, 400, 560, 528, 720, 528, 560, 528,
        720, 528, 416, 400, 528, 400, 416, 400, 528, 400,
    ],
    /* QP 28 */
    [
        512, 480, 640, 480, 512, 480, 640, 480, 480, 448, 608, 448, 480, 448, 608, 448, 640, 608,
        816, 608, 640, 608, 816, 608, 480, 448, 608, 448, 480, 448, 608, 448, 512, 480, 640, 480,
        512, 480, 640, 480, 480, 448, 608, 448, 480, 448, 608, 448, 640, 608, 816, 608, 640, 608,
        816, 608, 480, 448, 608, 448, 480, 448, 608, 448,
    ],
    /* QP 29 */
    [
        576, 544, 736, 544, 576, 544, 736, 544, 544, 512, 688, 512, 544, 512, 688, 512, 736, 688,
        928, 688, 736, 688, 928, 688, 544, 512, 688, 512, 544, 512, 688, 512, 576, 544, 736, 544,
        576, 544, 736, 544, 544, 512, 688, 512, 544, 512, 688, 512, 736, 688, 928, 688, 736, 688,
        928, 688, 544, 512, 688, 512, 544, 512, 688, 512,
    ],
    /* QP 30 */
    [
        320, 304, 400, 304, 320, 304, 400, 304, 304, 288, 384, 288, 304, 288, 384, 288, 400, 384,
        512, 384, 400, 384, 512, 384, 304, 288, 384, 288, 304, 288, 384, 288, 320, 304, 400, 304,
        320, 304, 400, 304, 304, 288, 384, 288, 304, 288, 384, 288, 400, 384, 512, 384, 400, 384,
        512, 384, 304, 288, 384, 288, 304, 288, 384, 288,
    ],
    /* QP 31 */
    [
        352, 336, 448, 336, 352, 336, 448, 336, 336, 304, 416, 304, 336, 304, 416, 304, 448, 416,
        560, 416, 448, 416, 560, 416, 336, 304, 416, 304, 336, 304, 416, 304, 352, 336, 448, 336,
        352, 336, 448, 336, 336, 304, 416, 304, 336, 304, 416, 304, 448, 416, 560, 416, 448, 416,
        560, 416, 336, 304, 416, 304, 336, 304, 416, 304,
    ],
    /* QP 32 */
    [
        416, 384, 528, 384, 416, 384, 528, 384, 384, 368, 496, 368, 384, 368, 496, 368, 528, 496,
        672, 496, 528, 496, 672, 496, 384, 368, 496, 368, 384, 368, 496, 368, 416, 384, 528, 384,
        416, 384, 528, 384, 384, 368, 496, 368, 384, 368, 496, 368, 528, 496, 672, 496, 528, 496,
        672, 496, 384, 368, 496, 368, 384, 368, 496, 368,
    ],
    /* QP 33 */
    [
        448, 416, 560, 416, 448, 416, 560, 416, 416, 400, 528, 400, 416, 400, 528, 400, 560, 528,
        720, 528, 560, 528, 720, 528, 416, 400, 528, 400, 416, 400, 528, 400, 448, 416, 560, 416,
        448, 416, 560, 416, 416, 400, 528, 400, 416, 400, 528, 400, 560, 528, 720, 528, 560, 528,
        720, 528, 416, 400, 528, 400, 416, 400, 528, 400,
    ],
    /* QP 34 */
    [
        512, 480, 640, 480, 512, 480, 640, 480, 480, 448, 608, 448, 480, 448, 608, 448, 640, 608,
        816, 608, 640, 608, 816, 608, 480, 448, 608, 448, 480, 448, 608, 448, 512, 480, 640, 480,
        512, 480, 640, 480, 480, 448, 608, 448, 480, 448, 608, 448, 640, 608, 816, 608, 640, 608,
        816, 608, 480, 448, 608, 448, 480, 448, 608, 448,
    ],
    /* QP 35 */
    [
        576, 544, 736, 544, 576, 544, 736, 544, 544, 512, 688, 512, 544, 512, 688, 512, 736, 688,
        928, 688, 736, 688, 928, 688, 544, 512, 688, 512, 544, 512, 688, 512, 576, 544, 736, 544,
        576, 544, 736, 544, 544, 512, 688, 512, 544, 512, 688, 512, 736, 688, 928, 688, 736, 688,
        928, 688, 544, 512, 688, 512, 544, 512, 688, 512,
    ],
    /* QP 36 */
    [
        320, 304, 400, 304, 320, 304, 400, 304, 304, 288, 384, 288, 304, 288, 384, 288, 400, 384,
        512, 384, 400, 384, 512, 384, 304, 288, 384, 288, 304, 288, 384, 288, 320, 304, 400, 304,
        320, 304, 400, 304, 304, 288, 384, 288, 304, 288, 384, 288, 400, 384, 512, 384, 400, 384,
        512, 384, 304, 288, 384, 288, 304, 288, 384, 288,
    ],
    /* QP 37 */
    [
        352, 336, 448, 336, 352, 336, 448, 336, 336, 304, 416, 304, 336, 304, 416, 304, 448, 416,
        560, 416, 448, 416, 560, 416, 336, 304, 416, 304, 336, 304, 416, 304, 352, 336, 448, 336,
        352, 336, 448, 336, 336, 304, 416, 304, 336, 304, 416, 304, 448, 416, 560, 416, 448, 416,
        560, 416, 336, 304, 416, 304, 336, 304, 416, 304,
    ],
    /* QP 38 */
    [
        416, 384, 528, 384, 416, 384, 528, 384, 384, 368, 496, 368, 384, 368, 496, 368, 528, 496,
        672, 496, 528, 496, 672, 496, 384, 368, 496, 368, 384, 368, 496, 368, 416, 384, 528, 384,
        416, 384, 528, 384, 384, 368, 496, 368, 384, 368, 496, 368, 528, 496, 672, 496, 528, 496,
        672, 496, 384, 368, 496, 368, 384, 368, 496, 368,
    ],
    /* QP 39 */
    [
        448, 416, 560, 416, 448, 416, 560, 416, 416, 400, 528, 400, 416, 400, 528, 400, 560, 528,
        720, 528, 560, 528, 720, 528, 416, 400, 528, 400, 416, 400, 528, 400, 448, 416, 560, 416,
        448, 416, 560, 416, 416, 400, 528, 400, 416, 400, 528, 400, 560, 528, 720, 528, 560, 528,
        720, 528, 416, 400, 528, 400, 416, 400, 528, 400,
    ],
    /* QP 40 */
    [
        512, 480, 640, 480, 512, 480, 640, 480, 480, 448, 608, 448, 480, 448, 608, 448, 640, 608,
        816, 608, 640, 608, 816, 608, 480, 448, 608, 448, 480, 448, 608, 448, 512, 480, 640, 480,
        512, 480, 640, 480, 480, 448, 608, 448, 480, 448, 608, 448, 640, 608, 816, 608, 640, 608,
        816, 608, 480, 448, 608, 448, 480, 448, 608, 448,
    ],
    /* QP 41 */
    [
        576, 544, 736, 544, 576, 544, 736, 544, 544, 512, 688, 512, 544, 512, 688, 512, 736, 688,
        928, 688, 736, 688, 928, 688, 544, 512, 688, 512, 544, 512, 688, 512, 576, 544, 736, 544,
        576, 544, 736, 544, 544, 512, 688, 512, 544, 512, 688, 512, 736, 688, 928, 688, 736, 688,
        928, 688, 544, 512, 688, 512, 544, 512, 688, 512,
    ],
    /* QP 42 */
    [
        320, 304, 400, 304, 320, 304, 400, 304, 304, 288, 384, 288, 304, 288, 384, 288, 400, 384,
        512, 384, 400, 384, 512, 384, 304, 288, 384, 288, 304, 288, 384, 288, 320, 304, 400, 304,
        320, 304, 400, 304, 304, 288, 384, 288, 304, 288, 384, 288, 400, 384, 512, 384, 400, 384,
        512, 384, 304, 288, 384, 288, 304, 288, 384, 288,
    ],
    /* QP 43 */
    [
        352, 336, 448, 336, 352, 336, 448, 336, 336, 304, 416, 304, 336, 304, 416, 304, 448, 416,
        560, 416, 448, 416, 560, 416, 336, 304, 416, 304, 336, 304, 416, 304, 352, 336, 448, 336,
        352, 336, 448, 336, 336, 304, 416, 304, 336, 304, 416, 304, 448, 416, 560, 416, 448, 416,
        560, 416, 336, 304, 416, 304, 336, 304, 416, 304,
    ],
    /* QP 44 */
    [
        416, 384, 528, 384, 416, 384, 528, 384, 384, 368, 496, 368, 384, 368, 496, 368, 528, 496,
        672, 496, 528, 496, 672, 496, 384, 368, 496, 368, 384, 368, 496, 368, 416, 384, 528, 384,
        416, 384, 528, 384, 384, 368, 496, 368, 384, 368, 496, 368, 528, 496, 672, 496, 528, 496,
        672, 496, 384, 368, 496, 368, 384, 368, 496, 368,
    ],
    /* QP 45 */
    [
        448, 416, 560, 416, 448, 416, 560, 416, 416, 400, 528, 400, 416, 400, 528, 400, 560, 528,
        720, 528, 560, 528, 720, 528, 416, 400, 528, 400, 416, 400, 528, 400, 448, 416, 560, 416,
        448, 416, 560, 416, 416, 400, 528, 400, 416, 400, 528, 400, 560, 528, 720, 528, 560, 528,
        720, 528, 416, 400, 528, 400, 416, 400, 528, 400,
    ],
    /* QP 46 */
    [
        512, 480, 640, 480, 512, 480, 640, 480, 480, 448, 608, 448, 480, 448, 608, 448, 640, 608,
        816, 608, 640, 608, 816, 608, 480, 448, 608, 448, 480, 448, 608, 448, 512, 480, 640, 480,
        512, 480, 640, 480, 480, 448, 608, 448, 480, 448, 608, 448, 640, 608, 816, 608, 640, 608,
        816, 608, 480, 448, 608, 448, 480, 448, 608, 448,
    ],
    /* QP 47 */
    [
        576, 544, 736, 544, 576, 544, 736, 544, 544, 512, 688, 512, 544, 512, 688, 512, 736, 688,
        928, 688, 736, 688, 928, 688, 544, 512, 688, 512, 544, 512, 688, 512, 576, 544, 736, 544,
        576, 544, 736, 544, 544, 512, 688, 512, 544, 512, 688, 512, 736, 688, 928, 688, 736, 688,
        928, 688, 544, 512, 688, 512, 544, 512, 688, 512,
    ],
    /* QP 48 */
    [
        320, 304, 400, 304, 320, 304, 400, 304, 304, 288, 384, 288, 304, 288, 384, 288, 400, 384,
        512, 384, 400, 384, 512, 384, 304, 288, 384, 288, 304, 288, 384, 288, 320, 304, 400, 304,
        320, 304, 400, 304, 304, 288, 384, 288, 304, 288, 384, 288, 400, 384, 512, 384, 400, 384,
        512, 384, 304, 288, 384, 288, 304, 288, 384, 288,
    ],
    /* QP 49 */
    [
        352, 336, 448, 336, 352, 336, 448, 336, 336, 304, 416, 304, 336, 304, 416, 304, 448, 416,
        560, 416, 448, 416, 560, 416, 336, 304, 416, 304, 336, 304, 416, 304, 352, 336, 448, 336,
        352, 336, 448, 336, 336, 304, 416, 304, 336, 304, 416, 304, 448, 416, 560, 416, 448, 416,
        560, 416, 336, 304, 416, 304, 336, 304, 416, 304,
    ],
    /* QP 50 */
    [
        416, 384, 528, 384, 416, 384, 528, 384, 384, 368, 496, 368, 384, 368, 496, 368, 528, 496,
        672, 496, 528, 496, 672, 496, 384, 368, 496, 368, 384, 368, 496, 368, 416, 384, 528, 384,
        416, 384, 528, 384, 384, 368, 496, 368, 384, 368, 496, 368, 528, 496, 672, 496, 528, 496,
        672, 496, 384, 368, 496, 368, 384, 368, 496, 368,
    ],
    /* QP 51 */
    [
        448, 416, 560, 416, 448, 416, 560, 416, 416, 400, 528, 400, 416, 400, 528, 400, 560, 528,
        720, 528, 560, 528, 720, 528, 416, 400, 528, 400, 416, 400, 528, 400, 448, 416, 560, 416,
        448, 416, 560, 416, 416, 400, 528, 400, 416, 400, 528, 400, 560, 528, 720, 528, 560, 528,
        720, 528, 416, 400, 528, 400, 416, 400, 528, 400,
    ],
];

// ============================================================================
// Core Context Structures & Type Definitions
// ============================================================================

pub use crate::decoder::parse_mb_syn_cavlc::SWelsNeighAvail;
use crate::common::macros::WelsMedian;
use crate::decoder::parse_mb_syn_cavlc::{IS_INTER, REF_NOT_AVAIL};

pub use crate::decoder::decoder_context::SPicture;
pub use crate::decoder::decoder_core::DqLayerState;
pub use crate::decoder::slice::EWelsSliceType;
use crate::safe::mb_grid::MbArray;

// ============================================================================
// Helper Utilities & Math Primitives
// ============================================================================

// Used by the B-slice motion-info branches in ParseInterBMotionInfoCabac.
pub use crate::decoder::decode_slice::WELS_MIN;
pub use crate::decoder::decode_slice::{
    g_kCacheNzcScanIdx, g_kuiCache30ScanIdx, g_kuiDequantCoeff, g_kuiScan4,
};
pub use crate::decoder::decode_slice::{g_ksInterBSubMbTypeInfo, g_ksInterPSubMbTypeInfo};
pub use crate::decoder::mv_pred::{
    FillSpatialDirect8x8Mv, FillTemporalDirect8x8Mv, PredMv, SubMbType, Update8x8RefIdx,
};
use crate::decoder::mv_pred::{MapColToList0, PredBDirectTemporal, PredMvBDirectSpatial};

#[inline(always)]
pub fn GetMbResProperty(pMBproperty: &mut i32, pResidualProperty: &mut i32, bCavlc: bool) {
    match *pResidualProperty {
        CHROMA_AC_U => {
            *pMBproperty = 1;
            *pResidualProperty = if bCavlc { CHROMA_AC } else { CHROMA_AC_U };
        }
        CHROMA_AC_V => {
            *pMBproperty = 2;
            *pResidualProperty = if bCavlc { CHROMA_AC } else { CHROMA_AC_V };
        }
        LUMA_DC_AC_INTRA => {
            *pMBproperty = 0;
            *pResidualProperty = LUMA_DC_AC;
        }
        CHROMA_DC_U => {
            *pMBproperty = 1;
            *pResidualProperty = if bCavlc { CHROMA_DC } else { CHROMA_DC_U };
        }
        CHROMA_DC_V => {
            *pMBproperty = 2;
            *pResidualProperty = if bCavlc { CHROMA_DC } else { CHROMA_DC_V };
        }
        I16_LUMA_AC => {
            *pMBproperty = 0;
        }
        I16_LUMA_DC => {
            *pMBproperty = 0;
        }
        LUMA_DC_AC_INTER => {
            *pMBproperty = 3;
            *pResidualProperty = LUMA_DC_AC;
        }
        CHROMA_DC_U_INTER => {
            *pMBproperty = 4;
            *pResidualProperty = if bCavlc { CHROMA_DC } else { CHROMA_DC_U };
        }
        CHROMA_DC_V_INTER => {
            *pMBproperty = 5;
            *pResidualProperty = if bCavlc { CHROMA_DC } else { CHROMA_DC_V };
        }
        CHROMA_AC_U_INTER => {
            *pMBproperty = 4;
            *pResidualProperty = if bCavlc { CHROMA_AC } else { CHROMA_AC_U };
        }
        CHROMA_AC_V_INTER => {
            *pMBproperty = 5;
            *pResidualProperty = if bCavlc { CHROMA_AC } else { CHROMA_AC_V };
        }
        LUMA_DC_AC_INTRA_8 => {
            *pMBproperty = 6;
            *pResidualProperty = LUMA_DC_AC_8;
        }
        LUMA_DC_AC_INTER_8 => {
            *pMBproperty = 7;
            *pResidualProperty = LUMA_DC_AC_8;
        }
        _ => {
            *pMBproperty = *pResidualProperty;
        }
    }
}

// ============================================================================
// Cache Update & Spatial Availability Helpers
// ============================================================================

#[cold]
#[inline(never)]
pub fn DecodeCabacIntraMbType(
    pCtx: &mut SliceCtx<'_>,
    _pNeighAvail: &SWelsNeighAvail,
    ctx_base: i32,
) -> u32 {
    let cabac_win = pCtx.rbsp;
    let pBinCtx = ctx_base as usize;
    let ctxs = &mut *pCtx.pCabacCtx;
    let engine = &mut *pCtx.sCabacDecEngine;
    let mut st = CabacState::load(engine);
    let pos = &mut engine.pos;

    match st.decode_bin(cabac_win, pos, &mut ctxs[pBinCtx]) {
        Ok(0) | Err(_) => {
            st.store(engine);
            return 0; // I4x4 (or error)
        }
        Ok(_) => {}
    }
    match st.decode_terminate(cabac_win, pos) {
        Ok(0) => {}
        Ok(_) => {
            st.store(engine);
            return 25; // PCM
        }
        Err(_) => {
            st.store(engine);
            return 0;
        }
    }

    let mut uiMbType: u32 = 1; // I16x16
    if let Ok(b) = st.decode_bin(cabac_win, pos, &mut ctxs[pBinCtx + 1]) {
        uiMbType += 12 * b;
    }
    let mut c2 = ctxs[pBinCtx + 2];
    if let Ok(b) = st.decode_bin(cabac_win, pos, &mut c2) {
        if b != 0 {
            if let Ok(b2) = st.decode_bin(cabac_win, pos, &mut c2) {
                uiMbType += 4 + 4 * b2;
            } else {
                uiMbType += 4 + 4;
            }
        }
    }
    ctxs[pBinCtx + 2] = c2;
    let mut c3 = ctxs[pBinCtx + 3];
    if let Ok(b) = st.decode_bin(cabac_win, pos, &mut c3) {
        uiMbType += 2 * b;
        if let Ok(b2) = st.decode_bin(cabac_win, pos, &mut c3) {
            uiMbType += b2;
        } else {
            uiMbType += b;
        }
    }
    ctxs[pBinCtx + 3] = c3;
    st.store(engine);
    uiMbType
}

#[cfg(feature = "bench-internals")]
pub fn UpdateP16x8RefIdxCabac(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefIndex: &mut [[i8; 30]; LIST_A],
    iPartIdx: i32,
    iRef: i8,
    iListIdx: i8,
) {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let iScan4Idx = g_kuiScan4[iPartIdx as usize] as usize;
    let iScan4Idx4 = 4 + iScan4Idx;
    let iCacheIdx = g_kuiCache30ScanIdx[iPartIdx as usize] as usize;
    let iCacheIdx6 = 6 + iCacheIdx;

    let pDecRef = pDec.pRefIndex[iListIdx as usize].get_mut(iMbXy);
    for offset in 0..4 {
        pDecRef[iScan4Idx + offset] = iRef;
        pDecRef[iScan4Idx4 + offset] = iRef;
        pRefIndex[iListIdx as usize][iCacheIdx + offset] = iRef;
        pRefIndex[iListIdx as usize][iCacheIdx6 + offset] = iRef;
    }
}

#[cfg(feature = "bench-internals")]
pub fn UpdateP8x16RefIdxCabac(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefIndex: &mut [[i8; 30]; LIST_A],
    mut iPartIdx: i32,
    iRef: i8,
    iListIdx: i8,
) {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    for _ in 0..2 {
        let iScan4Idx = g_kuiScan4[iPartIdx as usize] as usize;
        let iCacheIdx = g_kuiCache30ScanIdx[iPartIdx as usize] as usize;
        let iScan4Idx4 = 4 + iScan4Idx;
        let iCacheIdx6 = 6 + iCacheIdx;

        let pDecRef = pDec.pRefIndex[iListIdx as usize].get_mut(iMbXy);
        for offset in 0..2 {
            pDecRef[iScan4Idx + offset] = iRef;
            pDecRef[iScan4Idx4 + offset] = iRef;
            pRefIndex[iListIdx as usize][iCacheIdx + offset] = iRef;
            pRefIndex[iListIdx as usize][iCacheIdx6 + offset] = iRef;
        }
        iPartIdx += 8;
    }
}

pub fn UpdateP8x8RefIdxCabac(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    iPartIdx: i32,
    iRef: i8,
    iListIdx: i8,
) {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let iScan4Idx = g_kuiScan4[iPartIdx as usize] as usize;
    let pDecRef = pDec.pRefIndex[iListIdx as usize].get_mut(iMbXy);
    pDecRef[iScan4Idx] = iRef;
    pDecRef[iScan4Idx + 1] = iRef;
    pDecRef[iScan4Idx + 4] = iRef;
    pDecRef[iScan4Idx + 5] = iRef;
}

pub fn UpdateP8x8DirectCabac(pCurDqLayer: &mut DqLayerState, iPartIdx: i32) {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let iScan4Idx = g_kuiScan4[iPartIdx as usize] as usize;
    let pDirect = pCurDqLayer.grid.direct.get_mut(iMbXy);
    pDirect[iScan4Idx] = 1;
    pDirect[iScan4Idx + 1] = 1;
    pDirect[iScan4Idx + 4] = 1;
    pDirect[iScan4Idx + 5] = 1;
}

#[cfg(feature = "bench-internals")]
pub fn UpdateP16x16MvdCabac(pCurDqLayer: &mut DqLayerState, pMvd: &[i16; 2], iListIdx: i8) {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let [mvd_x, mvd_y] = *pMvd;
    let pMvdTarget = pCurDqLayer.grid.mvd[iListIdx as usize].get_mut(iMbXy);
    for i in 0..16 {
        pMvdTarget[i] = [mvd_x, mvd_y];
    }
}

#[cfg(feature = "bench-internals")]
pub fn UpdateP16x8MvdCabac(
    pCurDqLayer: &mut DqLayerState,
    pMvdCache: &mut [[[i16; 2]; 30]; LIST_A],
    mut iPartIdx: i32,
    pMvd: &[i16; 2],
    iListIdx: i8,
) {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let mvd_pair = *pMvd;
    for _ in 0..2 {
        let iScan4Idx = g_kuiScan4[iPartIdx as usize] as usize;
        let iScan4Idx4 = 4 + iScan4Idx;
        let iCacheIdx = g_kuiCache30ScanIdx[iPartIdx as usize] as usize;
        let iCacheIdx6 = 6 + iCacheIdx;

        let pMvdTarget = pCurDqLayer.grid.mvd[iListIdx as usize].get_mut(iMbXy);
        for off in 0..2 {
            pMvdTarget[iScan4Idx + off] = mvd_pair;
            pMvdTarget[iScan4Idx4 + off] = mvd_pair;
            pMvdCache[iListIdx as usize][iCacheIdx + off] = mvd_pair;
            pMvdCache[iListIdx as usize][iCacheIdx6 + off] = mvd_pair;
        }
        iPartIdx += 4;
    }
}

#[cfg(feature = "bench-internals")]
pub fn UpdateP8x16MvdCabac(
    pCurDqLayer: &mut DqLayerState,
    pMvdCache: &mut [[[i16; 2]; 30]; LIST_A],
    mut iPartIdx: i32,
    pMvd: &[i16; 2],
    iListIdx: i8,
) {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let mvd_pair = *pMvd;
    for _ in 0..2 {
        let iScan4Idx = g_kuiScan4[iPartIdx as usize] as usize;
        let iScan4Idx4 = 4 + iScan4Idx;
        let iCacheIdx = g_kuiCache30ScanIdx[iPartIdx as usize] as usize;
        let iCacheIdx6 = 6 + iCacheIdx;

        let pMvdTarget = pCurDqLayer.grid.mvd[iListIdx as usize].get_mut(iMbXy);
        for off in 0..2 {
            pMvdTarget[iScan4Idx + off] = mvd_pair;
            pMvdTarget[iScan4Idx4 + off] = mvd_pair;
            pMvdCache[iListIdx as usize][iCacheIdx + off] = mvd_pair;
            pMvdCache[iListIdx as usize][iCacheIdx6 + off] = mvd_pair;
        }
        iPartIdx += 8;
    }
}

pub fn UpdateP8x8RefCacheIdxCabac(
    pRefIndex: &mut [[i8; 30]; LIST_A],
    iPartIdx: i16,
    listIdx: i32,
    iRef: i8,
) {
    let uiCacheIdx = g_kuiCache30ScanIdx[iPartIdx as usize] as usize;
    pRefIndex[listIdx as usize][uiCacheIdx] = iRef;
    pRefIndex[listIdx as usize][uiCacheIdx + 1] = iRef;
    pRefIndex[listIdx as usize][uiCacheIdx + 6] = iRef;
    pRefIndex[listIdx as usize][uiCacheIdx + 7] = iRef;
}

// ============================================================================
// Macroblock Header & Syntax Parsing Functions
// ============================================================================

#[inline]
pub fn ParseEndOfSliceCabac(pCtx: &mut SliceCtx<'_>, uiBinVal: &mut u32) -> i32 {
    let engine = &mut *pCtx.sCabacDecEngine;
    let mut st = CabacState::load(engine);
    let res = st.decode_terminate(pCtx.rbsp, &mut engine.pos);
    st.store(engine);
    match res {
        Ok(b) => {
            *uiBinVal = b;
            ERR_NONE
        }
        Err(err) => {
            *uiBinVal = 0;
            err
        }
    }
}

#[inline(always)]
pub(crate) fn parse_skip_flag_cabac<const IS_B: bool>(
    pCtx: &mut SliceCtx<'_>,
    pNeighAvail: &SWelsNeighAvail,
    uiSkip: &mut u32,
) -> i32 {
    let base = if IS_B {
        NEW_CTX_OFFSET_SKIP + 13
    } else {
        NEW_CTX_OFFSET_SKIP
    };
    let iCtxInc = base
        + ((pNeighAvail.iLeftAvail != 0 && !IS_SKIP(pNeighAvail.iLeftType)) as i32)
        + ((pNeighAvail.iTopAvail != 0 && !IS_SKIP(pNeighAvail.iTopType)) as i32);
    let engine = &mut *pCtx.sCabacDecEngine;
    let mut st = CabacState::load(engine);
    let res = st.decode_bin_branchy(pCtx.rbsp, &mut engine.pos, &mut pCtx.pCabacCtx[iCtxInc as usize]);
    st.store(engine);
    match res {
        Ok(b) => {
            *uiSkip = b;
            ERR_NONE
        }
        Err(err) => {
            *uiSkip = 0;
            err
        }
    }
}

#[inline]
pub fn ParseMBTypeISliceCabac(
    pCtx: &mut SliceCtx<'_>,
    pNeighAvail: &SWelsNeighAvail,
    uiBinVal: &mut u32,
) -> i32 {
    *uiBinVal = 0;
    let cabac_win = pCtx.rbsp;
    let pBinCtx = NEW_CTX_OFFSET_MB_TYPE_I as usize;
    let iIdxA = (pNeighAvail.iLeftAvail != 0
        && (pNeighAvail.iLeftType != MB_TYPE_INTRA4x4 && pNeighAvail.iLeftType != MB_TYPE_INTRA8x8))
        as usize;
    let iIdxB = (pNeighAvail.iTopAvail != 0
        && (pNeighAvail.iTopType != MB_TYPE_INTRA4x4 && pNeighAvail.iTopType != MB_TYPE_INTRA8x8))
        as usize;
    let mb_ctx: &mut [SWelsCabacCtx; 8] = (&mut pCtx.pCabacCtx[pBinCtx..pBinCtx + 8])
        .try_into()
        .unwrap();
    let engine = &mut *pCtx.sCabacDecEngine;
    let mut st = CabacState::load(engine);
    let pos = &mut engine.pos;

    macro_rules! bin_br {
        ($i:expr) => {
            match st.decode_bin_branchy(cabac_win, pos, &mut mb_ctx[$i]) {
                Ok(b) => b,
                Err(err) => {
                    st.store(engine);
                    return err;
                }
            }
        };
    }
    macro_rules! bin_bl {
        ($i:expr) => {
            match st.decode_bin(cabac_win, pos, &mut mb_ctx[$i]) {
                Ok(b) => b,
                Err(err) => {
                    st.store(engine);
                    return err;
                }
            }
        };
    }

    let b0 = bin_br!(iIdxA + iIdxB);
    if b0 != 0 {
        let term = match st.decode_terminate(cabac_win, pos) {
            Ok(b) => b,
            Err(err) => {
                *uiBinVal = b0;
                st.store(engine);
                return err;
            }
        };
        if term == 1 {
            *uiBinVal = 25; // I_PCM
        } else {
            let mut val = 1 + bin_bl!(3) * 12;
            if bin_br!(4) != 0 {
                val += 4 + (bin_br!(5) << 2);
            }
            val += bin_bl!(6) << 1;
            val += bin_bl!(7);
            *uiBinVal = val;
        }
    }
    st.store(engine);
    ERR_NONE
}

#[cold]
#[inline(never)]
fn parse_p_intra_mb_type_cold(
    cabac_win: &[u8],
    pos: &mut usize,
    st: &mut CabacState,
    ctx4: &mut [SWelsCabacCtx; 4],
) -> Result<u32, i32> {
    let mut s = *st;
    macro_rules! bin_br {
        ($c:expr) => {
            match s.decode_bin_branchy(cabac_win, pos, $c) {
                Ok(b) => b,
                Err(err) => {
                    *st = s;
                    return Err(err);
                }
            }
        };
    }
    macro_rules! bin_bl {
        ($c:expr) => {
            match s.decode_bin(cabac_win, pos, $c) {
                Ok(b) => b,
                Err(err) => {
                    *st = s;
                    return Err(err);
                }
            }
        };
    }
    if bin_br!(&mut ctx4[0]) == 0 {
        *st = s;
        return Ok(5); // Intra 4x4
    }
    let term = match s.decode_terminate(cabac_win, pos) {
        Ok(b) => b,
        Err(err) => {
            *st = s;
            return Err(err);
        }
    };
    if term != 0 {
        *st = s;
        return Ok(30); // MB_TYPE_INTRA_PCM
    }
    let mut val = 6 + bin_bl!(&mut ctx4[1]) * 12;
    if bin_br!(&mut ctx4[2]) != 0 {
        val += 4 + (bin_bl!(&mut ctx4[2]) << 2);
    }
    let b9a = bin_bl!(&mut ctx4[3]);
    let b9b = bin_bl!(&mut ctx4[3]);
    *st = s;
    Ok(val + (b9a << 1) + b9b)
}

#[inline]
pub fn ParseMBTypePSliceCabac(
    pCtx: &mut SliceCtx<'_>,
    _pNeighAvail: &SWelsNeighAvail,
    uiMbType: &mut u32,
) -> i32 {
    *uiMbType = 0;
    let cabac_win = pCtx.rbsp;
    let base = NEW_CTX_OFFSET_SKIP as usize + 3;
    let mb_ctx: &mut [SWelsCabacCtx; 7] = (&mut pCtx.pCabacCtx[base..base + 7])
        .try_into()
        .unwrap();
    let engine = &mut *pCtx.sCabacDecEngine;
    let mut st = CabacState::load(engine);
    let pos = &mut engine.pos;

    macro_rules! bin_br {
        ($c:expr) => {
            match st.decode_bin_branchy(cabac_win, pos, $c) {
                Ok(b) => b,
                Err(err) => {
                    st.store(engine);
                    return err;
                }
            }
        };
    }

    if bin_br!(&mut mb_ctx[0]) != 0 {
        let ctx4: &mut [SWelsCabacCtx; 4] = (&mut mb_ctx[3..7]).try_into().unwrap();
        let mut tmp = st;
        let res = parse_p_intra_mb_type_cold(cabac_win, pos, &mut tmp, ctx4);
        tmp.store(engine);
        return match res {
            Ok(v) => {
                *uiMbType = v;
                ERR_NONE
            }
            Err(err) => err,
        };
    } else if bin_br!(&mut mb_ctx[1]) != 0 {
        let b = match st.decode_bin(cabac_win, pos, &mut mb_ctx[3]) {
            Ok(b) => b,
            Err(err) => {
                st.store(engine);
                return err;
            }
        };
        *uiMbType = 2 - b;
    } else {
        let b = match st.decode_bin(cabac_win, pos, &mut mb_ctx[2]) {
            Ok(b) => b,
            Err(err) => {
                st.store(engine);
                return err;
            }
        };
        *uiMbType = b * 3;
    }
    st.store(engine);
    ERR_NONE
}

#[inline]
pub fn ParseMBTypeBSliceCabac(
    pCtx: &mut SliceCtx<'_>,
    pNeighAvail: &SWelsNeighAvail,
    uiMbType: &mut u32,
) -> i32 {
    *uiMbType = 0;
    let cabac_win = pCtx.rbsp;
    let iIdxA = (pNeighAvail.iLeftAvail != 0 && !IS_DIRECT(pNeighAvail.iLeftType)) as usize;
    let iIdxB = (pNeighAvail.iTopAvail != 0 && !IS_DIRECT(pNeighAvail.iTopType)) as usize;
    let mb_ctx: &mut [SWelsCabacCtx; 6] = (&mut pCtx.pCabacCtx[27..33]).try_into().unwrap();
    let engine = &mut *pCtx.sCabacDecEngine;
    let mut st = CabacState::load(engine);
    let pos = &mut engine.pos;

    macro_rules! bin_br {
        ($c:expr) => {
            match st.decode_bin_branchy(cabac_win, pos, $c) {
                Ok(b) => b,
                Err(err) => {
                    st.store(engine);
                    return err;
                }
            }
        };
    }

    if bin_br!(&mut mb_ctx[iIdxA + iIdxB]) == 0 {
        *uiMbType = 0; // Bi_Direct
        st.store(engine);
        return ERR_NONE;
    }
    if bin_br!(&mut mb_ctx[3]) == 0 {
        let b = match st.decode_bin(cabac_win, pos, &mut mb_ctx[5]) {
            Ok(b) => b,
            Err(err) => {
                st.store(engine);
                return err;
            }
        };
        *uiMbType = 1 + b; // 16x16 L0L1
        st.store(engine);
        return ERR_NONE;
    }
    let b4 = match st.decode_bin(cabac_win, pos, &mut mb_ctx[4]) {
        Ok(b) => b,
        Err(err) => {
            st.store(engine);
            return err;
        }
    };
    let mut c5 = mb_ctx[5];
    macro_rules! bin_c5 {
        () => {
            match st.decode_bin(cabac_win, pos, &mut c5) {
                Ok(b) => b,
                Err(err) => {
                    mb_ctx[5] = c5;
                    st.store(engine);
                    return err;
                }
            }
        };
    }
    let val = (b4 << 3) | (bin_c5!() << 2) | (bin_c5!() << 1) | bin_c5!();
    if val < 8 {
        mb_ctx[5] = c5;
        st.store(engine);
        *uiMbType = val + 3;
        return ERR_NONE;
    } else if val == 13 {
        mb_ctx[5] = c5;
        st.store(engine);
        *uiMbType = DecodeCabacIntraMbType(pCtx, pNeighAvail, 32) + 23;
        return ERR_NONE;
    } else if val == 14 {
        mb_ctx[5] = c5;
        st.store(engine);
        *uiMbType = 11; // Bi8x16
        return ERR_NONE;
    } else if val == 15 {
        mb_ctx[5] = c5;
        st.store(engine);
        *uiMbType = 22; // 8x8
        return ERR_NONE;
    }
    let b5d = bin_c5!();
    mb_ctx[5] = c5;
    st.store(engine);
    *uiMbType = ((val << 1) | b5d) - 4;
    ERR_NONE
}

#[inline(always)]
pub(crate) fn parse_transform_size_8x8_flag_with_st(
    st: &mut CabacState,
    cabac_win: &[u8],
    pos: &mut usize,
    ctxs: &mut [SWelsCabacCtx; WELS_CONTEXT_COUNT],
    pCurDqLayer: &DqLayerState,
    pNeighAvail: &SWelsNeighAvail,
) -> Result<bool, i32> {
    let pBinCtx = NEW_CTX_OFFSET_TS_8x8_FLAG as usize;
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let iMbWidth = pCurDqLayer.iMbWidth as usize;

    let ts = &pCurDqLayer.grid.transform_size8x8_flag.as_slice()[..iMbXy];
    let iIdxA = if pNeighAvail.iLeftAvail != 0 {
        iMbXy.checked_sub(1).map_or(0, |l| ts[l] as usize)
    } else {
        0
    };
    let iIdxB = if pNeighAvail.iTopAvail != 0 {
        iMbXy.checked_sub(iMbWidth).map_or(0, |t| ts[t] as usize)
    } else {
        0
    };
    let ts_ctx: &mut [SWelsCabacCtx; 3] = (&mut ctxs[pBinCtx..pBinCtx + 3]).try_into().unwrap();
    st.decode_bin_branchy(cabac_win, pos, &mut ts_ctx[iIdxA + iIdxB])
        .map(|b| b != 0)
}

#[inline]
pub fn ParseTransformSize8x8FlagCabac(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pNeighAvail: &SWelsNeighAvail,
    bTransformSize8x8Flag: &mut bool,
) -> i32 {
    let engine = &mut *pCtx.sCabacDecEngine;
    let mut st = CabacState::load(engine);
    let res = parse_transform_size_8x8_flag_with_st(
        &mut st,
        pCtx.rbsp,
        &mut engine.pos,
        &mut *pCtx.pCabacCtx,
        pCurDqLayer,
        pNeighAvail,
    );
    st.store(engine);
    match res {
        Ok(flag) => {
            *bTransformSize8x8Flag = flag;
            ERR_NONE
        }
        Err(err) => err,
    }
}

#[inline(never)]
pub fn ParseSubMBTypeCabac(
    pCtx: &mut SliceCtx<'_>,
    _pNeighAvail: &SWelsNeighAvail,
    uiSubMbType: &mut u32,
) -> i32 {
    let cabac_win = pCtx.rbsp;
    let base = NEW_CTX_OFFSET_SUBMB_TYPE as usize;
    let sub_ctx: &mut [SWelsCabacCtx; 3] = (&mut pCtx.pCabacCtx[base..base + 3])
        .try_into()
        .unwrap();
    let engine = &mut *pCtx.sCabacDecEngine;
    let mut st = CabacState::load(engine);
    let pos = &mut engine.pos;

    macro_rules! bin_br {
        ($i:expr) => {
            match st.decode_bin_branchy(cabac_win, pos, &mut sub_ctx[$i]) {
                Ok(b) => b,
                Err(err) => {
                    st.store(engine);
                    return err;
                }
            }
        };
    }

    if bin_br!(0) != 0 {
        *uiSubMbType = 0;
    } else if bin_br!(1) != 0 {
        let b2 = match st.decode_bin(cabac_win, pos, &mut sub_ctx[2]) {
            Ok(b) => b,
            Err(err) => {
                st.store(engine);
                return err;
            }
        };
        *uiSubMbType = 3 - b2;
    } else {
        *uiSubMbType = 1;
    }
    st.store(engine);
    ERR_NONE
}

#[inline(never)]
pub fn ParseBSubMBTypeCabac(
    pCtx: &mut SliceCtx<'_>,
    _pNeighAvail: &SWelsNeighAvail,
    uiSubMbType: &mut u32,
) -> i32 {
    let cabac_win = pCtx.rbsp;
    let base = NEW_CTX_OFFSET_B_SUBMB_TYPE as usize;
    let sub_ctx: &mut [SWelsCabacCtx; 4] = (&mut pCtx.pCabacCtx[base..base + 4])
        .try_into()
        .unwrap();
    let engine = &mut *pCtx.sCabacDecEngine;
    let mut st = CabacState::load(engine);
    let pos = &mut engine.pos;

    macro_rules! bin_br {
        ($i:expr) => {
            match st.decode_bin_branchy(cabac_win, pos, &mut sub_ctx[$i]) {
                Ok(b) => b,
                Err(err) => {
                    st.store(engine);
                    return err;
                }
            }
        };
    }

    if bin_br!(0) == 0 {
        *uiSubMbType = 0; // B_Direct_8x8
        st.store(engine);
        return ERR_NONE;
    }
    if bin_br!(1) == 0 {
        let b = match st.decode_bin(cabac_win, pos, &mut sub_ctx[3]) {
            Ok(b) => b,
            Err(err) => {
                st.store(engine);
                return err;
            }
        };
        *uiSubMbType = 1 + b; // B_L0_8x8, B_L1_8x8
        st.store(engine);
        return ERR_NONE;
    }
    let mut val = 3u32;
    let b2 = bin_br!(2);
    let mut c3 = sub_ctx[3];
    macro_rules! bin_c3 {
        ($fn:ident) => {
            match st.$fn(cabac_win, pos, &mut c3) {
                Ok(b) => b,
                Err(err) => {
                    sub_ctx[3] = c3;
                    st.store(engine);
                    return err;
                }
            }
        };
    }
    if b2 != 0 {
        if bin_c3!(decode_bin_branchy) != 0 {
            let b = bin_c3!(decode_bin);
            sub_ctx[3] = c3;
            st.store(engine);
            *uiSubMbType = 11 + b; // B_L1_4x4, B_Bi_4x4
            return ERR_NONE;
        }
        val = 7;
    }
    let hi = bin_c3!(decode_bin);
    let lo = bin_c3!(decode_bin);
    sub_ctx[3] = c3;
    st.store(engine);
    *uiSubMbType = val + (hi << 1) + lo;
    ERR_NONE
}

#[inline(always)]
pub(crate) fn parse_intra_luma_mode_step(
    st: &mut CabacState,
    cabac_win: &[u8],
    pos: &mut usize,
    c0: &mut SWelsCabacCtx,
    c1: &mut SWelsCabacCtx,
) -> Result<i32, i32> {
    if st.decode_bin_branchy(cabac_win, pos, c0)? == 1 {
        return Ok(-1);
    }
    let b0 = st.decode_bin(cabac_win, pos, c1)?;
    let b1 = st.decode_bin(cabac_win, pos, c1)?;
    let b2 = st.decode_bin(cabac_win, pos, c1)?;
    Ok((b0 | (b1 << 1) | (b2 << 2)) as i32)
}

#[inline(always)]
pub fn ParseIntraPredModeLumaCabac(pCtx: &mut SliceCtx<'_>, iBinVal: &mut i32) -> i32 {
    let ctxs = &mut *pCtx.pCabacCtx;
    let base = NEW_CTX_OFFSET_IPR as usize;
    let mut c0 = ctxs[base];
    let mut c1 = ctxs[base + 1];
    let engine = &mut *pCtx.sCabacDecEngine;
    let mut st = CabacState::load(engine);
    *iBinVal = 0;
    let res = parse_intra_luma_mode_step(&mut st, pCtx.rbsp, &mut engine.pos, &mut c0, &mut c1);
    ctxs[base] = c0;
    ctxs[base + 1] = c1;
    st.store(engine);
    match res {
        Ok(v) => {
            *iBinVal = v;
            ERR_NONE
        }
        Err(err) => err,
    }
}

#[inline(always)]
pub(crate) fn parse_intra_chroma_mode_with_st(
    st: &mut CabacState,
    cabac_win: &[u8],
    pos: &mut usize,
    ctxs: &mut [SWelsCabacCtx; WELS_CONTEXT_COUNT],
    pCurDqLayer: &DqLayerState,
    pDec: &SPicture,
    uiNeighAvail: u8,
) -> Result<i32, i32> {
    let pMbType = &pDec.pMbType;
    let iLeftAvail = uiNeighAvail & 0x04;
    let iTopAvail = uiNeighAvail & 0x01;
    let iMbXy = pCurDqLayer.iMbXyIndex;

    let iIdxB = if iTopAvail != 0 {
        let top_idx = (iMbXy - pCurDqLayer.iMbWidth) as usize;
        let mode = *pCurDqLayer.grid.chroma_pred_mode.get(top_idx);
        (mode > 0 && mode <= 3 && *pMbType.get(top_idx) != MB_TYPE_INTRA_PCM) as usize
    } else {
        0
    };
    let iIdxA = if iLeftAvail != 0 {
        let left_idx = (iMbXy - 1) as usize;
        let mode = *pCurDqLayer.grid.chroma_pred_mode.get(left_idx);
        (mode > 0 && mode <= 3 && *pMbType.get(left_idx) != MB_TYPE_INTRA_PCM) as usize
    } else {
        0
    };
    let base = NEW_CTX_OFFSET_CIPR as usize;
    let cipr_ctx: &mut [SWelsCabacCtx; 4] = (&mut ctxs[base..base + 4]).try_into().unwrap();
    if st.decode_bin_branchy(cabac_win, pos, &mut cipr_ctx[iIdxA + iIdxB])? == 0 {
        return Ok(0);
    }
    let mut c3 = cipr_ctx[3];
    let res = match st.decode_bin_branchy(cabac_win, pos, &mut c3) {
        Ok(0) => Ok(1),
        Ok(_) => st.decode_bin(cabac_win, pos, &mut c3).map(|b2| (2 + b2) as i32),
        Err(err) => Err(err),
    };
    cipr_ctx[3] = c3;
    res
}

#[inline]
pub fn ParseIntraPredModeChromaCabac(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pDec: &SPicture,
    uiNeighAvail: u8,
    iBinVal: &mut i32,
) -> i32 {
    *iBinVal = 0;
    let engine = &mut *pCtx.sCabacDecEngine;
    let mut st = CabacState::load(engine);
    let res = parse_intra_chroma_mode_with_st(
        &mut st,
        pCtx.rbsp,
        &mut engine.pos,
        &mut *pCtx.pCabacCtx,
        pCurDqLayer,
        pDec,
        uiNeighAvail,
    );
    st.store(engine);
    match res {
        Ok(v) => {
            *iBinVal = v;
            ERR_NONE
        }
        Err(err) => err,
    }
}

// ============================================================================
// Inter Motion Vector & Reference Index Parsing
// ============================================================================

#[cfg(feature = "bench-internals")]
#[inline(always)]
pub fn ParseRefIdxCabac(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pDec: &SPicture,
    pNeighAvail: &SWelsNeighAvail,
    _nzc: &mut [u8; 48],
    ref_idx: &mut [[i8; 30]; LIST_A],
    direct: Option<&[i8; 30]>,
    iListIdx: i32,
    iZOrderIdx: i32,
    iActiveRefNum: i32,
    _b8mode: i32,
    iRefIdxVal: &mut i8,
) -> i32 {
    if iActiveRefNum == 1 {
        *iRefIdxVal = 0;
        return ERR_NONE;
    }
    parse_ref_idx_cabac_slow(
        pCtx,
        pCurDqLayer,
        pDec,
        pNeighAvail,
        ref_idx,
        direct,
        iListIdx,
        iZOrderIdx,
        iRefIdxVal,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn parse_ref_idx_cabac_slow(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pDec: &SPicture,
    pNeighAvail: &SWelsNeighAvail,
    ref_idx: &[[i8; 30]; LIST_A],
    direct: Option<&[i8; 30]>,
    iListIdx: i32,
    iZOrderIdx: i32,
    iRefIdxVal: &mut i8,
) -> i32 {
    let cabac_win = pCtx.rbsp;

    let iIdxA: i32;
    let iIdxB: i32;
    let mut iCtxInc: i32 = 0;
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let is_b = pCtx.eSliceType == EWelsSliceType::B_SLICE;

    let scan_cache = g_kuiCache30ScanIdx[iZOrderIdx as usize] as usize;

    if iZOrderIdx == 0 {
        iIdxB = (pNeighAvail.iTopAvail != 0
            && pNeighAvail.iTopType != MB_TYPE_INTRA_PCM
            && ref_idx[iListIdx as usize][scan_cache - 6] > 0) as i32;
        iIdxA = (pNeighAvail.iLeftAvail != 0
            && pNeighAvail.iLeftType != MB_TYPE_INTRA_PCM
            && ref_idx[iListIdx as usize][scan_cache - 1] > 0) as i32;
        if is_b {
            if iIdxB > 0 && direct.is_some_and(|d| d[scan_cache - 6] == 0) {
                iCtxInc += 2;
            }
            if iIdxA > 0 && direct.is_some_and(|d| d[scan_cache - 1] == 0) {
                iCtxInc += 1;
            }
        }
    } else if iZOrderIdx == 4 {
        let pRefIdxInMB = pDec.pRefIndex[iListIdx as usize].get(iMbXy);
        iIdxB = (pNeighAvail.iTopAvail != 0
            && pNeighAvail.iTopType != MB_TYPE_INTRA_PCM
            && ref_idx[iListIdx as usize][scan_cache - 6] > 0) as i32;
        iIdxA = (pRefIdxInMB[g_kuiScan4[iZOrderIdx as usize] as usize - 1] > 0) as i32;
        if is_b {
            if iIdxB > 0 && direct.is_some_and(|d| d[scan_cache - 6] == 0) {
                iCtxInc += 2;
            }
            if iIdxA > 0
                && pCurDqLayer.grid.direct.get(iMbXy)[g_kuiScan4[iZOrderIdx as usize] as usize - 1]
                    == 0
            {
                iCtxInc += 1;
            }
        }
    } else if iZOrderIdx == 8 {
        let pRefIdxInMB = pDec.pRefIndex[iListIdx as usize].get(iMbXy);
        iIdxB = (pRefIdxInMB[g_kuiScan4[iZOrderIdx as usize] as usize - 4] > 0) as i32;
        iIdxA = (pNeighAvail.iLeftAvail != 0
            && pNeighAvail.iLeftType != MB_TYPE_INTRA_PCM
            && ref_idx[iListIdx as usize][scan_cache - 1] > 0) as i32;
        if is_b {
            if iIdxB > 0
                && pCurDqLayer.grid.direct.get(iMbXy)[g_kuiScan4[iZOrderIdx as usize] as usize - 4]
                    == 0
            {
                iCtxInc += 2;
            }
            if iIdxA > 0 && direct.is_some_and(|d| d[scan_cache - 1] == 0) {
                iCtxInc += 1;
            }
        }
    } else {
        let pRefIdxInMB = pDec.pRefIndex[iListIdx as usize].get(iMbXy);
        iIdxB = (pRefIdxInMB[g_kuiScan4[iZOrderIdx as usize] as usize - 4] > 0) as i32;
        iIdxA = (pRefIdxInMB[g_kuiScan4[iZOrderIdx as usize] as usize - 1] > 0) as i32;
        if is_b {
            let pDirect = pCurDqLayer.grid.direct.get(iMbXy);
            if iIdxB > 0 && pDirect[g_kuiScan4[iZOrderIdx as usize] as usize - 4] == 0 {
                iCtxInc += 2;
            }
            if iIdxA > 0 && pDirect[g_kuiScan4[iZOrderIdx as usize] as usize - 1] == 0 {
                iCtxInc += 1;
            }
        }
    }

    if !is_b {
        iCtxInc = iIdxA + (iIdxB << 1);
    }

    let ctxs = &mut *pCtx.pCabacCtx;
    let engine = &mut *pCtx.sCabacDecEngine;
    let mut st = CabacState::load(engine);
    let pos = &mut engine.pos;
    let first = match st.decode_bin_branchy(cabac_win, pos, &mut ctxs[(NEW_CTX_OFFSET_REF_NO + iCtxInc) as usize]) {
        Ok(b) => b,
        Err(err) => {
            st.store(engine);
            return err;
        }
    };
    let val = if first != 0 {
        let base = (NEW_CTX_OFFSET_REF_NO + 4) as usize;
        let tail: &mut [SWelsCabacCtx; 2] = (&mut ctxs[base..base + 2]).try_into().unwrap();
        let mut tmp = st;
        let res = parse_ref_idx_gt0_with_st(&mut tmp, cabac_win, pos, tail);
        st = tmp;
        match res {
            Ok(v) => v,
            Err(err) => {
                st.store(engine);
                return err;
            }
        }
    } else {
        0
    };
    st.store(engine);
    *iRefIdxVal = val as i8;
    ERR_NONE
}

#[cfg(feature = "bench-internals")]
#[inline(always)]
pub fn ParseMvdInfoCabac(
    pCtx: &mut SliceCtx<'_>,
    _pNeighAvail: &SWelsNeighAvail,
    pRefIndex: &[[i8; 30]; LIST_A],
    pMvdCache: &[[[i16; 2]; 30]; LIST_A],
    index: i32,
    iListIdx: i8,
    iMvComp: i8,
    iMvdVal: &mut i16,
) -> i32 {
    let cabac_win = pCtx.rbsp;
    let mut iIdxA: i32 = 0;
    let pBinCtx = (NEW_CTX_OFFSET_MVD + (iMvComp as i32) * CTX_NUM_MVD) as usize;
    *iMvdVal = 0;

    let cache_idx = g_kuiCache30ScanIdx[index as usize] as usize;
    if pRefIndex[iListIdx as usize][cache_idx - 6] >= 0 {
        iIdxA = (pMvdCache[iListIdx as usize][cache_idx - 6][iMvComp as usize] as i32).abs();
    }
    if pRefIndex[iListIdx as usize][cache_idx - 1] >= 0 {
        iIdxA += (pMvdCache[iListIdx as usize][cache_idx - 1][iMvComp as usize] as i32).abs();
    }

    let mut iCtxInc = 0;
    if iIdxA >= 3 {
        iCtxInc = 1 + (iIdxA > 32) as i32;
    }

    let ctxs = &mut *pCtx.pCabacCtx;
    let engine = &mut *pCtx.sCabacDecEngine;
    let mut st = CabacState::load(engine);
    let pos = &mut engine.pos;
    let first = match st.decode_bin(cabac_win, pos, &mut ctxs[pBinCtx + iCtxInc as usize]) {
        Ok(b) => b,
        Err(err) => {
            st.store(engine);
            return err;
        }
    };
    if first != 0 {
        let mv_ctxs: &mut [SWelsCabacCtx; 4] =
            (&mut ctxs[pBinCtx + 3..pBinCtx + 7]).try_into().unwrap();
        let code = match st.decode_ueg_mv(cabac_win, pos, mv_ctxs) {
            Ok(v) => v,
            Err(err) => {
                st.store(engine);
                return err;
            }
        };
        let mag = code.wrapping_add(1) as i16;
        let sign = st.decode_bypass_prefilled();
        *iMvdVal = if sign != 0 { mag.wrapping_neg() } else { mag };
    }
    st.store(engine);
    ERR_NONE
}

/// Decodes a paired `(x, y)` MVD for one partition in a single out-of-line call,
/// hoisting the neighbor `ref_idx`/`mvd` loads once across both components, keeping
/// `CabacState` in registers across `x` and `y`, inlining `|mvd| == 0` and `|mvd| == 1`,
/// and avoiding duplicating `ParseMvdInfoCabac` across all 16 call sites in
/// `ParseInter{P,B}MotionInfoCabac`.
#[inline(always)]
fn parse_mvd_pair_from_incs_with_st(
    st: &mut CabacState,
    cabac_win: &[u8],
    pos: &mut usize,
    ctxs: &mut [SWelsCabacCtx; WELS_CONTEXT_COUNT],
    inc_x: usize,
    inc_y: usize,
) -> Result<[i16; 2], i32> {
    let base = NEW_CTX_OFFSET_MVD as usize;
    let mvd_ctx: &mut [SWelsCabacCtx; 14] = (&mut ctxs[base..base + 14]).try_into().unwrap();
    let (ctx_x, ctx_y) = mvd_ctx.split_at_mut(7);

    macro_rules! decode_comp {
        ($comp_ctx:expr, $inc:expr) => {{
            if st.decode_bin_branchy(cabac_win, pos, &mut $comp_ctx[$inc.min(2)])? == 0 {
                0i16
            } else {
                let tail: &mut [SWelsCabacCtx; 4] = (&mut $comp_ctx[3..7]).try_into().unwrap();
                let code = st.decode_ueg_mv(cabac_win, pos, tail)?;
                let mag = code.wrapping_add(1) as i16;
                st.decode_bypass_prefilled_signed(mag as i32) as i16
            }
        }};
    }

    let mx = decode_comp!(ctx_x, inc_x);
    let my = decode_comp!(ctx_y, inc_y);
    Ok([mx, my])
}

#[inline(never)]
fn parse_mvd_pair_cabac(
    pCtx: &mut SliceCtx<'_>,
    pRefIndex: &[[i8; 30]; LIST_A],
    pMvdCache: &[[[i16; 2]; 30]; LIST_A],
    index: i32,
    iListIdx: usize,
    pMvd: &mut [i16; 2],
) -> i32 {
    *pMvd = [0, 0];
    let cache_idx = g_kuiCache30ScanIdx[(index as usize) & 15] as usize;
    let top = cache_idx.wrapping_sub(6);
    assert!(top < 24);
    let list = iListIdx & 1;
    let ref_row = &pRefIndex[list];
    let mvd_row = &pMvdCache[list];
    let (mut sum_x, mut sum_y) = (0i32, 0i32);
    if ref_row[top] >= 0 {
        let m = mvd_row[top];
        sum_x = (m[0] as i32).abs();
        sum_y = (m[1] as i32).abs();
    }
    if ref_row[top + 5] >= 0 {
        let m = mvd_row[top + 5];
        sum_x += (m[0] as i32).abs();
        sum_y += (m[1] as i32).abs();
    }

    let engine = &mut *pCtx.sCabacDecEngine;
    let mut st = CabacState::load(engine);
    let inc_x = ((sum_x >= 3) as usize) + ((sum_x > 32) as usize);
    let inc_y = ((sum_y >= 3) as usize) + ((sum_y > 32) as usize);
    let res = parse_mvd_pair_from_incs_with_st(
        &mut st,
        pCtx.rbsp,
        &mut engine.pos,
        &mut *pCtx.pCabacCtx,
        inc_x,
        inc_y,
    );
    st.store(engine);
    match res {
        Ok(pair) => {
            *pMvd = pair;
            ERR_NONE
        }
        Err(err) => err,
    }
}

/// Precomputes a bitmask of reference-list indices `i < ref_count` that are present and
/// complete (or pending under multi-threading) with `!bRPLRError`, letting 16x16 CABAC
/// inter fast paths avoid per-MB `PicRefs` passing and `SPicture` resolution.
#[inline(never)]
pub(crate) fn compute_ref_ok_mask(
    pCtx: &SliceCtx<'_>,
    pDec: &SPicture,
    pRefs: PicRefs<'_>,
    list: usize,
    ref_count: i32,
    is_b: bool,
) -> u32 {
    if pCtx.bRPLRError || ref_count <= 0 {
        return 0;
    }
    let refs = &pCtx.sRefPic.pRefList[list];
    let n = (ref_count as usize).min(refs.len());
    let is_pending = pCtx.iThreadCount > 1;
    let mut mask = 0u32;
    for (i, &slot) in refs[..n].iter().enumerate() {
        if slot.is_some() {
            let resolved = pRefs.resolve(slot, Some(pDec));
            let ok = if is_b {
                resolved.is_some_and(|p| p.bIsComplete || is_pending)
            } else {
                resolved.is_none_or(|p| p.bIsComplete || is_pending)
            };
            if ok {
                mask |= 1u32 << i;
            }
        }
    }
    mask
}

#[cold]
#[inline(never)]
fn validate_ref_idx_cold<const IS_B: bool>(
    pCtx: &mut SliceCtx<'_>,
    list: usize,
    ref_count: i32,
    iref: &mut i8,
) -> i32 {
    let r = *iref;
    if r < 0 || (r as i32) >= ref_count || pCtx.sRefPic.pRefList[list][r as usize].is_none() {
        return handle_invalid_ref_idx::<IS_B>(pCtx, list, iref);
    }
    *pCtx.bMbRefConcealed = true;
    ERR_NONE
}

#[cold]
#[inline(never)]
fn handle_invalid_ref_idx<const CHECK_NULL_AFTER_EC: bool>(
    pCtx: &mut SliceCtx<'_>,
    list: usize,
    iref: &mut i8,
) -> i32 {
    *pCtx.bMbRefConcealed = true;
    if pCtx.bEcActive {
        *iref = 0;
        *pCtx.iErrorCode |= dsBitstreamError;
        if CHECK_NULL_AFTER_EC && pCtx.sRefPic.pRefList[list][0].is_none() {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_REF_INDEX);
        }
        ERR_NONE
    } else {
        GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_REF_INDEX)
    }
}

#[inline(always)]
fn pred_mv_16x16(
    ref_a: i8,
    mv_a: [i16; 2],
    ref_b: i8,
    mv_b: [i16; 2],
    ref_d: i8,
    mv_d: [i16; 2],
    iref: i8,
) -> [i16; 2] {
    if ref_b == REF_NOT_AVAIL && ref_d == REF_NOT_AVAIL && ref_a >= REF_NOT_IN_LIST {
        return mv_a;
    }
    let matches = (iref == ref_a) as u32 + (iref == ref_b) as u32 + (iref == ref_d) as u32;
    if matches == 1 {
        if iref == ref_a {
            mv_a
        } else if iref == ref_b {
            mv_b
        } else {
            mv_d
        }
    } else {
        [
            WelsMedian(mv_a[0], mv_b[0], mv_d[0]),
            WelsMedian(mv_a[1], mv_b[1], mv_d[1]),
        ]
    }
}

#[derive(Copy, Clone, Default)]
struct Neigh16x16 {
    mv_a: [i16; 2],
    mv_b: [i16; 2],
    mv_d: [i16; 2],
    ref_a: i8,
    ref_b: i8,
    ref_d: i8,
    mvd_inc: u8,
}

#[inline(always)]
fn load_neigh_16x16(
    na: &SWelsNeighAvail,
    ref_p: &[[i8; 16]],
    mv_p: &[[[i16; 2]; 16]],
    mvd_p: &[[[i16; 2]; 16]],
    mb_xy: usize,
    mb_w: usize,
) -> Neigh16x16 {
    let mut sum_x = 0i32;
    let mut sum_y = 0i32;
    let (ref_a, mv_a) = if na.iLeftAvail == 0 {
        (REF_NOT_AVAIL, [0, 0])
    } else if !IS_INTER(na.iLeftType) {
        (REF_NOT_IN_LIST, [0, 0])
    } else if let Some(lx) = mb_xy.checked_sub(1) {
        let r = ref_p[lx][3];
        if r >= 0 {
            let m = mvd_p[lx][3];
            sum_x += (m[0] as i32).abs();
            sum_y += (m[1] as i32).abs();
        }
        (r, mv_p[lx][3])
    } else {
        (REF_NOT_AVAIL, [0, 0])
    };
    let (ref_b, mv_b) = if na.iTopAvail == 0 {
        (REF_NOT_AVAIL, [0, 0])
    } else if !IS_INTER(na.iTopType) {
        (REF_NOT_IN_LIST, [0, 0])
    } else if let Some(tx) = mb_w.checked_sub(1).and_then(|w1| mb_xy.checked_sub(w1 + 1)) {
        let r = ref_p[tx][12];
        if r >= 0 {
            let m = mvd_p[tx][12];
            sum_x += (m[0] as i32).abs();
            sum_y += (m[1] as i32).abs();
        }
        (r, mv_p[tx][12])
    } else {
        (REF_NOT_AVAIL, [0, 0])
    };
    let (mut ref_d, mut mv_d) = if na.iRightTopAvail == 0 {
        (REF_NOT_AVAIL, [0, 0])
    } else if !IS_INTER(na.iRightTopType) {
        (REF_NOT_IN_LIST, [0, 0])
    } else if let Some(rtx) = mb_w.checked_sub(2).and_then(|w2| mb_xy.checked_sub(w2 + 1)) {
        (ref_p[rtx][12], mv_p[rtx][12])
    } else {
        (REF_NOT_AVAIL, [0, 0])
    };
    if ref_d == REF_NOT_AVAIL && na.iLeftTopAvail != 0 {
        if !IS_INTER(na.iLeftTopType) {
            ref_d = REF_NOT_IN_LIST;
            mv_d = [0, 0];
        } else if let Some(ltx) = mb_w.checked_add(1).and_then(|w1| mb_xy.checked_sub(w1)) {
            ref_d = ref_p[ltx][15];
            mv_d = mv_p[ltx][15];
        }
    }
    let inc_x = ((sum_x >= 3) as u8) + ((sum_x > 32) as u8);
    let inc_y = ((sum_y >= 3) as u8) + ((sum_y > 32) as u8);
    Neigh16x16 {
        mv_a,
        mv_b,
        mv_d,
        ref_a,
        ref_b,
        ref_d,
        mvd_inc: inc_x | (inc_y << 2),
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn parse_and_validate_ref_idx<const CHECK_NULL_AFTER_EC: bool>(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pDec: &SPicture,
    pRefs: PicRefs<'_>,
    pNeighAvail: &SWelsNeighAvail,
    ref_idx: &[[i8; 30]; LIST_A],
    direct: Option<&[i8; 30]>,
    list: usize,
    z_order_idx: i32,
    active_ref_num: i32,
    out_ref: &mut i8,
) -> i32 {
    let mut iref: i8 = 0;
    if active_ref_num != 1 {
        let err = parse_ref_idx_cabac_slow(
            pCtx,
            pCurDqLayer,
            pDec,
            pNeighAvail,
            ref_idx,
            direct,
            list as i32,
            z_order_idx,
            &mut iref,
        );
        if err != ERR_NONE {
            *out_ref = iref;
            return err;
        }
    }
    if iref < 0
        || iref as i32 >= active_ref_num
        || pCtx.sRefPic.pRefList[list][iref as usize].is_none()
    {
        let err = handle_invalid_ref_idx::<CHECK_NULL_AFTER_EC>(pCtx, list, &mut iref);
        if err != ERR_NONE {
            *out_ref = iref;
            return err;
        }
    }
    let b_is_pending = pCtx.iThreadCount > 1;
    let p = pRefs
        .resolve(pCtx.sRefPic.pRefList[list][iref as usize], Some(pDec))
        .map(|p| p.bIsComplete);
    let complete = if CHECK_NULL_AFTER_EC {
        p.is_some_and(|c| c || b_is_pending)
    } else {
        p.is_none_or(|c| c || b_is_pending)
    };
    *pCtx.bMbRefConcealed = pCtx.bRPLRError || *pCtx.bMbRefConcealed || !complete;
    *out_ref = iref;
    ERR_NONE
}

#[cold]
#[inline(never)]
fn parse_inter_b_direct_cold(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    direct_spatial: i32,
) -> i32 {
    let mut p_mv_direct = [[0i16; 2]; LIST_A];
    let mut i_ref = [0i8; LIST_A];
    let mut sub_mb_type: SubMbType = 0;
    if direct_spatial != 0 {
        PredMvBDirectSpatial(
            pCtx,
            pCurDqLayer,
            pDec,
            pRefs,
            &mut p_mv_direct,
            &mut i_ref,
            &mut sub_mb_type,
        )
    } else {
        PredBDirectTemporal(
            pCtx,
            pCurDqLayer,
            pDec,
            pRefs,
            &mut p_mv_direct,
            &mut i_ref,
            &mut sub_mb_type,
        )
    }
}

#[inline(never)]
fn parse_ref_idx_gt0_with_st(
    st: &mut CabacState,
    cabac_win: &[u8],
    pos: &mut usize,
    ctx_tail: &mut [SWelsCabacCtx; 2],
) -> Result<u32, i32> {
    let mut s = *st;
    let res = s.decode_unary_bin(cabac_win, pos, ctx_tail, 1);
    *st = s;
    res.map(|v| v + 1)
}

#[inline(always)]
fn parse_ref_idx_0_with_st(
    st: &mut CabacState,
    cabac_win: &[u8],
    pos: &mut usize,
    ctxs: &mut [SWelsCabacCtx; WELS_CONTEXT_COUNT],
    ref_count: i32,
    ctx_inc: usize,
) -> Result<i8, i32> {
    if ref_count == 1 {
        return Ok(0);
    }
    let first = st.decode_bin_branchy(
        cabac_win,
        pos,
        &mut ctxs[NEW_CTX_OFFSET_REF_NO as usize + ctx_inc],
    )?;
    if first == 0 {
        return Ok(0);
    }
    let base = (NEW_CTX_OFFSET_REF_NO + 4) as usize;
    let tail: &mut [SWelsCabacCtx; 2] = (&mut ctxs[base..base + 2]).try_into().unwrap();
    let mut tmp = *st;
    let res = parse_ref_idx_gt0_with_st(&mut tmp, cabac_win, pos, tail);
    *st = tmp;
    Ok(res? as i8)
}

/// Direct zero-cache fast path for `P_L0_16x16` (`uiMbType == 0`), avoiding the 540-byte
/// motion/MVD/ref stack zero-fill, `WelsFillCacheInterCabac`, and `ParseInterPMotionInfoCabac`
/// dispatch while keeping `CabacState` in registers across `ref_idx` and `(mvd_x, mvd_y)`.
#[inline(never)]
pub(crate) fn parse_inter_p_16x16_cabac(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    ref_ok_mask: u32,
    na: &SWelsNeighAvail,
) -> i32 {
    let ref_count0 = dq
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader
        .uiRefCount[0];
    let mb_xy = dq.iMbXyIndex as usize;
    let mb_w = dq.iMbWidth as usize;
    let n = {
        let rs = pDec.pRefIndex[LIST_0].as_slice();
        let ms = pDec.pMv[LIST_0].as_slice();
        let ds = dq.grid.mvd[LIST_0].as_slice();
        assert!(mb_xy < rs.len() && mb_xy < ms.len() && mb_xy < ds.len());
        load_neigh_16x16(na, &rs[..mb_xy], &ms[..mb_xy], &ds[..mb_xy], mb_xy, mb_w)
    };

    let ctx_inc = (n.ref_a > 0) as usize + (((n.ref_b > 0) as usize) << 1);
    let mut iref: i8;
    let engine_ptr_range_offset;
    {
        let engine = &mut *pCtx.sCabacDecEngine;
        let mut st = CabacState::load(engine);
        iref = match parse_ref_idx_0_with_st(
            &mut st,
            pCtx.rbsp,
            &mut engine.pos,
            &mut *pCtx.pCabacCtx,
            ref_count0,
            ctx_inc,
        ) {
            Ok(v) => v,
            Err(err) => {
                st.store(engine);
                return err;
            }
        };
        engine_ptr_range_offset = st;
    }

    if (iref as u32) >= 32 || (ref_ok_mask & (1u32 << (iref as u32))) == 0 {
        engine_ptr_range_offset.store(&mut *pCtx.sCabacDecEngine);
        let err = validate_ref_idx_cold::<false>(pCtx, LIST_0, ref_count0, &mut iref);
        if err != ERR_NONE {
            return err;
        }
    }

    let mvp = pred_mv_16x16(n.ref_a, n.mv_a, n.ref_b, n.mv_b, n.ref_d, n.mv_d, iref);
    let engine = &mut *pCtx.sCabacDecEngine;
    let mut st = engine_ptr_range_offset;
    let mvd = match parse_mvd_pair_from_incs_with_st(
        &mut st,
        pCtx.rbsp,
        &mut engine.pos,
        &mut *pCtx.pCabacCtx,
        (n.mvd_inc & 3) as usize,
        ((n.mvd_inc >> 2) & 3) as usize,
    ) {
        Ok(pair) => pair,
        Err(err) => {
            st.store(engine);
            return err;
        }
    };
    st.store(engine);
    let mv = [mvp[0].wrapping_add(mvd[0]), mvp[1].wrapping_add(mvd[1])];
    let rs = pDec.pRefIndex[LIST_0].as_mut_slice();
    let ms = pDec.pMv[LIST_0].as_mut_slice();
    let ds = dq.grid.mvd[LIST_0].as_mut_slice();
    assert!(mb_xy < rs.len() && mb_xy < ms.len() && mb_xy < ds.len());
    rs[mb_xy] = [iref; 16];
    ms[mb_xy].fill(mv);
    ds[mb_xy] = [mvd; 16];
    ERR_NONE
}

/// Direct zero-cache fast path for `B_L0_16x16`, `B_L1_16x16`, and `B_Bi_16x16`
/// (`uiMbType` in `1..=3`), loading neighbor slots only for active prediction lists and
/// keeping `CabacState` in registers across all `ref_idx` and MVD bins.
#[inline(never)]
pub(crate) fn parse_inter_b_16x16_cabac(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    ref_ok_masks: u64,
    na: &SWelsNeighAvail,
    mb_type: u32,
) -> i32 {
    let ref_count = dq
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader
        .uiRefCount;
    let mb_xy = dq.iMbXyIndex as usize;
    let mb_w = dq.iMbWidth as usize;
    let (dir_a, dir_b) = if ref_count[0] != 1 || ref_count[1] != 1 {
        let dir_p = &dq.grid.direct.as_slice()[..mb_xy];
        let da = if na.iLeftAvail != 0 && IS_INTER(na.iLeftType) {
            mb_xy.checked_sub(1).map_or(0, |i| dir_p[i][3])
        } else {
            0
        };
        let db = if na.iTopAvail != 0 && IS_INTER(na.iTopType) {
            mb_w.checked_sub(1)
                .and_then(|w1| mb_xy.checked_sub(w1 + 1))
                .map_or(0, |i| dir_p[i][12])
        } else {
            0
        };
        (da, db)
    } else {
        (0, 0)
    };
    let active = [IS_DIR(mb_type, 0, LIST_0), IS_DIR(mb_type, 0, LIST_1)];
    let mut neigh = [Neigh16x16::default(); LIST_A];
    let mut iref = [REF_NOT_IN_LIST; LIST_A];

    let mut st = CabacState::load(&*pCtx.sCabacDecEngine);
    for list in 0..LIST_A {
        if !active[list] {
            continue;
        }
        let n = {
            let rs = pDec.pRefIndex[list].as_slice();
            let ms = pDec.pMv[list].as_slice();
            let ds = dq.grid.mvd[list].as_slice();
            assert!(mb_xy < rs.len() && mb_xy < ms.len() && mb_xy < ds.len());
            load_neigh_16x16(na, &rs[..mb_xy], &ms[..mb_xy], &ds[..mb_xy], mb_xy, mb_w)
        };
        neigh[list] = n;
        let ctx_inc = ((n.ref_a > 0 && dir_a == 0) as usize)
            + (((n.ref_b > 0 && dir_b == 0) as usize) << 1);
        let mut r = match parse_ref_idx_0_with_st(
            &mut st,
            pCtx.rbsp,
            &mut pCtx.sCabacDecEngine.pos,
            &mut *pCtx.pCabacCtx,
            ref_count[list],
            ctx_inc,
        ) {
            Ok(v) => v,
            Err(err) => {
                st.store(&mut *pCtx.sCabacDecEngine);
                return err;
            }
        };
        let ok_mask = (ref_ok_masks >> (list * 32)) as u32;
        if (r as u32) >= 32 || (ok_mask & (1u32 << (r as u32))) == 0 {
            st.store(&mut *pCtx.sCabacDecEngine);
            let err = validate_ref_idx_cold::<true>(pCtx, list, ref_count[list], &mut r);
            if err != ERR_NONE {
                return err;
            }
        }
        iref[list] = r;
    }

    let engine = &mut *pCtx.sCabacDecEngine;
    let pos = &mut engine.pos;
    let ctxs = &mut *pCtx.pCabacCtx;
    let cabac_win = pCtx.rbsp;
    for list in 0..LIST_A {
        let (mv, mvd) = if active[list] {
            let n = neigh[list];
            let mvp = pred_mv_16x16(n.ref_a, n.mv_a, n.ref_b, n.mv_b, n.ref_d, n.mv_d, iref[list]);
            let mvd = match parse_mvd_pair_from_incs_with_st(
                &mut st,
                cabac_win,
                pos,
                ctxs,
                (n.mvd_inc & 3) as usize,
                ((n.mvd_inc >> 2) & 3) as usize,
            ) {
                Ok(pair) => pair,
                Err(err) => {
                    st.store(engine);
                    return err;
                }
            };
            ([mvp[0].wrapping_add(mvd[0]), mvp[1].wrapping_add(mvd[1])], mvd)
        } else {
            ([0, 0], [0, 0])
        };
        let rs = pDec.pRefIndex[list].as_mut_slice();
        let ms = pDec.pMv[list].as_mut_slice();
        let ds = dq.grid.mvd[list].as_mut_slice();
        assert!(mb_xy < rs.len() && mb_xy < ms.len() && mb_xy < ds.len());
        rs[mb_xy] = [iref[list]; 16];
        ms[mb_xy].fill(mv);
        ds[mb_xy] = [mvd; 16];
    }
    st.store(engine);
    ERR_NONE
}

#[derive(Copy, Clone, Default)]
struct NeighMv {
    mv: [i16; 2],
    r: i8,
}

#[derive(Copy, Clone, Default)]
struct Neigh2Part {
    l0: NeighMv,
    t0: NeighMv,
    /// `l2` (`left[11]`) for `16x8`, `t2` (`top[14]`) for `8x16`.
    p1_ext: NeighMv,
    diag0: NeighMv,
    diag1: NeighMv,
    mvd_l0: [i16; 2],
    mvd_t0: [i16; 2],
    mvd_p1_ext: [i16; 2],
}

#[inline(always)]
fn mvd_ctx_incs(r_a: i8, m_a: [i16; 2], r_b: i8, m_b: [i16; 2]) -> (usize, usize) {
    let mut sx = 0i32;
    let mut sy = 0i32;
    if r_a >= 0 {
        sx = (m_a[0] as i32).abs();
        sy = (m_a[1] as i32).abs();
    }
    if r_b >= 0 {
        sx += (m_b[0] as i32).abs();
        sy += (m_b[1] as i32).abs();
    }
    (
        ((sx >= 3) as usize) + ((sx > 32) as usize),
        ((sy >= 3) as usize) + ((sy > 32) as usize),
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn load_neigh_2part(
    na: &SWelsNeighAvail,
    ref_p: &[[i8; 16]],
    mv_p: &[[[i16; 2]; 16]],
    mvd_p: &[[[i16; 2]; 16]],
    mb_xy: usize,
    mb_w: usize,
    is_16x8: bool,
) -> Neigh2Part {
    let na_mv = NeighMv {
        mv: [0, 0],
        r: REF_NOT_AVAIL,
    };
    let nl_mv = NeighMv {
        mv: [0, 0],
        r: REF_NOT_IN_LIST,
    };
    let (l0, mvd_l0, l1, l2, mvd_l2) = if na.iLeftAvail == 0 {
        (na_mv, [0, 0], na_mv, na_mv, [0, 0])
    } else if !IS_INTER(na.iLeftType) {
        (nl_mv, [0, 0], nl_mv, nl_mv, [0, 0])
    } else if let Some(lx) = mb_xy.checked_sub(1) {
        let rr = &ref_p[lx];
        let mm = &mv_p[lx];
        let dd = &mvd_p[lx];
        (
            NeighMv { mv: mm[3], r: rr[3] },
            dd[3],
            NeighMv { mv: mm[7], r: rr[7] },
            NeighMv { mv: mm[11], r: rr[11] },
            dd[11],
        )
    } else {
        (na_mv, [0, 0], na_mv, na_mv, [0, 0])
    };
    let (t0, mvd_t0, t1, t2, mvd_t2) = if na.iTopAvail == 0 {
        (na_mv, [0, 0], na_mv, na_mv, [0, 0])
    } else if !IS_INTER(na.iTopType) {
        (nl_mv, [0, 0], nl_mv, nl_mv, [0, 0])
    } else if let Some(tx) = mb_w.checked_sub(1).and_then(|w1| mb_xy.checked_sub(w1 + 1)) {
        let rr = &ref_p[tx];
        let mm = &mv_p[tx];
        let dd = &mvd_p[tx];
        (
            NeighMv { mv: mm[12], r: rr[12] },
            dd[12],
            NeighMv { mv: mm[13], r: rr[13] },
            NeighMv { mv: mm[14], r: rr[14] },
            dd[14],
        )
    } else {
        (na_mv, [0, 0], na_mv, na_mv, [0, 0])
    };
    let rt = if na.iRightTopAvail == 0 {
        na_mv
    } else if !IS_INTER(na.iRightTopType) {
        nl_mv
    } else if let Some(rtx) = mb_w.checked_sub(2).and_then(|w2| mb_xy.checked_sub(w2 + 1)) {
        NeighMv {
            mv: mv_p[rtx][12],
            r: ref_p[rtx][12],
        }
    } else {
        na_mv
    };
    let lt = if na.iLeftTopAvail == 0 {
        na_mv
    } else if !IS_INTER(na.iLeftTopType) {
        nl_mv
    } else if let Some(ltx) = mb_w.checked_add(1).and_then(|w1| mb_xy.checked_sub(w1)) {
        NeighMv {
            mv: mv_p[ltx][15],
            r: ref_p[ltx][15],
        }
    } else {
        na_mv
    };
    if is_16x8 {
        let diag0 = if rt.r != REF_NOT_AVAIL { rt } else { lt };
        Neigh2Part {
            l0,
            t0,
            p1_ext: l2,
            diag0,
            diag1: l1,
            mvd_l0,
            mvd_t0,
            mvd_p1_ext: mvd_l2,
        }
    } else {
        let diag0 = if t2.r != REF_NOT_AVAIL { t2 } else { lt };
        let diag1 = if rt.r != REF_NOT_AVAIL { rt } else { t1 };
        Neigh2Part {
            l0,
            t0,
            p1_ext: t2,
            diag0,
            diag1,
            mvd_l0,
            mvd_t0,
            mvd_p1_ext: mvd_t2,
        }
    }
}

#[inline(always)]
fn pred_mv_2part(
    n: &Neigh2Part,
    is_16x8: bool,
    part: usize,
    r0: i8,
    mv0: [i16; 2],
    r_cur: i8,
) -> [i16; 2] {
    let p0 = NeighMv { mv: mv0, r: r0 };
    let (a, b, d, pref) = if is_16x8 {
        if part == 0 {
            (n.l0, n.t0, n.diag0, n.t0)
        } else {
            (n.p1_ext, p0, n.diag1, n.p1_ext)
        }
    } else if part == 0 {
        (n.l0, n.t0, n.diag0, n.l0)
    } else {
        (p0, n.p1_ext, n.diag1, n.diag1)
    };
    if r_cur == pref.r {
        return pref.mv;
    }
    pred_mv_16x16(a.r, a.mv, b.r, b.mv, d.r, d.mv, r_cur)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn store_2part_grid(
    pDec: &mut SPicture,
    dq: &mut DqLayerState,
    list: usize,
    mb_xy: usize,
    is_16x8: bool,
    iref: [i8; 2],
    mv: [[i16; 2]; 2],
    mvd: [[i16; 2]; 2],
) {
    let rs = pDec.pRefIndex[list].as_mut_slice();
    let ms = pDec.pMv[list].as_mut_slice();
    let ds = dq.grid.mvd[list].as_mut_slice();
    assert!(mb_xy < rs.len() && mb_xy < ms.len() && mb_xy < ds.len());
    let (r0, r1) = (iref[0], iref[1]);
    let (v0, v1) = (mv[0], mv[1]);
    let (d0, d1) = (mvd[0], mvd[1]);
    if is_16x8 {
        rs[mb_xy] = [r0, r0, r0, r0, r0, r0, r0, r0, r1, r1, r1, r1, r1, r1, r1, r1];
        ms[mb_xy] = [v0, v0, v0, v0, v0, v0, v0, v0, v1, v1, v1, v1, v1, v1, v1, v1];
        ds[mb_xy] = [d0, d0, d0, d0, d0, d0, d0, d0, d1, d1, d1, d1, d1, d1, d1, d1];
    } else {
        rs[mb_xy] = [r0, r0, r1, r1, r0, r0, r1, r1, r0, r0, r1, r1, r0, r0, r1, r1];
        ms[mb_xy] = [v0, v0, v1, v1, v0, v0, v1, v1, v0, v0, v1, v1, v0, v0, v1, v1];
        ds[mb_xy] = [d0, d0, d1, d1, d0, d0, d1, d1, d0, d0, d1, d1, d0, d0, d1, d1];
    }
}

/// Direct zero-cache fast path for P- and B-slice `16x8` and `8x16` macroblocks,
/// avoiding the `540–570 B` stack zero-fill, `WelsFillCacheInterCabac`,
/// `WelsFillDirectCacheCabac`, `CabacState` reloads, and repeated grid/cache writes.
/// Single non-monomorphized body keeps `.text` below the superseded `ParseInter{P,B}` arms.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn parse_inter_2part_cabac(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut SPicture,
    ref_ok_masks: u64,
    na: &SWelsNeighAvail,
    mb_type: u32,
    is_b: bool,
) -> i32 {
    let is_16x8 = IS_INTER_16x8(mb_type);
    let ref_count = dq
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader
        .uiRefCount;
    let mb_xy = dq.iMbXyIndex as usize;
    let mb_w = dq.iMbWidth as usize;
    let (dir_l0, dir_t0, dir_p1_ext) = if is_b && (ref_count[0] != 1 || ref_count[1] != 1) {
        let dir_p = &dq.grid.direct.as_slice()[..mb_xy];
        let (dl0, dl2) = if na.iLeftAvail != 0 && IS_INTER(na.iLeftType) {
            mb_xy.checked_sub(1).map_or((0, 0), |i| (dir_p[i][3], dir_p[i][11]))
        } else {
            (0, 0)
        };
        let (dt0, dt2) = if na.iTopAvail != 0 && IS_INTER(na.iTopType) {
            mb_w.checked_sub(1)
                .and_then(|w1| mb_xy.checked_sub(w1 + 1))
                .map_or((0, 0), |i| (dir_p[i][12], dir_p[i][14]))
        } else {
            (0, 0)
        };
        (dl0, dt0, if is_16x8 { dl2 } else { dt2 })
    } else {
        (0, 0, 0)
    };
    let n_lists = if is_b { LIST_A } else { 1 };
    let active = if is_b {
        [
            [IS_DIR(mb_type, 0, LIST_0), IS_DIR(mb_type, 1, LIST_0)],
            [IS_DIR(mb_type, 0, LIST_1), IS_DIR(mb_type, 1, LIST_1)],
        ]
    } else {
        [[true, true], [false, false]]
    };
    let mut neigh = [Neigh2Part::default(); LIST_A];
    let mut iref = [[REF_NOT_IN_LIST; 2]; LIST_A];
    let mut st = CabacState::load(&*pCtx.sCabacDecEngine);
    for list in 0..n_lists {
        if !active[list][0] && !active[list][1] {
            continue;
        }
        let n = {
            let rs = pDec.pRefIndex[list].as_slice();
            let ms = pDec.pMv[list].as_slice();
            let ds = dq.grid.mvd[list].as_slice();
            assert!(mb_xy < rs.len() && mb_xy < ms.len() && mb_xy < ds.len());
            load_neigh_2part(na, &rs[..mb_xy], &ms[..mb_xy], &ds[..mb_xy], mb_xy, mb_w, is_16x8)
        };
        neigh[list] = n;
        let ok_mask = (ref_ok_masks >> (list * 32)) as u32;
        for part in 0..2usize {
            if !active[list][part] {
                continue;
            }
            let ctx_inc = if part == 0 {
                ((n.l0.r > 0 && dir_l0 == 0) as usize)
                    + (((n.t0.r > 0 && dir_t0 == 0) as usize) << 1)
            } else if is_16x8 {
                ((n.p1_ext.r > 0 && dir_p1_ext == 0) as usize)
                    + (((iref[list][0] > 0) as usize) << 1)
            } else {
                ((iref[list][0] > 0) as usize)
                    + (((n.p1_ext.r > 0 && dir_p1_ext == 0) as usize) << 1)
            };
            let mut r = match parse_ref_idx_0_with_st(
                &mut st,
                pCtx.rbsp,
                &mut pCtx.sCabacDecEngine.pos,
                &mut *pCtx.pCabacCtx,
                ref_count[list],
                ctx_inc,
            ) {
                Ok(v) => v,
                Err(err) => {
                    st.store(&mut *pCtx.sCabacDecEngine);
                    return err;
                }
            };
            if (r as u32) >= 32 || (ok_mask & (1u32 << (r as u32))) == 0 {
                st.store(&mut *pCtx.sCabacDecEngine);
                let err = if is_b {
                    validate_ref_idx_cold::<true>(pCtx, list, ref_count[list], &mut r)
                } else {
                    validate_ref_idx_cold::<false>(pCtx, list, ref_count[list], &mut r)
                };
                if err != ERR_NONE {
                    return err;
                }
            }
            iref[list][part] = r;
        }
    }
    let engine = &mut *pCtx.sCabacDecEngine;
    let pos = &mut engine.pos;
    let ctxs = &mut *pCtx.pCabacCtx;
    let cabac_win = pCtx.rbsp;
    for list in 0..n_lists {
        let mut mv = [[0i16; 2]; 2];
        let mut mvd = [[0i16; 2]; 2];
        if active[list][0] || active[list][1] {
            let n = &neigh[list];
            for part in 0..2usize {
                if !active[list][part] {
                    continue;
                }
                let mvp = pred_mv_2part(n, is_16x8, part, iref[list][0], mv[0], iref[list][part]);
                let (inc_x, inc_y) = if part == 0 {
                    mvd_ctx_incs(n.l0.r, n.mvd_l0, n.t0.r, n.mvd_t0)
                } else if is_16x8 {
                    mvd_ctx_incs(n.p1_ext.r, n.mvd_p1_ext, iref[list][0], mvd[0])
                } else {
                    mvd_ctx_incs(iref[list][0], mvd[0], n.p1_ext.r, n.mvd_p1_ext)
                };
                let d = match parse_mvd_pair_from_incs_with_st(
                    &mut st, cabac_win, pos, ctxs, inc_x, inc_y,
                ) {
                    Ok(pair) => pair,
                    Err(err) => {
                        st.store(engine);
                        return err;
                    }
                };
                mvd[part] = d;
                mv[part] = [mvp[0].wrapping_add(d[0]), mvp[1].wrapping_add(d[1])];
            }
        }
        store_2part_grid(pDec, dq, list, mb_xy, is_16x8, iref[list], mv, mvd);
    }
    st.store(engine);
    ERR_NONE
}

pub fn ParseInterPMotionInfoCabac(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    pNeighAvail: &SWelsNeighAvail,
    _pNonZeroCount: &mut [u8; 48],
    pMotionVector: &mut [[[i16; 2]; 30]; LIST_A],
    pMvdCache: &mut [[[i16; 2]; 30]; LIST_A],
    pRefIndex: &mut [[i8; 30]; LIST_A],
) -> i32 {
    let pRefCount0 = pCurDqLayer
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader
        .uiRefCount[0];
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let mut pMv = [0i16; 2];
    let mut pMvd = [0i16; 2];

    let mbType = *pDec.pMbType.get(iMbXy);

    match mbType {
        MB_TYPE_16x16 => {
            let mask0 = compute_ref_ok_mask(pCtx, &*pDec, pRefs, LIST_0, pRefCount0, false);
            return parse_inter_p_16x16_cabac(pCtx, pCurDqLayer, pDec, mask0, pNeighAvail);
        }
        MB_TYPE_16x8 | MB_TYPE_8x16 => {
            let mask0 = compute_ref_ok_mask(pCtx, &*pDec, pRefs, LIST_0, pRefCount0, false) as u64;
            return parse_inter_2part_cabac(
                pCtx,
                pCurDqLayer,
                pDec,
                mask0,
                pNeighAvail,
                mbType,
                false,
            );
        }
        MB_TYPE_8x8 | MB_TYPE_8x8_REF0 => {
            let mut pRefIdx = [0i8; 4];
            let mut pSubPartCount = [0i8; 4];
            let mut pPartW = [0i8; 4];
            let mut uiSubMbType: u32 = 0;

            let pNoSubMbPartSizeLessThan8x8Flag = pCurDqLayer
                .grid
                .no_sub_mb_part_size_less_than8x8_flag
                .get_mut(iMbXy);
            let sub_mb_types = pCurDqLayer.grid.sub_mb_type.get_mut(iMbXy);

            for i in 0..4 {
                let err = ParseSubMBTypeCabac(pCtx, pNeighAvail, &mut uiSubMbType);
                if err != ERR_NONE {
                    return err;
                }
                if uiSubMbType >= 4 {
                    return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_SUB_MB_TYPE);
                }
                sub_mb_types[i] = g_ksInterPSubMbTypeInfo[uiSubMbType as usize].iType;
                pSubPartCount[i] = g_ksInterPSubMbTypeInfo[uiSubMbType as usize].iPartCount;
                pPartW[i] = g_ksInterPSubMbTypeInfo[uiSubMbType as usize].iPartWidth;

                *pNoSubMbPartSizeLessThan8x8Flag =
                    *pNoSubMbPartSizeLessThan8x8Flag && (uiSubMbType == 0);
            }

            for i in 0..4 {
                let iIdx8 = (i << 2) as i32;
                let err = parse_and_validate_ref_idx::<false>(
                    pCtx,
                    pCurDqLayer,
                    &*pDec,
                    pRefs,
                    pNeighAvail,
                    pRefIndex,
                    None,
                    LIST_0,
                    iIdx8,
                    pRefCount0,
                    &mut pRefIdx[i],
                );
                if err != ERR_NONE {
                    return err;
                }
                UpdateP8x8RefIdxCabac(pCurDqLayer, &mut *pDec, iIdx8, pRefIdx[i], LIST_0 as i8);
            }

            for i in 0..4 {
                let iPartCount = pSubPartCount[i] as usize;
                uiSubMbType = pCurDqLayer.grid.sub_mb_type.get(iMbXy)[i];
                let iBlockW = pPartW[i] as usize;
                let mut iCacheIdx = g_kuiCache30ScanIdx[i << 2] as usize;

                pRefIndex[0][iCacheIdx] = pRefIdx[i];
                pRefIndex[0][iCacheIdx + 1] = pRefIdx[i];
                pRefIndex[0][iCacheIdx + 6] = pRefIdx[i];
                pRefIndex[0][iCacheIdx + 7] = pRefIdx[i];

                for j in 0..iPartCount {
                    let iPartIdx = (i << 2) + j * iBlockW;
                    let iScan4Idx = g_kuiScan4[iPartIdx] as usize;
                    iCacheIdx = g_kuiCache30ScanIdx[iPartIdx] as usize;

                    PredMv(
                        pMotionVector,
                        pRefIndex,
                        LIST_0,
                        iPartIdx,
                        iBlockW,
                        pRefIdx[i],
                        &mut pMv,
                    );
                    let err = parse_mvd_pair_cabac(
                        pCtx,
                        pRefIndex,
                        pMvdCache,
                        iPartIdx as i32,
                        LIST_0,
                        &mut pMvd,
                    );
                    if err != ERR_NONE {
                        return err;
                    }

                    pMv[0] = pMv[0].wrapping_add(pMvd[0]);
                    pMv[1] = pMv[1].wrapping_add(pMvd[1]);

                    let pDecMv = pDec.pMv[0].get_mut(iMbXy);
                    let pMvdTarget = pCurDqLayer.grid.mvd[0].get_mut(iMbXy);

                    if SUB_MB_TYPE_8x8 == uiSubMbType {
                        pDecMv[iScan4Idx] = pMv;
                        pDecMv[iScan4Idx + 1] = pMv;
                        pDecMv[iScan4Idx + 4] = pMv;
                        pDecMv[iScan4Idx + 5] = pMv;

                        pMvdTarget[iScan4Idx] = pMvd;
                        pMvdTarget[iScan4Idx + 1] = pMvd;
                        pMvdTarget[iScan4Idx + 4] = pMvd;
                        pMvdTarget[iScan4Idx + 5] = pMvd;

                        pMotionVector[0][iCacheIdx] = pMv;
                        pMotionVector[0][iCacheIdx + 1] = pMv;
                        pMotionVector[0][iCacheIdx + 6] = pMv;
                        pMotionVector[0][iCacheIdx + 7] = pMv;

                        pMvdCache[0][iCacheIdx] = pMvd;
                        pMvdCache[0][iCacheIdx + 1] = pMvd;
                        pMvdCache[0][iCacheIdx + 6] = pMvd;
                        pMvdCache[0][iCacheIdx + 7] = pMvd;
                    } else if SUB_MB_TYPE_8x4 == uiSubMbType {
                        pDecMv[iScan4Idx] = pMv;
                        pDecMv[iScan4Idx + 1] = pMv;
                        pMvdTarget[iScan4Idx] = pMvd;
                        pMvdTarget[iScan4Idx + 1] = pMvd;

                        pMotionVector[0][iCacheIdx] = pMv;
                        pMotionVector[0][iCacheIdx + 1] = pMv;
                        pMvdCache[0][iCacheIdx] = pMvd;
                        pMvdCache[0][iCacheIdx + 1] = pMvd;
                    } else if SUB_MB_TYPE_4x8 == uiSubMbType {
                        pDecMv[iScan4Idx] = pMv;
                        pDecMv[iScan4Idx + 4] = pMv;
                        pMvdTarget[iScan4Idx] = pMvd;
                        pMvdTarget[iScan4Idx + 4] = pMvd;

                        pMotionVector[0][iCacheIdx] = pMv;
                        pMotionVector[0][iCacheIdx + 6] = pMv;
                        pMvdCache[0][iCacheIdx] = pMvd;
                        pMvdCache[0][iCacheIdx + 6] = pMvd;
                    } else {
                        pDecMv[iScan4Idx] = pMv;
                        pMvdTarget[iScan4Idx] = pMvd;
                        pMotionVector[0][iCacheIdx] = pMv;
                        pMvdCache[0][iCacheIdx] = pMvd;
                    }
                }
            }
        }
        _ => {}
    }
    ERR_NONE
}

pub fn ParseInterBMotionInfoCabac(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    pNeighAvail: &SWelsNeighAvail,
    _pNonZeroCount: &mut [u8; 48],
    pMotionVector: &mut [[[i16; 2]; 30]; LIST_A],
    pMvdCache: &mut [[[i16; 2]; 30]; LIST_A],
    pRefIndex: &mut [[i8; 30]; LIST_A],
    pDirect: &mut [i8; 30],
) -> i32 {
    let pRefCountHdr = pCurDqLayer
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader
        .uiRefCount;
    let iDirectSpatialMvPredFlag = pCurDqLayer
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader
        .iDirectSpatialMvPredFlag;
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;

    let pRefCount = pRefCountHdr;
    let mbType = *pDec.pMbType.get(iMbXy);

    // Four entries because the 8x8 path duplicates the low pair into the high pair,
    // so it can store both blocks at once.
    let mut pMv = [0i16; 4];
    let mut pMvd = [0i16; 4];
    let mut iRef = [0i8; LIST_A];

    if IS_DIRECT(mbType) {
        return parse_inter_b_direct_cold(
            pCtx,
            pCurDqLayer,
            pDec,
            pRefs,
            iDirectSpatialMvPredFlag,
        );
    } else if IS_INTER_16x16(mbType) {
        let rc = pCurDqLayer
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .uiRefCount;
        let m0 = compute_ref_ok_mask(pCtx, &*pDec, pRefs, LIST_0, rc[0], true) as u64;
        let m1 = compute_ref_ok_mask(pCtx, &*pDec, pRefs, LIST_1, rc[1], true) as u64;
        return parse_inter_b_16x16_cabac(
            pCtx,
            pCurDqLayer,
            pDec,
            m0 | (m1 << 32),
            pNeighAvail,
            mbType,
        );
    } else if IS_INTER_16x8(mbType) || IS_INTER_8x16(mbType) {
        let m0 = compute_ref_ok_mask(pCtx, &*pDec, pRefs, LIST_0, pRefCount[0], true) as u64;
        let m1 = compute_ref_ok_mask(pCtx, &*pDec, pRefs, LIST_1, pRefCount[1], true) as u64;
        return parse_inter_2part_cabac(
            pCtx,
            pCurDqLayer,
            pDec,
            m0 | (m1 << 32),
            pNeighAvail,
            mbType,
            true,
        );
    } else if IS_Inter_8x8(mbType) {
        let mut pSubPartCount = [0i8; 4];
        let mut pPartW = [0i8; 4];
        let mut uiSubMbType: u32 = 0;
        // sub_mb_type, partition
        let mut pMvDirect = [[0i16; 2]; LIST_A];
        if pCtx.sRefPic.pRefList[LIST_1][0].is_none() {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_DATA, ERR_INFO_REFERENCE_PIC_LOST);
        }
        let bIsLongRef = pRefs
            .resolve(pCtx.ref_id(LIST_1, 0), Some(&*pDec))
            .is_some_and(|p| p.bIsLongRef);
        let ref0Count = WELS_MIN(pRefCountHdr[LIST_0], pCtx.sRefPic.uiRefCount[LIST_0] as i32);
        let mut has_direct_called = false;
        let mut directSubMbType: SubMbType = 0;

        for i in 0..4usize {
            let err = ParseBSubMBTypeCabac(pCtx, pNeighAvail, &mut uiSubMbType);
            if err != ERR_NONE {
                return err;
            }
            if uiSubMbType >= 13 {
                // invalid sub_mb_type
                return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_SUB_MB_TYPE);
            }
            pSubPartCount[i] = g_ksInterBSubMbTypeInfo[uiSubMbType as usize].iPartCount;
            pPartW[i] = g_ksInterBSubMbTypeInfo[uiSubMbType as usize].iPartWidth;

            // ITU-T H.264 7.3.5 / 7.3.5.2: clear `noSubMbPartSizeLessThan8x8Flag` when
            // a sub-macroblock has more than one partition or is `B_Direct_8x8` with
            // `direct_8x8_inference_flag == 0`. Departs from upstream
            // `parse_mb_syn_cabac.cpp:915`.
            if pSubPartCount[i] > 1
                || (IS_DIRECT(g_ksInterBSubMbTypeInfo[uiSubMbType as usize].iType)
                    && !pCtx
                        .active_sps()
                        .is_some_and(|sps| sps.bDirect8x8InferenceFlag))
            {
                *pCurDqLayer
                    .grid
                    .no_sub_mb_part_size_less_than8x8_flag
                    .get_mut(iMbXy) = false;
            }

            if IS_DIRECT(g_ksInterBSubMbTypeInfo[uiSubMbType as usize].iType) {
                if !has_direct_called {
                    if iDirectSpatialMvPredFlag != 0 {
                        let ret = PredMvBDirectSpatial(
                            pCtx,
                            &mut *pCurDqLayer,
                            pDec,
                            pRefs,
                            &mut pMvDirect,
                            &mut iRef,
                            &mut directSubMbType,
                        );
                        if ret != ERR_NONE {
                            return ret;
                        }
                    } else {
                        // temporal direct mode
                        let ret = PredBDirectTemporal(
                            pCtx,
                            &mut *pCurDqLayer,
                            pDec,
                            pRefs,
                            &mut pMvDirect,
                            &mut iRef,
                            &mut directSubMbType,
                        );
                        if ret != ERR_NONE {
                            return ret;
                        }
                    }
                    has_direct_called = true;
                }
                pCurDqLayer.grid.sub_mb_type.get_mut(iMbXy)[i] = directSubMbType;
                if IS_SUB_4x4(pCurDqLayer.grid.sub_mb_type.get(iMbXy)[i]) {
                    pSubPartCount[i] = 4;
                    pPartW[i] = 1;
                }
            } else {
                pCurDqLayer.grid.sub_mb_type.get_mut(iMbXy)[i] =
                    g_ksInterBSubMbTypeInfo[uiSubMbType as usize].iType;
            }
        }

        let pSubMbType = *pCurDqLayer.grid.sub_mb_type.get(iMbXy);

        // 6.4.11.7 / 8.4.1.3.2 declare a partition that follows the current one in decoding
        // order unavailable, which the cache implements by pre-marking those cells
        // REF_NOT_AVAIL. Temporal direct refs are recorded here and written at the
        // sub-macroblock's turn in the mv loop, as the spatial path does, so that a
        // not-yet-decoded direct sub-macroblock never becomes an available neighbour C.
        let mut ref_idx_list = [[REF_NOT_IN_LIST; 4]; LIST_A];

        for i in 0..4usize {
            // Direct 8x8 Ref and mv
            let iIdx8 = (i << 2) as i16;
            if IS_DIRECT(pSubMbType[i]) {
                if iDirectSpatialMvPredFlag != 0 {
                    FillSpatialDirect8x8Mv(
                        &mut *pCurDqLayer,
                        &mut *pDec,
                        iIdx8,
                        pSubPartCount[i],
                        pPartW[i],
                        directSubMbType,
                        bIsLongRef,
                        &pMvDirect,
                        &iRef,
                        Some(&mut *pMotionVector),
                        Some(&mut *pMvdCache),
                    );
                } else {
                    let mut colocList = LIST_0;
                    iRef[LIST_1] = 0;
                    iRef[LIST_0] = 0;
                    let uiColoc4Idx = g_kuiScan4[iIdx8 as usize] as usize;
                    if pCurDqLayer.iColocIntra[uiColoc4Idx] == 0 {
                        iRef[LIST_0] = 0;
                        let colocRefIndexL0 = pCurDqLayer.iColocRefIndex[LIST_0][uiColoc4Idx];
                        if colocRefIndexL0 >= 0 {
                            iRef[LIST_0] = MapColToList0(
                                pCtx,
                                pRefs,
                                Some(&*pDec),
                                colocRefIndexL0,
                                ref0Count,
                            );
                        } else {
                            colocList = LIST_1;
                        }
                    }
                    Update8x8RefIdx(&mut *pCurDqLayer, &mut *pDec, iIdx8, LIST_0, iRef[LIST_0]);
                    Update8x8RefIdx(&mut *pCurDqLayer, &mut *pDec, iIdx8, LIST_1, iRef[LIST_1]);
                    ref_idx_list[LIST_0][i] = iRef[LIST_0];
                    ref_idx_list[LIST_1][i] = iRef[LIST_1];
                    FillTemporalDirect8x8Mv(
                        &mut *pCurDqLayer,
                        &mut *pDec,
                        iIdx8,
                        pSubPartCount[i],
                        pPartW[i],
                        directSubMbType,
                        &iRef,
                        colocList,
                        Some(&mut *pMotionVector),
                        Some(&mut *pMvdCache),
                    );
                }
            }
        }

        // ref no-direct
        for listIdx in LIST_0..LIST_A {
            for i in 0..4usize {
                let iIdx8 = (i << 2) as i16;
                let subMbType = pSubMbType[i];
                let mut iref: i8 = REF_NOT_IN_LIST;
                if IS_DIRECT(subMbType) {
                    if iDirectSpatialMvPredFlag != 0 {
                        Update8x8RefIdx(
                            &mut *pCurDqLayer,
                            &mut *pDec,
                            iIdx8,
                            listIdx,
                            iRef[listIdx],
                        );
                        ref_idx_list[listIdx][i] = iRef[listIdx];
                    }
                    UpdateP8x8DirectCabac(pCurDqLayer, iIdx8 as i32);
                } else {
                    if IS_DIR(subMbType, 0, listIdx) {
                        let err = parse_and_validate_ref_idx::<true>(
                            pCtx,
                            pCurDqLayer,
                            &*pDec,
                            pRefs,
                            pNeighAvail,
                            pRefIndex,
                            Some(pDirect),
                            listIdx,
                            iIdx8 as i32,
                            pRefCount[listIdx],
                            &mut iref,
                        );
                        if err != ERR_NONE {
                            return err;
                        }
                    }
                    Update8x8RefIdx(&mut *pCurDqLayer, &mut *pDec, iIdx8, listIdx, iref);
                    ref_idx_list[listIdx][i] = iref;
                }
            }
        }

        // mv
        for listIdx in LIST_0..LIST_A {
            for i in 0..4usize {
                let iIdx8 = (i << 2) as i16;
                let subMbType = pSubMbType[i];
                let iref = ref_idx_list[listIdx][i];
                UpdateP8x8RefCacheIdxCabac(pRefIndex, iIdx8, listIdx as i32, iref);

                if IS_DIRECT(subMbType) {
                    continue;
                }

                let is_dir = IS_DIR(subMbType, 0, listIdx);
                let iPartCount = pSubPartCount[i];
                let iBlockW = pPartW[i];
                for j in 0..iPartCount as usize {
                    let iPartIdx = (i << 2) + j * iBlockW as usize;
                    let iScan4Idx = g_kuiScan4[iPartIdx] as usize;
                    let iCacheIdx = g_kuiCache30ScanIdx[iPartIdx] as usize;
                    if is_dir {
                        let mut mvp: [i16; 2] = [0, 0];
                        PredMv(
                            pMotionVector,
                            pRefIndex,
                            listIdx,
                            iPartIdx,
                            iBlockW as usize,
                            iref,
                            &mut mvp,
                        );
                        pMv[0] = mvp[0];
                        pMv[1] = mvp[1];
                        let err = parse_mvd_pair_cabac(
                            pCtx,
                            pRefIndex,
                            pMvdCache,
                            iPartIdx as i32,
                            listIdx as usize,
                            (&mut pMvd[..2]).try_into().unwrap(),
                        );
                        if err != ERR_NONE {
                            return err;
                        }
                        pMv[0] = pMv[0].wrapping_add(pMvd[0]);
                        pMv[1] = pMv[1].wrapping_add(pMvd[1]);
                    } else {
                        pMv[0] = 0;
                        pMv[1] = 0;
                        pMvd[0] = 0;
                        pMvd[1] = 0;
                    }

                    let pDecMv = pDec.pMv[listIdx].get_mut(iMbXy);
                    let pLayerMvd = pCurDqLayer.grid.mvd[listIdx].get_mut(iMbXy);
                    let mv2: [i16; 2] = [pMv[0], pMv[1]];
                    let mvd2: [i16; 2] = [pMvd[0], pMvd[1]];

                    if IS_SUB_8x8(subMbType) {
                        // MB_TYPE_8x8: duplicate the pair, then store 8 bytes (two blocks)
                        pMv[2] = pMv[0];
                        pMv[3] = pMv[1];
                        pMvd[2] = pMvd[0];
                        pMvd[3] = pMvd[1];
                        pDecMv[iScan4Idx] = mv2;
                        pDecMv[iScan4Idx + 1] = mv2;
                        pDecMv[iScan4Idx + 4] = mv2;
                        pDecMv[iScan4Idx + 5] = mv2;
                        pLayerMvd[iScan4Idx] = mvd2;
                        pLayerMvd[iScan4Idx + 1] = mvd2;
                        pLayerMvd[iScan4Idx + 4] = mvd2;
                        pLayerMvd[iScan4Idx + 5] = mvd2;
                        pMotionVector[listIdx][iCacheIdx] = mv2;
                        pMotionVector[listIdx][iCacheIdx + 1] = mv2;
                        pMotionVector[listIdx][iCacheIdx + 6] = mv2;
                        pMotionVector[listIdx][iCacheIdx + 7] = mv2;
                        pMvdCache[listIdx][iCacheIdx] = mvd2;
                        pMvdCache[listIdx][iCacheIdx + 1] = mvd2;
                        pMvdCache[listIdx][iCacheIdx + 6] = mvd2;
                        pMvdCache[listIdx][iCacheIdx + 7] = mvd2;
                    } else if IS_SUB_4x4(subMbType) {
                        // MB_TYPE_4x4
                        pDecMv[iScan4Idx] = mv2;
                        pLayerMvd[iScan4Idx] = mvd2;
                        pMotionVector[listIdx][iCacheIdx] = mv2;
                        pMvdCache[listIdx][iCacheIdx] = mvd2;
                    } else if IS_SUB_4x8(subMbType) {
                        // MB_TYPE_4x8 5, 7, 9
                        pDecMv[iScan4Idx] = mv2;
                        pDecMv[iScan4Idx + 4] = mv2;
                        pLayerMvd[iScan4Idx] = mvd2;
                        pLayerMvd[iScan4Idx + 4] = mvd2;
                        pMotionVector[listIdx][iCacheIdx] = mv2;
                        pMotionVector[listIdx][iCacheIdx + 6] = mv2;
                        pMvdCache[listIdx][iCacheIdx] = mvd2;
                        pMvdCache[listIdx][iCacheIdx + 6] = mvd2;
                    } else {
                        // MB_TYPE_8x4 4, 6, 8
                        pMv[2] = pMv[0];
                        pMv[3] = pMv[1];
                        pMvd[2] = pMvd[0];
                        pMvd[3] = pMvd[1];
                        pDecMv[iScan4Idx] = mv2;
                        pDecMv[iScan4Idx + 1] = mv2;
                        pLayerMvd[iScan4Idx] = mvd2;
                        pLayerMvd[iScan4Idx + 1] = mvd2;
                        pMotionVector[listIdx][iCacheIdx] = mv2;
                        pMotionVector[listIdx][iCacheIdx + 1] = mv2;
                        pMvdCache[listIdx][iCacheIdx] = mvd2;
                        pMvdCache[listIdx][iCacheIdx + 1] = mvd2;
                    }
                }
            }
        }
    }
    ERR_NONE
}

// ============================================================================
// Coded Block Pattern & Delta QP Parsing
// ============================================================================

#[inline]
#[allow(dead_code)]
pub fn ParseCbpInfoCabac(
    pCtx: &mut SliceCtx<'_>,
    pNeighAvail: &SWelsNeighAvail,
    uiCbp: &mut u32,
) -> i32 {
    let is_mono = pCtx
        .active_sps()
        .is_some_and(|sps| sps.uiChromaFormatIdc == 0);
    let engine = &mut *pCtx.sCabacDecEngine;
    let mut st = CabacState::load(engine);
    let res = parse_cbp_info_cabac_with_st(
        &mut st,
        pCtx.rbsp,
        &mut engine.pos,
        &mut *pCtx.pCabacCtx,
        pNeighAvail,
        is_mono,
        uiCbp,
    );
    st.store(engine);
    res
}

#[inline]
pub(crate) fn parse_cbp_info_cabac_with_st(
    st: &mut CabacState,
    cabac_win: &[u8],
    pos: &mut usize,
    ctxs: &mut [SWelsCabacCtx; WELS_CONTEXT_COUNT],
    pNeighAvail: &SWelsNeighAvail,
    is_mono: bool,
    uiCbp: &mut u32,
) -> i32 {
    let top_avail = pNeighAvail.iTopAvail != 0;
    let left_avail = pNeighAvail.iLeftAvail != 0;
    let top_pcm = pNeighAvail.iTopType == MB_TYPE_INTRA_PCM;
    let left_pcm = pNeighAvail.iLeftType == MB_TYPE_INTRA_PCM;
    let top_non_pcm = (top_avail && !top_pcm) as usize;
    let left_non_pcm = (left_avail && !left_pcm) as usize;
    let top_cbp = pNeighAvail.iTopCbp as usize;
    let left_cbp = pNeighAvail.iLeftCbp as usize;
    let b_top0 = top_non_pcm & ((!top_cbp >> 2) & 1);
    let b_top1 = top_non_pcm & ((!top_cbp >> 3) & 1);
    let a_left0 = left_non_pcm & ((!left_cbp >> 1) & 1);
    let a_left1 = left_non_pcm & ((!left_cbp >> 3) & 1);

    let cbp_base = NEW_CTX_OFFSET_CBP as usize;
    let cbp_ctx: &mut [SWelsCabacCtx; 12] = (&mut ctxs[cbp_base..cbp_base + 12]).try_into().unwrap();
    macro_rules! cbp_luma_bin {
        ($idx:expr) => {{
            match st.decode_bin(cabac_win, pos, &mut cbp_ctx[($idx) & 3]) {
                Ok(b) => b,
                Err(err) => return err,
            }
        }};
    }
    let b0 = cbp_luma_bin!(a_left0 + (b_top0 << 1));
    let b1 = cbp_luma_bin!(((b0 == 0) as usize) + (b_top1 << 1));
    let b2 = cbp_luma_bin!(a_left1 + (((b0 == 0) as usize) << 1));
    let b3 = cbp_luma_bin!(((b2 == 0) as usize) + (((b1 == 0) as usize) << 1));
    let cbp = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3);
    *uiCbp = cbp;

    if !is_mono {
        let top_c = top_cbp >> 4;
        let left_c = left_cbp >> 4;
        let i_idx_b = (top_avail && (top_pcm || top_c != 0)) as usize;
        let i_idx_a = (left_avail && (left_pcm || left_c != 0)) as usize;
        let b4 = match st.decode_bin_branchy(
            cabac_win,
            pos,
            &mut cbp_ctx[CTX_NUM_CBP as usize + i_idx_a + (i_idx_b << 1)],
        ) {
            Ok(b) => b,
            Err(err) => return err,
        };
        if b4 != 0 {
            let i_idx_b = (top_avail && (top_pcm || top_c == 2)) as usize;
            let i_idx_a = (left_avail && (left_pcm || left_c == 2)) as usize;
            let b5 = match st.decode_bin(
                cabac_win,
                pos,
                &mut cbp_ctx[2 * CTX_NUM_CBP as usize + i_idx_a + (i_idx_b << 1)],
            ) {
                Ok(b) => b,
                Err(err) => return err,
            };
            *uiCbp = cbp + (1 << (4 + b5));
        }
    }
    ERR_NONE
}

#[inline(always)]
pub(crate) fn parse_delta_qp_with_st(
    st: &mut CabacState,
    cabac_win: &[u8],
    pos: &mut usize,
    ctxs: &mut [SWelsCabacCtx; WELS_CONTEXT_COUNT],
    last_delta_qp: &mut i32,
) -> Result<i32, i32> {
    let pBinCtx = NEW_CTX_OFFSET_DELTA_QP as usize;
    let iCtxInc = (*last_delta_qp != 0) as usize;
    let first = st.decode_bin_branchy(cabac_win, pos, &mut ctxs[pBinCtx + iCtxInc])?;
    let delta = if first != 0 {
        let code = st.decode_unary_bin(cabac_win, pos, &mut ctxs[pBinCtx + 2..pBinCtx + 4], 1)? + 1;
        let mag = ((code + 1) >> 1) as i32;
        if (code & 1) == 0 { -mag } else { mag }
    } else {
        0
    };
    *last_delta_qp = delta;
    Ok(delta)
}

#[cfg(feature = "bench-internals")]
#[inline]
pub fn ParseDeltaQpCabac(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    iQpDelta: &mut i32,
) -> i32 {
    let pCurrSlice = &mut pCurDqLayer.sLayerInfo.sSliceInLayer;
    let engine = &mut *pCtx.sCabacDecEngine;
    let mut st = CabacState::load(engine);
    let res = parse_delta_qp_with_st(
        &mut st,
        pCtx.rbsp,
        &mut engine.pos,
        &mut *pCtx.pCabacCtx,
        &mut pCurrSlice.iLastDeltaQp,
    );
    st.store(engine);
    match res {
        Ok(delta) => {
            *iQpDelta = delta;
            ERR_NONE
        }
        Err(err) => {
            *iQpDelta = 0;
            err
        }
    }
}

/// `mb_type` is `(*pDec).pMbType`, the picture's family, not `grid.mb_type`: the
const _: () = {
    let mut i = 0;
    while i < 64 {
        assert!(g_kuiIdx2CtxSignificantCoeffFlag8x8[i] < 15);
        assert!(g_kuiIdx2CtxLastSignificantCoeffFlag8x8[i] < 9);
        i += 1;
    }
    assert!(CTX_NUM_MVD == 7);
    assert!((NEW_CTX_OFFSET_MVD as usize) + 14 <= WELS_CONTEXT_COUNT);
    assert!((NEW_CTX_OFFSET_REF_NO as usize) + 6 <= WELS_CONTEXT_COUNT);
    assert!(NEW_CTX_OFFSET_LAST_8x8 == NEW_CTX_OFFSET_MAP_8x8 + 15);
    assert!(NEW_CTX_OFFSET_ONE_8x8 == NEW_CTX_OFFSET_MAP_8x8 + 24);
    assert!(NEW_CTX_OFFSET_ABS_8x8 == NEW_CTX_OFFSET_MAP_8x8 + 29);
    assert!((NEW_CTX_OFFSET_MAP_8x8 as usize) + 34 <= WELS_CONTEXT_COUNT);
    assert!(NEW_CTX_OFFSET_ABS == NEW_CTX_OFFSET_ONE + 5);
    assert!(g_kBlockCat2CtxOffsetCBF[CHROMA_DC_U as usize] == 12);
    assert!(g_kBlockCat2CtxOffsetCBF[CHROMA_DC_V as usize] == 12);
    assert!(g_kBlockCat2CtxOffsetMap[CHROMA_DC_U as usize] == 44);
    assert!(g_kBlockCat2CtxOffsetMap[CHROMA_DC_V as usize] == 44);
    assert!(g_kBlockCat2CtxOffsetLast[CHROMA_DC_U as usize] == 44);
    assert!(g_kBlockCat2CtxOffsetLast[CHROMA_DC_V as usize] == 44);
    assert!(g_kBlockCat2CtxOffsetOne[CHROMA_DC_U as usize] == 30);
    assert!(g_kBlockCat2CtxOffsetOne[CHROMA_DC_V as usize] == 30);
    assert!(g_kuiDequantCoeff.len() == 52);
    assert!(g_kMaxPos[CHROMA_AC_U as usize] == g_kMaxPos[CHROMA_AC_V as usize]);
    assert!(g_kBlockCat2CtxOffsetCBF[CHROMA_AC_U as usize] == g_kBlockCat2CtxOffsetCBF[CHROMA_AC_V as usize]);
    assert!(g_kBlockCat2CtxOffsetMap[CHROMA_AC_U as usize] == g_kBlockCat2CtxOffsetMap[CHROMA_AC_V as usize]);
    assert!(g_kBlockCat2CtxOffsetLast[CHROMA_AC_U as usize] == g_kBlockCat2CtxOffsetLast[CHROMA_AC_V as usize]);
    assert!(g_kBlockCat2CtxOffsetOne[CHROMA_AC_U as usize] == g_kBlockCat2CtxOffsetOne[CHROMA_AC_V as usize]);
    let mut r = 1;
    while r <= 10 {
        if r != LUMA_DC_AC_8 as usize {
            let max_pos = g_kMaxPos[r] as usize;
            let cbf_off = g_kBlockCat2CtxOffsetCBF[r] as usize;
            let map_off = g_kBlockCat2CtxOffsetMap[r] as usize;
            let last_off = g_kBlockCat2CtxOffsetLast[r] as usize;
            assert!(max_pos <= 15);
            assert!(NEW_CTX_OFFSET_CBF as usize + cbf_off + 4 <= NEW_CTX_OFFSET_MAP as usize);
            assert!(NEW_CTX_OFFSET_MAP as usize + map_off + max_pos <= NEW_CTX_OFFSET_LAST as usize);
            assert!(NEW_CTX_OFFSET_LAST as usize + last_off + max_pos <= NEW_CTX_OFFSET_ONE as usize);
        }
        assert!(g_kBlockCat2CtxOffsetOne[r] == g_kBlockCat2CtxOffsetAbs[r]);
        assert!(g_kMaxC2[r] >= 0 && g_kMaxC2[r] <= 4);
        assert!(NEW_CTX_OFFSET_ONE as usize + g_kBlockCat2CtxOffsetOne[r] as usize + 10 <= WELS_CONTEXT_COUNT);
        r += 1;
    }
};

#[cold]
#[inline(never)]
fn parse_residual_block_cabac_luma8x8_fallback(
    cabac_win: &[u8],
    engine: &mut super::cabac_decoder::SWelsCabacDecEngine,
    ctx8: &mut [SWelsCabacCtx; 34],
    mut sig_mask: u64,
    pScanTable: &[u8],
    sTCoeff: &mut [i16],
    pDeQuantMul: &[u16; 64],
    hi_qp: bool,
    shift_hi: u32,
    shift_lo: u32,
    round_lo: i32,
) -> Result<usize, i32> {
    let mut st = CabacState::load(engine);
    let pos = &mut engine.pos;
    let mut c1: usize = 1;
    let mut c2: usize = 0;
    let mut count: usize = 0;
    while sig_mask != 0 {
        let j = (63 - sig_mask.leading_zeros()) as usize;
        sig_mask ^= 1u64 << j;
        count += 1;
        let gt1 = match st.decode_bin(cabac_win, pos, &mut ctx8[24 + (c1 & 7)]) {
            Ok(b) => b,
            Err(err) => {
                st.store(engine);
                return Err(err);
            }
        };
        let mut sig_val: i32 = 1 + gt1 as i32;
        if sig_val == 2 {
            let extra = match st.decode_ueg_level(cabac_win, pos, &mut ctx8[29 + c2.min(4)]) {
                Ok(v) => v,
                Err(err) => {
                    st.store(engine);
                    return Err(err);
                }
            };
            sig_val += extra as i32;
            c2 = (c2 + 1).min(4);
            c1 = 0;
        } else if c1 != 0 {
            c1 = (c1 + 1).min(4);
        }
        let sign = match st.decode_bypass(cabac_win, pos) {
            Ok(b) => b,
            Err(err) => {
                st.store(engine);
                return Err(err);
            }
        };
        if sign != 0 {
            sig_val = -sig_val;
        }
        let i = pScanTable[j] as usize;
        let prod = sig_val.wrapping_mul(pDeQuantMul[i] as i32);
        sTCoeff[i] = if hi_qp {
            prod.wrapping_shl(shift_hi) as i16
        } else {
            (prod.wrapping_add(round_lo) >> shift_lo) as i16
        };
    }
    st.store(engine);
    Ok(count)
}

/// Cold single-block fallback for `ParseResidualBlockCabac8x8` (only reached when the
/// batched `ParseResidualBlocksCabac8x8` path is bypassed).
#[cold]
#[inline(never)]
fn parse_residual_block_cabac_luma8x8(
    cabac_win: &[u8],
    engine: &mut super::cabac_decoder::SWelsCabacDecEngine,
    ctxs: &mut [SWelsCabacCtx; WELS_CONTEXT_COUNT],
    pScanTable: &[u8],
    sTCoeff: &mut [i16],
    pDeQuantMul: &[u16; 64],
    uiQp: u8,
) -> Result<usize, i32> {
    let ctx8: &mut [SWelsCabacCtx; 34] =
        (&mut ctxs[NEW_CTX_OFFSET_MAP_8x8 as usize..NEW_CTX_OFFSET_MAP_8x8 as usize + 34])
            .try_into()
            .unwrap();
    let mut sig_mask: u64 = 0;
    let qp_shift = (uiQp / 6) as u32;
    let hi_qp = uiQp >= 36;
    let shift_hi = qp_shift.saturating_sub(6);
    let shift_lo = 6u32.saturating_sub(qp_shift);
    let round_lo = 1i32 << (5u32.saturating_sub(qp_shift));

    let mut st = CabacState::load(engine);
    let pos = &mut engine.pos;
    let mut reached_end = true;
    for i in 0..63usize {
        let i_ctx = (g_kuiIdx2CtxSignificantCoeffFlag8x8[i] & 0x0f) as usize;
        let sig = match st.decode_bin(cabac_win, pos, &mut ctx8[i_ctx]) {
            Ok(b) => b,
            Err(err) => {
                st.store(engine);
                return Err(err);
            }
        };
        if sig != 0 {
            sig_mask |= 1u64 << i;
            let i_last = (g_kuiIdx2CtxLastSignificantCoeffFlag8x8[i] & 0x0f) as usize;
            let last = match st.decode_bin(cabac_win, pos, &mut ctx8[15 + i_last]) {
                Ok(b) => b,
                Err(err) => {
                    st.store(engine);
                    return Err(err);
                }
            };
            if last != 0 {
                reached_end = false;
                break;
            }
        }
    }
    if reached_end {
        sig_mask |= 1u64 << 63;
    }

    st.store(engine);
    parse_residual_block_cabac_luma8x8_fallback(
        cabac_win,
        engine,
        ctx8,
        sig_mask,
        pScanTable,
        sTCoeff,
        pDeQuantMul,
        hi_qp,
        shift_hi,
        shift_lo,
        round_lo,
    )
}

#[cold]
#[inline(never)]
pub fn ParseResidualBlockCabac8x8(
    _pNeighAvail: &SWelsNeighAvail,
    pNonZeroCountCache: &mut [u8; 48],
    iIndex: i32,
    _iMaxNumCoeff: i32,
    pScanTable: &[u8],
    iResProperty: i32,
    sTCoeff: &mut [i16],
    uiQp: u8,
    pCtx: &mut SliceCtx<'_>,
) -> i32 {
    let mut iMbResProperty: i32 = 0;
    let mut iResProp = iResProperty;
    GetMbResProperty(&mut iMbResProperty, &mut iResProp, false);

    let pDeQuantMul: &[u16; 64] = if pCtx.bUseScalingList {
        &pCtx.pDequant_coeff_buffer8x8[(iMbResProperty - 6) as usize][uiQp as usize]
    } else {
        &g_kuiDequantCoeff8x8[uiQp as usize]
    };

    let cabac_win = pCtx.rbsp;
    let ctxs = &mut *pCtx.pCabacCtx;

    let count = if iResProp == LUMA_DC_AC_8 {
        match parse_residual_block_cabac_luma8x8(
            cabac_win,
            &mut *pCtx.sCabacDecEngine,
            ctxs,
            pScanTable,
            sTCoeff,
            pDeQuantMul,
            uiQp,
        ) {
            Ok(c) => c,
            Err(err) => return err,
        }
    } else {
        let mut count = 0usize;
        let res = iResProp as usize;
        let pMapCtx = (NEW_CTX_OFFSET_MAP + g_kBlockCat2CtxOffsetMap[res] as i32) as usize;
        let pLastCtx = (NEW_CTX_OFFSET_LAST + g_kBlockCat2CtxOffsetLast[res] as i32) as usize;
        let i1 = g_kMaxPos[res] as usize;
        let pOneCtx = (NEW_CTX_OFFSET_ONE + g_kBlockCat2CtxOffsetOne[res] as i32) as usize;
        let pAbsCtx = (NEW_CTX_OFFSET_ABS + g_kBlockCat2CtxOffsetAbs[res] as i32) as usize;
        let iMaxType = g_kMaxC2[res] as usize;
        let mut st = CabacState::load(&*pCtx.sCabacDecEngine);
        let engine = &mut *pCtx.sCabacDecEngine;
        let pos = &mut engine.pos;
        let mut reached_end = true;
        for i in 0..i1 {
            let sig = match st.decode_bin(cabac_win, pos, &mut ctxs[pMapCtx + i]) {
                Ok(b) => b,
                Err(err) => {
                    st.store(engine);
                    return err;
                }
            };
            if sig != 0 {
                count += 1;
                let last = match st.decode_bin(cabac_win, pos, &mut ctxs[pLastCtx + i]) {
                    Ok(b) => b,
                    Err(err) => {
                        st.store(engine);
                        return err;
                    }
                };
                if last != 0 {
                    reached_end = false;
                    break;
                }
            }
        }
        if reached_end {
            count += 1;
        }
        let mut c1: usize = 1;
        let mut c2: usize = 0;
        for _ in 0..count {
            let gt1 = match st.decode_bin(cabac_win, pos, &mut ctxs[pOneCtx + c1]) {
                Ok(b) => b,
                Err(err) => {
                    st.store(engine);
                    return err;
                }
            };
            if gt1 != 0 {
                if let Err(err) = st.decode_ueg_level(cabac_win, pos, &mut ctxs[pAbsCtx + c2]) {
                    st.store(engine);
                    return err;
                }
                c2 = (c2 + 1).min(iMaxType);
                c1 = 0;
            } else if c1 != 0 {
                c1 = (c1 + 1).min(4);
            }
            if let Err(err) = st.decode_bypass(cabac_win, pos) {
                st.store(engine);
                return err;
            }
        }
        st.store(engine);
        count
    };

    let total_u8 = count as u8;
    pNonZeroCountCache[g_kCacheNzcScanIdx[iIndex as usize] as usize] = total_u8;
    pNonZeroCountCache[g_kCacheNzcScanIdx[(iIndex + 1) as usize] as usize] = total_u8;
    pNonZeroCountCache[g_kCacheNzcScanIdx[(iIndex + 2) as usize] as usize] = total_u8;
    pNonZeroCountCache[g_kCacheNzcScanIdx[(iIndex + 3) as usize] as usize] = total_u8;

    ERR_NONE
}

const SIG_LAST_CTX_8X8: [u8; 64] = {
    let mut out = [0u8; 64];
    let mut i = 0usize;
    while i < 64 {
        out[i] = (g_kuiIdx2CtxSignificantCoeffFlag8x8[i] & 0x0f)
            | ((g_kuiIdx2CtxLastSignificantCoeffFlag8x8[i] & 0x0f) << 4);
        i += 1;
    }
    out
};

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn parse_residual_blocks_cabac_8x8_fallback(
    pNeighAvail: &SWelsNeighAvail,
    pNonZeroCountCache: &mut [u8; 48],
    quad_mask: u8,
    iMaxNumCoeff: i32,
    pScanTable: &[u8],
    iResProperty: i32,
    coeffs: &mut [i16],
    uiQp: u8,
    pCtx: &mut SliceCtx<'_>,
) -> i32 {
    for q in 0..4usize {
        let idx = q * 4;
        if (quad_mask & (1 << q)) != 0 {
            coeffs[q * 64..(q + 1) * 64].fill(0);
            let ret = ParseResidualBlockCabac8x8(
                pNeighAvail,
                pNonZeroCountCache,
                idx as i32,
                iMaxNumCoeff,
                pScanTable,
                iResProperty,
                &mut coeffs[q * 64..],
                uiQp,
                pCtx,
            );
            if ret != ERR_NONE {
                return ret;
            }
        } else {
            pNonZeroCountCache[g_kCacheNzcScanIdx[idx] as usize] = 0;
            pNonZeroCountCache[g_kCacheNzcScanIdx[idx + 2] as usize] = 0;
        }
    }
    ERR_NONE
}

/// Decodes all four 8x8 luma residual blocks of a macroblock (gated by `quad_mask`) in one
/// call, keeping `CabacState` in registers across active blocks and hoisting `uiQp` shift
/// math, `pDeQuantMul`, `ctx8`, and `pScanTable` slicing once per macroblock.
#[cfg_attr(all(target_arch = "x86_64", not(feature = "scalar")), cold)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn parse_residual_blocks_cabac_8x8_baseline(
    pNeighAvail: &SWelsNeighAvail,
    pNonZeroCountCache: &mut [u8; 48],
    quad_mask: u8,
    pScanTable: &[u8],
    iResProperty: i32,
    coeffs: &mut [i16],
    uiQp: u8,
    pCtx: &mut SliceCtx<'_>,
) -> i32 {
    parse_residual_blocks_cabac_8x8_body(
        pNeighAvail, pNonZeroCountCache, quad_mask, pScanTable, iResProperty, coeffs, uiQp, pCtx,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ParseResidualBlocksCabac8x8(
    pNeighAvail: &SWelsNeighAvail,
    pNonZeroCountCache: &mut [u8; 48],
    quad_mask: u8,
    pScanTable: &[u8],
    iResProperty: i32,
    coeffs: &mut [i16],
    uiQp: u8,
    pCtx: &mut SliceCtx<'_>,
) -> i32 {
    #[cfg(all(target_arch = "x86_64", not(feature = "scalar")))]
    if let Some(tok) = crate::simd::tokens::Bmi2LzcntToken::try_fast_enabled() {
        return crate::simd::bmi2_dispatch::cabac_8x8(
            pNeighAvail, pNonZeroCountCache, quad_mask, pScanTable, iResProperty, coeffs, uiQp,
            pCtx, tok,
        );
    }
    parse_residual_blocks_cabac_8x8_baseline(
        pNeighAvail, pNonZeroCountCache, quad_mask, pScanTable, iResProperty, coeffs, uiQp, pCtx,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn parse_residual_blocks_cabac_8x8_body(
    pNeighAvail: &SWelsNeighAvail,
    pNonZeroCountCache: &mut [u8; 48],
    quad_mask: u8,
    pScanTable: &[u8],
    iResProperty: i32,
    coeffs: &mut [i16],
    uiQp: u8,
    pCtx: &mut SliceCtx<'_>,
) -> i32 {
    let mut iMbResProperty: i32 = 0;
    let mut iResProp = iResProperty;
    GetMbResProperty(&mut iMbResProperty, &mut iResProp, false);

    if iResProp != LUMA_DC_AC_8 || pScanTable.len() < 64 || coeffs.len() < 256 {
        return parse_residual_blocks_cabac_8x8_fallback(
            pNeighAvail,
            pNonZeroCountCache,
            quad_mask,
            0,
            pScanTable,
            iResProperty,
            coeffs,
            uiQp,
            pCtx,
        );
    }

    const _: () = {
        let mut i = 6;
        while i < 52 {
            let mut j = 0;
            while j < 64 {
                assert!(g_kuiDequantCoeff8x8[i][j] == g_kuiDequantCoeff8x8[i % 6][j]);
                j += 1;
            }
            i += 1;
        }
    };
    let qp_shift = (uiQp / 6) as u32;
    let qp_rem = (uiQp % 6) as usize;
    let pDeQuantMul: &[u16; 64] = if pCtx.bUseScalingList {
        &pCtx.pDequant_coeff_buffer8x8[(iMbResProperty - 6) as usize][uiQp as usize]
    } else {
        &g_kuiDequantCoeff8x8[qp_rem]
    };
    let hi_qp = uiQp >= 36;
    let shift_hi = qp_shift.saturating_sub(6);
    let shift_lo = 6u32.saturating_sub(qp_shift);
    let round_lo = 1i32 << (5u32.saturating_sub(qp_shift));
    let scan: &[u8; 64] = (&pScanTable[..64]).try_into().unwrap();
    let coeffs256: &mut [i16; 256] = (&mut coeffs[..256]).try_into().unwrap();

    let cabac_win = pCtx.rbsp;
    let ctx8: &mut [SWelsCabacCtx; 34] = (&mut pCtx.pCabacCtx
        [NEW_CTX_OFFSET_MAP_8x8 as usize..NEW_CTX_OFFSET_MAP_8x8 as usize + 34])
        .try_into()
        .unwrap();
    let engine = &mut *pCtx.sCabacDecEngine;
    let mut st = CabacState::load(engine);
    let pos = &mut engine.pos;

    // `decode_exp_bypass_cold` returns at most 65,534 (`|sig_val| <= 65,550 < 2^17`), so
    // `(sig_val << 6) | scan_pos` fits in 24 signed bits with 8 bits of headroom.
    let mut nz_packed = [0i32; 64];
    for q in 0..4usize {
        let nzc_base = match q {
            0 => 9usize,
            1 => 11usize,
            2 => 25usize,
            _ => 27usize,
        };
        if (quad_mask & (1 << q)) == 0 {
            pNonZeroCountCache[nzc_base] = 0;
            pNonZeroCountCache[nzc_base + 8] = 0;
            continue;
        }

        let mut rev_mask: u64 = 0;
        let mut reached_end = true;
        for i in 0..63usize {
            let packed_ctx = SIG_LAST_CTX_8X8[i];
            let i_ctx = (packed_ctx & 0x0f) as usize;
            let sig = match st.decode_bin_branchy(cabac_win, pos, &mut ctx8[i_ctx]) {
                Ok(b) => b,
                Err(err) => {
                    st.store(engine);
                    return err;
                }
            };
            if sig != 0 {
                rev_mask |= 1u64 << (63 - i);
                let i_last = (packed_ctx >> 4) as usize;
                let last = match st.decode_bin_branchy(cabac_win, pos, &mut ctx8[15 + i_last]) {
                    Ok(b) => b,
                    Err(err) => {
                        st.store(engine);
                        return err;
                    }
                };
                if last != 0 {
                    reached_end = false;
                    break;
                }
            }
        }
        if reached_end {
            rev_mask |= 1u64;
        }

        let mut c1: usize = 1;
        let mut c2: usize = 0;
        let mut count: usize = 0;
        while rev_mask != 0 {
            let r = (rev_mask.trailing_zeros() & 63) as usize;
            rev_mask &= rev_mask.wrapping_sub(1);
            let gt1 = match st.decode_bin_branchy_with::<true>(cabac_win, pos, &mut ctx8[24 + (c1 & 7)]) {
                Ok(b) => b,
                Err(err) => {
                    st.store(engine);
                    return err;
                }
            };
            let mut sig_val: i32 = 1 + gt1 as i32;
            if sig_val == 2 {
                let extra = match st.decode_ueg_level(cabac_win, pos, &mut ctx8[29 + c2.min(4)]) {
                    Ok(v) => v,
                    Err(err) => {
                        st.store(engine);
                        return err;
                    }
                };
                sig_val += extra as i32;
                c2 = (c2 + 1).min(4);
                c1 = 0;
            } else if c1 != 0 {
                c1 = (c1 + 1).min(4);
            }
            sig_val = st.decode_bypass_prefilled_signed(sig_val);
            nz_packed[count & 63] = sig_val.wrapping_shl(6) | ((63 - r) as i32);
            count += 1;
        }
        let coeff: &mut [i16; 64] = (&mut coeffs256[q * 64..q * 64 + 64]).try_into().unwrap();
        coeff.fill(0);
        let n = count.min(64);
        if hi_qp {
            for &p in &nz_packed[..n] {
                let i = (scan[(p & 63) as usize] & 63) as usize;
                coeff[i] = (p >> 6).wrapping_mul(pDeQuantMul[i] as i32).wrapping_shl(shift_hi) as i16;
            }
        } else {
            for &p in &nz_packed[..n] {
                let i = (scan[(p & 63) as usize] & 63) as usize;
                let prod = (p >> 6).wrapping_mul(pDeQuantMul[i] as i32);
                coeff[i] = (prod.wrapping_add(round_lo) >> shift_lo) as i16;
            }
        }
        let count_u8 = count as u8;
        pNonZeroCountCache[nzc_base] = count_u8;
        pNonZeroCountCache[nzc_base + 1] = count_u8;
        pNonZeroCountCache[nzc_base + 8] = count_u8;
        pNonZeroCountCache[nzc_base + 9] = count_u8;
    }

    st.store(engine);
    ERR_NONE
}

#[cold]
#[inline(never)]
fn parse_residual_block_cabac_ac_levels_fallback(
    cabac_win: &[u8],
    engine: &mut super::cabac_decoder::SWelsCabacDecEngine,
    one_ctx: &mut [SWelsCabacCtx; 5],
    abs_ctx: &mut [SWelsCabacCtx; 5],
    mut sig_mask: u32,
    max_c2: usize,
    pScanTable: &[u8],
    sTCoeff: &mut [i16],
    default_dequant: &[u16; 8],
    custom_dequant: Option<&[u32; 16]>,
) -> Result<u8, i32> {
    let mut st = CabacState::load(engine);
    let pos = &mut engine.pos;
    let mut c1: usize = 1;
    let mut c2: usize = 0;
    let mut count: u8 = 0;
    while sig_mask != 0 {
        let j = (31 - sig_mask.leading_zeros()) as usize;
        sig_mask ^= 1u32 << j;
        count += 1;
        let gt1 = match st.decode_bin_branchy_with::<true>(cabac_win, pos, &mut one_ctx[c1.min(4)]) {
            Ok(b) => b,
            Err(err) => {
                st.store(engine);
                return Err(err);
            }
        };
        let mut sig_val: i32 = 1 + gt1 as i32;
        if sig_val == 2 {
            let extra = match st.decode_ueg_level(cabac_win, pos, &mut abs_ctx[c2.min(4)]) {
                Ok(v) => v,
                Err(err) => {
                    st.store(engine);
                    return Err(err);
                }
            };
            sig_val += extra as i32;
            c2 = (c2 + 1).min(max_c2);
            c1 = 0;
        } else if c1 != 0 {
            c1 = (c1 + 1).min(4);
        }
        let sign = st.decode_bypass_prefilled();
        if sign != 0 {
            sig_val = -sig_val;
        }
        let scan_idx = pScanTable[j] as usize;
        if let Some(custom) = custom_dequant {
            let mul = custom[scan_idx] as i64;
            sTCoeff[scan_idx] = (((sig_val as i64 * mul) + 8) >> 4) as i16;
        } else {
            let mul = default_dequant[scan_idx & 0x07] as i32;
            sTCoeff[scan_idx] = sig_val.wrapping_mul(mul) as i16;
        }
    }
    st.store(engine);
    Ok(count)
}

/// Cold single-block 4x4 non-DC residual fallback (only reached from
/// `parse_residual_blocks_cabac_ac_fallback` or direct `ParseResidualBlockCabac` calls).
#[cold]
#[inline(never)]
fn parse_residual_block_cabac_ac_nonzero(
    cabac_win: &[u8],
    engine: &mut super::cabac_decoder::SWelsCabacDecEngine,
    ctxs: &mut [SWelsCabacCtx; WELS_CONTEXT_COUNT],
    res: usize,
    pScanTable: &[u8],
    sTCoeff: &mut [i16],
    default_dequant: &[u16; 8],
    custom_dequant: Option<&[u32; 16]>,
) -> Result<u8, i32> {
    assert!((1..=10).contains(&res) && res != LUMA_DC_AC_8 as usize);
    let i1 = (g_kMaxPos[res] as usize).min(15);
    let map_off = NEW_CTX_OFFSET_MAP as usize + g_kBlockCat2CtxOffsetMap[res] as usize;
    let last_off = g_kBlockCat2CtxOffsetLast[res] as usize;
    let one_off = NEW_CTX_OFFSET_ONE as usize + g_kBlockCat2CtxOffsetOne[res] as usize;
    let max_c2 = (g_kMaxC2[res] as usize).min(4);

    let mut sig_mask: u32 = 0;
    let mut st = CabacState::load(engine);
    let pos = &mut engine.pos;

    {
        let (map_region, last_region) = ctxs.split_at_mut(NEW_CTX_OFFSET_LAST as usize);
        let map_ctx = &mut map_region[map_off..map_off + i1];
        let last_ctx = &mut last_region[last_off..last_off + i1];
        let mut reached_end = true;
        for (i, (mc, lc)) in map_ctx.iter_mut().zip(last_ctx.iter_mut()).enumerate() {
            let sig = match st.decode_bin_branchy(cabac_win, pos, mc) {
                Ok(b) => b,
                Err(err) => {
                    st.store(engine);
                    return Err(err);
                }
            };
            if sig != 0 {
                sig_mask |= 1u32 << i;
                let last = match st.decode_bin_branchy(cabac_win, pos, lc) {
                    Ok(b) => b,
                    Err(err) => {
                        st.store(engine);
                        return Err(err);
                    }
                };
                if last != 0 {
                    reached_end = false;
                    break;
                }
            }
        }
        if reached_end {
            sig_mask |= 1u32 << i1;
        }
    }

    let one_abs: &mut [SWelsCabacCtx; 10] = (&mut ctxs[one_off..one_off + 10]).try_into().unwrap();
    let (one_slice, abs_slice) = one_abs.split_at_mut(5);
    let one_ctx: &mut [SWelsCabacCtx; 5] = one_slice.try_into().unwrap();
    let abs_ctx: &mut [SWelsCabacCtx; 5] = abs_slice.try_into().unwrap();

    st.store(engine);
    parse_residual_block_cabac_ac_levels_fallback(
        cabac_win,
        engine,
        one_ctx,
        abs_ctx,
        sig_mask,
        max_c2,
        pScanTable,
        sTCoeff,
        default_dequant,
        custom_dequant,
    )
}

/// Decodes a nonzero I16x16 luma DC or chroma DC residual block (kept out of line so the
/// 64-byte `dc` buffer is never allocated or zeroed on the common AC block path).
#[inline(never)]
fn parse_residual_block_cabac_dc_nonzero(
    iResProp: i32,
    iMbResProperty: i32,
    pScanTable: &[u8],
    sTCoeff: &mut [i16],
    uiQp: u8,
    pCtx: &mut SliceCtx<'_>,
) -> Result<u8, i32> {
    let res = iResProp as usize;
    let i1 = (g_kMaxPos[res] as usize).min(15);
    let map_off = NEW_CTX_OFFSET_MAP as usize + g_kBlockCat2CtxOffsetMap[res] as usize;
    let last_off = g_kBlockCat2CtxOffsetLast[res] as usize;
    let one_off = NEW_CTX_OFFSET_ONE as usize + g_kBlockCat2CtxOffsetOne[res] as usize;
    let max_c2 = (g_kMaxC2[res] as usize).min(4);

    let cabac_win = pCtx.rbsp;
    let ctxs = &mut *pCtx.pCabacCtx;
    let engine = &mut *pCtx.sCabacDecEngine;
    let mut nz_pos = [0u8; 16];
    let mut dc = [0i32; 16];
    let mut count = 0usize;
    let mut st = CabacState::load(engine);
    let pos = &mut engine.pos;

    {
        let (map_region, last_region) = ctxs.split_at_mut(NEW_CTX_OFFSET_LAST as usize);
        let map_ctx = &mut map_region[map_off..map_off + i1];
        let last_ctx = &mut last_region[last_off..last_off + i1];
        let mut reached_end = true;
        for (i, (mc, lc)) in map_ctx.iter_mut().zip(last_ctx.iter_mut()).enumerate() {
            let sig = match st.decode_bin_branchy(cabac_win, pos, mc) {
                Ok(b) => b,
                Err(err) => {
                    st.store(engine);
                    return Err(err);
                }
            };
            if sig != 0 {
                nz_pos[count & 15] = i as u8;
                count += 1;
                let last = match st.decode_bin_branchy(cabac_win, pos, lc) {
                    Ok(b) => b,
                    Err(err) => {
                        st.store(engine);
                        return Err(err);
                    }
                };
                if last != 0 {
                    reached_end = false;
                    break;
                }
            }
        }
        if reached_end {
            nz_pos[count & 15] = i1 as u8;
            count += 1;
        }
    }
    let one_abs: &mut [SWelsCabacCtx; 10] = (&mut ctxs[one_off..one_off + 10]).try_into().unwrap();
    let (one_slice, abs_slice) = one_abs.split_at_mut(5);
    let one_ctx: &mut [SWelsCabacCtx; 5] = one_slice.try_into().unwrap();
    let abs_ctx: &mut [SWelsCabacCtx; 5] = abs_slice.try_into().unwrap();
    let mut c1: usize = 1;
    let mut c2: usize = 0;
    let mut idx = count.min(16);
    while idx > 0 {
        idx -= 1;
        let gt1 = match st.decode_bin_branchy_with::<true>(cabac_win, pos, &mut one_ctx[c1.min(4)]) {
            Ok(b) => b,
            Err(err) => {
                st.store(engine);
                return Err(err);
            }
        };
        let mut sig_val: i32 = 1 + gt1 as i32;
        if sig_val == 2 {
            let extra = match st.decode_ueg_level(cabac_win, pos, &mut abs_ctx[c2.min(4)]) {
                Ok(v) => v,
                Err(err) => {
                    st.store(engine);
                    return Err(err);
                }
            };
            sig_val += extra as i32;
            c2 = (c2 + 1).min(max_c2);
            c1 = 0;
        } else if c1 != 0 {
            c1 = (c1 + 1).min(4);
        }
        let sign = st.decode_bypass_prefilled();
        if sign != 0 {
            sig_val = -sig_val;
        }
        let scan_idx = pScanTable[nz_pos[idx] as usize] as usize;
        dc[scan_idx >> 4] = sig_val;
    }
    st.store(engine);

    if iResProp == I16_LUMA_DC {
        super::parse_mb_syn_cavlc::WelsLumaDcDequantIdct(&dc, sTCoeff, uiQp, pCtx);
    } else {
        let h = super::parse_mb_syn_cavlc::WelsChromaDcIdct(&[dc[0], dc[1], dc[2], dc[3]]);
        let (dequant_mul0, shift) = if !pCtx.bUseScalingList {
            (g_kuiDequantCoeff[uiQp as usize][0] as i64, 1)
        } else {
            (
                pCtx.pDequant_coeff_buffer4x4[iMbResProperty as usize][uiQp as usize][0] as i64,
                5,
            )
        };
        for j in 0..4 {
            let scan_idx = pScanTable[j] as usize;
            sTCoeff[scan_idx] = (h[scan_idx >> 4].wrapping_mul(dequant_mul0) >> shift) as i16;
        }
    }
    Ok(count as u8)
}

#[inline(never)]
pub fn ParseResidualBlockCabac(
    pNeighAvail: &SWelsNeighAvail,
    pNonZeroCountCache: &mut [u8; 48],
    iIndex: i32,
    _iMaxNumCoeff: i32,
    pScanTable: &[u8],
    iResProperty: i32,
    sTCoeff: &mut [i16],
    uiQp: u8,
    pCtx: &mut SliceCtx<'_>,
    iCurrBlkXy: i32,
    iMbWidth: i32,
    cbf_dc: &mut MbArray<u16>,
    mb_type: &MbArray<u32>,
) -> i32 {
    let mut iMbResProperty: i32 = 0;
    let mut iResProp = iResProperty;
    GetMbResProperty(&mut iMbResProperty, &mut iResProp, false);

    let z_idx = iIndex as usize;
    assert!(z_idx < 24);
    let cur_nzc_idx = g_kCacheNzcScanIdx[z_idx] as usize;
    assert!((8..48).contains(&cur_nzc_idx));

    let is_dc = iResProp == I16_LUMA_DC || iResProp == CHROMA_DC_U || iResProp == CHROMA_DC_V;
    let curr_mb_type = *mb_type.get(iCurrBlkXy as usize);
    let is_intra = IS_INTRA(curr_mb_type) as usize;
    let (n_a, n_b) = if is_dc {
        let mut na = is_intra;
        let mut nb = is_intra;
        if pNeighAvail.iTopAvail != 0 {
            let top_xy = (iCurrBlkXy - iMbWidth) as usize;
            nb = (pNeighAvail.iTopType == MB_TYPE_INTRA_PCM
                || ((*cbf_dc.get(top_xy) >> iResProp) & 1) != 0) as usize;
        }
        if pNeighAvail.iLeftAvail != 0 {
            let left_xy = (iCurrBlkXy - 1) as usize;
            na = (pNeighAvail.iLeftType == MB_TYPE_INTRA_PCM
                || ((*cbf_dc.get(left_xy) >> iResProp) & 1) != 0) as usize;
        }
        (na, nb)
    } else {
        let curr_is_pcm = curr_mb_type == MB_TYPE_INTRA_PCM;
        let top_nzc = pNonZeroCountCache[cur_nzc_idx - 8];
        let left_nzc = pNonZeroCountCache[cur_nzc_idx - 1];
        let top_pcm = if g_kTopBlkInsideMb[z_idx] != 0 {
            curr_is_pcm
        } else {
            pNeighAvail.iTopType == MB_TYPE_INTRA_PCM
        };
        let left_pcm = if g_kLeftBlkInsideMb[z_idx] != 0 {
            curr_is_pcm
        } else {
            pNeighAvail.iLeftType == MB_TYPE_INTRA_PCM
        };
        let nb = std::hint::select_unpredictable(
            top_nzc == 0xff,
            is_intra,
            (top_nzc != 0 || top_pcm) as usize,
        );
        let na = std::hint::select_unpredictable(
            left_nzc == 0xff,
            is_intra,
            (left_nzc != 0 || left_pcm) as usize,
        );
        (na, nb)
    };

    let ctx_offset =
        NEW_CTX_OFFSET_CBF as usize + g_kBlockCat2CtxOffsetCBF[iResProp as usize] as usize + n_a + (n_b << 1);
    let engine = &mut *pCtx.sCabacDecEngine;
    let mut st = CabacState::load(engine);
    let res = st.decode_bin_branchy(pCtx.rbsp, &mut engine.pos, &mut pCtx.pCabacCtx[ctx_offset]);
    st.store(engine);
    let ui_cbp_bit = match res {
        Ok(b) => b,
        Err(err) => return err,
    };
    if ui_cbp_bit == 0 {
        pNonZeroCountCache[cur_nzc_idx] = 0;
        return ERR_NONE;
    }

    let count = if is_dc {
        *cbf_dc.get_mut(iCurrBlkXy as usize) |= 1 << iResProp;
        match parse_residual_block_cabac_dc_nonzero(
            iResProp,
            iMbResProperty,
            pScanTable,
            sTCoeff,
            uiQp,
            pCtx,
        ) {
            Ok(c) => c,
            Err(err) => return err,
        }
    } else {
        let custom = if pCtx.bUseScalingList {
            Some(&pCtx.pDequant_coeff_buffer4x4[iMbResProperty as usize][uiQp as usize])
        } else {
            None
        };
        match parse_residual_block_cabac_ac_nonzero(
            pCtx.rbsp,
            &mut *pCtx.sCabacDecEngine,
            &mut *pCtx.pCabacCtx,
            iResProp as usize,
            pScanTable,
            sTCoeff,
            &g_kuiDequantCoeff[uiQp as usize],
            custom,
        ) {
            Ok(c) => c,
            Err(err) => return err,
        }
    };
    pNonZeroCountCache[cur_nzc_idx] = count;
    ERR_NONE
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn parse_residual_blocks_cabac_ac_fallback(
    pNeighAvail: &SWelsNeighAvail,
    pNonZeroCountCache: &mut [u8; 48],
    base_idx: usize,
    num_quads: usize,
    quad_mask: u8,
    zero_quad_mask: u8,
    pScanTable: &[u8],
    iResProperty: i32,
    coeffs: &mut [i16],
    uiQp: u8,
    pCtx: &mut SliceCtx<'_>,
    iCurrBlkXy: i32,
    iMbWidth: i32,
    cbf_dc: &mut MbArray<u16>,
    mb_type: &MbArray<u32>,
) -> i32 {
    for q in 0..num_quads {
        let z_base = base_idx + q * 4;
        if (quad_mask & (1 << q)) != 0 {
            if (zero_quad_mask & (1 << q)) != 0 {
                coeffs[q * 64..(q + 1) * 64].fill(0);
            }
            for sub in 0..4 {
                let blk = q * 4 + sub;
                let ret = ParseResidualBlockCabac(
                    pNeighAvail,
                    pNonZeroCountCache,
                    (z_base + sub) as i32,
                    0,
                    pScanTable,
                    iResProperty,
                    &mut coeffs[blk * 16..],
                    uiQp,
                    pCtx,
                    iCurrBlkXy,
                    iMbWidth,
                    cbf_dc,
                    mb_type,
                );
                if ret != ERR_NONE {
                    return ret;
                }
            }
        } else {
            pNonZeroCountCache[g_kCacheNzcScanIdx[z_base] as usize] = 0;
            pNonZeroCountCache[g_kCacheNzcScanIdx[z_base + 2] as usize] = 0;
        }
    }
    ERR_NONE
}

/// Decodes `num_quads` 2x2 groups of non-DC 4x4 CABAC residual blocks in one call, keeping
/// `CabacState` (`range` and sentinel-tagged `offset`) in registers across all CBF bins and
/// nonzero blocks, and hoisting `mb_type`, `uiQp`, `scan`, and context-slice splitting once
/// per macroblock instead of once per 4x4 block.
#[repr(C, align(64))]
struct ZigzagScanMulRev([[u32; 16]; 52]);

const ZIGZAG_SCAN_16: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
const ZIGZAG_SCAN_16_REV: [u8; 16] = [15, 14, 11, 7, 10, 13, 12, 9, 6, 3, 2, 5, 8, 4, 1, 0];

const fn build_zigzag_scan_mul_rev() -> ZigzagScanMulRev {
    let mut out = [[0u32; 16]; 52];
    let mut qp = 0usize;
    while qp < 52 {
        let mut k = 0usize;
        while k < 16 {
            let s = ZIGZAG_SCAN_16[k] as usize;
            out[qp][15 - k] = ((s as u32) << 16) | (g_kuiDequantCoeff[qp][s & 0x07] as u32);
            k += 1;
        }
        qp += 1;
    }
    ZigzagScanMulRev(out)
}

/// Cache-line-aligned packed `(scan_pos << 16) | dequant_mul` table in reversed zigzag
/// order (`index = 15 - k`), shared by both full 16-coeff (`scan_start = 0`, `init_bit = 1 << 15`)
/// and 15-coeff AC (`scan_start = 1`, `init_bit = 1 << 14`) 4x4 CABAC residual blocks.
static SCAN_MUL_ZIGZAG_REV: ZigzagScanMulRev = build_zigzag_scan_mul_rev();

#[inline(always)]
fn quad_nzc_base(quad_idx: usize) -> usize {
    match quad_idx {
        0 => 9,
        1 => 11,
        2 => 25,
        3 => 27,
        4 => 14,
        _ => 38,
    }
}

/// `quad_cfg` packs `(base_idx & 0xff) | (num_quads << 8) | (quad_mask << 16) | (zero_quad_mask << 24)`.
/// `prop_qp` packs `(iResProperty & 0xffff) | ((uiQp as u32) << 16)`.
#[cfg_attr(all(target_arch = "x86_64", not(feature = "scalar")), cold)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn parse_residual_blocks_cabac_ac_baseline(
    pNeighAvail: &SWelsNeighAvail,
    pNonZeroCountCache: &mut [u8; 48],
    quad_cfg: u32,
    scan_start: usize,
    prop_qp: u32,
    coeffs: &mut [i16],
    curr_mb_type: u32,
    pCtx: &mut SliceCtx<'_>,
    iCurrBlkXy: i32,
    iMbWidth: i32,
    cbf_dc: &mut MbArray<u16>,
    mb_type: &MbArray<u32>,
) -> i32 {
    parse_residual_blocks_cabac_ac_body(
        pNeighAvail, pNonZeroCountCache, quad_cfg, scan_start, prop_qp, coeffs, curr_mb_type, pCtx,
        iCurrBlkXy, iMbWidth, cbf_dc, mb_type,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ParseResidualBlocksCabacAc(
    pNeighAvail: &SWelsNeighAvail,
    pNonZeroCountCache: &mut [u8; 48],
    quad_cfg: u32,
    scan_start: usize,
    prop_qp: u32,
    coeffs: &mut [i16],
    curr_mb_type: u32,
    pCtx: &mut SliceCtx<'_>,
    iCurrBlkXy: i32,
    iMbWidth: i32,
    cbf_dc: &mut MbArray<u16>,
    mb_type: &MbArray<u32>,
) -> i32 {
    #[cfg(all(target_arch = "x86_64", not(feature = "scalar")))]
    if let Some(tok) = crate::simd::tokens::Bmi2LzcntToken::try_fast_enabled() {
        return crate::simd::bmi2_dispatch::cabac_ac(
            pNeighAvail, pNonZeroCountCache, quad_cfg, scan_start, prop_qp, coeffs, curr_mb_type,
            pCtx, iCurrBlkXy, iMbWidth, cbf_dc, mb_type, tok,
        );
    }
    parse_residual_blocks_cabac_ac_baseline(
        pNeighAvail, pNonZeroCountCache, quad_cfg, scan_start, prop_qp, coeffs, curr_mb_type, pCtx,
        iCurrBlkXy, iMbWidth, cbf_dc, mb_type,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn parse_residual_blocks_cabac_ac_body(
    pNeighAvail: &SWelsNeighAvail,
    pNonZeroCountCache: &mut [u8; 48],
    quad_cfg: u32,
    scan_start: usize,
    prop_qp: u32,
    coeffs: &mut [i16],
    curr_mb_type: u32,
    pCtx: &mut SliceCtx<'_>,
    iCurrBlkXy: i32,
    iMbWidth: i32,
    cbf_dc: &mut MbArray<u16>,
    mb_type: &MbArray<u32>,
) -> i32 {
    let base_idx = (quad_cfg & 0xff) as usize;
    let num_quads = ((quad_cfg >> 8) & 0xff) as usize;
    let quad_mask = ((quad_cfg >> 16) & 0xff) as u8;
    let zero_quad_mask = (quad_cfg >> 24) as u8;
    let iResProperty = (prop_qp & 0xffff) as i32;
    let uiQp = ((prop_qp >> 16) & 0xff) as u8;

    let mut iMbResProperty: i32 = 0;
    let mut iResProp = iResProperty;
    GetMbResProperty(&mut iMbResProperty, &mut iResProp, false);

    let res = iResProp as usize;
    let any_pcm = curr_mb_type == MB_TYPE_INTRA_PCM
        || (pNeighAvail.iTopAvail != 0 && pNeighAvail.iTopType == MB_TYPE_INTRA_PCM)
        || (pNeighAvail.iLeftAvail != 0 && pNeighAvail.iLeftType == MB_TYPE_INTRA_PCM);
    let is_ac_cat = matches!(res, 2 | 3 | 5 | 9 | 10);
    let i1 = if res == 3 { 15usize } else { 14usize };
    let use_scaling = pCtx.bUseScalingList;
    if !is_ac_cat
        || any_pcm
        || (uiQp as usize) >= 52
        || (use_scaling && (iMbResProperty as usize) >= pCtx.pDequant_coeff_buffer4x4.len())
        || (base_idx & 3) != 0
        || base_idx + num_quads * 4 > 24
        || coeffs.len() < num_quads * 64
        || scan_start + i1 != 15
    {
        return parse_residual_blocks_cabac_ac_fallback(
            pNeighAvail,
            pNonZeroCountCache,
            base_idx,
            num_quads,
            quad_mask,
            zero_quad_mask,
            &ZIGZAG_SCAN_16[scan_start..],
            iResProperty,
            coeffs,
            uiQp,
            pCtx,
            iCurrBlkXy,
            iMbWidth,
            cbf_dc,
            mb_type,
        );
    }

    let is_intra = IS_INTRA(curr_mb_type) as usize;
    let q0 = base_idx >> 2;
    if use_scaling {
        return parse_residual_blocks_cabac_ac_scaled(
            pNonZeroCountCache,
            q0,
            num_quads,
            quad_mask,
            zero_quad_mask,
            res,
            i1,
            is_intra,
            scan_start,
            coeffs,
            &pCtx.pDequant_coeff_buffer4x4[iMbResProperty as usize][uiQp as usize],
            pCtx.rbsp,
            &mut *pCtx.pCabacCtx,
            &mut *pCtx.sCabacDecEngine,
        );
    }
    parse_residual_blocks_cabac_ac_impl::<false>(
        pNonZeroCountCache,
        q0,
        num_quads,
        quad_mask,
        zero_quad_mask,
        res,
        i1,
        is_intra,
        scan_start,
        coeffs,
        &SCAN_MUL_ZIGZAG_REV.0[uiQp as usize],
        &[0u32; 16],
        pCtx.rbsp,
        &mut *pCtx.pCabacCtx,
        &mut *pCtx.sCabacDecEngine,
    )
}

#[cfg_attr(all(target_arch = "x86_64", not(feature = "scalar")), cold)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn parse_residual_blocks_cabac_ac_scaled_fallback(
    pNonZeroCountCache: &mut [u8; 48],
    q0: usize,
    num_quads: usize,
    quad_mask: u8,
    zero_quad_mask: u8,
    res: usize,
    i1: usize,
    is_intra: usize,
    scan_start: usize,
    coeffs: &mut [i16],
    custom_dequant: &[u32; 16],
    cabac_win: &[u8],
    ctxs: &mut [SWelsCabacCtx; WELS_CONTEXT_COUNT],
    engine: &mut super::cabac_decoder::SWelsCabacDecEngine,
) -> i32 {
    parse_residual_blocks_cabac_ac_scaled_body(
        pNonZeroCountCache, q0, num_quads, quad_mask, zero_quad_mask, res, i1, is_intra,
        scan_start, coeffs, custom_dequant, cabac_win, ctxs, engine,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn parse_residual_blocks_cabac_ac_scaled(
    pNonZeroCountCache: &mut [u8; 48],
    q0: usize,
    num_quads: usize,
    quad_mask: u8,
    zero_quad_mask: u8,
    res: usize,
    i1: usize,
    is_intra: usize,
    scan_start: usize,
    coeffs: &mut [i16],
    custom_dequant: &[u32; 16],
    cabac_win: &[u8],
    ctxs: &mut [SWelsCabacCtx; WELS_CONTEXT_COUNT],
    engine: &mut super::cabac_decoder::SWelsCabacDecEngine,
) -> i32 {
    #[cfg(all(target_arch = "x86_64", not(feature = "scalar")))]
    if let Some(tok) = crate::simd::tokens::Bmi2LzcntToken::try_fast_enabled() {
        return crate::simd::bmi2_dispatch::cabac_ac_scaled_call(
            pNonZeroCountCache, q0, num_quads, quad_mask, zero_quad_mask, res, i1, is_intra,
            scan_start, coeffs, custom_dequant, cabac_win, ctxs, engine, tok,
        );
    }
    parse_residual_blocks_cabac_ac_scaled_fallback(
        pNonZeroCountCache, q0, num_quads, quad_mask, zero_quad_mask, res, i1, is_intra,
        scan_start, coeffs, custom_dequant, cabac_win, ctxs, engine,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn parse_residual_blocks_cabac_ac_scaled_body(
    pNonZeroCountCache: &mut [u8; 48],
    q0: usize,
    num_quads: usize,
    quad_mask: u8,
    zero_quad_mask: u8,
    res: usize,
    i1: usize,
    is_intra: usize,
    scan_start: usize,
    coeffs: &mut [i16],
    custom_dequant: &[u32; 16],
    cabac_win: &[u8],
    ctxs: &mut [SWelsCabacCtx; WELS_CONTEXT_COUNT],
    engine: &mut super::cabac_decoder::SWelsCabacDecEngine,
) -> i32 {
    assert!(
        matches!(res, 2 | 3 | 5 | 9 | 10)
            && (i1 == 14 || i1 == 15)
            && scan_start + i1 == 15
            && q0 + num_quads <= 6
            && coeffs.len() >= num_quads * 64
    );
    parse_residual_blocks_cabac_ac_impl::<true>(
        pNonZeroCountCache,
        q0,
        num_quads,
        quad_mask,
        zero_quad_mask,
        res,
        i1,
        is_intra,
        scan_start,
        coeffs,
        &SCAN_MUL_ZIGZAG_REV.0[0],
        custom_dequant,
        cabac_win,
        ctxs,
        engine,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn parse_residual_blocks_cabac_ac_impl<const SCALED: bool>(
    pNonZeroCountCache: &mut [u8; 48],
    q0: usize,
    num_quads: usize,
    quad_mask: u8,
    zero_quad_mask: u8,
    res: usize,
    i1: usize,
    is_intra: usize,
    scan_start: usize,
    coeffs: &mut [i16],
    scan_mul_rev: &[u32; 16],
    custom_dequant: &[u32; 16],
    cabac_win: &[u8],
    ctxs: &mut [SWelsCabacCtx; WELS_CONTEXT_COUNT],
    engine: &mut super::cabac_decoder::SWelsCabacDecEngine,
) -> i32 {
    const _: () = {
        assert!(g_kMaxPos[2] == 14 && g_kMaxPos[3] == 15 && g_kMaxPos[5] == 14 && g_kMaxPos[9] == 14 && g_kMaxPos[10] == 14);
        assert!(g_kMaxC2[2] == 4 && g_kMaxC2[3] == 4 && g_kMaxC2[5] == 4 && g_kMaxC2[9] == 4 && g_kMaxC2[10] == 4);
        assert!(g_kBlockCat2CtxOffsetCBF[2] == 4 && g_kBlockCat2CtxOffsetMap[2] == 15 && g_kBlockCat2CtxOffsetLast[2] == 15 && g_kBlockCat2CtxOffsetOne[2] == 10);
        assert!(g_kBlockCat2CtxOffsetCBF[3] == 8 && g_kBlockCat2CtxOffsetMap[3] == 29 && g_kBlockCat2CtxOffsetLast[3] == 29 && g_kBlockCat2CtxOffsetOne[3] == 20);
        assert!(g_kBlockCat2CtxOffsetCBF[5] == 16 && g_kBlockCat2CtxOffsetMap[5] == 47 && g_kBlockCat2CtxOffsetLast[5] == 47 && g_kBlockCat2CtxOffsetOne[5] == 39);
        assert!(g_kBlockCat2CtxOffsetCBF[9] == 16 && g_kBlockCat2CtxOffsetMap[9] == 47 && g_kBlockCat2CtxOffsetLast[9] == 47 && g_kBlockCat2CtxOffsetOne[9] == 39);
        assert!(g_kBlockCat2CtxOffsetCBF[10] == 16 && g_kBlockCat2CtxOffsetMap[10] == 47 && g_kBlockCat2CtxOffsetLast[10] == 47 && g_kBlockCat2CtxOffsetOne[10] == 39);
    };

    debug_assert_eq!(scan_start + i1, 15);
    let _ = scan_start;
    const _: () = {
        let mut k = 0;
        while k < 16 {
            assert!(ZIGZAG_SCAN_16_REV[k] == ZIGZAG_SCAN_16[15 - k]);
            k += 1;
        }
    };
    let (cbf_off, map_off, one_off) = match res {
        2 => (NEW_CTX_OFFSET_CBF as usize + 4, 15usize, 10usize),
        3 => (NEW_CTX_OFFSET_CBF as usize + 8, 29usize, 20usize),
        _ => (NEW_CTX_OFFSET_CBF as usize + 16, 47usize, 39usize),
    };

    let (cbf_region, rest) = ctxs.split_at_mut(NEW_CTX_OFFSET_MAP as usize);
    let (map_region, rest) = rest.split_at_mut((NEW_CTX_OFFSET_LAST - NEW_CTX_OFFSET_MAP) as usize);
    let (last_region, rest) = rest.split_at_mut((NEW_CTX_OFFSET_ONE - NEW_CTX_OFFSET_LAST) as usize);
    let cbf_ctx: &mut [SWelsCabacCtx; 4] = (&mut cbf_region[cbf_off..cbf_off + 4]).try_into().unwrap();
    let map_ctx = &mut map_region[map_off..map_off + i1];
    let last_ctx = &mut last_region[map_off..map_off + i1];
    let (one_slice, abs_slice) = rest[one_off..one_off + 10].split_at_mut(5);
    let one_ctx: &mut [SWelsCabacCtx; 5] = one_slice.try_into().unwrap();
    let abs_ctx: &mut [SWelsCabacCtx; 5] = abs_slice.try_into().unwrap();

    let mut st = CabacState::load(engine);
    let pos = &mut engine.pos;

    for (q, quad_slice) in (0..num_quads).zip(coeffs.chunks_exact_mut(64)) {
        let nzc_base = quad_nzc_base(q0 + q);
        if (quad_mask & (1 << q)) == 0 {
            pNonZeroCountCache[nzc_base] = 0;
            pNonZeroCountCache[nzc_base + 8] = 0;
            continue;
        }
        let zero_quad = (zero_quad_mask & (1 << q)) != 0;
        let quad_coeffs: &mut [i16; 64] = quad_slice.try_into().unwrap();
        let qn: &mut [u8; 18] = (&mut pNonZeroCountCache[nzc_base - 8..nzc_base + 10])
            .try_into()
            .unwrap();
        for sub in 0..4usize {
            let off = (sub & 1) | ((sub & 2) << 2);
            let top_nzc = qn[off];
            let left_nzc = qn[off + 7];
            let nb = std::hint::select_unpredictable(
                top_nzc == 0xff,
                is_intra,
                (top_nzc != 0) as usize,
            );
            let na = std::hint::select_unpredictable(
                left_nzc == 0xff,
                is_intra,
                (left_nzc != 0) as usize,
            );
            let cbf_bit = match st.decode_bin_branchy(cabac_win, pos, &mut cbf_ctx[(na + (nb << 1)) & 3]) {
                Ok(b) => b,
                Err(err) => {
                    st.store(engine);
                    return err;
                }
            };
            if cbf_bit == 0 {
                if zero_quad {
                    quad_coeffs[sub * 16] = 0;
                }
                qn[off + 8] = 0;
                continue;
            }

            // Pack nonzero coefficient count in bits 16..24 (avoiding a 16-insn software
            // popcount on baseline x86-64 without +popcnt) and reverse-zigzag bitmask in 0..16.
            let mut rev_mask: u32 = 0;
            let mut reached_end = true;
            for (i, (mc, lc)) in map_ctx.iter_mut().zip(last_ctx.iter_mut()).enumerate() {
                let sig = match st.decode_bin_branchy(cabac_win, pos, mc) {
                    Ok(b) => b,
                    Err(err) => {
                        st.store(engine);
                        return err;
                    }
                };
                if sig != 0 {
                    rev_mask += (1u32 << (i1 - i)) | 0x1_0000;
                    let last = match st.decode_bin_branchy(cabac_win, pos, lc) {
                        Ok(b) => b,
                        Err(err) => {
                            st.store(engine);
                            return err;
                        }
                    };
                    if last != 0 {
                        reached_end = false;
                        break;
                    }
                }
            }
            if reached_end {
                rev_mask += 0x1_0001;
            }

            // `pNonZeroCountCache` is a per-MB scratch array discarded on error returns, so
            // storing the nonzero count now frees its spill slot across the level loop.
            qn[off + 8] = (rev_mask >> 16) as u8;
            rev_mask &= 0xffff;
            let coeff: &mut [i16; 16] = (&mut quad_coeffs[sub * 16..sub * 16 + 16])
                .try_into()
                .unwrap();
            if zero_quad {
                coeff.fill(0);
            }
            let mut c1: usize = 1;
            let mut c2: usize = 0;
            loop {
                let r = (rev_mask.trailing_zeros() & 15) as usize;
                rev_mask &= rev_mask.wrapping_sub(1);
                let gt1 = match st.decode_bin_branchy_with::<true>(cabac_win, pos, &mut one_ctx[c1.min(4)]) {
                    Ok(b) => b,
                    Err(err) => {
                        st.store(engine);
                        return err;
                    }
                };
                let mut sig_val: i32 = 1 + gt1 as i32;
                if sig_val == 2 {
                    let extra = match st.decode_ueg_level(cabac_win, pos, &mut abs_ctx[c2.min(4)]) {
                        Ok(v) => v,
                        Err(err) => {
                            st.store(engine);
                            return err;
                        }
                    };
                    sig_val += extra as i32;
                    c2 = (c2 + 1).min(4);
                    c1 = 0;
                } else if c1 != 0 {
                    c1 = (c1 + 1).min(4);
                }
                sig_val = st.decode_bypass_prefilled_signed(sig_val);
                if SCALED {
                    let scan_idx = (ZIGZAG_SCAN_16_REV[r] & 15) as usize;
                    let mul = custom_dequant[scan_idx] as i64;
                    coeff[scan_idx] = (((sig_val as i64 * mul) + 8) >> 4) as i16;
                } else {
                    let packed = scan_mul_rev[r];
                    let scan_idx = ((packed >> 16) & 15) as usize;
                    let mul = (packed as u16) as i32;
                    coeff[scan_idx] = sig_val.wrapping_mul(mul) as i16;
                }
                if rev_mask == 0 {
                    break;
                }
            }
        }
    }

    st.store(engine);
    ERR_NONE
}

/// Decodes both Cb and Cr 2x2 chroma DC CABAC blocks in one call, keeping `CabacState` in
/// registers across both CBF bins and zeroing a plane's 64 `i16` coefficients only when its
/// DC CBF is nonzero (otherwise clearing just the four DC slots `0, 16, 32, 48` checked by
/// `idct_four_res_add_pred`). Returns a 2-bit mask of planes whose 64-entry buffer was zeroed.
#[cfg_attr(all(target_arch = "x86_64", not(feature = "scalar")), cold)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn parse_residual_blocks_cabac_chroma_dc_fallback(
    pNeighAvail: &SWelsNeighAvail,
    pNonZeroCountCache: &mut [u8; 48],
    is_intra: bool,
    chroma_qp: [u8; 2],
    chroma_coeffs: &mut [i16; 128],
    pCtx: &mut SliceCtx<'_>,
    iCurrBlkXy: i32,
    iMbWidth: i32,
    cbf_dc: &mut MbArray<u16>,
) -> Result<u8, i32> {
    parse_residual_blocks_cabac_chroma_dc_body(
        pNeighAvail, pNonZeroCountCache, is_intra, chroma_qp, chroma_coeffs, pCtx, iCurrBlkXy,
        iMbWidth, cbf_dc,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ParseResidualBlocksCabacChromaDc(
    pNeighAvail: &SWelsNeighAvail,
    pNonZeroCountCache: &mut [u8; 48],
    is_intra: bool,
    chroma_qp: [u8; 2],
    chroma_coeffs: &mut [i16; 128],
    pCtx: &mut SliceCtx<'_>,
    iCurrBlkXy: i32,
    iMbWidth: i32,
    cbf_dc: &mut MbArray<u16>,
) -> Result<u8, i32> {
    #[cfg(all(target_arch = "x86_64", not(feature = "scalar")))]
    if let Some(tok) = crate::simd::tokens::Bmi2LzcntToken::try_fast_enabled() {
        return crate::simd::bmi2_dispatch::cabac_chroma_dc(
            pNeighAvail, pNonZeroCountCache, is_intra, chroma_qp, chroma_coeffs, pCtx, iCurrBlkXy,
            iMbWidth, cbf_dc, tok,
        );
    }
    parse_residual_blocks_cabac_chroma_dc_fallback(
        pNeighAvail, pNonZeroCountCache, is_intra, chroma_qp, chroma_coeffs, pCtx, iCurrBlkXy,
        iMbWidth, cbf_dc,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn parse_residual_blocks_cabac_chroma_dc_body(
    pNeighAvail: &SWelsNeighAvail,
    pNonZeroCountCache: &mut [u8; 48],
    is_intra: bool,
    chroma_qp: [u8; 2],
    chroma_coeffs: &mut [i16; 128],
    pCtx: &mut SliceCtx<'_>,
    iCurrBlkXy: i32,
    iMbWidth: i32,
    cbf_dc: &mut MbArray<u16>,
) -> Result<u8, i32> {
    let mb_xy = iCurrBlkXy as usize;
    let mb_w = iMbWidth as usize;
    let cbf_s = cbf_dc.as_mut_slice();
    assert!(mb_xy < cbf_s.len());
    let (cbf_prev, cbf_tail) = cbf_s.split_at_mut(mb_xy);
    let cur_cbf = &mut cbf_tail[0];
    let top_avail = pNeighAvail.iTopAvail != 0;
    let left_avail = pNeighAvail.iLeftAvail != 0;
    let top_pcm = pNeighAvail.iTopType == MB_TYPE_INTRA_PCM;
    let left_pcm = pNeighAvail.iLeftType == MB_TYPE_INTRA_PCM;
    let top_cbf = if top_avail && !top_pcm {
        mb_w.checked_sub(1)
            .and_then(|w1| mb_xy.checked_sub(w1 + 1))
            .map_or(0, |i| cbf_prev[i])
    } else {
        0
    };
    let left_cbf = if left_avail && !left_pcm {
        mb_xy.checked_sub(1).map_or(0, |i| cbf_prev[i])
    } else {
        0
    };
    let (dq0, dq1, shift) = if !pCtx.bUseScalingList {
        (
            g_kuiDequantCoeff[chroma_qp[0] as usize][0] as i64,
            g_kuiDequantCoeff[chroma_qp[1] as usize][0] as i64,
            1u32,
        )
    } else {
        let base = if is_intra { 1usize } else { 4usize };
        (
            pCtx.pDequant_coeff_buffer4x4[base][chroma_qp[0] as usize][0] as i64,
            pCtx.pDequant_coeff_buffer4x4[base + 1][chroma_qp[1] as usize][0] as i64,
            5u32,
        )
    };
    let dqs = [dq0, dq1];
    let cabac_win = pCtx.rbsp;
    let ctxs = &mut *pCtx.pCabacCtx;
    let (cbf_region, rest) = ctxs.split_at_mut(NEW_CTX_OFFSET_MAP as usize);
    let (map_region, rest) = rest.split_at_mut((NEW_CTX_OFFSET_LAST - NEW_CTX_OFFSET_MAP) as usize);
    let (last_region, rest) = rest.split_at_mut((NEW_CTX_OFFSET_ONE - NEW_CTX_OFFSET_LAST) as usize);
    let cbf_base = NEW_CTX_OFFSET_CBF as usize + 12;
    let cbf_ctx: &mut [SWelsCabacCtx; 4] = (&mut cbf_region[cbf_base..cbf_base + 4])
        .try_into()
        .unwrap();
    let map_ctx: &mut [SWelsCabacCtx; 3] = (&mut map_region[44..47]).try_into().unwrap();
    let last_ctx: &mut [SWelsCabacCtx; 3] = (&mut last_region[44..47]).try_into().unwrap();
    let (one_slice, abs_slice) = rest[30..40].split_at_mut(5);
    let one_ctx: &mut [SWelsCabacCtx; 5] = one_slice.try_into().unwrap();
    let abs_ctx: &mut [SWelsCabacCtx; 5] = abs_slice.try_into().unwrap();

    let engine = &mut *pCtx.sCabacDecEngine;
    let mut st = CabacState::load(engine);
    let pos = &mut engine.pos;
    let intra_bit = is_intra as usize;
    let mut dc_mask = 0u8;
    let mut new_cbf_bits = 0u16;

    macro_rules! bail_err {
        ($err:expr) => {{
            if new_cbf_bits != 0 {
                *cur_cbf |= new_cbf_bits;
            }
            st.store(engine);
            return Err($err);
        }};
    }

    for plane in 0..2usize {
        let res_prop = (CHROMA_DC_U as usize) + plane;
        let nb = if top_avail {
            (top_pcm || ((top_cbf >> res_prop) & 1) != 0) as usize
        } else {
            intra_bit
        };
        let na = if left_avail {
            (left_pcm || ((left_cbf >> res_prop) & 1) != 0) as usize
        } else {
            intra_bit
        };
        let cur_nzc_idx = g_kCacheNzcScanIdx[16 + plane * 4] as usize;
        let plane_coeff = &mut chroma_coeffs[plane * 64..plane * 64 + 64];
        let cbf_bit = match st.decode_bin_branchy(cabac_win, pos, &mut cbf_ctx[(na + (nb << 1)) & 3]) {
            Ok(b) => b,
            Err(err) => bail_err!(err),
        };
        if cbf_bit == 0 {
            plane_coeff[0] = 0;
            plane_coeff[16] = 0;
            plane_coeff[32] = 0;
            plane_coeff[48] = 0;
            pNonZeroCountCache[cur_nzc_idx] = 0;
            continue;
        }
        new_cbf_bits |= 1u16 << res_prop;
        dc_mask |= 1u8 << plane;

        let mut rev_mask: u32 = 0;
        let mut reached_end = true;
        for i in 0..3usize {
            let sig = match st.decode_bin_branchy(cabac_win, pos, &mut map_ctx[i]) {
                Ok(b) => b,
                Err(err) => bail_err!(err),
            };
            if sig != 0 {
                rev_mask |= 1u32 << (3 - i);
                let last = match st.decode_bin_branchy(cabac_win, pos, &mut last_ctx[i]) {
                    Ok(b) => b,
                    Err(err) => bail_err!(err),
                };
                if last != 0 {
                    reached_end = false;
                    break;
                }
            }
        }
        if reached_end {
            rev_mask |= 1;
        }

        let mut dc = [0i32; 4];
        let mut c1: usize = 1;
        let mut c2: usize = 0;
        let mut count: u8 = 0;
        loop {
            let r = (rev_mask.trailing_zeros() & 3) as usize;
            rev_mask &= rev_mask.wrapping_sub(1);
            count += 1;
            let gt1 = match st.decode_bin_branchy_with::<true>(cabac_win, pos, &mut one_ctx[c1.min(4)]) {
                Ok(b) => b,
                Err(err) => bail_err!(err),
            };
            let mut sig_val: i32 = 1 + gt1 as i32;
            if sig_val == 2 {
                let extra = match st.decode_ueg_level(cabac_win, pos, &mut abs_ctx[c2.min(3)]) {
                    Ok(v) => v,
                    Err(err) => bail_err!(err),
                };
                sig_val += extra as i32;
                c2 = (c2 + 1).min(3);
                c1 = 0;
            } else if c1 != 0 {
                c1 = (c1 + 1).min(4);
            }
            dc[3 - r] = st.decode_bypass_prefilled_signed(sig_val);
            if rev_mask == 0 {
                break;
            }
        }
        let h = super::parse_mb_syn_cavlc::WelsChromaDcIdct(&dc);
        let dq = dqs[plane];
        plane_coeff.fill(0);
        for k in 0..4usize {
            plane_coeff[k * 16] = (h[k].wrapping_mul(dq) >> shift) as i16;
        }
        pNonZeroCountCache[cur_nzc_idx] = count;
    }

    if new_cbf_bits != 0 {
        *cur_cbf |= new_cbf_bits;
    }
    st.store(engine);
    Ok(dc_mask)
}

#[cold]
#[inline(never)]
pub fn ParseIPCMInfoCabac(
    pCtx: &mut SliceCtx<'_>,
    pBsAux: &mut BsReader,
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
) -> i32 {
    let iDstStrideLuma = pDec.linesize(0);
    let iDstStrideChroma = pDec.linesize(1);
    let iMbX = pCurDqLayer.iMbX;
    let iMbY = pCurDqLayer.iMbY;
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;

    let iMbOffsetLuma = (iMbX + iMbY * iDstStrideLuma) << 4;
    let iMbOffsetChroma = (iMbX + iMbY * iDstStrideChroma) << 3;

    *pDec.pMbType.get_mut(iMbXy) = MB_TYPE_INTRA_PCM;
    RestoreCabacDecEngineToBS(&mut *pCtx.sCabacDecEngine, pBsAux);

    let iBytesLeft = pBsAux.cursor.len() as isize - pBsAux.cursor.pos() as isize;
    if iBytesLeft < 384 {
        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_CABAC_NO_BS_TO_READ);
    }
    let iPcmStart = pBsAux.cursor.pos();
    if !pCtx.bParseOnly {
        let src: &[u8; 384] = (&pCtx.sRawData.window_from(pBsAux.start)
            [iPcmStart..iPcmStart + 384])
            .try_into()
            .unwrap();
        let mut s = 0usize;
        for (plane_idx, rows, width, stride, mb_offset) in [
            (
                0usize,
                16usize,
                16usize,
                iDstStrideLuma as usize,
                iMbOffsetLuma as usize,
            ),
            (1, 8, 8, iDstStrideChroma as usize, iMbOffsetChroma as usize),
            (2, 8, 8, iDstStrideChroma as usize, iMbOffsetChroma as usize),
        ] {
            let base = pDec.plane(plane_idx).origin() + mb_offset;
            let dst = pDec.plane_mut(plane_idx).as_mut_slice();
            assert!(
                stride >= width
                    && base <= dst.len()
                    && (rows - 1)
                        .checked_mul(stride)
                        .and_then(|n| n.checked_add(width))
                        .is_some_and(|n| n <= dst.len() - base)
            );
            for (row_dst, row_src) in dst[base..]
                .chunks_mut(stride)
                .take(rows)
                .zip(src[s..s + rows * width].chunks_exact(width))
            {
                row_dst[..width].copy_from_slice(row_src);
            }
            s += rows * width;
        }
    }

    pBsAux.cursor.set_pos(iPcmStart + 384);

    let lqp = pCurDqLayer.grid.luma_qp.as_mut_slice();
    let cqp = pCurDqLayer.grid.chroma_qp.as_mut_slice();
    let nzc = pCurDqLayer.grid.nzc.as_mut_slice();
    assert!(iMbXy < lqp.len() && iMbXy < cqp.len() && iMbXy < nzc.len());
    lqp[iMbXy] = 0;
    cqp[iMbXy] = [0, 0];
    nzc[iMbXy].fill(16);

    let (buf, cursor) = pBsAux.split(pCtx.sRawData);
    let mut err = InitReadBits(buf, cursor, 1);
    if err != ERR_NONE {
        return err;
    }
    err = InitCabacDecEngineFromBS(&mut *pCtx.sCabacDecEngine, pBsAux, pCtx.sRawData);
    if err != ERR_NONE {
        return err;
    }

    ERR_NONE
}

#[cfg(test)]
mod inter_2part_tests {
    use super::*;
    use crate::decoder::mv_pred::{PredInter8x16Mv, PredInter16x8Mv};

    #[test]
    fn mvd_ctx_incs_thresholds() {
        assert_eq!(mvd_ctx_incs(-1, [100, 100], -2, [50, 50]), (0, 0));
        assert_eq!(mvd_ctx_incs(0, [-2, 3], -1, [99, 99]), (0, 1));
        assert_eq!(mvd_ctx_incs(0, [16, -16], 1, [-16, 17]), (1, 2));
        assert_eq!(mvd_ctx_incs(0, [0, 32], 0, [3, 0]), (1, 1));
    }

    #[test]
    fn load_and_pred_2part_match_reference_pred_mv() {
        let mut na = SWelsNeighAvail {
            iLeftAvail: 1,
            iLeftType: MB_TYPE_16x16,
            iTopAvail: 1,
            iTopType: MB_TYPE_16x16,
            iRightTopAvail: 1,
            iRightTopType: MB_TYPE_16x16,
            iLeftTopAvail: 1,
            iLeftTopType: MB_TYPE_INTRA4x4,
            ..Default::default()
        };

        let mb_w = 3usize;
        let mb_xy = 4usize; // (x=1, y=1)
        let mut ref_p = vec![[REF_NOT_AVAIL; 16]; 6];
        let mut mv_p = vec![[[0i16; 2]; 16]; 6];
        let mut mvd_p = vec![[[0i16; 2]; 16]; 6];

        // left = 3, top = 1, rt = 2, lt = 0 (intra -> REF_NOT_IN_LIST)
        ref_p[3][3] = 0; mv_p[3][3] = [10, -4]; mvd_p[3][3] = [1, -2];
        ref_p[3][7] = 2; mv_p[3][7] = [-8, 12];
        ref_p[3][11] = 1; mv_p[3][11] = [6, 2]; mvd_p[3][11] = [4, 0];
        ref_p[1][12] = 1; mv_p[1][12] = [20, 8]; mvd_p[1][12] = [3, 30];
        ref_p[1][13] = 0; mv_p[1][13] = [-2, 14];
        ref_p[1][14] = 2; mv_p[1][14] = [12, -6]; mvd_p[1][14] = [0, 5];
        ref_p[2][12] = 0; mv_p[2][12] = [-16, 4];
        ref_p[0][15] = 3; mv_p[0][15] = [99, 99]; // ignored because lt is intra

        for (rt_avail, top_avail) in [(0, 1), (1, 1), (0, 0)] {
            na.iRightTopAvail = rt_avail;
            na.iTopAvail = top_avail;
            let mut ref_cache = [[REF_NOT_AVAIL; 30]; LIST_A];
            let mut mv_cache = [[[0i16; 2]; 30]; LIST_A];
            ref_cache[0][0] = REF_NOT_IN_LIST;
            ref_cache[0][6] = 0; mv_cache[0][6] = [10, -4];
            ref_cache[0][12] = 2; mv_cache[0][12] = [-8, 12];
            ref_cache[0][18] = 1; mv_cache[0][18] = [6, 2];
            if top_avail != 0 {
                ref_cache[0][1] = 1; mv_cache[0][1] = [20, 8];
                ref_cache[0][2] = 0; mv_cache[0][2] = [-2, 14];
                ref_cache[0][3] = 2; mv_cache[0][3] = [12, -6];
            }
            if rt_avail != 0 {
                ref_cache[0][5] = 0; mv_cache[0][5] = [-16, 4];
            }

            let n16 = load_neigh_2part(&na, &ref_p[..mb_xy], &mv_p[..mb_xy], &mvd_p[..mb_xy], mb_xy, mb_w, true);
            let n8 = load_neigh_2part(&na, &ref_p[..mb_xy], &mv_p[..mb_xy], &mvd_p[..mb_xy], mb_xy, mb_w, false);
            for r0 in 0i8..=3 {
                let mut ref_mvp = [0i16; 2];
                PredInter16x8Mv(&mv_cache, &ref_cache, 0, 0, r0, &mut ref_mvp);
                assert_eq!(pred_mv_2part(&n16, true, 0, 0, [0, 0], r0), ref_mvp);
                PredInter8x16Mv(&mv_cache, &ref_cache, 0, 0, r0, &mut ref_mvp);
                assert_eq!(pred_mv_2part(&n8, false, 0, 0, [0, 0], r0), ref_mvp);

                let mv0 = [7, -11];
                ref_cache[0][13] = r0; mv_cache[0][13] = mv0;
                ref_cache[0][8] = r0; mv_cache[0][8] = mv0;
                for r1 in 0i8..=3 {
                    PredInter16x8Mv(&mv_cache, &ref_cache, 0, 8, r1, &mut ref_mvp);
                    assert_eq!(pred_mv_2part(&n16, true, 1, r0, mv0, r1), ref_mvp);
                    PredInter8x16Mv(&mv_cache, &ref_cache, 0, 4, r1, &mut ref_mvp);
                    assert_eq!(pred_mv_2part(&n8, false, 1, r0, mv0, r1), ref_mvp);
                }
            }
        }
    }
}
