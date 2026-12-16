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
    CabacState, DecodeBinCabac, DecodeTerminateCabac, DecodeUnaryBinCabac,
    InitCabacDecEngineFromBS, RestoreCabacDecEngineToBS, SWelsCabacCtx, WELS_CONTEXT_COUNT,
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
    FillSpatialDirect8x8Mv, FillTemporalDirect8x8Mv, PredInter8x16Mv, PredInter16x8Mv, PredMv,
    SubMbType, Update8x8RefIdx, UpdateP8x16MotionInfo, UpdateP16x8MotionInfo,
    UpdateP16x16MotionInfo,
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

#[inline]
pub fn DecodeCabacIntraMbType(
    pCtx: &mut SliceCtx<'_>,
    _pNeighAvail: &SWelsNeighAvail,
    ctx_base: i32,
) -> u32 {
    let mut uiCode: u32 = 0;
    let cabac_win = pCtx.rbsp;
    let pBinCtx = ctx_base as usize;

    if DecodeBinCabac(
        cabac_win,
        &mut *pCtx.sCabacDecEngine,
        &mut pCtx.pCabacCtx[pBinCtx],
        &mut uiCode,
    ) != ERR_NONE
    {
        return 0;
    }
    if uiCode == 0 {
        return 0; // I4x4
    }

    if DecodeTerminateCabac(cabac_win, &mut *pCtx.sCabacDecEngine, &mut uiCode) != ERR_NONE {
        return 0;
    }
    if uiCode != 0 {
        return 25; // PCM
    }

    let mut uiMbType: u32 = 1; // I16x16
    DecodeBinCabac(
        cabac_win,
        &mut *pCtx.sCabacDecEngine,
        &mut pCtx.pCabacCtx[pBinCtx + 1],
        &mut uiCode,
    );
    uiMbType += 12 * uiCode;

    DecodeBinCabac(
        cabac_win,
        &mut *pCtx.sCabacDecEngine,
        &mut pCtx.pCabacCtx[pBinCtx + 2],
        &mut uiCode,
    );
    if uiCode != 0 {
        DecodeBinCabac(
            cabac_win,
            &mut *pCtx.sCabacDecEngine,
            &mut pCtx.pCabacCtx[pBinCtx + 2],
            &mut uiCode,
        );
        uiMbType += 4 + 4 * uiCode;
    }
    DecodeBinCabac(
        cabac_win,
        &mut *pCtx.sCabacDecEngine,
        &mut pCtx.pCabacCtx[pBinCtx + 3],
        &mut uiCode,
    );
    uiMbType += 2 * uiCode;
    DecodeBinCabac(
        cabac_win,
        &mut *pCtx.sCabacDecEngine,
        &mut pCtx.pCabacCtx[pBinCtx + 3],
        &mut uiCode,
    );
    uiMbType += uiCode;
    uiMbType
}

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

pub fn UpdateP16x16MvdCabac(pCurDqLayer: &mut DqLayerState, pMvd: &[i16; 2], iListIdx: i8) {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let [mvd_x, mvd_y] = *pMvd;
    let pMvdTarget = pCurDqLayer.grid.mvd[iListIdx as usize].get_mut(iMbXy);
    for i in 0..16 {
        pMvdTarget[i] = [mvd_x, mvd_y];
    }
}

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
    let cabac_win = pCtx.rbsp;
    *uiBinVal = 0;
    let err = DecodeTerminateCabac(cabac_win, &mut *pCtx.sCabacDecEngine, &mut *(uiBinVal));
    if err != ERR_NONE {
        return err;
    }
    ERR_NONE
}

#[inline(always)]
pub fn ParseSkipFlagCabac(
    pCtx: &mut SliceCtx<'_>,
    pNeighAvail: &SWelsNeighAvail,
    uiSkip: &mut u32,
) -> i32 {
    let cabac_win = pCtx.rbsp;
    *uiSkip = 0;
    let mut iCtxInc: i32 = NEW_CTX_OFFSET_SKIP;
    iCtxInc += ((pNeighAvail.iLeftAvail != 0 && !IS_SKIP(pNeighAvail.iLeftType)) as i32)
        + ((pNeighAvail.iTopAvail != 0 && !IS_SKIP(pNeighAvail.iTopType)) as i32);
    if pCtx.eSliceType == EWelsSliceType::B_SLICE {
        iCtxInc += 13;
    }
    let pBinCtx = iCtxInc as usize;
    let err = DecodeBinCabac(
        cabac_win,
        &mut *pCtx.sCabacDecEngine,
        &mut pCtx.pCabacCtx[pBinCtx],
        &mut *(uiSkip),
    );
    if err != ERR_NONE {
        return err;
    }
    ERR_NONE
}

#[inline]
pub fn ParseMBTypeISliceCabac(
    pCtx: &mut SliceCtx<'_>,
    pNeighAvail: &SWelsNeighAvail,
    uiBinVal: &mut u32,
) -> i32 {
    let mut uiCode: u32 = 0;
    *uiBinVal = 0;
    let cabac_win = pCtx.rbsp;
    let pBinCtx = NEW_CTX_OFFSET_MB_TYPE_I as usize;

    let iIdxA = (pNeighAvail.iLeftAvail != 0
        && (pNeighAvail.iLeftType != MB_TYPE_INTRA4x4 && pNeighAvail.iLeftType != MB_TYPE_INTRA8x8))
        as i32;
    let iIdxB = (pNeighAvail.iTopAvail != 0
        && (pNeighAvail.iTopType != MB_TYPE_INTRA4x4 && pNeighAvail.iTopType != MB_TYPE_INTRA8x8))
        as i32;
    let iCtxInc = iIdxA + iIdxB;

    let mut err = DecodeBinCabac(
        cabac_win,
        &mut *pCtx.sCabacDecEngine,
        &mut pCtx.pCabacCtx[pBinCtx + iCtxInc as usize],
        &mut uiCode,
    );
    if err != ERR_NONE {
        return err;
    }
    *uiBinVal = uiCode;

    if *uiBinVal != 0 {
        err = DecodeTerminateCabac(cabac_win, &mut *pCtx.sCabacDecEngine, &mut uiCode);
        if err != ERR_NONE {
            return err;
        }
        if uiCode == 1 {
            *uiBinVal = 25; // I_PCM
        } else {
            err = DecodeBinCabac(
                cabac_win,
                &mut *pCtx.sCabacDecEngine,
                &mut pCtx.pCabacCtx[pBinCtx + 3],
                &mut uiCode,
            );
            if err != ERR_NONE {
                return err;
            }
            *uiBinVal = 1 + uiCode * 12;

            err = DecodeBinCabac(
                cabac_win,
                &mut *pCtx.sCabacDecEngine,
                &mut pCtx.pCabacCtx[pBinCtx + 4],
                &mut uiCode,
            );
            if err != ERR_NONE {
                return err;
            }
            if uiCode != 0 {
                err = DecodeBinCabac(
                    cabac_win,
                    &mut *pCtx.sCabacDecEngine,
                    &mut pCtx.pCabacCtx[pBinCtx + 5],
                    &mut uiCode,
                );
                if err != ERR_NONE {
                    return err;
                }
                *uiBinVal += 4;
                if uiCode != 0 {
                    *uiBinVal += 4;
                }
            }

            err = DecodeBinCabac(
                cabac_win,
                &mut *pCtx.sCabacDecEngine,
                &mut pCtx.pCabacCtx[pBinCtx + 6],
                &mut uiCode,
            );
            if err != ERR_NONE {
                return err;
            }
            *uiBinVal += uiCode << 1;

            err = DecodeBinCabac(
                cabac_win,
                &mut *pCtx.sCabacDecEngine,
                &mut pCtx.pCabacCtx[pBinCtx + 7],
                &mut uiCode,
            );
            if err != ERR_NONE {
                return err;
            }
            *uiBinVal += uiCode;
        }
    }
    ERR_NONE
}

#[inline]
pub fn ParseMBTypePSliceCabac(
    pCtx: &mut SliceCtx<'_>,
    _pNeighAvail: &SWelsNeighAvail,
    uiMbType: &mut u32,
) -> i32 {
    let mut uiCode: u32 = 0;
    *uiMbType = 0;
    let cabac_win = pCtx.rbsp;
    let pBinCtx = NEW_CTX_OFFSET_SKIP as usize;

    let mut err = DecodeBinCabac(
        cabac_win,
        &mut *pCtx.sCabacDecEngine,
        &mut pCtx.pCabacCtx[pBinCtx + 3],
        &mut uiCode,
    );
    if err != ERR_NONE {
        return err;
    }

    if uiCode != 0 {
        err = DecodeBinCabac(
            cabac_win,
            &mut *pCtx.sCabacDecEngine,
            &mut pCtx.pCabacCtx[pBinCtx + 6],
            &mut uiCode,
        );
        if err != ERR_NONE {
            return err;
        }
        if uiCode != 0 {
            err = DecodeTerminateCabac(cabac_win, &mut *pCtx.sCabacDecEngine, &mut uiCode);
            if err != ERR_NONE {
                return err;
            }
            if uiCode != 0 {
                *uiMbType = 30; // MB_TYPE_INTRA_PCM
                return ERR_NONE;
            }

            err = DecodeBinCabac(
                cabac_win,
                &mut *pCtx.sCabacDecEngine,
                &mut pCtx.pCabacCtx[pBinCtx + 7],
                &mut uiCode,
            );
            if err != ERR_NONE {
                return err;
            }
            *uiMbType = 6 + uiCode * 12;

            err = DecodeBinCabac(
                cabac_win,
                &mut *pCtx.sCabacDecEngine,
                &mut pCtx.pCabacCtx[pBinCtx + 8],
                &mut uiCode,
            );
            if err != ERR_NONE {
                return err;
            }
            if uiCode != 0 {
                *uiMbType += 4;
                err = DecodeBinCabac(
                    cabac_win,
                    &mut *pCtx.sCabacDecEngine,
                    &mut pCtx.pCabacCtx[pBinCtx + 8],
                    &mut uiCode,
                );
                if err != ERR_NONE {
                    return err;
                }
                if uiCode != 0 {
                    *uiMbType += 4;
                }
            }

            err = DecodeBinCabac(
                cabac_win,
                &mut *pCtx.sCabacDecEngine,
                &mut pCtx.pCabacCtx[pBinCtx + 9],
                &mut uiCode,
            );
            if err != ERR_NONE {
                return err;
            }
            *uiMbType += uiCode << 1;

            err = DecodeBinCabac(
                cabac_win,
                &mut *pCtx.sCabacDecEngine,
                &mut pCtx.pCabacCtx[pBinCtx + 9],
                &mut uiCode,
            );
            if err != ERR_NONE {
                return err;
            }
            *uiMbType += uiCode;
        } else {
            *uiMbType = 5; // Intra 4x4
        }
    } else {
        err = DecodeBinCabac(
            cabac_win,
            &mut *pCtx.sCabacDecEngine,
            &mut pCtx.pCabacCtx[pBinCtx + 4],
            &mut uiCode,
        );
        if err != ERR_NONE {
            return err;
        }
        if uiCode != 0 {
            err = DecodeBinCabac(
                cabac_win,
                &mut *pCtx.sCabacDecEngine,
                &mut pCtx.pCabacCtx[pBinCtx + 6],
                &mut uiCode,
            );
            if err != ERR_NONE {
                return err;
            }
            if uiCode != 0 {
                *uiMbType = 1;
            } else {
                *uiMbType = 2;
            }
        } else {
            err = DecodeBinCabac(
                cabac_win,
                &mut *pCtx.sCabacDecEngine,
                &mut pCtx.pCabacCtx[pBinCtx + 5],
                &mut uiCode,
            );
            if err != ERR_NONE {
                return err;
            }
            if uiCode != 0 {
                *uiMbType = 3;
            } else {
                *uiMbType = 0;
            }
        }
    }
    ERR_NONE
}

#[inline]
pub fn ParseMBTypeBSliceCabac(
    pCtx: &mut SliceCtx<'_>,
    pNeighAvail: &SWelsNeighAvail,
    uiMbType: &mut u32,
) -> i32 {
    let mut uiCode: u32 = 0;
    *uiMbType = 0;
    let cabac_win = pCtx.rbsp;
    let pBinCtx = 27;

    let iIdxA = (pNeighAvail.iLeftAvail != 0 && !IS_DIRECT(pNeighAvail.iLeftType)) as i32;
    let iIdxB = (pNeighAvail.iTopAvail != 0 && !IS_DIRECT(pNeighAvail.iTopType)) as i32;
    let iCtxInc = iIdxA + iIdxB;

    let mut err = DecodeBinCabac(
        cabac_win,
        &mut *pCtx.sCabacDecEngine,
        &mut pCtx.pCabacCtx[pBinCtx + iCtxInc as usize],
        &mut uiCode,
    );
    if err != ERR_NONE {
        return err;
    }

    if uiCode == 0 {
        *uiMbType = 0; // Bi_Direct
    } else {
        err = DecodeBinCabac(
            cabac_win,
            &mut *pCtx.sCabacDecEngine,
            &mut pCtx.pCabacCtx[pBinCtx + 3],
            &mut uiCode,
        );
        if err != ERR_NONE {
            return err;
        }
        if uiCode == 0 {
            err = DecodeBinCabac(
                cabac_win,
                &mut *pCtx.sCabacDecEngine,
                &mut pCtx.pCabacCtx[pBinCtx + 5],
                &mut uiCode,
            );
            if err != ERR_NONE {
                return err;
            }
            *uiMbType = 1 + uiCode; // 16x16 L0L1
        } else {
            err = DecodeBinCabac(
                cabac_win,
                &mut *pCtx.sCabacDecEngine,
                &mut pCtx.pCabacCtx[pBinCtx + 4],
                &mut uiCode,
            );
            if err != ERR_NONE {
                return err;
            }
            *uiMbType = uiCode << 3;
            err = DecodeBinCabac(
                cabac_win,
                &mut *pCtx.sCabacDecEngine,
                &mut pCtx.pCabacCtx[pBinCtx + 5],
                &mut uiCode,
            );
            if err != ERR_NONE {
                return err;
            }
            *uiMbType |= uiCode << 2;
            err = DecodeBinCabac(
                cabac_win,
                &mut *pCtx.sCabacDecEngine,
                &mut pCtx.pCabacCtx[pBinCtx + 5],
                &mut uiCode,
            );
            if err != ERR_NONE {
                return err;
            }
            *uiMbType |= uiCode << 1;
            err = DecodeBinCabac(
                cabac_win,
                &mut *pCtx.sCabacDecEngine,
                &mut pCtx.pCabacCtx[pBinCtx + 5],
                &mut uiCode,
            );
            if err != ERR_NONE {
                return err;
            }
            *uiMbType |= uiCode;

            if *uiMbType < 8 {
                *uiMbType += 3;
                return ERR_NONE;
            } else if *uiMbType == 13 {
                *uiMbType = DecodeCabacIntraMbType(pCtx, pNeighAvail, 32) + 23;
                return ERR_NONE;
            } else if *uiMbType == 14 {
                *uiMbType = 11; // Bi8x16
                return ERR_NONE;
            } else if *uiMbType == 15 {
                *uiMbType = 22; // 8x8
                return ERR_NONE;
            }

            *uiMbType <<= 1;
            err = DecodeBinCabac(
                cabac_win,
                &mut *pCtx.sCabacDecEngine,
                &mut pCtx.pCabacCtx[pBinCtx + 5],
                &mut uiCode,
            );
            if err != ERR_NONE {
                return err;
            }
            *uiMbType |= uiCode;
            *uiMbType -= 4;
        }
    }
    ERR_NONE
}

#[inline]
pub fn ParseTransformSize8x8FlagCabac(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pNeighAvail: &SWelsNeighAvail,
    bTransformSize8x8Flag: &mut bool,
) -> i32 {
    let mut uiCode: u32 = 0;
    let cabac_win = pCtx.rbsp;
    let pBinCtx = NEW_CTX_OFFSET_TS_8x8_FLAG as usize;
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let iMbWidth = pCurDqLayer.iMbWidth as usize;

    let iIdxA = if pNeighAvail.iLeftAvail != 0 {
        *pCurDqLayer.grid.transform_size8x8_flag.get(iMbXy - 1) as i32
    } else {
        0
    };
    let iIdxB = if pNeighAvail.iTopAvail != 0 {
        *pCurDqLayer
            .grid
            .transform_size8x8_flag
            .get(iMbXy - iMbWidth) as i32
    } else {
        0
    };
    let iCtxInc = iIdxA + iIdxB;

    let err = DecodeBinCabac(
        cabac_win,
        &mut *pCtx.sCabacDecEngine,
        &mut pCtx.pCabacCtx[pBinCtx + iCtxInc as usize],
        &mut uiCode,
    );
    if err != ERR_NONE {
        return err;
    }
    *bTransformSize8x8Flag = uiCode != 0;
    ERR_NONE
}

#[inline(always)]
pub fn ParseSubMBTypeCabac(
    pCtx: &mut SliceCtx<'_>,
    _pNeighAvail: &SWelsNeighAvail,
    uiSubMbType: &mut u32,
) -> i32 {
    let mut uiCode: u32 = 0;
    let cabac_win = pCtx.rbsp;
    let pBinCtx = NEW_CTX_OFFSET_SUBMB_TYPE as usize;

    let mut err = DecodeBinCabac(
        cabac_win,
        &mut *pCtx.sCabacDecEngine,
        &mut pCtx.pCabacCtx[pBinCtx],
        &mut uiCode,
    );
    if err != ERR_NONE {
        return err;
    }
    if uiCode != 0 {
        *uiSubMbType = 0;
    } else {
        err = DecodeBinCabac(
            cabac_win,
            &mut *pCtx.sCabacDecEngine,
            &mut pCtx.pCabacCtx[pBinCtx + 1],
            &mut uiCode,
        );
        if err != ERR_NONE {
            return err;
        }
        if uiCode != 0 {
            err = DecodeBinCabac(
                cabac_win,
                &mut *pCtx.sCabacDecEngine,
                &mut pCtx.pCabacCtx[pBinCtx + 2],
                &mut uiCode,
            );
            if err != ERR_NONE {
                return err;
            }
            *uiSubMbType = 3 - uiCode;
        } else {
            *uiSubMbType = 1;
        }
    }
    ERR_NONE
}

#[inline(always)]
pub fn ParseBSubMBTypeCabac(
    pCtx: &mut SliceCtx<'_>,
    _pNeighAvail: &SWelsNeighAvail,
    uiSubMbType: &mut u32,
) -> i32 {
    let mut uiCode: u32 = 0;
    let cabac_win = pCtx.rbsp;
    let pBinCtx = NEW_CTX_OFFSET_B_SUBMB_TYPE as usize;

    let mut err = DecodeBinCabac(
        cabac_win,
        &mut *pCtx.sCabacDecEngine,
        &mut pCtx.pCabacCtx[pBinCtx],
        &mut uiCode,
    );
    if err != ERR_NONE {
        return err;
    }
    if uiCode == 0 {
        *uiSubMbType = 0; // B_Direct_8x8
        return ERR_NONE;
    }

    err = DecodeBinCabac(
        cabac_win,
        &mut *pCtx.sCabacDecEngine,
        &mut pCtx.pCabacCtx[pBinCtx + 1],
        &mut uiCode,
    );
    if err != ERR_NONE {
        return err;
    }
    if uiCode == 0 {
        err = DecodeBinCabac(
            cabac_win,
            &mut *pCtx.sCabacDecEngine,
            &mut pCtx.pCabacCtx[pBinCtx + 3],
            &mut uiCode,
        );
        if err != ERR_NONE {
            return err;
        }
        *uiSubMbType = 1 + uiCode; // B_L0_8x8, B_L1_8x8
        return ERR_NONE;
    }

    *uiSubMbType = 3;
    err = DecodeBinCabac(
        cabac_win,
        &mut *pCtx.sCabacDecEngine,
        &mut pCtx.pCabacCtx[pBinCtx + 2],
        &mut uiCode,
    );
    if err != ERR_NONE {
        return err;
    }
    if uiCode != 0 {
        err = DecodeBinCabac(
            cabac_win,
            &mut *pCtx.sCabacDecEngine,
            &mut pCtx.pCabacCtx[pBinCtx + 3],
            &mut uiCode,
        );
        if err != ERR_NONE {
            return err;
        }
        if uiCode != 0 {
            err = DecodeBinCabac(
                cabac_win,
                &mut *pCtx.sCabacDecEngine,
                &mut pCtx.pCabacCtx[pBinCtx + 3],
                &mut uiCode,
            );
            if err != ERR_NONE {
                return err;
            }
            *uiSubMbType = 11 + uiCode; // B_L1_4x4, B_Bi_4x4
            return ERR_NONE;
        }
        *uiSubMbType += 4;
    }

    err = DecodeBinCabac(
        cabac_win,
        &mut *pCtx.sCabacDecEngine,
        &mut pCtx.pCabacCtx[pBinCtx + 3],
        &mut uiCode,
    );
    if err != ERR_NONE {
        return err;
    }
    *uiSubMbType += 2 * uiCode;

    err = DecodeBinCabac(
        cabac_win,
        &mut *pCtx.sCabacDecEngine,
        &mut pCtx.pCabacCtx[pBinCtx + 3],
        &mut uiCode,
    );
    if err != ERR_NONE {
        return err;
    }
    *uiSubMbType += uiCode;
    ERR_NONE
}

#[inline(always)]
pub fn ParseIntraPredModeLumaCabac(pCtx: &mut SliceCtx<'_>, iBinVal: &mut i32) -> i32 {
    let cabac_win = pCtx.rbsp;
    let mut uiCode: u32 = 0;
    *iBinVal = 0;
    let mut err = DecodeBinCabac(
        cabac_win,
        &mut *pCtx.sCabacDecEngine,
        &mut pCtx.pCabacCtx[NEW_CTX_OFFSET_IPR as usize],
        &mut uiCode,
    );
    if err != ERR_NONE {
        return err;
    }
    if uiCode == 1 {
        *iBinVal = -1;
    } else {
        let pCtx1 = (NEW_CTX_OFFSET_IPR + 1) as usize;
        err = DecodeBinCabac(
            cabac_win,
            &mut *pCtx.sCabacDecEngine,
            &mut pCtx.pCabacCtx[pCtx1],
            &mut uiCode,
        );
        if err != ERR_NONE {
            return err;
        }
        *iBinVal |= uiCode as i32;

        err = DecodeBinCabac(
            cabac_win,
            &mut *pCtx.sCabacDecEngine,
            &mut pCtx.pCabacCtx[pCtx1],
            &mut uiCode,
        );
        if err != ERR_NONE {
            return err;
        }
        *iBinVal |= (uiCode as i32) << 1;

        err = DecodeBinCabac(
            cabac_win,
            &mut *pCtx.sCabacDecEngine,
            &mut pCtx.pCabacCtx[pCtx1],
            &mut uiCode,
        );
        if err != ERR_NONE {
            return err;
        }
        *iBinVal |= (uiCode as i32) << 2;
    }
    ERR_NONE
}

#[inline]
pub fn ParseIntraPredModeChromaCabac(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pDec: &SPicture,
    uiNeighAvail: u8,
    iBinVal: &mut i32,
) -> i32 {
    let cabac_win = pCtx.rbsp;
    let mut uiCode: u32 = 0;
    let pMbType = &pDec.pMbType;
    let iLeftAvail = uiNeighAvail & 0x04;
    let iTopAvail = uiNeighAvail & 0x01;
    let iMbXy = pCurDqLayer.iMbXyIndex;

    *iBinVal = 0;

    let iIdxB = if iTopAvail != 0 {
        let top_idx = (iMbXy - pCurDqLayer.iMbWidth) as usize;
        let mode = *pCurDqLayer.grid.chroma_pred_mode.get(top_idx);
        (mode > 0 && mode <= 3 && *pMbType.get(top_idx) != MB_TYPE_INTRA_PCM) as i32
    } else {
        0
    };
    let iIdxA = if iLeftAvail != 0 {
        let left_idx = (iMbXy - 1) as usize;
        let mode = *pCurDqLayer.grid.chroma_pred_mode.get(left_idx);
        (mode > 0 && mode <= 3 && *pMbType.get(left_idx) != MB_TYPE_INTRA_PCM) as i32
    } else {
        0
    };
    let iCtxInc = iIdxA + iIdxB;

    let mut err = DecodeBinCabac(
        cabac_win,
        &mut *pCtx.sCabacDecEngine,
        &mut pCtx.pCabacCtx[(NEW_CTX_OFFSET_CIPR + iCtxInc) as usize],
        &mut uiCode,
    );
    if err != ERR_NONE {
        return err;
    }
    *iBinVal = uiCode as i32;

    if *iBinVal != 0 {
        let mut iSym: u32 = 0;
        err = DecodeBinCabac(
            cabac_win,
            &mut *pCtx.sCabacDecEngine,
            &mut pCtx.pCabacCtx[(NEW_CTX_OFFSET_CIPR + 3) as usize],
            &mut iSym,
        );
        if err != ERR_NONE {
            return err;
        }
        if iSym == 0 {
            *iBinVal = (iSym + 1) as i32;
            return ERR_NONE;
        }
        iSym = 0;
        loop {
            err = DecodeBinCabac(
                cabac_win,
                &mut *pCtx.sCabacDecEngine,
                &mut pCtx.pCabacCtx[(NEW_CTX_OFFSET_CIPR + 3) as usize],
                &mut uiCode,
            );
            if err != ERR_NONE {
                return err;
            }
            iSym += 1;
            if uiCode == 0 || iSym >= 1 {
                break;
            }
        }
        if uiCode != 0 && iSym == 1 {
            iSym += 1;
        }
        *iBinVal = (iSym + 1) as i32;
    }
    ERR_NONE
}

// ============================================================================
// Inter Motion Vector & Reference Index Parsing
// ============================================================================

#[inline]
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
    let cabac_win = pCtx.rbsp;
    if iActiveRefNum == 1 {
        *iRefIdxVal = 0;
        return ERR_NONE;
    }

    let mut uiCode: u32 = 0;
    let iIdxA: i32;
    let iIdxB: i32;
    let mut iCtxInc: i32 = 0;
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let pRefIdxInMB = *pDec.pRefIndex[iListIdx as usize].get(iMbXy);
    let pDirect = pCurDqLayer.grid.direct.get(iMbXy);

    let scan_cache = g_kuiCache30ScanIdx[iZOrderIdx as usize] as usize;

    if iZOrderIdx == 0 {
        iIdxB = (pNeighAvail.iTopAvail != 0
            && pNeighAvail.iTopType != MB_TYPE_INTRA_PCM
            && ref_idx[iListIdx as usize][scan_cache - 6] > 0) as i32;
        iIdxA = (pNeighAvail.iLeftAvail != 0
            && pNeighAvail.iLeftType != MB_TYPE_INTRA_PCM
            && ref_idx[iListIdx as usize][scan_cache - 1] > 0) as i32;
        if pCtx.eSliceType == EWelsSliceType::B_SLICE {
            if iIdxB > 0 && direct.is_some_and(|d| d[scan_cache - 6] == 0) {
                iCtxInc += 2;
            }
            if iIdxA > 0 && direct.is_some_and(|d| d[scan_cache - 1] == 0) {
                iCtxInc += 1;
            }
        }
    } else if iZOrderIdx == 4 {
        iIdxB = (pNeighAvail.iTopAvail != 0
            && pNeighAvail.iTopType != MB_TYPE_INTRA_PCM
            && ref_idx[iListIdx as usize][scan_cache - 6] > 0) as i32;
        iIdxA = (pRefIdxInMB[g_kuiScan4[iZOrderIdx as usize] as usize - 1] > 0) as i32;
        if pCtx.eSliceType == EWelsSliceType::B_SLICE {
            if iIdxB > 0 && direct.is_some_and(|d| d[scan_cache - 6] == 0) {
                iCtxInc += 2;
            }
            if iIdxA > 0 && pDirect[g_kuiScan4[iZOrderIdx as usize] as usize - 1] == 0 {
                iCtxInc += 1;
            }
        }
    } else if iZOrderIdx == 8 {
        iIdxB = (pRefIdxInMB[g_kuiScan4[iZOrderIdx as usize] as usize - 4] > 0) as i32;
        iIdxA = (pNeighAvail.iLeftAvail != 0
            && pNeighAvail.iLeftType != MB_TYPE_INTRA_PCM
            && ref_idx[iListIdx as usize][scan_cache - 1] > 0) as i32;
        if pCtx.eSliceType == EWelsSliceType::B_SLICE {
            if iIdxB > 0 && pDirect[g_kuiScan4[iZOrderIdx as usize] as usize - 4] == 0 {
                iCtxInc += 2;
            }
            if iIdxA > 0 && direct.is_some_and(|d| d[scan_cache - 1] == 0) {
                iCtxInc += 1;
            }
        }
    } else {
        iIdxB = (pRefIdxInMB[g_kuiScan4[iZOrderIdx as usize] as usize - 4] > 0) as i32;
        iIdxA = (pRefIdxInMB[g_kuiScan4[iZOrderIdx as usize] as usize - 1] > 0) as i32;
        if pCtx.eSliceType == EWelsSliceType::B_SLICE {
            if iIdxB > 0 && pDirect[g_kuiScan4[iZOrderIdx as usize] as usize - 4] == 0 {
                iCtxInc += 2;
            }
            if iIdxA > 0 && pDirect[g_kuiScan4[iZOrderIdx as usize] as usize - 1] == 0 {
                iCtxInc += 1;
            }
        }
    }

    if pCtx.eSliceType != EWelsSliceType::B_SLICE {
        iCtxInc = iIdxA + (iIdxB << 1);
    }

    let mut err = DecodeBinCabac(
        cabac_win,
        &mut *pCtx.sCabacDecEngine,
        &mut pCtx.pCabacCtx[(NEW_CTX_OFFSET_REF_NO + iCtxInc) as usize],
        &mut uiCode,
    );
    if err != ERR_NONE {
        return err;
    }
    if uiCode != 0 {
        err = DecodeUnaryBinCabac(
            cabac_win,
            &mut *pCtx.sCabacDecEngine,
            &mut pCtx.pCabacCtx[(NEW_CTX_OFFSET_REF_NO + 4) as usize
                ..(NEW_CTX_OFFSET_REF_NO + 4) as usize + (1 + 1)],
            1,
            &mut uiCode,
        );
        if err != ERR_NONE {
            return err;
        }
        uiCode += 1;
    }
    *iRefIdxVal = uiCode as i8;
    ERR_NONE
}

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
        let sign = match st.decode_bypass(cabac_win, pos) {
            Ok(b) => b,
            Err(err) => {
                st.store(engine);
                return err;
            }
        };
        *iMvdVal = if sign != 0 { mag.wrapping_neg() } else { mag };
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
    pNonZeroCount: &mut [u8; 48],
    pMotionVector: &mut [[[i16; 2]; 30]; LIST_A],
    pMvdCache: &mut [[[i16; 2]; 30]; LIST_A],
    pRefIndex: &mut [[i8; 30]; LIST_A],
) -> i32 {
    let pRefCountHdr = pCurDqLayer
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader
        .uiRefCount;
    let ppRefPic = &pCtx.sRefPic.pRefList[LIST_0];
    let pRefCount0 = pRefCountHdr[0];
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let mut pMv = [0i16; 2];
    let mut pMvd = [0i16; 2];
    let mut iRef = [0i8; 2];

    let bIsPending = pCtx.iThreadCount > 1;
    let mbType = *pDec.pMbType.get(iMbXy);

    match mbType {
        MB_TYPE_16x16 => {
            let iPartIdx = 0;
            let err = ParseRefIdxCabac(
                pCtx,
                pCurDqLayer,
                &*pDec,
                pNeighAvail,
                pNonZeroCount,
                pRefIndex,
                // P slices have no direct cache.
                None,
                LIST_0 as i32,
                iPartIdx,
                pRefCount0,
                0,
                &mut iRef[0],
            );
            if err != ERR_NONE {
                return err;
            }
            if iRef[0] < 0 || iRef[0] as i32 >= pRefCount0 || ppRefPic[iRef[0] as usize].is_none() {
                *pCtx.bMbRefConcealed = true;
                if pCtx.bEcActive {
                    iRef[0] = 0;
                    *pCtx.iErrorCode |= dsBitstreamError;
                } else {
                    return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_REF_INDEX);
                }
            }
            let pPic0 = pRefs
                .resolve(ppRefPic[iRef[0] as usize], Some(&*pDec))
                .map(|p| p.bIsComplete);
            *pCtx.bMbRefConcealed =
                pCtx.bRPLRError || *pCtx.bMbRefConcealed || !pPic0.is_none_or(|c| c || bIsPending);

            PredMv(pMotionVector, pRefIndex, LIST_0, 0, 4, iRef[0], &mut pMv);
            let mut err = ParseMvdInfoCabac(
                pCtx,
                pNeighAvail,
                pRefIndex,
                pMvdCache,
                iPartIdx,
                LIST_0 as i8,
                0,
                &mut pMvd[0],
            );
            if err != ERR_NONE {
                return err;
            }
            err = ParseMvdInfoCabac(
                pCtx,
                pNeighAvail,
                pRefIndex,
                pMvdCache,
                iPartIdx,
                LIST_0 as i8,
                1,
                &mut pMvd[1],
            );
            if err != ERR_NONE {
                return err;
            }

            pMv[0] = pMv[0].wrapping_add(pMvd[0]);
            pMv[1] = pMv[1].wrapping_add(pMvd[1]);

            UpdateP16x16MotionInfo(&mut *pCurDqLayer, &mut *pDec, LIST_0, iRef[0], &pMv);
            UpdateP16x16MvdCabac(pCurDqLayer, &pMvd, LIST_0 as i8);
        }
        MB_TYPE_16x8 => {
            for i in 0..2 {
                let iPartIdx = i << 3;
                let err = ParseRefIdxCabac(
                    pCtx,
                    pCurDqLayer,
                    &*pDec,
                    pNeighAvail,
                    pNonZeroCount,
                    pRefIndex,
                    // P slices have no direct cache.
                    None,
                    LIST_0 as i32,
                    iPartIdx,
                    pRefCount0,
                    0,
                    &mut iRef[i as usize],
                );
                if err != ERR_NONE {
                    return err;
                }
                if iRef[i as usize] < 0
                    || iRef[i as usize] as i32 >= pRefCount0
                    || ppRefPic[iRef[i as usize] as usize].is_none()
                {
                    *pCtx.bMbRefConcealed = true;
                    if pCtx.bEcActive {
                        iRef[i as usize] = 0;
                        *pCtx.iErrorCode |= dsBitstreamError;
                    } else {
                        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_REF_INDEX);
                    }
                }
                let pPic = pRefs
                    .resolve(ppRefPic[iRef[i as usize] as usize], Some(&*pDec))
                    .map(|p| p.bIsComplete);
                *pCtx.bMbRefConcealed = pCtx.bRPLRError
                    || *pCtx.bMbRefConcealed
                    || !pPic.is_none_or(|c| c || bIsPending);
                UpdateP16x8RefIdxCabac(
                    pCurDqLayer,
                    &mut *pDec,
                    pRefIndex,
                    iPartIdx,
                    iRef[i as usize],
                    LIST_0 as i8,
                );
            }
            for i in 0..2 {
                let iPartIdx = i << 3;
                PredInter16x8Mv(
                    pMotionVector,
                    pRefIndex,
                    LIST_0,
                    iPartIdx,
                    iRef[i],
                    &mut pMv,
                );
                let mut err = ParseMvdInfoCabac(
                    pCtx,
                    pNeighAvail,
                    pRefIndex,
                    pMvdCache,
                    iPartIdx as i32,
                    LIST_0 as i8,
                    0,
                    &mut pMvd[0],
                );
                if err != ERR_NONE {
                    return err;
                }
                err = ParseMvdInfoCabac(
                    pCtx,
                    pNeighAvail,
                    pRefIndex,
                    pMvdCache,
                    iPartIdx as i32,
                    LIST_0 as i8,
                    1,
                    &mut pMvd[1],
                );
                if err != ERR_NONE {
                    return err;
                }

                pMv[0] = pMv[0].wrapping_add(pMvd[0]);
                pMv[1] = pMv[1].wrapping_add(pMvd[1]);

                UpdateP16x8MotionInfo(
                    &mut *pCurDqLayer,
                    &mut *pDec,
                    pMotionVector,
                    pRefIndex,
                    LIST_0,
                    iPartIdx,
                    iRef[i],
                    &pMv,
                );
                UpdateP16x8MvdCabac(pCurDqLayer, pMvdCache, iPartIdx as i32, &pMvd, LIST_0 as i8);
            }
        }
        MB_TYPE_8x16 => {
            for i in 0..2 {
                let iPartIdx = i << 2;
                let err = ParseRefIdxCabac(
                    pCtx,
                    pCurDqLayer,
                    &*pDec,
                    pNeighAvail,
                    pNonZeroCount,
                    pRefIndex,
                    // P slices have no direct cache.
                    None,
                    LIST_0 as i32,
                    iPartIdx,
                    pRefCount0,
                    0,
                    &mut iRef[i as usize],
                );
                if err != ERR_NONE {
                    return err;
                }
                if iRef[i as usize] < 0
                    || iRef[i as usize] as i32 >= pRefCount0
                    || ppRefPic[iRef[i as usize] as usize].is_none()
                {
                    *pCtx.bMbRefConcealed = true;
                    if pCtx.bEcActive {
                        iRef[i as usize] = 0;
                        *pCtx.iErrorCode |= dsBitstreamError;
                    } else {
                        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_REF_INDEX);
                    }
                }
                let pPic = pRefs
                    .resolve(ppRefPic[iRef[i as usize] as usize], Some(&*pDec))
                    .map(|p| p.bIsComplete);
                *pCtx.bMbRefConcealed = pCtx.bRPLRError
                    || *pCtx.bMbRefConcealed
                    || !pPic.is_none_or(|c| c || bIsPending);
                UpdateP8x16RefIdxCabac(
                    pCurDqLayer,
                    &mut *pDec,
                    pRefIndex,
                    iPartIdx,
                    iRef[i as usize],
                    LIST_0 as i8,
                );
            }
            for i in 0..2 {
                let iPartIdx = i << 2;
                PredInter8x16Mv(pMotionVector, pRefIndex, LIST_0, i << 2, iRef[i], &mut pMv);
                let mut err = ParseMvdInfoCabac(
                    pCtx,
                    pNeighAvail,
                    pRefIndex,
                    pMvdCache,
                    iPartIdx as i32,
                    LIST_0 as i8,
                    0,
                    &mut pMvd[0],
                );
                if err != ERR_NONE {
                    return err;
                }
                err = ParseMvdInfoCabac(
                    pCtx,
                    pNeighAvail,
                    pRefIndex,
                    pMvdCache,
                    iPartIdx as i32,
                    LIST_0 as i8,
                    1,
                    &mut pMvd[1],
                );
                if err != ERR_NONE {
                    return err;
                }

                pMv[0] = pMv[0].wrapping_add(pMvd[0]);
                pMv[1] = pMv[1].wrapping_add(pMvd[1]);

                UpdateP8x16MotionInfo(
                    &mut *pCurDqLayer,
                    &mut *pDec,
                    pMotionVector,
                    pRefIndex,
                    LIST_0,
                    iPartIdx,
                    iRef[i],
                    &pMv,
                );
                UpdateP8x16MvdCabac(pCurDqLayer, pMvdCache, iPartIdx as i32, &pMvd, LIST_0 as i8);
            }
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

            for i in 0..4 {
                let err = ParseSubMBTypeCabac(pCtx, pNeighAvail, &mut uiSubMbType);
                if err != ERR_NONE {
                    return err;
                }
                if uiSubMbType >= 4 {
                    return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_SUB_MB_TYPE);
                }
                pCurDqLayer.grid.sub_mb_type.get_mut(iMbXy)[i] =
                    g_ksInterPSubMbTypeInfo[uiSubMbType as usize].iType;
                pSubPartCount[i] = g_ksInterPSubMbTypeInfo[uiSubMbType as usize].iPartCount;
                pPartW[i] = g_ksInterPSubMbTypeInfo[uiSubMbType as usize].iPartWidth;

                *pNoSubMbPartSizeLessThan8x8Flag =
                    *pNoSubMbPartSizeLessThan8x8Flag && (uiSubMbType == 0);
            }

            for i in 0..4 {
                let iIdx8 = (i << 2) as i32;
                let err = ParseRefIdxCabac(
                    pCtx,
                    pCurDqLayer,
                    &*pDec,
                    pNeighAvail,
                    pNonZeroCount,
                    pRefIndex,
                    // P slices have no direct cache.
                    None,
                    LIST_0 as i32,
                    iIdx8,
                    pRefCount0,
                    1,
                    &mut pRefIdx[i],
                );
                if err != ERR_NONE {
                    return err;
                }
                if pRefIdx[i] < 0
                    || pRefIdx[i] as i32 >= pRefCount0
                    || ppRefPic[pRefIdx[i] as usize].is_none()
                {
                    *pCtx.bMbRefConcealed = true;
                    if pCtx.bEcActive {
                        pRefIdx[i] = 0;
                        *pCtx.iErrorCode |= dsBitstreamError;
                    } else {
                        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_REF_INDEX);
                    }
                }
                let pPic = pRefs
                    .resolve(ppRefPic[pRefIdx[i] as usize], Some(&*pDec))
                    .map(|p| p.bIsComplete);
                *pCtx.bMbRefConcealed = pCtx.bRPLRError
                    || *pCtx.bMbRefConcealed
                    || !pPic.is_none_or(|c| c || bIsPending);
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
                    let mut err = ParseMvdInfoCabac(
                        pCtx,
                        pNeighAvail,
                        pRefIndex,
                        pMvdCache,
                        iPartIdx as i32,
                        LIST_0 as i8,
                        0,
                        &mut pMvd[0],
                    );
                    if err != ERR_NONE {
                        return err;
                    }
                    err = ParseMvdInfoCabac(
                        pCtx,
                        pNeighAvail,
                        pRefIndex,
                        pMvdCache,
                        iPartIdx as i32,
                        LIST_0 as i8,
                        1,
                        &mut pMvd[1],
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
    pNonZeroCount: &mut [u8; 48],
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

    let bIsPending = pCtx.iThreadCount > 1;

    /// `pCtx->bMbRefConcealed = pCtx->bRPLRError || pCtx->bMbRefConcealed ||
    ///  !(pRefList[ref] && (pRefList[ref]->bIsComplete || bIsPending))`
    macro_rules! note_ref_concealed {
        ($listIdx:expr, $iref:expr) => {{
            let p = pRefs
                .resolve(pCtx.ref_id($listIdx, $iref as usize), Some(&*pDec))
                .map(|p| p.bIsComplete);
            *pCtx.bMbRefConcealed =
                pCtx.bRPLRError || *pCtx.bMbRefConcealed || !p.is_some_and(|c| c || bIsPending);
        }};
    }

    /// Shared `ref_idx` validation: `RETURN_ERR_IF_NULL` on the concealed path.
    macro_rules! check_ref_idx {
        ($listIdx:expr, $iref:expr) => {{
            let list = $listIdx;
            let ppRefPic = &pCtx.sRefPic.pRefList[list];
            if $iref < 0 || $iref as i32 >= pRefCount[list] || ppRefPic[$iref as usize].is_none() {
                *pCtx.bMbRefConcealed = true;
                if pCtx.bEcActive {
                    $iref = 0;
                    *pCtx.iErrorCode |= dsBitstreamError;
                    if ppRefPic[$iref as usize].is_none() {
                        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_REF_INDEX);
                    }
                } else {
                    return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_REF_INDEX);
                }
            }
            note_ref_concealed!(list, $iref);
        }};
    }

    if IS_DIRECT(mbType) {
        let mut pMvDirect = [[0i16; 2]; LIST_A];
        let mut subMbType: SubMbType = 0;
        if iDirectSpatialMvPredFlag != 0 {
            // predict direct spatial mv
            let ret = PredMvBDirectSpatial(
                pCtx,
                &mut *pCurDqLayer,
                pDec,
                pRefs,
                &mut pMvDirect,
                &mut iRef,
                &mut subMbType,
            );
            if ret != ERR_NONE {
                return ret;
            }
        } else {
            // temporal direct 16x16 mode
            let ret = PredBDirectTemporal(
                pCtx,
                &mut *pCurDqLayer,
                pDec,
                pRefs,
                &mut pMvDirect,
                &mut iRef,
                &mut subMbType,
            );
            if ret != ERR_NONE {
                return ret;
            }
        }
    } else if IS_INTER_16x16(mbType) {
        let iPartIdx = 0;
        for listIdx in LIST_0..LIST_A {
            iRef[listIdx] = REF_NOT_IN_LIST;
            if IS_DIR(mbType, 0, listIdx) {
                let err = ParseRefIdxCabac(
                    pCtx,
                    pCurDqLayer,
                    &*pDec,
                    pNeighAvail,
                    pNonZeroCount,
                    pRefIndex,
                    Some(pDirect),
                    listIdx as i32,
                    iPartIdx,
                    pRefCount[listIdx],
                    0,
                    &mut iRef[listIdx],
                );
                if err != ERR_NONE {
                    return err;
                }
                check_ref_idx!(listIdx, iRef[listIdx]);
            }
        }
        for listIdx in LIST_0..LIST_A {
            if IS_DIR(mbType, 0, listIdx) {
                let mut mvp: [i16; 2] = [0, 0];
                PredMv(
                    pMotionVector,
                    pRefIndex,
                    listIdx,
                    0,
                    4,
                    iRef[listIdx],
                    &mut mvp,
                );
                pMv[0] = mvp[0];
                pMv[1] = mvp[1];
                let mut err = ParseMvdInfoCabac(
                    pCtx,
                    pNeighAvail,
                    pRefIndex,
                    pMvdCache,
                    iPartIdx,
                    listIdx as i8,
                    0,
                    &mut pMvd[0],
                );
                if err != ERR_NONE {
                    return err;
                }
                err = ParseMvdInfoCabac(
                    pCtx,
                    pNeighAvail,
                    pRefIndex,
                    pMvdCache,
                    iPartIdx,
                    listIdx as i8,
                    1,
                    &mut pMvd[1],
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
            let mv2: [i16; 2] = [pMv[0], pMv[1]];
            let mvd2: [i16; 2] = [pMvd[0], pMvd[1]];
            UpdateP16x16MotionInfo(&mut *pCurDqLayer, &mut *pDec, listIdx, iRef[listIdx], &mv2);
            UpdateP16x16MvdCabac(pCurDqLayer, &mvd2, listIdx as i8);
        }
    } else if IS_INTER_16x8(mbType) {
        let mut ref_idx_list = [[REF_NOT_IN_LIST; 2]; LIST_A];
        for listIdx in LIST_0..LIST_A {
            for i in 0..2usize {
                let iPartIdx = (i << 3) as i32;
                let mut ref_idx: i8 = REF_NOT_IN_LIST;
                if IS_DIR(mbType, i, listIdx) {
                    let err = ParseRefIdxCabac(
                        pCtx,
                        pCurDqLayer,
                        &*pDec,
                        pNeighAvail,
                        pNonZeroCount,
                        pRefIndex,
                        Some(pDirect),
                        listIdx as i32,
                        iPartIdx,
                        pRefCount[listIdx],
                        0,
                        &mut ref_idx,
                    );
                    if err != ERR_NONE {
                        return err;
                    }
                    check_ref_idx!(listIdx, ref_idx);
                }
                UpdateP16x8RefIdxCabac(
                    pCurDqLayer,
                    &mut *pDec,
                    pRefIndex,
                    iPartIdx,
                    ref_idx,
                    listIdx as i8,
                );
                ref_idx_list[listIdx][i] = ref_idx;
            }
        }
        for listIdx in LIST_0..LIST_A {
            for i in 0..2usize {
                let iPartIdx = (i << 3) as i32;
                let ref_idx = ref_idx_list[listIdx][i];
                if IS_DIR(mbType, i, listIdx) {
                    let mut mvp: [i16; 2] = [0, 0];
                    PredInter16x8Mv(
                        pMotionVector,
                        pRefIndex,
                        listIdx,
                        iPartIdx as usize,
                        ref_idx,
                        &mut mvp,
                    );
                    pMv[0] = mvp[0];
                    pMv[1] = mvp[1];
                    let mut err = ParseMvdInfoCabac(
                        pCtx,
                        pNeighAvail,
                        pRefIndex,
                        pMvdCache,
                        iPartIdx,
                        listIdx as i8,
                        0,
                        &mut pMvd[0],
                    );
                    if err != ERR_NONE {
                        return err;
                    }
                    err = ParseMvdInfoCabac(
                        pCtx,
                        pNeighAvail,
                        pRefIndex,
                        pMvdCache,
                        iPartIdx,
                        listIdx as i8,
                        1,
                        &mut pMvd[1],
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
                let mv2: [i16; 2] = [pMv[0], pMv[1]];
                let mvd2: [i16; 2] = [pMvd[0], pMvd[1]];
                UpdateP16x8MotionInfo(
                    &mut *pCurDqLayer,
                    &mut *pDec,
                    pMotionVector,
                    pRefIndex,
                    listIdx,
                    iPartIdx as usize,
                    ref_idx,
                    &mv2,
                );
                UpdateP16x8MvdCabac(pCurDqLayer, pMvdCache, iPartIdx, &mvd2, listIdx as i8);
            }
        }
    } else if IS_INTER_8x16(mbType) {
        let mut ref_idx_list = [[REF_NOT_IN_LIST; 2]; LIST_A];
        for listIdx in LIST_0..LIST_A {
            for i in 0..2usize {
                let iPartIdx = (i << 2) as i32;
                let mut ref_idx: i8 = REF_NOT_IN_LIST;
                if IS_DIR(mbType, i, listIdx) {
                    let err = ParseRefIdxCabac(
                        pCtx,
                        pCurDqLayer,
                        &*pDec,
                        pNeighAvail,
                        pNonZeroCount,
                        pRefIndex,
                        Some(pDirect),
                        listIdx as i32,
                        iPartIdx,
                        pRefCount[listIdx],
                        0,
                        &mut ref_idx,
                    );
                    if err != ERR_NONE {
                        return err;
                    }
                    check_ref_idx!(listIdx, ref_idx);
                }
                UpdateP8x16RefIdxCabac(
                    pCurDqLayer,
                    &mut *pDec,
                    pRefIndex,
                    iPartIdx,
                    ref_idx,
                    listIdx as i8,
                );
                ref_idx_list[listIdx][i] = ref_idx;
            }
        }
        for listIdx in LIST_0..LIST_A {
            for i in 0..2usize {
                let iPartIdx = (i << 2) as i32;
                let ref_idx = ref_idx_list[listIdx][i];
                if IS_DIR(mbType, i, listIdx) {
                    let mut mvp: [i16; 2] = [0, 0];
                    PredInter8x16Mv(
                        pMotionVector,
                        pRefIndex,
                        listIdx,
                        iPartIdx as usize,
                        ref_idx,
                        &mut mvp,
                    );
                    pMv[0] = mvp[0];
                    pMv[1] = mvp[1];
                    let mut err = ParseMvdInfoCabac(
                        pCtx,
                        pNeighAvail,
                        pRefIndex,
                        pMvdCache,
                        iPartIdx,
                        listIdx as i8,
                        0,
                        &mut pMvd[0],
                    );
                    if err != ERR_NONE {
                        return err;
                    }
                    err = ParseMvdInfoCabac(
                        pCtx,
                        pNeighAvail,
                        pRefIndex,
                        pMvdCache,
                        iPartIdx,
                        listIdx as i8,
                        1,
                        &mut pMvd[1],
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
                let mv2: [i16; 2] = [pMv[0], pMv[1]];
                let mvd2: [i16; 2] = [pMvd[0], pMvd[1]];
                UpdateP8x16MotionInfo(
                    &mut *pCurDqLayer,
                    &mut *pDec,
                    pMotionVector,
                    pRefIndex,
                    listIdx,
                    iPartIdx as usize,
                    ref_idx,
                    &mv2,
                );
                UpdateP8x16MvdCabac(pCurDqLayer, pMvdCache, iPartIdx, &mvd2, listIdx as i8);
            }
        }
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
                        let err = ParseRefIdxCabac(
                            pCtx,
                            pCurDqLayer,
                            &*pDec,
                            pNeighAvail,
                            pNonZeroCount,
                            pRefIndex,
                            Some(pDirect),
                            listIdx as i32,
                            iIdx8 as i32,
                            pRefCount[listIdx],
                            1,
                            &mut iref,
                        );
                        if err != ERR_NONE {
                            return err;
                        }
                        check_ref_idx!(listIdx, iref);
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
                        let mut err = ParseMvdInfoCabac(
                            pCtx,
                            pNeighAvail,
                            pRefIndex,
                            pMvdCache,
                            iPartIdx as i32,
                            listIdx as i8,
                            0,
                            &mut pMvd[0],
                        );
                        if err != ERR_NONE {
                            return err;
                        }
                        err = ParseMvdInfoCabac(
                            pCtx,
                            pNeighAvail,
                            pRefIndex,
                            pMvdCache,
                            iPartIdx as i32,
                            listIdx as i8,
                            1,
                            &mut pMvd[1],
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
pub fn ParseCbpInfoCabac(
    pCtx: &mut SliceCtx<'_>,
    pNeighAvail: &SWelsNeighAvail,
    uiCbp: &mut u32,
) -> i32 {
    let cabac_win = pCtx.rbsp;
    let is_mono = pCtx
        .active_sps()
        .is_some_and(|sps| sps.uiChromaFormatIdc == 0);
    let b_top0 = (pNeighAvail.iTopAvail != 0
        && pNeighAvail.iTopType != MB_TYPE_INTRA_PCM
        && ((pNeighAvail.iTopCbp & (1 << 2)) == 0)) as usize;
    let b_top1 = (pNeighAvail.iTopAvail != 0
        && pNeighAvail.iTopType != MB_TYPE_INTRA_PCM
        && ((pNeighAvail.iTopCbp & (1 << 3)) == 0)) as usize;
    let a_left0 = (pNeighAvail.iLeftAvail != 0
        && pNeighAvail.iLeftType != MB_TYPE_INTRA_PCM
        && ((pNeighAvail.iLeftCbp & (1 << 1)) == 0)) as usize;
    let a_left1 = (pNeighAvail.iLeftAvail != 0
        && pNeighAvail.iLeftType != MB_TYPE_INTRA_PCM
        && ((pNeighAvail.iLeftCbp & (1 << 3)) == 0)) as usize;

    let cbp_base = NEW_CTX_OFFSET_CBP as usize;
    let cbp_ctx: &mut [SWelsCabacCtx; 12] = (&mut pCtx.pCabacCtx[cbp_base..cbp_base + 12])
        .try_into()
        .unwrap();
    let engine = &mut *pCtx.sCabacDecEngine;
    let mut st = CabacState::load(engine);
    let pos = &mut engine.pos;
    macro_rules! cbp_bin {
        ($idx:expr) => {
            match st.decode_bin(cabac_win, pos, &mut cbp_ctx[$idx]) {
                Ok(b) => b,
                Err(err) => {
                    st.store(engine);
                    return err;
                }
            }
        };
    }
    let b0 = cbp_bin!(a_left0 + (b_top0 << 1));
    let b1 = cbp_bin!(((b0 == 0) as usize) + (b_top1 << 1));
    let b2 = cbp_bin!(a_left1 + (((b0 == 0) as usize) << 1));
    let b3 = cbp_bin!(((b2 == 0) as usize) + (((b1 == 0) as usize) << 1));
    let cbp = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3);
    *uiCbp = cbp;

    if !is_mono {
        let i_idx_b = (pNeighAvail.iTopAvail != 0
            && (pNeighAvail.iTopType == MB_TYPE_INTRA_PCM || ((pNeighAvail.iTopCbp >> 4) != 0)))
            as usize;
        let i_idx_a = (pNeighAvail.iLeftAvail != 0
            && (pNeighAvail.iLeftType == MB_TYPE_INTRA_PCM || ((pNeighAvail.iLeftCbp >> 4) != 0)))
            as usize;
        let b4 = cbp_bin!(CTX_NUM_CBP as usize + i_idx_a + (i_idx_b << 1));
        if b4 != 0 {
            let i_idx_b = (pNeighAvail.iTopAvail != 0
                && (pNeighAvail.iTopType == MB_TYPE_INTRA_PCM
                    || ((pNeighAvail.iTopCbp >> 4) == 2))) as usize;
            let i_idx_a = (pNeighAvail.iLeftAvail != 0
                && (pNeighAvail.iLeftType == MB_TYPE_INTRA_PCM
                    || ((pNeighAvail.iLeftCbp >> 4) == 2))) as usize;
            let b5 = cbp_bin!(2 * CTX_NUM_CBP as usize + i_idx_a + (i_idx_b << 1));
            *uiCbp = cbp + (1 << (4 + b5));
        }
    }
    st.store(engine);
    ERR_NONE
}

#[inline]
pub fn ParseDeltaQpCabac(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    iQpDelta: &mut i32,
) -> i32 {
    let cabac_win = pCtx.rbsp;
    let mut uiCode: u32 = 0;
    let pCurrSlice = &mut pCurDqLayer.sLayerInfo.sSliceInLayer;
    *iQpDelta = 0;
    let pBinCtx = NEW_CTX_OFFSET_DELTA_QP as usize;
    let iCtxInc = (pCurrSlice.iLastDeltaQp != 0) as i32;

    let mut err = DecodeBinCabac(
        cabac_win,
        &mut *pCtx.sCabacDecEngine,
        &mut pCtx.pCabacCtx[pBinCtx + iCtxInc as usize],
        &mut uiCode,
    );
    if err != ERR_NONE {
        return err;
    }
    if uiCode != 0 {
        err = DecodeUnaryBinCabac(
            cabac_win,
            &mut *pCtx.sCabacDecEngine,
            &mut pCtx.pCabacCtx[pBinCtx + 2..pBinCtx + 2 + (1 + 1) as usize],
            1,
            &mut uiCode,
        );
        if err != ERR_NONE {
            return err;
        }
        uiCode += 1;
        *iQpDelta = ((uiCode + 1) >> 1) as i32;
        if (uiCode & 1) == 0 {
            *iQpDelta = -*iQpDelta;
        }
    }
    pCurrSlice.iLastDeltaQp = *iQpDelta;
    ERR_NONE
}

/// `mb_type` is `(*pDec).pMbType`, the picture's family, not `grid.mb_type`: the
const _: () = {
    let mut i = 0;
    while i < 64 {
        assert!(g_kuiIdx2CtxSignificantCoeffFlag8x8[i] < 15);
        assert!(g_kuiIdx2CtxLastSignificantCoeffFlag8x8[i] < 9);
        i += 1;
    }
    assert!(NEW_CTX_OFFSET_LAST_8x8 == NEW_CTX_OFFSET_MAP_8x8 + 15);
    assert!(NEW_CTX_OFFSET_ONE_8x8 == NEW_CTX_OFFSET_MAP_8x8 + 24);
    assert!(NEW_CTX_OFFSET_ABS_8x8 == NEW_CTX_OFFSET_MAP_8x8 + 29);
    assert!((NEW_CTX_OFFSET_MAP_8x8 as usize) + 34 <= WELS_CONTEXT_COUNT);
    assert!(NEW_CTX_OFFSET_ABS == NEW_CTX_OFFSET_ONE + 5);
    let mut r = 1;
    while r <= 10 {
        if r != LUMA_DC_AC_8 as usize {
            let max_pos = g_kMaxPos[r] as usize;
            let map_off = g_kBlockCat2CtxOffsetMap[r] as usize;
            let last_off = g_kBlockCat2CtxOffsetLast[r] as usize;
            assert!(max_pos <= 15);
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
    nz_pos: &[u8; 64],
    count: usize,
    pScanTable: &[u8],
    sTCoeff: &mut [i16],
    pDeQuantMul: &[u16; 64],
    hi_qp: bool,
    shift_hi: u32,
    shift_lo: u32,
    round_lo: i32,
) -> Result<(), i32> {
    let mut st = CabacState::load(engine);
    let pos = &mut engine.pos;
    let mut c1: usize = 1;
    let mut c2: usize = 0;
    for idx in (0..count).rev() {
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
        let j = nz_pos[idx] as usize;
        let i = pScanTable[j] as usize;
        let prod = sig_val.wrapping_mul(pDeQuantMul[i] as i32);
        sTCoeff[i] = if hi_qp {
            prod.wrapping_shl(shift_hi) as i16
        } else {
            (prod.wrapping_add(round_lo) >> shift_lo) as i16
        };
    }
    st.store(engine);
    Ok(())
}

/// Fast path for `ParseResidualBlockCabac8x8` when `iResProp == LUMA_DC_AC_8` (all callers).
/// Kept out of line so `WelsDecodeMbCabacResidualHelper` stays compact and this loop gets
/// the full register file with zero spills.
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
    let mut nz_pos = [0u8; 64];
    let mut count = 0usize;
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
            nz_pos[count & 63] = i as u8;
            count += 1;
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
        nz_pos[count & 63] = 63;
        count += 1;
    }

    let count_clamped = count.min(64);
    if pScanTable.len() < 64 || sTCoeff.len() < 64 {
        st.store(engine);
        parse_residual_block_cabac_luma8x8_fallback(
            cabac_win,
            engine,
            ctx8,
            &nz_pos,
            count_clamped,
            pScanTable,
            sTCoeff,
            pDeQuantMul,
            hi_qp,
            shift_hi,
            shift_lo,
            round_lo,
        )?;
        return Ok(count);
    }

    let scan: &[u8; 64] = (&pScanTable[..64]).try_into().unwrap();
    let coeff: &mut [i16; 64] = (&mut sTCoeff[..64]).try_into().unwrap();
    let mut c1: usize = 1;
    let mut c2: usize = 0;
    let mut idx = count_clamped;
    while idx > 0 {
        idx -= 1;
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
        let j = (nz_pos[idx] & 63) as usize;
        let i = (scan[j] & 63) as usize;
        let prod = sig_val.wrapping_mul(pDeQuantMul[i] as i32);
        coeff[i] = if hi_qp {
            prod.wrapping_shl(shift_hi) as i16
        } else {
            (prod.wrapping_add(round_lo) >> shift_lo) as i16
        };
    }
    st.store(engine);
    Ok(count)
}

#[inline]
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

#[cold]
#[inline(never)]
fn parse_residual_block_cabac_ac_levels_fallback(
    cabac_win: &[u8],
    engine: &mut super::cabac_decoder::SWelsCabacDecEngine,
    one_ctx: &mut [SWelsCabacCtx; 5],
    abs_ctx: &mut [SWelsCabacCtx; 5],
    nz_pos: &[u8; 16],
    count: usize,
    max_c2: usize,
    pScanTable: &[u8],
    sTCoeff: &mut [i16],
    default_dequant: &[u16; 8],
    custom_dequant: Option<&[u32; 16]>,
) -> Result<(), i32> {
    let mut st = CabacState::load(engine);
    let pos = &mut engine.pos;
    let mut c1: usize = 1;
    let mut c2: usize = 0;
    for idx in (0..count).rev() {
        let gt1 = match st.decode_bin(cabac_win, pos, &mut one_ctx[c1.min(4)]) {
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
        let j = nz_pos[idx] as usize;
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
    Ok(())
}

/// Decodes a nonzero 4x4 non-DC residual block with hoisted context and output slice bounds.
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

    let mut nz_pos = [0u8; 16];
    let mut count = 0usize;
    let mut st = CabacState::load(engine);
    let pos = &mut engine.pos;

    {
        let (map_region, last_region) = ctxs.split_at_mut(NEW_CTX_OFFSET_LAST as usize);
        let map_ctx = &mut map_region[map_off..map_off + i1];
        let last_ctx = &mut last_region[last_off..last_off + i1];
        let mut reached_end = true;
        for (i, (mc, lc)) in map_ctx.iter_mut().zip(last_ctx.iter_mut()).enumerate() {
            let sig = match st.decode_bin(cabac_win, pos, mc) {
                Ok(b) => b,
                Err(err) => {
                    st.store(engine);
                    return Err(err);
                }
            };
            if sig != 0 {
                nz_pos[count & 15] = i as u8;
                count += 1;
                let last = match st.decode_bin(cabac_win, pos, lc) {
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
    let count_clamped = count.min(16);

    if custom_dequant.is_some() || pScanTable.len() <= i1 || sTCoeff.len() < 16 {
        st.store(engine);
        parse_residual_block_cabac_ac_levels_fallback(
            cabac_win,
            engine,
            one_ctx,
            abs_ctx,
            &nz_pos,
            count_clamped,
            max_c2,
            pScanTable,
            sTCoeff,
            default_dequant,
            custom_dequant,
        )?;
        return Ok(count as u8);
    }

    let scan = &pScanTable[..=i1];
    let coeff: &mut [i16; 16] = (&mut sTCoeff[..16]).try_into().unwrap();
    let mut c1: usize = 1;
    let mut c2: usize = 0;
    let mut idx = count_clamped;
    while idx > 0 {
        idx -= 1;
        let gt1 = match st.decode_bin(cabac_win, pos, &mut one_ctx[c1.min(4)]) {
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
        let j = (nz_pos[idx] as usize).min(i1);
        let scan_idx = (scan[j] & 15) as usize;
        let mul = default_dequant[scan_idx & 0x07] as i32;
        coeff[scan_idx] = sig_val.wrapping_mul(mul) as i16;
    }
    st.store(engine);
    Ok(count as u8)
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
            let sig = match st.decode_bin(cabac_win, pos, mc) {
                Ok(b) => b,
                Err(err) => {
                    st.store(engine);
                    return Err(err);
                }
            };
            if sig != 0 {
                nz_pos[count & 15] = i as u8;
                count += 1;
                let last = match st.decode_bin(cabac_win, pos, lc) {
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
        let gt1 = match st.decode_bin(cabac_win, pos, &mut one_ctx[c1.min(4)]) {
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

#[inline(always)]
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
    let mut n_a: i8 = IS_INTRA(curr_mb_type) as i8;
    let mut n_b: i8 = n_a;
    if is_dc {
        if pNeighAvail.iTopAvail != 0 {
            let top_xy = (iCurrBlkXy - iMbWidth) as usize;
            n_b = (*mb_type.get(top_xy) == MB_TYPE_INTRA_PCM
                || ((*cbf_dc.get(top_xy) >> iResProp) & 1) != 0) as i8;
        }
        if pNeighAvail.iLeftAvail != 0 {
            let left_xy = (iCurrBlkXy - 1) as usize;
            n_a = (*mb_type.get(left_xy) == MB_TYPE_INTRA_PCM
                || ((*cbf_dc.get(left_xy) >> iResProp) & 1) != 0) as i8;
        }
    } else {
        let curr_is_pcm = curr_mb_type == MB_TYPE_INTRA_PCM;
        let top_nzc = pNonZeroCountCache[cur_nzc_idx - 8];
        if top_nzc != 0xff {
            n_b = (top_nzc != 0
                || if g_kTopBlkInsideMb[z_idx] != 0 {
                    curr_is_pcm
                } else {
                    *mb_type.get((iCurrBlkXy - iMbWidth) as usize) == MB_TYPE_INTRA_PCM
                }) as i8;
        }
        let left_nzc = pNonZeroCountCache[cur_nzc_idx - 1];
        if left_nzc != 0xff {
            n_a = (left_nzc != 0
                || if g_kLeftBlkInsideMb[z_idx] != 0 {
                    curr_is_pcm
                } else {
                    *mb_type.get((iCurrBlkXy - 1) as usize) == MB_TYPE_INTRA_PCM
                }) as i8;
        }
    }

    let ctx_inc = (n_a as i32) + ((n_b as i32) << 1);
    let ctx_offset =
        (NEW_CTX_OFFSET_CBF + g_kBlockCat2CtxOffsetCBF[iResProp as usize] as i32 + ctx_inc)
            as usize;
    let mut ui_cbp_bit = 0u32;
    let err = DecodeBinCabac(
        pCtx.rbsp,
        &mut *pCtx.sCabacDecEngine,
        &mut pCtx.pCabacCtx[ctx_offset],
        &mut ui_cbp_bit,
    );
    if err != ERR_NONE {
        return err;
    }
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
        let src = &pCtx.sRawData.window_from(pBsAux.start)[iPcmStart..];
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
            for r in 0..rows {
                let row = base + r * stride;
                dst[row..row + width].copy_from_slice(&src[s..s + width]);
                s += width;
            }
        }
    }

    pBsAux.cursor.set_pos(iPcmStart + 384);

    *pCurDqLayer.grid.luma_qp.get_mut(iMbXy) = 0;
    let pChromaQp = pCurDqLayer.grid.chroma_qp.get_mut(iMbXy);
    pChromaQp[0] = 0;
    pChromaQp[1] = 0;
    pCurDqLayer.grid.nzc.get_mut(iMbXy).fill(16);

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
