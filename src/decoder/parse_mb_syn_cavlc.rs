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

//! # Macroblock Syntax Parsing & CAVLC Entropy Decoding
//!
//! C++: `codec/decoder/core/src/parse_mb_syn_cavlc.cpp`,
//! `codec/decoder/core/inc/parse_mb_syn_cavlc.h`.
//!
//! Implements macroblock-level syntax parsing, context-adaptive variable-length
//! decoding (CAVLC), neighbor availability derivation, intra prediction mode
//! verification, and inter-frame motion information parsing for H.264 / AVC decoding.

#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![deny(unsafe_code)]
#![forbid(unsafe_code)]

use crate::safe::bits::BsCursor;

// ============================================================================
// Constants & Error Codes
// ============================================================================

pub const MAX_LEVEL_PREFIX: i32 = 15;
/// ITU-T H.264 9.2.2.1 Note: in High-family profiles `level_prefix` may reach
/// `11 + bit_depth` (`19` for 8-bit video), whereas Baseline, Main, and Extended
/// cap `level_prefix` at 15 (A.2.1–A.2.3). Departs from upstream
/// `parse_mb_syn_cavlc.cpp:48`.
pub const MAX_LEVEL_PREFIX_HIGH: i32 = 19;

#[inline(always)]
pub const fn max_level_prefix_for_profile(profile_idc: u8) -> i32 {
    match profile_idc {
        100 | 110 | 122 | 244 | 44 | 86 => MAX_LEVEL_PREFIX_HIGH,
        _ => MAX_LEVEL_PREFIX,
    }
}
pub const LIST_0: usize = 0;
pub const LIST_1: usize = 1;
pub const LIST_A: usize = 2;

pub const REF_NOT_AVAIL: i8 = -2;
pub const REF_NOT_IN_LIST: i8 = -1;

use crate::decoder::error_code::*;

pub const dsBitstreamError: i32 = 0x04;

// AVC Macroblock Types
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

pub const MB_TYPE_INTER: u32 = MB_TYPE_16x16
    | MB_TYPE_16x8
    | MB_TYPE_8x16
    | MB_TYPE_8x8
    | MB_TYPE_8x8_REF0
    | MB_TYPE_SKIP
    | MB_TYPE_DIRECT;

#[inline(always)]
pub const fn IS_INTRANxN(t: u32) -> bool {
    (t & (MB_TYPE_INTRA4x4 | MB_TYPE_INTRA8x8)) != 0
}
#[inline(always)]
pub const fn IS_INTRA16x16(t: u32) -> bool {
    (t & MB_TYPE_INTRA16x16) != 0
}
#[inline(always)]
pub const fn IS_INTER(t: u32) -> bool {
    (t & MB_TYPE_INTER) != 0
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
    (t & (MB_TYPE_8x8 | MB_TYPE_8x8_REF0)) != 0
}
#[inline(always)]
pub const fn IS_DIRECT(t: u32) -> bool {
    (t & MB_TYPE_DIRECT) != 0
}
#[inline(always)]
pub const fn IS_SUB_8x8(sub_type: u32) -> bool {
    (sub_type & SUB_MB_TYPE_8x8) != 0
}
#[inline(always)]
pub const fn IS_SUB_8x4(sub_type: u32) -> bool {
    (sub_type & SUB_MB_TYPE_8x4) != 0
}
#[inline(always)]
pub const fn IS_SUB_4x8(sub_type: u32) -> bool {
    (sub_type & SUB_MB_TYPE_4x8) != 0
}
#[inline(always)]
pub const fn IS_SUB_4x4(sub_type: u32) -> bool {
    (sub_type & SUB_MB_TYPE_4x4) != 0
}
#[inline(always)]
pub const fn IS_DIR(a: u32, part: usize, list: usize) -> bool {
    (a & (MB_TYPE_P0L0 << (part + 2 * list))) != 0
}

// Intra prediction mode identifiers
pub const I16_PRED_V: i8 = 0;
pub const I16_PRED_H: i8 = 1;
pub const I16_PRED_DC: i8 = 2;
pub const I16_PRED_P: i8 = 3;
pub const I16_PRED_DC_L: i8 = 4;
pub const I16_PRED_DC_T: i8 = 5;
pub const I16_PRED_DC_128: i8 = 6;
pub const MAX_PRED_MODE_ID_I16x16: i8 = 3;

pub const I4_PRED_V: i8 = 0;
pub const I4_PRED_H: i8 = 1;
pub const I4_PRED_DC: i8 = 2;
pub const I4_PRED_DDL: i8 = 3;
pub const I4_PRED_DDR: i8 = 4;
pub const I4_PRED_VR: i8 = 5;
pub const I4_PRED_HD: i8 = 6;
pub const I4_PRED_VL: i8 = 7;
pub const I4_PRED_HU: i8 = 8;
pub const I4_PRED_DC_L: i8 = 9;
pub const I4_PRED_DC_T: i8 = 10;
pub const I4_PRED_DC_128: i8 = 11;
pub const I4_PRED_DDL_TOP: i8 = 12;
pub const I4_PRED_VL_TOP: i8 = 13;
pub const MAX_PRED_MODE_ID_I4x4: i8 = 8;

pub const C_PRED_DC: i8 = 0;
pub const C_PRED_H: i8 = 1;
pub const C_PRED_V: i8 = 2;
pub const C_PRED_P: i8 = 3;
pub const C_PRED_DC_L: i8 = 4;
pub const C_PRED_DC_T: i8 = 5;
pub const C_PRED_DC_128: i8 = 6;

// Residual block properties (retained for legacy `GetMbResProperty` unit tests)
#[cfg(test)]
pub const I16_LUMA_DC: i32 = 1;
#[cfg(test)]
pub const I16_LUMA_AC: i32 = 2;
#[cfg(test)]
pub const LUMA_DC_AC: i32 = 3;
#[cfg(test)]
pub const CHROMA_DC: i32 = 4;
#[cfg(test)]
pub const CHROMA_AC: i32 = 5;
#[cfg(test)]
pub const LUMA_DC_AC_8: i32 = 6;
#[cfg(test)]
pub const CHROMA_DC_U: i32 = 7;
#[cfg(test)]
pub const CHROMA_DC_V: i32 = 8;
#[cfg(test)]
pub const CHROMA_AC_U: i32 = 9;
#[cfg(test)]
pub const CHROMA_AC_V: i32 = 10;
#[cfg(test)]
pub const LUMA_DC_AC_INTRA: i32 = 11;
#[cfg(test)]
pub const LUMA_DC_AC_INTER: i32 = 12;
#[cfg(test)]
pub const CHROMA_DC_U_INTER: i32 = 13;
#[cfg(test)]
pub const CHROMA_DC_V_INTER: i32 = 14;
#[cfg(test)]
pub const CHROMA_AC_U_INTER: i32 = 15;
#[cfg(test)]
pub const CHROMA_AC_V_INTER: i32 = 16;
#[cfg(test)]
pub const LUMA_DC_AC_INTRA_8: i32 = 17;
#[cfg(test)]
pub const LUMA_DC_AC_INTER_8: i32 = 18;

// ============================================================================
// Core Data Structures
// ============================================================================

/// 32-bit big-endian bit window cache for CAVLC parsing (retained for unit tests).
#[cfg(test)]
#[derive(Debug, Copy, Clone)]
pub struct TagReadBitsCache<'a> {
    pub uiCache32Bit: u32,
    pub uiRemainBits: u8,
    pub pBuf: &'a [u8],
}
#[cfg(test)]
pub type SReadBitsCache<'a> = TagReadBitsCache<'a>;

#[cfg(test)]
impl Default for TagReadBitsCache<'_> {
    fn default() -> Self {
        Self {
            uiCache32Bit: 0,
            uiRemainBits: 0,
            pBuf: &[],
        }
    }
}

/// Neighbor availability tracking descriptor
#[repr(C)]
#[derive(Debug, Copy, Clone, Default)]
pub struct SWelsNeighAvail {
    // Field order matches `SWelsNeighAvail` in
    // `codec/decoder/core/inc/mb_cache.h` — while C++ shared this struct via raw
    // pointer casts between the CAVLC, CABAC and slice-decode modules, Rust shares
    // it via safe references.
    pub iTopAvail: i32,
    pub iLeftAvail: i32,
    pub iRightTopAvail: i32,
    pub iLeftTopAvail: i32,

    pub iLeftType: u32,
    pub iTopType: u32,
    pub iLeftTopType: u32,
    pub iRightTopType: u32,

    pub iTopCbp: u8,
    pub iLeftCbp: u8,
    pub iDummy: [u8; 2],
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct SI16PredInfo {
    pub iPredMode: i8,
    pub iLeftAvail: i8,
    pub iTopAvail: i8,
    pub iLeftTopAvail: i8,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct SI4PredInfo {
    pub iPredMode: i8,
    pub iLeftAvail: i8,
    pub iTopAvail: i8,
    pub iLeftTopAvail: i8,
}

/// VLC lookup table pointers — `SVlcTable`, `codec/decoder/core/inc/vlc_decoder.h`.
///
/// Each pointer refers to a table of `[value, bit-count]` pairs of varying length.
/// `'static` because every entry is a `static` table in `vlc_tables.rs`, built once
/// per decoder by [`InitVlcTable`].
#[derive(Clone, Copy)]
pub struct SVlcTable {
    pub kpCoeffTokenVlcTable: [[&'static [[u8; 2]]; 8]; 4],
    pub kpChromaCoeffTokenVlcTable: &'static [[u8; 2]],
    pub kpZeroTable: [&'static [[u8; 2]]; 7],
    pub kpTotalZerosTable: [[&'static [[u8; 2]]; 15]; 2],
}

/// C++: `InitVlcTable`, `codec/decoder/core/inc/vlc_decoder.h`.
pub fn InitVlcTable(pVlcTable: &mut SVlcTable) {
    use crate::decoder::vlc_tables::*;
    pVlcTable.kpChromaCoeffTokenVlcTable = &g_kuiVlcChromaTable;

    pVlcTable.kpCoeffTokenVlcTable = [[&[]; 8]; 4];
    pVlcTable.kpCoeffTokenVlcTable[0][0] = &g_kuiVlcTable_0;
    pVlcTable.kpCoeffTokenVlcTable[0][1] = &g_kuiVlcTable_1;
    pVlcTable.kpCoeffTokenVlcTable[0][2] = &g_kuiVlcTable_2;
    pVlcTable.kpCoeffTokenVlcTable[0][3] = &g_kuiVlcTable_3;

    pVlcTable.kpCoeffTokenVlcTable[1][0] = &g_kuiVlcTable_0_0;
    pVlcTable.kpCoeffTokenVlcTable[1][1] = &g_kuiVlcTable_0_1;
    pVlcTable.kpCoeffTokenVlcTable[1][2] = &g_kuiVlcTable_0_2;
    pVlcTable.kpCoeffTokenVlcTable[1][3] = &g_kuiVlcTable_0_3;

    pVlcTable.kpCoeffTokenVlcTable[2][0] = &g_kuiVlcTable_1_0;
    pVlcTable.kpCoeffTokenVlcTable[2][1] = &g_kuiVlcTable_1_1;
    pVlcTable.kpCoeffTokenVlcTable[2][2] = &g_kuiVlcTable_1_2;
    pVlcTable.kpCoeffTokenVlcTable[2][3] = &g_kuiVlcTable_1_3;

    pVlcTable.kpCoeffTokenVlcTable[3][0] = &g_kuiVlcTable_2_0;
    pVlcTable.kpCoeffTokenVlcTable[3][1] = &g_kuiVlcTable_2_1;
    pVlcTable.kpCoeffTokenVlcTable[3][2] = &g_kuiVlcTable_2_2;
    pVlcTable.kpCoeffTokenVlcTable[3][3] = &g_kuiVlcTable_2_3;
    pVlcTable.kpCoeffTokenVlcTable[3][4] = &g_kuiVlcTable_2_4;
    pVlcTable.kpCoeffTokenVlcTable[3][5] = &g_kuiVlcTable_2_5;
    pVlcTable.kpCoeffTokenVlcTable[3][6] = &g_kuiVlcTable_2_6;
    pVlcTable.kpCoeffTokenVlcTable[3][7] = &g_kuiVlcTable_2_7;

    pVlcTable.kpZeroTable[0] = &g_kuiZeroLeftTable0;
    pVlcTable.kpZeroTable[1] = &g_kuiZeroLeftTable1;
    pVlcTable.kpZeroTable[2] = &g_kuiZeroLeftTable2;
    pVlcTable.kpZeroTable[3] = &g_kuiZeroLeftTable3;
    pVlcTable.kpZeroTable[4] = &g_kuiZeroLeftTable4;
    pVlcTable.kpZeroTable[5] = &g_kuiZeroLeftTable5;
    pVlcTable.kpZeroTable[6] = &g_kuiZeroLeftTable6;

    pVlcTable.kpTotalZerosTable[0][0] = &g_kuiTotalZerosTable0;
    pVlcTable.kpTotalZerosTable[0][1] = &g_kuiTotalZerosTable1;
    pVlcTable.kpTotalZerosTable[0][2] = &g_kuiTotalZerosTable2;
    pVlcTable.kpTotalZerosTable[0][3] = &g_kuiTotalZerosTable3;
    pVlcTable.kpTotalZerosTable[0][4] = &g_kuiTotalZerosTable4;
    pVlcTable.kpTotalZerosTable[0][5] = &g_kuiTotalZerosTable5;
    pVlcTable.kpTotalZerosTable[0][6] = &g_kuiTotalZerosTable6;
    pVlcTable.kpTotalZerosTable[0][7] = &g_kuiTotalZerosTable7;
    pVlcTable.kpTotalZerosTable[0][8] = &g_kuiTotalZerosTable8;
    pVlcTable.kpTotalZerosTable[0][9] = &g_kuiTotalZerosTable9;
    pVlcTable.kpTotalZerosTable[0][10] = &g_kuiTotalZerosTable10;
    pVlcTable.kpTotalZerosTable[0][11] = &g_kuiTotalZerosTable11;
    pVlcTable.kpTotalZerosTable[0][12] = &g_kuiTotalZerosTable12;
    pVlcTable.kpTotalZerosTable[0][13] = &g_kuiTotalZerosTable13;
    pVlcTable.kpTotalZerosTable[0][14] = &g_kuiTotalZerosTable14;
    pVlcTable.kpTotalZerosTable[1][0] = &g_kuiTotalZerosChromaTable0;
    pVlcTable.kpTotalZerosTable[1][1] = &g_kuiTotalZerosChromaTable1;
    pVlcTable.kpTotalZerosTable[1][2] = &g_kuiTotalZerosChromaTable2;
}

// Forward definitions of the decoder ABI structs
use crate::common::macros::WelsMedian;
use crate::decoder::decoder_context::{PicRefs, SliceCtx};
pub use crate::decoder::picture::SPicture;

use crate::decoder::dec_golomb::{BsGetOneBit, BsGetSe, BsGetTe0, BsGetUe};
pub use crate::decoder::decode_slice::{g_ksInterBSubMbTypeInfo, g_ksInterPSubMbTypeInfo};
pub use crate::decoder::decode_slice::{
    g_kuiCache30ScanIdx, g_kuiCache48CountScan4Idx, g_kuiChromaDcScan, g_kuiDequantCoeff,
    g_kuiLumaDcZigzagScan, g_kuiScan4, g_kuiScan8, g_kuiZigzagScan, g_kuiZigzagScan8x8, IS_INTRA,
};
pub use crate::decoder::decoder_core::DqLayerState;
use crate::decoder::mv_pred::{
    FillSpatialDirect8x8Mv, FillTemporalDirect8x8Mv, MapColToList0, PredBDirectTemporal,
    PredInter8x16Mv, PredInter16x8Mv, PredMv, PredMvBDirectSpatial, SubMbType, Update8x8RefIdx,
    UpdateP8x16MotionInfo, UpdateP16x8MotionInfo, UpdateP16x16MotionInfo,
};
use crate::decoder::parse_mb_syn_cabac::g_kuiDequantCoeff8x8;
use crate::decoder::slice::EWelsSliceType;

#[cfg(test)]
#[inline(always)]
pub fn POP_BUFFER(pBitsCache: &mut SReadBitsCache<'_>, iCount: u32) {
    {
        pBitsCache.uiCache32Bit = pBitsCache.uiCache32Bit.wrapping_shl(iCount);
        pBitsCache.uiRemainBits = pBitsCache.uiRemainBits.wrapping_sub(iCount as u8);
    }
}

#[cfg(test)]
#[inline(always)]
pub fn SHIFT_BUFFER(pBitsCache: &mut SReadBitsCache<'_>) {
    {
        // pBuf is advanced FIRST, so the two bytes shifted in are the
        // original pBuf[4] and pBuf[5].
        pBitsCache.pBuf = pBitsCache.pBuf.get(2..).unwrap_or(&[]);
        let pBuf = pBitsCache.pBuf;
        let b23 = if let Some(&[_, _, b2, b3]) = pBuf.first_chunk::<4>() {
            u16::from_be_bytes([b2, b3]) as u32
        } else {
            let b2 = pBuf.get(2).copied().unwrap_or(0) as u32;
            let b3 = pBuf.get(3).copied().unwrap_or(0) as u32;
            (b2 << 8) | b3
        };
        pBitsCache.uiRemainBits = pBitsCache.uiRemainBits.wrapping_add(16);
        let shift = 32u32.wrapping_sub(pBitsCache.uiRemainBits as u32);
        pBitsCache.uiCache32Bit |= b23.wrapping_shl(shift);
    }
}

#[inline(always)]
#[cfg(test)]
pub fn wels_non_zero_count_average(nA: i8, nB: i8) -> i8 {
    let mut nC = (nA as i32) + (nB as i32) + 1;
    let shift = if nA != -1 && nB != -1 { 1 } else { 0 };
    nC >>= shift;
    let add = if nA == -1 && nB == -1 { 1 } else { 0 };
    (nC + add) as i8
}

// ============================================================================
// Static Lookup Tables
// ============================================================================

#[cfg(test)]
pub static g_kuiNcMapTable: [u8; 17] = [0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3];

pub const g_kuiVlcTableNeedMoreBitsThread: [u8; 3] = [4, 4, 8];
pub static g_kuiVlcTableMoreBitsCount0: [u8; 4] = [8, 2, 1, 1];
pub static g_kuiVlcTableMoreBitsCount1: [u8; 4] = [6, 3, 1, 1];
pub static g_kuiVlcTableMoreBitsCount2: [u8; 8] = [2, 2, 2, 2, 1, 1, 1, 1];

#[cfg(test)]
pub static g_kuiTotalZerosBitNumMap: [u8; 15] = [9, 6, 6, 5, 5, 6, 6, 6, 6, 5, 4, 4, 3, 2, 1];
#[cfg(test)]
pub static g_kuiTotalZerosBitNumChromaMap: [u8; 3] = [3, 2, 1];
#[cfg(test)]
pub static g_kuiZeroLeftBitNumMap: [u8; 16] = [0, 1, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3];

pub static g_ksI16PredInfo: [SI16PredInfo; 4] = [
    SI16PredInfo {
        iPredMode: I16_PRED_V,
        iLeftAvail: 0,
        iTopAvail: 1,
        iLeftTopAvail: 0,
    },
    SI16PredInfo {
        iPredMode: I16_PRED_H,
        iLeftAvail: 1,
        iTopAvail: 0,
        iLeftTopAvail: 0,
    },
    SI16PredInfo {
        iPredMode: 0,
        iLeftAvail: 0,
        iTopAvail: 0,
        iLeftTopAvail: 0,
    },
    SI16PredInfo {
        iPredMode: I16_PRED_P,
        iLeftAvail: 1,
        iTopAvail: 1,
        iLeftTopAvail: 1,
    },
];

pub static g_ksChromaPredInfo: [SI16PredInfo; 4] = [
    SI16PredInfo {
        iPredMode: 0,
        iLeftAvail: 0,
        iTopAvail: 0,
        iLeftTopAvail: 0,
    },
    SI16PredInfo {
        iPredMode: C_PRED_H,
        iLeftAvail: 1,
        iTopAvail: 0,
        iLeftTopAvail: 0,
    },
    SI16PredInfo {
        iPredMode: C_PRED_V,
        iLeftAvail: 0,
        iTopAvail: 1,
        iLeftTopAvail: 0,
    },
    SI16PredInfo {
        iPredMode: C_PRED_P,
        iLeftAvail: 1,
        iTopAvail: 1,
        iLeftTopAvail: 1,
    },
];

pub static g_ksI4PredInfo: [SI4PredInfo; 9] = [
    SI4PredInfo {
        iPredMode: I4_PRED_V,
        iLeftAvail: 0,
        iTopAvail: 1,
        iLeftTopAvail: 0,
    },
    SI4PredInfo {
        iPredMode: I4_PRED_H,
        iLeftAvail: 1,
        iTopAvail: 0,
        iLeftTopAvail: 0,
    },
    SI4PredInfo {
        iPredMode: 0,
        iLeftAvail: 0,
        iTopAvail: 0,
        iLeftTopAvail: 0,
    },
    SI4PredInfo {
        iPredMode: I4_PRED_DDL,
        iLeftAvail: 0,
        iTopAvail: 1,
        iLeftTopAvail: 0,
    },
    SI4PredInfo {
        iPredMode: I4_PRED_DDR,
        iLeftAvail: 1,
        iTopAvail: 1,
        iLeftTopAvail: 1,
    },
    SI4PredInfo {
        iPredMode: I4_PRED_VR,
        iLeftAvail: 1,
        iTopAvail: 1,
        iLeftTopAvail: 1,
    },
    SI4PredInfo {
        iPredMode: I4_PRED_HD,
        iLeftAvail: 1,
        iTopAvail: 1,
        iLeftTopAvail: 1,
    },
    SI4PredInfo {
        iPredMode: I4_PRED_VL,
        iLeftAvail: 0,
        iTopAvail: 1,
        iLeftTopAvail: 0,
    },
    SI4PredInfo {
        iPredMode: I4_PRED_HU,
        iLeftAvail: 1,
        iTopAvail: 0,
        iLeftTopAvail: 0,
    },
];

pub const g_kuiVlcTrailingOneTotalCoeffTable: [[u8; 2]; 62] = [
    [0, 0],
    [0, 1],
    [1, 1],
    [0, 2],
    [1, 2],
    [2, 2],
    [0, 3],
    [1, 3],
    [2, 3],
    [3, 3],
    [0, 4],
    [1, 4],
    [2, 4],
    [3, 4],
    [0, 5],
    [1, 5],
    [2, 5],
    [3, 5],
    [0, 6],
    [1, 6],
    [2, 6],
    [3, 6],
    [0, 7],
    [1, 7],
    [2, 7],
    [3, 7],
    [0, 8],
    [1, 8],
    [2, 8],
    [3, 8],
    [0, 9],
    [1, 9],
    [2, 9],
    [3, 9],
    [0, 10],
    [1, 10],
    [2, 10],
    [3, 10],
    [0, 11],
    [1, 11],
    [2, 11],
    [3, 11],
    [0, 12],
    [1, 12],
    [2, 12],
    [3, 12],
    [0, 13],
    [1, 13],
    [2, 13],
    [3, 13],
    [0, 14],
    [1, 14],
    [2, 14],
    [3, 14],
    [0, 15],
    [1, 15],
    [2, 15],
    [3, 15],
    [0, 16],
    [1, 16],
    [2, 16],
    [3, 16],
];

// ============================================================================
// Neighborhood Availability & Context Loading
// ============================================================================

#[cold]
#[inline(never)]
fn get_neighbor_avail_mb_type_slow(
    na: &mut SWelsNeighAvail,
    dq: &DqLayerState,
    pDec: &SPicture,
) {
    let iCurXy = dq.iMbXyIndex;
    let iCurX = dq.iMbX;
    let iCurY = dq.iMbY;
    let s_idc = dq.grid.slice_idc.as_slice();
    let cbp = dq.grid.cbp.as_slice();
    let mb_type = pDec.pMbType.as_slice();
    let iCurSliceIdc = s_idc[iCurXy as usize];

    let mut iLeftXy = 0usize;
    let mut iTopXy = 0usize;
    let mut iLeftTopXy = 0usize;
    let mut iRightTopXy = 0usize;

    if iCurX != 0 {
        iLeftXy = (iCurXy - 1) as usize;
        na.iLeftAvail = if s_idc[iLeftXy] == iCurSliceIdc { 1 } else { 0 };
        na.iLeftCbp = if na.iLeftAvail != 0 {
            cbp[iLeftXy] as u8
        } else {
            0
        };
    } else {
        na.iLeftAvail = 0;
        na.iLeftTopAvail = 0;
        na.iLeftCbp = 0;
    }

    if iCurY != 0 {
        let top = iCurXy - dq.iMbWidth;
        iTopXy = top as usize;
        na.iTopAvail = if s_idc[iTopXy] == iCurSliceIdc { 1 } else { 0 };
        na.iTopCbp = if na.iTopAvail != 0 {
            cbp[iTopXy] as u8
        } else {
            0
        };

        if iCurX != 0 {
            iLeftTopXy = (top - 1) as usize;
            na.iLeftTopAvail = if s_idc[iLeftTopXy] == iCurSliceIdc {
                1
            } else {
                0
            };
        } else {
            na.iLeftTopAvail = 0;
        }

        if iCurX != (dq.iMbWidth - 1) {
            iRightTopXy = (top + 1) as usize;
            na.iRightTopAvail = if s_idc[iRightTopXy] == iCurSliceIdc {
                1
            } else {
                0
            };
        } else {
            na.iRightTopAvail = 0;
        }
    } else {
        na.iTopAvail = 0;
        na.iLeftTopAvail = 0;
        na.iRightTopAvail = 0;
        na.iTopCbp = 0;
    }

    na.iLeftType = if na.iLeftAvail != 0 { mb_type[iLeftXy] } else { 0 };
    na.iTopType = if na.iTopAvail != 0 { mb_type[iTopXy] } else { 0 };
    na.iLeftTopType = if na.iLeftTopAvail != 0 { mb_type[iLeftTopXy] } else { 0 };
    na.iRightTopType = if na.iRightTopAvail != 0 { mb_type[iRightTopXy] } else { 0 };
}

/// Evaluates spatial neighborhood availability (Left, Top, Top-Left, Top-Right)
/// for the current macroblock across slice boundaries.
pub fn GetNeighborAvailMbType(
    pNeighAvail: &mut SWelsNeighAvail,
    pCurDqLayer: Option<&DqLayerState>,
    pDec: &SPicture,
) {
    let Some(dq) = pCurDqLayer else {
        return;
    };
    let iCurX = dq.iMbX;
    let iCurY = dq.iMbY;
    let w = dq.iMbWidth;
    if iCurX > 0 && iCurY > 0 && w >= 3 && iCurX < w - 1 && dq.iMbXyIndex >= 0 {
        let wu = w as usize;
        let cur = dq.iMbXyIndex as usize;
        if cur > wu {
            let left = cur - 1;
            let top = cur - wu;
            let lt = top - 1;
            let rt = top + 1;
            if let (Some(s_idc), Some(cbp), Some(mb_type)) = (
                dq.grid.slice_idc.as_slice().get(..=cur),
                dq.grid.cbp.as_slice().get(..cur),
                pDec.pMbType.as_slice().get(..cur),
            ) {
                let cs = s_idc[cur];
                if ((s_idc[left] ^ cs) | (s_idc[top] ^ cs) | (s_idc[lt] ^ cs) | (s_idc[rt] ^ cs))
                    == 0
                {
                    pNeighAvail.iLeftAvail = 1;
                    pNeighAvail.iTopAvail = 1;
                    pNeighAvail.iLeftTopAvail = 1;
                    pNeighAvail.iRightTopAvail = 1;
                    pNeighAvail.iLeftCbp = cbp[left] as u8;
                    pNeighAvail.iTopCbp = cbp[top] as u8;
                    pNeighAvail.iLeftType = mb_type[left];
                    pNeighAvail.iTopType = mb_type[top];
                    pNeighAvail.iLeftTopType = mb_type[lt];
                    pNeighAvail.iRightTopType = mb_type[rt];
                    return;
                }
            }
        }
    }
    get_neighbor_avail_mb_type_slow(pNeighAvail, dq, pDec);
}

#[inline(always)]
fn fill_cache_nzc_both(pNonZeroCount: &mut [u8; 48], pTopNzc: &[i8; 24], pLeftNzc: &[i8; 24]) {
    pNonZeroCount[0] = 0;
    pNonZeroCount[1] = pTopNzc[12] as u8;
    pNonZeroCount[2] = pTopNzc[13] as u8;
    pNonZeroCount[3] = pTopNzc[14] as u8;
    pNonZeroCount[4] = pTopNzc[15] as u8;
    pNonZeroCount[5] = 0;
    pNonZeroCount[6] = pTopNzc[20] as u8;
    pNonZeroCount[7] = pTopNzc[21] as u8;
    pNonZeroCount[29] = 0;
    pNonZeroCount[30] = pTopNzc[22] as u8;
    pNonZeroCount[31] = pTopNzc[23] as u8;

    pNonZeroCount[8 * 1] = pLeftNzc[3] as u8;
    pNonZeroCount[8 * 2] = pLeftNzc[7] as u8;
    pNonZeroCount[8 * 3] = pLeftNzc[11] as u8;
    pNonZeroCount[8 * 4] = pLeftNzc[15] as u8;
    pNonZeroCount[5 + 8 * 1] = pLeftNzc[17] as u8;
    pNonZeroCount[5 + 8 * 2] = pLeftNzc[21] as u8;
    pNonZeroCount[5 + 8 * 4] = pLeftNzc[19] as u8;
    pNonZeroCount[5 + 8 * 5] = pLeftNzc[23] as u8;
}

#[cold]
#[inline(never)]
fn fill_cache_nzc_slow(na: &SWelsNeighAvail, pNonZeroCount: &mut [u8; 48], dq: &DqLayerState) {
    let iCurXy = dq.iMbXyIndex;
    let nzc = dq.grid.nzc.as_slice();
    if na.iTopAvail != 0 {
        let pTopNzc = &nzc[(iCurXy - dq.iMbWidth) as usize];
        for k in 0..4 {
            pNonZeroCount[1 + k] = pTopNzc[12 + k] as u8;
        }
        pNonZeroCount[0] = 0;
        pNonZeroCount[5] = 0;
        pNonZeroCount[29] = 0;
        for k in 0..2 {
            pNonZeroCount[6 + k] = pTopNzc[20 + k] as u8;
            pNonZeroCount[30 + k] = pTopNzc[22 + k] as u8;
        }
    } else {
        for k in 0..4 {
            pNonZeroCount[1 + k] = 0xFF;
        }
        pNonZeroCount[0] = 0xFF;
        pNonZeroCount[5] = 0xFF;
        pNonZeroCount[29] = 0xFF;
        for k in 0..2 {
            pNonZeroCount[6 + k] = 0xFF;
            pNonZeroCount[30 + k] = 0xFF;
        }
    }

    if na.iLeftAvail != 0 {
        let pLeftNzc = &nzc[(iCurXy - 1) as usize];
        pNonZeroCount[8 * 1] = pLeftNzc[3] as u8;
        pNonZeroCount[8 * 2] = pLeftNzc[7] as u8;
        pNonZeroCount[8 * 3] = pLeftNzc[11] as u8;
        pNonZeroCount[8 * 4] = pLeftNzc[15] as u8;

        pNonZeroCount[5 + 8 * 1] = pLeftNzc[17] as u8;
        pNonZeroCount[5 + 8 * 2] = pLeftNzc[21] as u8;
        pNonZeroCount[5 + 8 * 4] = pLeftNzc[19] as u8;
        pNonZeroCount[5 + 8 * 5] = pLeftNzc[23] as u8;
    } else {
        pNonZeroCount[8 * 1] = 0xFF;
        pNonZeroCount[8 * 2] = 0xFF;
        pNonZeroCount[8 * 3] = 0xFF;
        pNonZeroCount[8 * 4] = 0xFF;

        pNonZeroCount[5 + 8 * 1] = 0xFF;
        pNonZeroCount[5 + 8 * 2] = 0xFF;
        pNonZeroCount[5 + 8 * 4] = 0xFF;
        pNonZeroCount[5 + 8 * 5] = 0xFF;
    }
}

/// Fills the 48-entry local cache `pNonZeroCount` from neighboring macroblocks.
pub fn WelsFillCacheNonZeroCount(
    pNeighAvail: &SWelsNeighAvail,
    pNonZeroCount: &mut [u8; 48],
    pCurDqLayer: Option<&DqLayerState>,
) {
    let Some(dq) = pCurDqLayer else {
        return;
    };
    if pNeighAvail.iTopAvail != 0 && pNeighAvail.iLeftAvail != 0 && dq.iMbWidth >= 1 && dq.iMbXyIndex >= dq.iMbWidth {
        let cur = dq.iMbXyIndex as usize;
        let w = dq.iMbWidth as usize;
        let nzc = &dq.grid.nzc.as_slice()[..cur];
        fill_cache_nzc_both(pNonZeroCount, &nzc[cur - w], &nzc[cur - 1]);
    } else {
        fill_cache_nzc_slow(pNeighAvail, pNonZeroCount, dq);
    }
}

pub fn WelsFillCacheConstrain1IntraNxN(
    pNeighAvail: &SWelsNeighAvail,
    pNonZeroCount: &mut [u8; 48],
    pIntraPredMode: &mut [i8; 48],
    pCurDqLayer: &DqLayerState,
) {
    {
        WelsFillCacheNonZeroCount(pNeighAvail, pNonZeroCount, Some(pCurDqLayer));

        let na = pNeighAvail;
        let dq = pCurDqLayer;
        let iCurXy = dq.iMbXyIndex;
        let mut iTopXy = 0;
        let mut iLeftXy = 0;

        if na.iTopAvail != 0 {
            iTopXy = iCurXy - dq.iMbWidth;
        }
        if na.iLeftAvail != 0 {
            iLeftXy = iCurXy - 1;
        }

        if na.iTopAvail != 0 && IS_INTRANxN(na.iTopType) {
            let pTopMode = dq.grid.intra_pred_mode.get(iTopXy as usize);
            pIntraPredMode[1..5].copy_from_slice(&pTopMode[..4]);
        } else {
            let iPred: i8 = if IS_INTRA16x16(na.iTopType) || (MB_TYPE_INTRA_PCM == na.iTopType) {
                0x02
            } else {
                -1
            };
            for k in 0..4 {
                pIntraPredMode[1 + k] = iPred;
            }
        }

        if na.iLeftAvail != 0 && IS_INTRANxN(na.iLeftType) {
            let pLeftMode = dq.grid.intra_pred_mode.get(iLeftXy as usize);
            pIntraPredMode[0 + 8] = pLeftMode[4];
            pIntraPredMode[0 + 8 * 2] = pLeftMode[5];
            pIntraPredMode[0 + 8 * 3] = pLeftMode[6];
            pIntraPredMode[0 + 8 * 4] = pLeftMode[3];
        } else {
            let iPred: i8 = if IS_INTRA16x16(na.iLeftType) || (MB_TYPE_INTRA_PCM == na.iLeftType) {
                2
            } else {
                -1
            };
            pIntraPredMode[0 + 8] = iPred;
            pIntraPredMode[0 + 8 * 2] = iPred;
            pIntraPredMode[0 + 8 * 3] = iPred;
            pIntraPredMode[0 + 8 * 4] = iPred;
        }
    }
}

#[inline(always)]
fn all_neigh_inter(na: &SWelsNeighAvail) -> bool {
    na.iLeftAvail != 0
        && na.iTopAvail != 0
        && na.iLeftTopAvail != 0
        && na.iRightTopAvail != 0
        && IS_INTER(na.iLeftType)
        && IS_INTER(na.iTopType)
        && IS_INTER(na.iLeftTopType)
        && IS_INTER(na.iRightTopType)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fill_cache_inter_cabac_slow(
    na: &SWelsNeighAvail,
    iMvArray: &mut [[[i16; 2]; 30]; LIST_A],
    iMvdCache: &mut [[[i16; 2]; 30]; LIST_A],
    iRefIdxArray: &mut [[i8; 30]; LIST_A],
    dq: &DqLayerState,
    pDec: &SPicture,
    listCount: usize,
) {
    let cur = dq.iMbXyIndex as usize;
    let w = dq.iMbWidth as usize;
    for listIdx in 0..listCount {
        let mvs = &pDec.pMv[listIdx].as_slice()[..cur];
        let mvds = &dq.grid.mvd[listIdx].as_slice()[..cur];
        let refs = &pDec.pRefIndex[listIdx].as_slice()[..cur];
        let dst_mv = &mut iMvArray[listIdx];
        let dst_mvd = &mut iMvdCache[listIdx];
        let dst_ref = &mut iRefIdxArray[listIdx];

        if na.iLeftAvail != 0 && IS_INTER(na.iLeftType) {
            let idx = cur - 1;
            let (pMv, pMvd, pRef) = (&mvs[idx], &mvds[idx], &refs[idx]);
            dst_mv[6] = pMv[3];
            dst_mv[12] = pMv[7];
            dst_mv[18] = pMv[11];
            dst_mv[24] = pMv[15];
            dst_mvd[6] = pMvd[3];
            dst_mvd[12] = pMvd[7];
            dst_mvd[18] = pMvd[11];
            dst_mvd[24] = pMvd[15];
            dst_ref[6] = pRef[3];
            dst_ref[12] = pRef[7];
            dst_ref[18] = pRef[11];
            dst_ref[24] = pRef[15];
        } else {
            dst_mv[6] = [0, 0];
            dst_mv[12] = [0, 0];
            dst_mv[18] = [0, 0];
            dst_mv[24] = [0, 0];
            dst_mvd[6] = [0, 0];
            dst_mvd[12] = [0, 0];
            dst_mvd[18] = [0, 0];
            dst_mvd[24] = [0, 0];
            let val = if na.iLeftAvail == 0 { REF_NOT_AVAIL } else { REF_NOT_IN_LIST };
            dst_ref[6] = val;
            dst_ref[12] = val;
            dst_ref[18] = val;
            dst_ref[24] = val;
        }

        if na.iLeftTopAvail != 0 && IS_INTER(na.iLeftTopType) {
            let idx = cur - 1 - w;
            dst_mv[0] = mvs[idx][15];
            dst_mvd[0] = mvds[idx][15];
            dst_ref[0] = refs[idx][15];
        } else {
            dst_mv[0] = [0, 0];
            dst_mvd[0] = [0, 0];
            dst_ref[0] = if na.iLeftTopAvail == 0 { REF_NOT_AVAIL } else { REF_NOT_IN_LIST };
        }

        if na.iTopAvail != 0 && IS_INTER(na.iTopType) {
            let idx = cur - w;
            dst_mv[1..5].copy_from_slice(&mvs[idx][12..16]);
            dst_mvd[1..5].copy_from_slice(&mvds[idx][12..16]);
            dst_ref[1..5].copy_from_slice(&refs[idx][12..16]);
        } else {
            dst_mv[1..5].fill([0, 0]);
            dst_mvd[1..5].fill([0, 0]);
            let val = if na.iTopAvail == 0 { REF_NOT_AVAIL } else { REF_NOT_IN_LIST };
            dst_ref[1..5].fill(val);
        }

        if na.iRightTopAvail != 0 && IS_INTER(na.iRightTopType) {
            let idx = cur + 1 - w;
            dst_mv[5] = mvs[idx][12];
            dst_mvd[5] = mvds[idx][12];
            dst_ref[5] = refs[idx][12];
        } else {
            dst_mv[5] = [0, 0];
            dst_mvd[5] = [0, 0];
            dst_ref[5] = if na.iRightTopAvail == 0 { REF_NOT_AVAIL } else { REF_NOT_IN_LIST };
        }

        dst_mv[9] = [0, 0];
        dst_mv[21] = [0, 0];
        dst_mv[11] = [0, 0];
        dst_mv[17] = [0, 0];
        dst_mv[23] = [0, 0];
        dst_mvd[9] = [0, 0];
        dst_mvd[21] = [0, 0];
        dst_mvd[11] = [0, 0];
        dst_mvd[17] = [0, 0];
        dst_mvd[23] = [0, 0];
        dst_ref[9] = REF_NOT_AVAIL;
        dst_ref[21] = REF_NOT_AVAIL;
        dst_ref[11] = REF_NOT_AVAIL;
        dst_ref[17] = REF_NOT_AVAIL;
        dst_ref[23] = REF_NOT_AVAIL;
    }
}

pub fn WelsFillCacheInterCabac(
    pNeighAvail: &SWelsNeighAvail,
    pNonZeroCount: &mut [u8; 48],
    iMvArray: &mut [[[i16; 2]; 30]; LIST_A],
    iMvdCache: &mut [[[i16; 2]; 30]; LIST_A],
    iRefIdxArray: &mut [[i8; 30]; LIST_A],
    pCurDqLayer: &DqLayerState,
    pDec: &SPicture,
) {
    let dq = pCurDqLayer;
    let pSliceHeader = &dq.sLayerInfo.sSliceInLayer.sSliceHeaderExt.sSliceHeader;
    let listCount = if pSliceHeader.eSliceType == EWelsSliceType::B_SLICE {
        2
    } else {
        1
    };

    let w = dq.iMbWidth;
    if all_neigh_inter(pNeighAvail) && w >= 2 && dq.iMbXyIndex >= 0 && (dq.iMbXyIndex as usize) > (w as usize) {
        let cur = dq.iMbXyIndex as usize;
        let wu = w as usize;
        let left = cur - 1;
        let top = cur - wu;
        let lt = top - 1;
        let rt = top + 1;
        let nzc = &dq.grid.nzc.as_slice()[..cur];
        fill_cache_nzc_both(pNonZeroCount, &nzc[top], &nzc[left]);

        for listIdx in 0..listCount {
            let mvs = &pDec.pMv[listIdx].as_slice()[..cur];
            let mvds = &dq.grid.mvd[listIdx].as_slice()[..cur];
            let refs = &pDec.pRefIndex[listIdx].as_slice()[..cur];
            let dst_mv = &mut iMvArray[listIdx];
            let dst_mvd = &mut iMvdCache[listIdx];
            let dst_ref = &mut iRefIdxArray[listIdx];

            let (lmv, lmvd, lref) = (&mvs[left], &mvds[left], &refs[left]);
            dst_mv[6] = lmv[3];
            dst_mv[12] = lmv[7];
            dst_mv[18] = lmv[11];
            dst_mv[24] = lmv[15];
            dst_mvd[6] = lmvd[3];
            dst_mvd[12] = lmvd[7];
            dst_mvd[18] = lmvd[11];
            dst_mvd[24] = lmvd[15];
            dst_ref[6] = lref[3];
            dst_ref[12] = lref[7];
            dst_ref[18] = lref[11];
            dst_ref[24] = lref[15];

            dst_mv[0] = mvs[lt][15];
            dst_mvd[0] = mvds[lt][15];
            dst_ref[0] = refs[lt][15];

            dst_mv[1..5].copy_from_slice(&mvs[top][12..16]);
            dst_mvd[1..5].copy_from_slice(&mvds[top][12..16]);
            dst_ref[1..5].copy_from_slice(&refs[top][12..16]);

            dst_mv[5] = mvs[rt][12];
            dst_mvd[5] = mvds[rt][12];
            dst_ref[5] = refs[rt][12];

            dst_mv[9] = [0, 0];
            dst_mv[21] = [0, 0];
            dst_mv[11] = [0, 0];
            dst_mv[17] = [0, 0];
            dst_mv[23] = [0, 0];
            dst_mvd[9] = [0, 0];
            dst_mvd[21] = [0, 0];
            dst_mvd[11] = [0, 0];
            dst_mvd[17] = [0, 0];
            dst_mvd[23] = [0, 0];
            dst_ref[9] = REF_NOT_AVAIL;
            dst_ref[21] = REF_NOT_AVAIL;
            dst_ref[11] = REF_NOT_AVAIL;
            dst_ref[17] = REF_NOT_AVAIL;
            dst_ref[23] = REF_NOT_AVAIL;
        }
        return;
    }

    WelsFillCacheNonZeroCount(pNeighAvail, pNonZeroCount, Some(dq));
    fill_cache_inter_cabac_slow(pNeighAvail, iMvArray, iMvdCache, iRefIdxArray, dq, pDec, listCount);
}

#[inline(never)]
fn fill_cache_inter_slow(
    na: &SWelsNeighAvail,
    iMvArray: &mut [[[i16; 2]; 30]; LIST_A],
    iRefIdxArray: &mut [[i8; 30]; LIST_A],
    dq: &DqLayerState,
    pDec: &SPicture,
    listCount: usize,
) {
    let cur = dq.iMbXyIndex as usize;
    let w = dq.iMbWidth as usize;
    for listIdx in 0..listCount {
        let mvs = &pDec.pMv[listIdx].as_slice()[..cur];
        let refs = &pDec.pRefIndex[listIdx].as_slice()[..cur];
        let dst_mv = &mut iMvArray[listIdx];
        let dst_ref = &mut iRefIdxArray[listIdx];

        if na.iLeftAvail != 0 && IS_INTER(na.iLeftType) {
            let idx = cur - 1;
            let (pMv, pRef) = (&mvs[idx], &refs[idx]);
            dst_mv[6] = pMv[3];
            dst_mv[12] = pMv[7];
            dst_mv[18] = pMv[11];
            dst_mv[24] = pMv[15];
            dst_ref[6] = pRef[3];
            dst_ref[12] = pRef[7];
            dst_ref[18] = pRef[11];
            dst_ref[24] = pRef[15];
        } else {
            dst_mv[6] = [0, 0];
            dst_mv[12] = [0, 0];
            dst_mv[18] = [0, 0];
            dst_mv[24] = [0, 0];
            let val = if na.iLeftAvail == 0 { REF_NOT_AVAIL } else { REF_NOT_IN_LIST };
            dst_ref[6] = val;
            dst_ref[12] = val;
            dst_ref[18] = val;
            dst_ref[24] = val;
        }

        if na.iLeftTopAvail != 0 && IS_INTER(na.iLeftTopType) {
            let idx = cur - 1 - w;
            dst_mv[0] = mvs[idx][15];
            dst_ref[0] = refs[idx][15];
        } else {
            dst_mv[0] = [0, 0];
            dst_ref[0] = if na.iLeftTopAvail == 0 { REF_NOT_AVAIL } else { REF_NOT_IN_LIST };
        }

        if na.iTopAvail != 0 && IS_INTER(na.iTopType) {
            let idx = cur - w;
            dst_mv[1..5].copy_from_slice(&mvs[idx][12..16]);
            dst_ref[1..5].copy_from_slice(&refs[idx][12..16]);
        } else {
            dst_mv[1..5].fill([0, 0]);
            let val = if na.iTopAvail == 0 { REF_NOT_AVAIL } else { REF_NOT_IN_LIST };
            dst_ref[1..5].fill(val);
        }

        if na.iRightTopAvail != 0 && IS_INTER(na.iRightTopType) {
            let idx = cur + 1 - w;
            dst_mv[5] = mvs[idx][12];
            dst_ref[5] = refs[idx][12];
        } else {
            dst_mv[5] = [0, 0];
            dst_ref[5] = if na.iRightTopAvail == 0 { REF_NOT_AVAIL } else { REF_NOT_IN_LIST };
        }

        dst_mv[9] = [0, 0];
        dst_mv[21] = [0, 0];
        dst_mv[11] = [0, 0];
        dst_mv[17] = [0, 0];
        dst_mv[23] = [0, 0];
        dst_ref[9] = REF_NOT_AVAIL;
        dst_ref[21] = REF_NOT_AVAIL;
        dst_ref[11] = REF_NOT_AVAIL;
        dst_ref[17] = REF_NOT_AVAIL;
        dst_ref[23] = REF_NOT_AVAIL;
    }
}

/// C++: `WelsFillCacheInter`, `parse_mb_syn_cavlc.cpp` — the CAVLC variant, which
/// is the CABAC one without the mvd cache.
pub fn WelsFillCacheInter(
    pNeighAvail: &SWelsNeighAvail,
    pNonZeroCount: &mut [u8; 48],
    iMvArray: &mut [[[i16; 2]; 30]; LIST_A],
    iRefIdxArray: &mut [[i8; 30]; LIST_A],
    pCurDqLayer: &DqLayerState,
    pDec: &SPicture,
) {
    let dq = pCurDqLayer;
    let pSliceHeader = &dq.sLayerInfo.sSliceInLayer.sSliceHeaderExt.sSliceHeader;
    let listCount = if pSliceHeader.eSliceType == EWelsSliceType::B_SLICE {
        2
    } else {
        1
    };

    let w = dq.iMbWidth;
    if all_neigh_inter(pNeighAvail) && w >= 2 && dq.iMbXyIndex >= 0 && (dq.iMbXyIndex as usize) > (w as usize) {
        let cur = dq.iMbXyIndex as usize;
        let wu = w as usize;
        let left = cur - 1;
        let top = cur - wu;
        let lt = top - 1;
        let rt = top + 1;
        let nzc = &dq.grid.nzc.as_slice()[..cur];
        fill_cache_nzc_both(pNonZeroCount, &nzc[top], &nzc[left]);

        for listIdx in 0..listCount {
            let mvs = &pDec.pMv[listIdx].as_slice()[..cur];
            let refs = &pDec.pRefIndex[listIdx].as_slice()[..cur];
            let dst_mv = &mut iMvArray[listIdx];
            let dst_ref = &mut iRefIdxArray[listIdx];

            let (lmv, lref) = (&mvs[left], &refs[left]);
            dst_mv[6] = lmv[3];
            dst_mv[12] = lmv[7];
            dst_mv[18] = lmv[11];
            dst_mv[24] = lmv[15];
            dst_ref[6] = lref[3];
            dst_ref[12] = lref[7];
            dst_ref[18] = lref[11];
            dst_ref[24] = lref[15];

            dst_mv[0] = mvs[lt][15];
            dst_ref[0] = refs[lt][15];

            dst_mv[1..5].copy_from_slice(&mvs[top][12..16]);
            dst_ref[1..5].copy_from_slice(&refs[top][12..16]);

            dst_mv[5] = mvs[rt][12];
            dst_ref[5] = refs[rt][12];

            dst_mv[9] = [0, 0];
            dst_mv[21] = [0, 0];
            dst_mv[11] = [0, 0];
            dst_mv[17] = [0, 0];
            dst_mv[23] = [0, 0];
            dst_ref[9] = REF_NOT_AVAIL;
            dst_ref[21] = REF_NOT_AVAIL;
            dst_ref[11] = REF_NOT_AVAIL;
            dst_ref[17] = REF_NOT_AVAIL;
            dst_ref[23] = REF_NOT_AVAIL;
        }
        return;
    }

    WelsFillCacheNonZeroCount(pNeighAvail, pNonZeroCount, Some(dq));
    fill_cache_inter_slow(pNeighAvail, iMvArray, iRefIdxArray, dq, pDec, listCount);
}

#[cold]
#[inline(never)]
fn handle_invalid_ref_idx_cavlc<const CHECK_NULL_AFTER_EC: bool>(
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
fn note_ref_concealed_cavlc(
    pCtx: &mut SliceCtx<'_>,
    pDec: &SPicture,
    pRefs: PicRefs<'_>,
    list: usize,
    iref: i8,
    b_is_pending: bool,
) {
    let p = pRefs
        .resolve(pCtx.ref_id(list, iref as usize), Some(pDec))
        .map(|p| p.bIsComplete);
    *pCtx.bMbRefConcealed =
        pCtx.bRPLRError || *pCtx.bMbRefConcealed || !p.is_some_and(|c| c || b_is_pending);
}

#[cold]
#[inline(never)]
fn load_neigh_16x16_cavlc_slow(
    na: &SWelsNeighAvail,
    refs: &[[i8; 16]],
    mvs: &[[[i16; 2]; 16]],
    mb_xy: usize,
    mb_w: usize,
) -> (i8, [i16; 2], i8, [i16; 2], i8, [i16; 2]) {
    let refs = &refs[..mb_xy];
    let mvs = &mvs[..mb_xy];
    let (ref_a, mv_a) = if na.iLeftAvail != 0 && IS_INTER(na.iLeftType) {
        let lx = mb_xy - 1;
        (refs[lx][3], mvs[lx][3])
    } else {
        let r = if na.iLeftAvail == 0 {
            REF_NOT_AVAIL
        } else {
            REF_NOT_IN_LIST
        };
        (r, [0, 0])
    };
    let (ref_b, mv_b) = if na.iTopAvail != 0 && IS_INTER(na.iTopType) {
        let tx = mb_xy - mb_w;
        (refs[tx][12], mvs[tx][12])
    } else {
        let r = if na.iTopAvail == 0 {
            REF_NOT_AVAIL
        } else {
            REF_NOT_IN_LIST
        };
        (r, [0, 0])
    };
    let (mut ref_d, mut mv_d) = if na.iRightTopAvail != 0 && IS_INTER(na.iRightTopType) {
        let rtx = mb_xy + 1 - mb_w;
        (refs[rtx][12], mvs[rtx][12])
    } else {
        let r = if na.iRightTopAvail == 0 {
            REF_NOT_AVAIL
        } else {
            REF_NOT_IN_LIST
        };
        (r, [0, 0])
    };
    if ref_d == REF_NOT_AVAIL {
        if na.iLeftTopAvail != 0 && IS_INTER(na.iLeftTopType) {
            let ltx = mb_xy - 1 - mb_w;
            ref_d = refs[ltx][15];
            mv_d = mvs[ltx][15];
        } else if na.iLeftTopAvail != 0 {
            ref_d = REF_NOT_IN_LIST;
            mv_d = [0, 0];
        }
    }
    (ref_a, mv_a, ref_b, mv_b, ref_d, mv_d)
}

#[inline(always)]
fn pred_mv_16x16_cavlc(
    na: &SWelsNeighAvail,
    refs: &[[i8; 16]],
    mvs: &[[[i16; 2]; 16]],
    mb_xy: usize,
    mb_w: usize,
    iref: i8,
) -> [i16; 2] {
    let (ref_a, mv_a, ref_b, mv_b, ref_d, mv_d) = if na.iLeftAvail != 0
        && na.iTopAvail != 0
        && na.iRightTopAvail != 0
        && IS_INTER(na.iLeftType)
        && IS_INTER(na.iTopType)
        && IS_INTER(na.iRightTopType)
        && mb_w >= 2
        && mb_xy >= mb_w
        && mb_xy <= refs.len()
        && mb_xy <= mvs.len()
    {
        let refs_p = &refs[..mb_xy];
        let mvs_p = &mvs[..mb_xy];
        let left = mb_xy - 1;
        let top = mb_xy - mb_w;
        let rt = top + 1;
        let rd = refs_p[rt][12];
        if rd != REF_NOT_AVAIL {
            (
                refs_p[left][3],
                mvs_p[left][3],
                refs_p[top][12],
                mvs_p[top][12],
                rd,
                mvs_p[rt][12],
            )
        } else {
            load_neigh_16x16_cavlc_slow(na, refs, mvs, mb_xy, mb_w)
        }
    } else {
        load_neigh_16x16_cavlc_slow(na, refs, mvs, mb_xy, mb_w)
    };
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

/// Direct zero-cache fast path for CAVLC `P_L0_16x16` when SVC motion-prediction
/// flags are off. Preserves `ParseInterInfo`'s exact `ref_idx` validation
/// (including not returning early on `ppRefPic[0].is_none()` under EC).
#[inline(never)]
pub(crate) fn parse_inter_p_16x16_cavlc(
    pCtx: &mut SliceCtx<'_>,
    dq: &DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    na: &SWelsNeighAvail,
    buf: &[u8],
    pBs: &mut BsCursor,
) -> i32 {
    let ref_count0 = dq
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader
        .uiRefCount[LIST_0];
    let mb_xy = dq.iMbXyIndex as usize;
    let mb_w = dq.iMbWidth as usize;
    let mut ui_code = 0u32;
    let ret = BsGetTe0(buf, pBs, ref_count0, &mut ui_code);
    if ret != 0 {
        return ret;
    }
    let i_ref = ui_code as i32;
    let mut iref = i_ref as i8;
    if i_ref < 0
        || i_ref >= ref_count0
        || pCtx.sRefPic.pRefList[LIST_0][i_ref as usize].is_none()
    {
        let r = handle_invalid_ref_idx_cavlc::<false>(pCtx, LIST_0, &mut iref);
        if r != ERR_NONE {
            return r;
        }
    }
    note_ref_concealed_cavlc(pCtx, pDec, pRefs, LIST_0, iref, pCtx.iThreadCount > 1);
    let mut mv = pred_mv_16x16_cavlc(
        na,
        pDec.pRefIndex[LIST_0].as_slice(),
        pDec.pMv[LIST_0].as_slice(),
        mb_xy,
        mb_w,
        iref,
    );
    let mut i_code = 0i32;
    let ret = BsGetSe(buf, pBs, &mut i_code);
    if ret != 0 {
        return ret;
    }
    mv[0] = mv[0].wrapping_add(i_code as i16);
    let ret = BsGetSe(buf, pBs, &mut i_code);
    if ret != 0 {
        return ret;
    }
    mv[1] = mv[1].wrapping_add(i_code as i16);
    pDec.pRefIndex[LIST_0].get_mut(mb_xy).fill(iref);
    pDec.pMv[LIST_0].get_mut(mb_xy).fill(mv);
    ERR_NONE
}

/// Direct zero-cache fast path for CAVLC `B_{L0,L1,Bi}_16x16` when SVC
/// motion-prediction flags are off. Parses both lists' `ref_idx` before `mvd`
/// and preserves `ParseInterBInfo`'s EC null-check semantics.
#[inline(never)]
pub(crate) fn parse_inter_b_16x16_cavlc(
    pCtx: &mut SliceCtx<'_>,
    dq: &DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    na: &SWelsNeighAvail,
    mb_type: u32,
    buf: &[u8],
    pBs: &mut BsCursor,
) -> i32 {
    let ref_count = dq
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader
        .uiRefCount;
    let mb_xy = dq.iMbXyIndex as usize;
    let mb_w = dq.iMbWidth as usize;
    let b_is_pending = pCtx.iThreadCount > 1;
    let active = [IS_DIR(mb_type, 0, LIST_0), IS_DIR(mb_type, 0, LIST_1)];
    let mut ref_idx = [REF_NOT_IN_LIST; LIST_A];
    let mut ui_code = 0u32;
    for list in LIST_0..LIST_A {
        if !active[list] {
            continue;
        }
        let ret = BsGetTe0(buf, pBs, ref_count[list], &mut ui_code);
        if ret != 0 {
            return ret;
        }
        let mut iref = ui_code as i8;
        if iref < 0
            || i32::from(iref) >= ref_count[list]
            || pCtx.sRefPic.pRefList[list][iref as usize].is_none()
        {
            let r = handle_invalid_ref_idx_cavlc::<true>(pCtx, list, &mut iref);
            if r != ERR_NONE {
                return r;
            }
        }
        note_ref_concealed_cavlc(pCtx, pDec, pRefs, list, iref, b_is_pending);
        ref_idx[list] = iref;
    }
    let mut i_code = 0i32;
    for list in LIST_0..LIST_A {
        let mv = if active[list] {
            let mut m = pred_mv_16x16_cavlc(
                na,
                pDec.pRefIndex[list].as_slice(),
                pDec.pMv[list].as_slice(),
                mb_xy,
                mb_w,
                ref_idx[list],
            );
            let ret = BsGetSe(buf, pBs, &mut i_code);
            if ret != 0 {
                return ret;
            }
            m[0] = m[0].wrapping_add(i_code as i16);
            let ret = BsGetSe(buf, pBs, &mut i_code);
            if ret != 0 {
                return ret;
            }
            m[1] = m[1].wrapping_add(i_code as i16);
            m
        } else {
            [0i16; 2]
        };
        pDec.pRefIndex[list].get_mut(mb_xy).fill(ref_idx[list]);
        pDec.pMv[list].get_mut(mb_xy).fill(mv);
    }
    ERR_NONE
}

/// C++: `ParseInterInfo`, `parse_mb_syn_cavlc.cpp`.
pub fn ParseInterInfo(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    iMvArray: &mut [[[i16; 2]; 30]; LIST_A],
    iRefIdxArray: &mut [[i8; 30]; LIST_A],
    buf: &[u8],
    pBs: &mut BsCursor,
) -> i32 {
    let bDefaultMotionPredFlag = pCurDqLayer
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .bDefaultMotionPredFlag;
    let bAdaptiveMotionPredFlag = pCurDqLayer
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .bAdaptiveMotionPredFlag;
    let uiRefCountHdr = pCurDqLayer
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader
        .uiRefCount;
    let ppRefPic = &pCtx.sRefPic.pRefList[0];
    let mut iRefCount = [0i32; 2];
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let mut iMotionPredFlag = [if bDefaultMotionPredFlag { 1u32 } else { 0u32 }; 4];
    let mut uiCode = 0u32;
    let mut iCode = 0i32;
    iRefCount[0] = uiRefCountHdr[0];
    iRefCount[1] = uiRefCountHdr[1];

    let bIsPending = pCtx.iThreadCount > 1;
    let ec_active = pCtx.bEcActive;

    let mb_type = *pDec.pMbType.get(iMbXy);
    match mb_type {
        MB_TYPE_16x16 => {
            let mut iRefIdx: i32;
            if bAdaptiveMotionPredFlag {
                let ret = BsGetOneBit(buf, pBs, &mut uiCode);
                if ret != 0 {
                    return ret as i32;
                }
                iMotionPredFlag[0] = uiCode;
            }
            if iMotionPredFlag[0] == 0 {
                let ret = BsGetTe0(buf, pBs, iRefCount[0], &mut uiCode);
                if ret != 0 {
                    return ret;
                }
                iRefIdx = uiCode as i32;
                if iRefIdx < 0 || iRefIdx >= iRefCount[0] || ppRefPic[iRefIdx as usize].is_none() {
                    *pCtx.bMbRefConcealed = true;
                    if ec_active {
                        iRefIdx = 0;
                        *pCtx.iErrorCode |= dsBitstreamError;
                    } else {
                        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_REF_INDEX);
                    }
                }
                let pRefPic = pRefs
                    .resolve(ppRefPic[iRefIdx as usize], Some(&*pDec))
                    .map(|p| p.bIsComplete);
                *pCtx.bMbRefConcealed = pCtx.bRPLRError
                    || *pCtx.bMbRefConcealed
                    || !pRefPic.is_some_and(|c| c || bIsPending);
            } else {
                return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_UNSUPPORTED_ILP);
            }
            let mut iMv = [0i16; 2];
            PredMv(&*iMvArray, &*iRefIdxArray, 0, 0, 4, iRefIdx as i8, &mut iMv);

            let ret = BsGetSe(buf, pBs, &mut iCode);
            if ret != 0 {
                return ret;
            }
            iMv[0] = iMv[0].wrapping_add(iCode as i16);
            let ret = BsGetSe(buf, pBs, &mut iCode);
            if ret != 0 {
                return ret;
            }
            iMv[1] = iMv[1].wrapping_add(iCode as i16);
            UpdateP16x16MotionInfo(&mut *pCurDqLayer, &mut *pDec, 0, iRefIdx as i8, &iMv);
        }
        MB_TYPE_16x8 => {
            let mut iRefIdx = [0i32; 2];
            for i in 0..2 {
                if bAdaptiveMotionPredFlag {
                    let ret = BsGetOneBit(buf, pBs, &mut uiCode);
                    if ret != 0 {
                        return ret as i32;
                    }
                    iMotionPredFlag[i] = uiCode;
                }
            }
            for i in 0..2 {
                if iMotionPredFlag[i] != 0 {
                    return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_UNSUPPORTED_ILP);
                }
                let ret = BsGetTe0(buf, pBs, iRefCount[0], &mut uiCode);
                if ret != 0 {
                    return ret;
                }
                iRefIdx[i] = uiCode as i32;
                if iRefIdx[i] < 0
                    || iRefIdx[i] >= iRefCount[0]
                    || ppRefPic[iRefIdx[i] as usize].is_none()
                {
                    *pCtx.bMbRefConcealed = true;
                    if ec_active {
                        iRefIdx[i] = 0;
                        *pCtx.iErrorCode |= dsBitstreamError;
                    } else {
                        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_REF_INDEX);
                    }
                }
                let pRefPic = pRefs
                    .resolve(ppRefPic[iRefIdx[i] as usize], Some(&*pDec))
                    .map(|p| p.bIsComplete);
                *pCtx.bMbRefConcealed = pCtx.bRPLRError
                    || *pCtx.bMbRefConcealed
                    || !pRefPic.is_some_and(|c| c || bIsPending);
            }
            for i in 0..2 {
                let mut iMv = [0i16; 2];
                PredInter16x8Mv(
                    &*iMvArray,
                    &*iRefIdxArray,
                    0,
                    i << 3,
                    iRefIdx[i] as i8,
                    &mut iMv,
                );

                let ret = BsGetSe(buf, pBs, &mut iCode);
                if ret != 0 {
                    return ret;
                }
                iMv[0] = iMv[0].wrapping_add(iCode as i16);
                let ret = BsGetSe(buf, pBs, &mut iCode);
                if ret != 0 {
                    return ret;
                }
                iMv[1] = iMv[1].wrapping_add(iCode as i16);
                UpdateP16x8MotionInfo(
                    &mut *pCurDqLayer,
                    &mut *pDec,
                    iMvArray,
                    iRefIdxArray,
                    0,
                    i << 3,
                    iRefIdx[i] as i8,
                    &iMv,
                );
            }
        }
        MB_TYPE_8x16 => {
            let mut iRefIdx = [0i32; 2];
            for i in 0..2 {
                if bAdaptiveMotionPredFlag {
                    let ret = BsGetOneBit(buf, pBs, &mut uiCode);
                    if ret != 0 {
                        return ret as i32;
                    }
                    iMotionPredFlag[i] = uiCode;
                }
            }
            for i in 0..2 {
                if iMotionPredFlag[i] == 0 {
                    let ret = BsGetTe0(buf, pBs, iRefCount[0], &mut uiCode);
                    if ret != 0 {
                        return ret;
                    }
                    iRefIdx[i] = uiCode as i32;
                    if iRefIdx[i] < 0
                        || iRefIdx[i] >= iRefCount[0]
                        || ppRefPic[iRefIdx[i] as usize].is_none()
                    {
                        *pCtx.bMbRefConcealed = true;
                        if ec_active {
                            iRefIdx[i] = 0;
                            *pCtx.iErrorCode |= dsBitstreamError;
                        } else {
                            return GENERATE_ERROR_NO(
                                ERR_LEVEL_MB_DATA,
                                ERR_INFO_INVALID_REF_INDEX,
                            );
                        }
                    }
                    let pRefPic = pRefs
                        .resolve(ppRefPic[iRefIdx[i] as usize], Some(&*pDec))
                        .map(|p| p.bIsComplete);
                    *pCtx.bMbRefConcealed = pCtx.bRPLRError
                        || *pCtx.bMbRefConcealed
                        || !pRefPic.is_some_and(|c| c || bIsPending);
                } else {
                    return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_UNSUPPORTED_ILP);
                }
            }
            for i in 0..2 {
                let mut iMv = [0i16; 2];
                PredInter8x16Mv(
                    &*iMvArray,
                    &*iRefIdxArray,
                    0,
                    i << 2,
                    iRefIdx[i] as i8,
                    &mut iMv,
                );

                let ret = BsGetSe(buf, pBs, &mut iCode);
                if ret != 0 {
                    return ret;
                }
                iMv[0] = iMv[0].wrapping_add(iCode as i16);
                let ret = BsGetSe(buf, pBs, &mut iCode);
                if ret != 0 {
                    return ret;
                }
                iMv[1] = iMv[1].wrapping_add(iCode as i16);
                UpdateP8x16MotionInfo(
                    &mut *pCurDqLayer,
                    &mut *pDec,
                    iMvArray,
                    iRefIdxArray,
                    0,
                    i << 2,
                    iRefIdx[i] as i8,
                    &iMv,
                );
            }
        }
        MB_TYPE_8x8 | MB_TYPE_8x8_REF0 => {
            let mut iRefIdx = [0i32; 4];
            let mut iSubPartCount = [0i32; 4];
            let mut iPartWidth = [0i32; 4];

            if MB_TYPE_8x8_REF0 == mb_type {
                iRefCount[0] = 1;
                iRefCount[1] = 1;
            }

            let pSubMbType = pCurDqLayer.grid.sub_mb_type.get_mut(iMbXy);
            let pNoSubMbPartSizeLessThan8x8Flag = pCurDqLayer
                .grid
                .no_sub_mb_part_size_less_than8x8_flag
                .get_mut(iMbXy);

            for i in 0..4 {
                let ret = BsGetUe(buf, pBs, &mut uiCode);
                if ret != 0 {
                    return ret as i32;
                }
                let uiSubMbType = uiCode;
                if uiSubMbType >= 4 {
                    return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_SUB_MB_TYPE);
                }
                pSubMbType[i] = g_ksInterPSubMbTypeInfo[uiSubMbType as usize].iType;
                iSubPartCount[i] = g_ksInterPSubMbTypeInfo[uiSubMbType as usize].iPartCount as i32;
                iPartWidth[i] = g_ksInterPSubMbTypeInfo[uiSubMbType as usize].iPartWidth as i32;
                *pNoSubMbPartSizeLessThan8x8Flag =
                    *pNoSubMbPartSizeLessThan8x8Flag && (uiSubMbType == 0);
            }

            if bAdaptiveMotionPredFlag {
                for i in 0..4 {
                    let ret = BsGetOneBit(buf, pBs, &mut uiCode);
                    if ret != 0 {
                        return ret as i32;
                    }
                    iMotionPredFlag[i] = uiCode;
                }
            }

            if MB_TYPE_8x8_REF0 == mb_type {
                let ref_idx_mb = pDec.pRefIndex[0].get_mut(iMbXy);
                ref_idx_mb.fill(0);
            } else {
                for i in 0..4 {
                    let iIndex8 = (i as i32) << 2;
                    let uiScan4Idx = g_kuiScan4[iIndex8 as usize] as usize;

                    if iMotionPredFlag[i] == 0 {
                        let ret = BsGetTe0(buf, pBs, iRefCount[0], &mut uiCode);
                        if ret != 0 {
                            return ret;
                        }
                        iRefIdx[i] = uiCode as i32;
                        if iRefIdx[i] < 0
                            || iRefIdx[i] >= iRefCount[0]
                            || ppRefPic[iRefIdx[i] as usize].is_none()
                        {
                            *pCtx.bMbRefConcealed = true;
                            if ec_active {
                                iRefIdx[i] = 0;
                                *pCtx.iErrorCode |= dsBitstreamError;
                            } else {
                                return GENERATE_ERROR_NO(
                                    ERR_LEVEL_MB_DATA,
                                    ERR_INFO_INVALID_REF_INDEX,
                                );
                            }
                        }
                        let pRefPic = pRefs
                            .resolve(ppRefPic[iRefIdx[i] as usize], Some(&*pDec))
                            .map(|p| p.bIsComplete);
                        *pCtx.bMbRefConcealed = pCtx.bRPLRError
                            || *pCtx.bMbRefConcealed
                            || !pRefPic.is_some_and(|c| c || bIsPending);

                        let ref_idx_mb = pDec.pRefIndex[0].get_mut(iMbXy);
                        ref_idx_mb[uiScan4Idx] = iRefIdx[i] as i8;
                        ref_idx_mb[uiScan4Idx + 1] = iRefIdx[i] as i8;
                        ref_idx_mb[uiScan4Idx + 4] = iRefIdx[i] as i8;
                        ref_idx_mb[uiScan4Idx + 5] = iRefIdx[i] as i8;
                    } else {
                        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_UNSUPPORTED_ILP);
                    }
                }
            }

            for i in 0..4 {
                let iPartCount = iSubPartCount[i];
                let uiSubMbType = pSubMbType[i];
                let iBlockWidth = iPartWidth[i];
                let iIdx = (i as i32) << 2;
                let uiIdx4Cache = g_kuiCache30ScanIdx[iIdx as usize] as usize;

                iRefIdxArray[0][uiIdx4Cache] = iRefIdx[i] as i8;
                iRefIdxArray[0][uiIdx4Cache + 1] = iRefIdx[i] as i8;
                iRefIdxArray[0][uiIdx4Cache + 6] = iRefIdx[i] as i8;
                iRefIdxArray[0][uiIdx4Cache + 7] = iRefIdx[i] as i8;

                for j in 0..iPartCount {
                    let iPartIdx = iIdx + j * iBlockWidth;
                    let uiScan4Idx = g_kuiScan4[iPartIdx as usize] as usize;
                    let uiCacheIdx = g_kuiCache30ScanIdx[iPartIdx as usize] as usize;
                    let mut iMv = [0i16; 2];
                    PredMv(
                        &*iMvArray,
                        &*iRefIdxArray,
                        0,
                        iPartIdx as usize,
                        iBlockWidth as usize,
                        iRefIdx[i] as i8,
                        &mut iMv,
                    );

                    let ret = BsGetSe(buf, pBs, &mut iCode);
                    if ret != 0 {
                        return ret;
                    }
                    iMv[0] = iMv[0].wrapping_add(iCode as i16);
                    let ret = BsGetSe(buf, pBs, &mut iCode);
                    if ret != 0 {
                        return ret;
                    }
                    iMv[1] = iMv[1].wrapping_add(iCode as i16);

                    let mv_mb = pDec.pMv[0].get_mut(iMbXy);
                    if SUB_MB_TYPE_8x8 == uiSubMbType {
                        mv_mb[uiScan4Idx] = iMv;
                        mv_mb[uiScan4Idx + 1] = iMv;
                        mv_mb[uiScan4Idx + 4] = iMv;
                        mv_mb[uiScan4Idx + 5] = iMv;
                        iMvArray[0][uiCacheIdx] = iMv;
                        iMvArray[0][uiCacheIdx + 1] = iMv;
                        iMvArray[0][uiCacheIdx + 6] = iMv;
                        iMvArray[0][uiCacheIdx + 7] = iMv;
                    } else if SUB_MB_TYPE_8x4 == uiSubMbType {
                        mv_mb[uiScan4Idx] = iMv;
                        mv_mb[uiScan4Idx + 1] = iMv;
                        iMvArray[0][uiCacheIdx] = iMv;
                        iMvArray[0][uiCacheIdx + 1] = iMv;
                    } else if SUB_MB_TYPE_4x8 == uiSubMbType {
                        mv_mb[uiScan4Idx] = iMv;
                        mv_mb[uiScan4Idx + 4] = iMv;
                        iMvArray[0][uiCacheIdx] = iMv;
                        iMvArray[0][uiCacheIdx + 6] = iMv;
                    } else {
                        // SUB_MB_TYPE_4x4
                        mv_mb[uiScan4Idx] = iMv;
                        iMvArray[0][uiCacheIdx] = iMv;
                    }
                }
            }
        }
        _ => {}
    }
    ERR_NONE
}

/// C++: `ParseInterBInfo`, `parse_mb_syn_cavlc.cpp`.
///
/// `WELS_CHECK_SE_BOTH_WARNING` on the vertical mv is warning-only
/// (`dec_golomb.h`), so there is no range check here.
pub fn ParseInterBInfo(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut SPicture,
    pRefs: PicRefs<'_>,
    iMvArray: &mut [[[i16; 2]; 30]; LIST_A],
    iRefIdxArray: &mut [[i8; 30]; LIST_A],
    buf: &[u8],
    pBs: &mut BsCursor,
) -> i32 {
    let bDefaultMotionPredFlag = pCurDqLayer
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .bDefaultMotionPredFlag;
    let bAdaptiveMotionPredFlag = pCurDqLayer
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .bAdaptiveMotionPredFlag;
    let iDirectSpatialMvPredFlag = pCurDqLayer
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader
        .iDirectSpatialMvPredFlag;
    let uiRefCountHdr = pCurDqLayer
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader
        .uiRefCount;
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;

    let mut ref_idx_list = [[-1i8; 4]; LIST_A];
    let mut iRef = [0i8; 2];
    let mut iRefCount = [0i32; 2];
    let mut iMotionPredFlag = [[if bDefaultMotionPredFlag { 1u8 } else { 0u8 }; 4]; LIST_A];
    let mut iMv = [0i16; 2];
    let mut uiCode = 0u32;
    let mut iCode = 0i32;
    iRefCount[0] = uiRefCountHdr[0];
    iRefCount[1] = uiRefCountHdr[1];

    let bIsPending = pCtx.iThreadCount > 1;
    let ec_active = pCtx.bEcActive;

    /// `pCtx->bMbRefConcealed = pCtx->bRPLRError || pCtx->bMbRefConcealed ||
    ///  !(ppRefPic[list][ref] && (ppRefPic[list][ref]->bIsComplete || bIsPending))`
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
            if $iref < 0
                || i32::from($iref) >= iRefCount[list]
                || ppRefPic[$iref as usize].is_none()
            {
                *pCtx.bMbRefConcealed = true;
                if ec_active {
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

    let mbType = *pDec.pMbType.get(iMbXy);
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
        if bAdaptiveMotionPredFlag {
            for listIdx in LIST_0..LIST_A {
                if IS_DIR(mbType, 0, listIdx) {
                    let ret = BsGetOneBit(buf, pBs, &mut uiCode);
                    if ret != 0 {
                        return ret as i32;
                    }
                    iMotionPredFlag[listIdx][0] = uiCode as u8;
                }
            }
        }
        for listIdx in LIST_0..LIST_A {
            if IS_DIR(mbType, 0, listIdx) {
                if iMotionPredFlag[listIdx][0] == 0 {
                    let ret = BsGetTe0(buf, pBs, iRefCount[listIdx], &mut uiCode);
                    if ret != 0 {
                        return ret;
                    }
                    // Narrows into `ref_idx_list`'s `i8` element.
                    ref_idx_list[listIdx][0] = uiCode as i8;
                    check_ref_idx!(listIdx, ref_idx_list[listIdx][0]);
                } else {
                    // "inter parse: iMotionPredFlag = 1 not supported."
                    return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_UNSUPPORTED_ILP);
                }
            }
        }
        for listIdx in LIST_0..LIST_A {
            if IS_DIR(mbType, 0, listIdx) {
                PredMv(
                    &*iMvArray,
                    &*iRefIdxArray,
                    listIdx,
                    0,
                    4,
                    ref_idx_list[listIdx][0],
                    &mut iMv,
                );
                let ret = BsGetSe(buf, pBs, &mut iCode);
                if ret != 0 {
                    return ret;
                }
                iMv[0] = iMv[0].wrapping_add(iCode as i16);
                let ret = BsGetSe(buf, pBs, &mut iCode);
                if ret != 0 {
                    return ret;
                }
                iMv[1] = iMv[1].wrapping_add(iCode as i16);
            } else {
                iMv[0] = 0;
                iMv[1] = 0;
            }
            UpdateP16x16MotionInfo(
                &mut *pCurDqLayer,
                &mut *pDec,
                listIdx,
                ref_idx_list[listIdx][0],
                &iMv,
            );
        }
    } else if IS_INTER_16x8(mbType) {
        if bAdaptiveMotionPredFlag {
            for listIdx in LIST_0..LIST_A {
                for i in 0..2usize {
                    if IS_DIR(mbType, i, listIdx) {
                        let ret = BsGetOneBit(buf, pBs, &mut uiCode);
                        if ret != 0 {
                            return ret as i32;
                        }
                        iMotionPredFlag[listIdx][i] = uiCode as u8;
                    }
                }
            }
        }
        for listIdx in LIST_0..LIST_A {
            for i in 0..2usize {
                if IS_DIR(mbType, i, listIdx) {
                    if iMotionPredFlag[listIdx][i] == 0 {
                        let ret = BsGetTe0(buf, pBs, iRefCount[listIdx], &mut uiCode);
                        if ret != 0 {
                            return ret;
                        }
                        let mut iRefIdx = uiCode as i32;
                        check_ref_idx!(listIdx, iRefIdx);
                        ref_idx_list[listIdx][i] = iRefIdx as i8;
                    } else {
                        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_UNSUPPORTED_ILP);
                    }
                }
            }
        }
        // Read mvd_L0 then mvd_L1
        for listIdx in LIST_0..LIST_A {
            // Partitions
            for i in 0..2usize {
                let iPartIdx = (i << 3) as i32;
                let iRefIdx = ref_idx_list[listIdx][i];
                if IS_DIR(mbType, i, listIdx) {
                    PredInter16x8Mv(
                        &*iMvArray,
                        &*iRefIdxArray,
                        listIdx,
                        iPartIdx as usize,
                        iRefIdx,
                        &mut iMv,
                    );
                    let ret = BsGetSe(buf, pBs, &mut iCode);
                    if ret != 0 {
                        return ret;
                    }
                    iMv[0] = iMv[0].wrapping_add(iCode as i16);
                    let ret = BsGetSe(buf, pBs, &mut iCode);
                    if ret != 0 {
                        return ret;
                    }
                    iMv[1] = iMv[1].wrapping_add(iCode as i16);
                } else {
                    iMv[0] = 0;
                    iMv[1] = 0;
                }
                UpdateP16x8MotionInfo(
                    &mut *pCurDqLayer,
                    &mut *pDec,
                    iMvArray,
                    iRefIdxArray,
                    listIdx,
                    iPartIdx as usize,
                    iRefIdx,
                    &iMv,
                );
            }
        }
    } else if IS_INTER_8x16(mbType) {
        if bAdaptiveMotionPredFlag {
            for listIdx in LIST_0..LIST_A {
                for i in 0..2usize {
                    if IS_DIR(mbType, i, listIdx) {
                        let ret = BsGetOneBit(buf, pBs, &mut uiCode);
                        if ret != 0 {
                            return ret as i32;
                        }
                        iMotionPredFlag[listIdx][i] = uiCode as u8;
                    }
                }
            }
        }
        for listIdx in LIST_0..LIST_A {
            for i in 0..2usize {
                if IS_DIR(mbType, i, listIdx) {
                    if iMotionPredFlag[listIdx][i] == 0 {
                        let ret = BsGetTe0(buf, pBs, iRefCount[listIdx], &mut uiCode);
                        if ret != 0 {
                            return ret;
                        }
                        let mut iRefIdx = uiCode as i32;
                        check_ref_idx!(listIdx, iRefIdx);
                        ref_idx_list[listIdx][i] = iRefIdx as i8;
                    } else {
                        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_UNSUPPORTED_ILP);
                    }
                }
            }
        }
        for listIdx in LIST_0..LIST_A {
            for i in 0..2usize {
                let iPartIdx = (i << 2) as i32;
                let iRefIdx = ref_idx_list[listIdx][i];
                if IS_DIR(mbType, i, listIdx) {
                    PredInter8x16Mv(
                        &*iMvArray,
                        &*iRefIdxArray,
                        listIdx,
                        iPartIdx as usize,
                        iRefIdx,
                        &mut iMv,
                    );
                    let ret = BsGetSe(buf, pBs, &mut iCode);
                    if ret != 0 {
                        return ret;
                    }
                    iMv[0] = iMv[0].wrapping_add(iCode as i16);
                    let ret = BsGetSe(buf, pBs, &mut iCode);
                    if ret != 0 {
                        return ret;
                    }
                    iMv[1] = iMv[1].wrapping_add(iCode as i16);
                } else {
                    iMv[0] = 0;
                    iMv[1] = 0;
                }
                UpdateP8x16MotionInfo(
                    &mut *pCurDqLayer,
                    &mut *pDec,
                    iMvArray,
                    iRefIdxArray,
                    listIdx,
                    iPartIdx as usize,
                    iRefIdx,
                    &iMv,
                );
            }
        }
    } else if IS_Inter_8x8(mbType) {
        let mut pSubPartCount = [0i8; 4];
        let mut pPartW = [0i8; 4];
        // sub_mb_type, partition
        let mut pMvDirect = [[0i16; 2]; LIST_A];
        if pCtx.sRefPic.pRefList[LIST_1][0].is_none() {
            // "Colocated Ref Picture for B-Slice is lost, B-Slice decoding cannot be continued!"
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_DATA, ERR_INFO_REFERENCE_PIC_LOST);
        }
        let bIsLongRef = pRefs
            .resolve(pCtx.ref_id(LIST_1, 0), Some(&*pDec))
            .is_some_and(|p| p.bIsLongRef);
        let ref0Count = std::cmp::min(
            uiRefCountHdr[LIST_0],
            pCtx.sRefPic.uiRefCount[LIST_0] as i32,
        );
        let mut has_direct_called = false;
        let mut directSubMbType: SubMbType = 0;

        // uiSubMbType, partition
        for i in 0..4usize {
            let ret = BsGetUe(buf, pBs, &mut uiCode);
            if ret != 0 {
                return ret as i32;
            }
            let uiSubMbType = uiCode;
            if uiSubMbType >= 13 {
                // invalid uiSubMbType
                return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_SUB_MB_TYPE);
            }
            pSubPartCount[i] = g_ksInterBSubMbTypeInfo[uiSubMbType as usize].iPartCount;
            pPartW[i] = g_ksInterBSubMbTypeInfo[uiSubMbType as usize].iPartWidth;

            // ITU-T H.264 7.3.5 / 7.3.5.2: clear `noSubMbPartSizeLessThan8x8Flag` when
            // a sub-macroblock has more than one partition or is `B_Direct_8x8` with
            // `direct_8x8_inference_flag == 0`. Departs from upstream
            // `parse_mb_syn_cavlc.cpp:1563`.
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
                let pSubMbType = pCurDqLayer.grid.sub_mb_type.get_mut(iMbXy);
                pSubMbType[i] = directSubMbType;
                if IS_SUB_4x4(pSubMbType[i]) {
                    pSubPartCount[i] = 4;
                    pPartW[i] = 1;
                }
            } else {
                pCurDqLayer.grid.sub_mb_type.get_mut(iMbXy)[i] =
                    g_ksInterBSubMbTypeInfo[uiSubMbType as usize].iType;
            }
        }
        let pSubMbType = *pCurDqLayer.grid.sub_mb_type.get(iMbXy);
        if bAdaptiveMotionPredFlag {
            for listIdx in LIST_0..LIST_A {
                for i in 0..4usize {
                    let is_dir = IS_DIR(pSubMbType[i], 0, listIdx);
                    if is_dir {
                        let ret = BsGetOneBit(buf, pBs, &mut uiCode);
                        if ret != 0 {
                            return ret as i32;
                        }
                        iMotionPredFlag[listIdx][i] = uiCode as u8;
                    }
                }
            }
        }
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
                        Some(iMvArray),
                        // CAVLC has no mvd cache.
                        None,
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
                    FillTemporalDirect8x8Mv(
                        &mut *pCurDqLayer,
                        &mut *pDec,
                        iIdx8,
                        pSubPartCount[i],
                        pPartW[i],
                        directSubMbType,
                        &iRef,
                        colocList,
                        Some(iMvArray),
                        // CAVLC has no mvd cache.
                        None,
                    );
                    // `ref_idx_list` is initialised to -1 above, and the mv loop below copies
                    // it into the MV-prediction cache for every sub-macroblock, so a temporal
                    // direct sub-macroblock must record the reference index 8.4.1.2.3 derives
                    // for it; otherwise it advertises REF_NOT_IN_LIST to its neighbours and the
                    // partitions predicted after it mis-predict their motion vectors.
                    ref_idx_list[LIST_0][i] = iRef[LIST_0];
                    ref_idx_list[LIST_1][i] = iRef[LIST_1];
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
                } else {
                    if IS_DIR(subMbType, 0, listIdx) {
                        if iMotionPredFlag[listIdx][i] == 0 {
                            let ret = BsGetTe0(buf, pBs, iRefCount[listIdx], &mut uiCode);
                            if ret != 0 {
                                return ret;
                            }
                            iref = uiCode as i8;
                            check_ref_idx!(listIdx, iref);
                        } else {
                            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_UNSUPPORTED_ILP);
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
                let iPartCount = pSubPartCount[i];
                let iBlockW = pPartW[i];

                let uiCacheIdx = g_kuiCache30ScanIdx[i << 2] as usize;

                let iref = ref_idx_list[listIdx][i];
                iRefIdxArray[listIdx][uiCacheIdx] = iref;
                iRefIdxArray[listIdx][uiCacheIdx + 1] = iref;
                iRefIdxArray[listIdx][uiCacheIdx + 6] = iref;
                iRefIdxArray[listIdx][uiCacheIdx + 7] = iref;

                let subMbType = pSubMbType[i];
                if IS_DIRECT(subMbType) {
                    continue;
                }
                let is_dir = IS_DIR(subMbType, 0, listIdx);
                for j in 0..iPartCount as usize {
                    let iPartIdx = (i << 2) + j * iBlockW as usize;
                    let uiScan4Idx = g_kuiScan4[iPartIdx] as usize;
                    let uiCacheIdx = g_kuiCache30ScanIdx[iPartIdx] as usize;
                    if is_dir {
                        PredMv(
                            &*iMvArray,
                            &*iRefIdxArray,
                            listIdx,
                            iPartIdx,
                            iBlockW as usize,
                            iref,
                            &mut iMv,
                        );
                        let ret = BsGetSe(buf, pBs, &mut iCode);
                        if ret != 0 {
                            return ret;
                        }
                        iMv[0] = iMv[0].wrapping_add(iCode as i16);
                        let ret = BsGetSe(buf, pBs, &mut iCode);
                        if ret != 0 {
                            return ret;
                        }
                        iMv[1] = iMv[1].wrapping_add(iCode as i16);
                    } else {
                        iMv[0] = 0;
                        iMv[1] = 0;
                    }

                    let mv_mb = pDec.pMv[listIdx].get_mut(iMbXy);
                    if IS_SUB_8x8(subMbType) {
                        // MB_TYPE_8x8
                        mv_mb[uiScan4Idx] = iMv;
                        mv_mb[uiScan4Idx + 1] = iMv;
                        mv_mb[uiScan4Idx + 4] = iMv;
                        mv_mb[uiScan4Idx + 5] = iMv;
                        iMvArray[listIdx][uiCacheIdx] = iMv;
                        iMvArray[listIdx][uiCacheIdx + 1] = iMv;
                        iMvArray[listIdx][uiCacheIdx + 6] = iMv;
                        iMvArray[listIdx][uiCacheIdx + 7] = iMv;
                    } else if IS_SUB_8x4(subMbType) {
                        mv_mb[uiScan4Idx] = iMv;
                        mv_mb[uiScan4Idx + 1] = iMv;
                        iMvArray[listIdx][uiCacheIdx] = iMv;
                        iMvArray[listIdx][uiCacheIdx + 1] = iMv;
                    } else if IS_SUB_4x8(subMbType) {
                        mv_mb[uiScan4Idx] = iMv;
                        mv_mb[uiScan4Idx + 4] = iMv;
                        iMvArray[listIdx][uiCacheIdx] = iMv;
                        iMvArray[listIdx][uiCacheIdx + 6] = iMv;
                    } else {
                        // SUB_MB_TYPE_4x4 == uiSubMbType
                        mv_mb[uiScan4Idx] = iMv;
                        iMvArray[listIdx][uiCacheIdx] = iMv;
                    }
                }
            }
        }
    }
    ERR_NONE
}

pub fn WelsFillDirectCacheCabac(
    pNeighAvail: &SWelsNeighAvail,
    iDirect: &mut [i8; 30],
    pCurDqLayer: &DqLayerState,
) {
    let na = pNeighAvail;
    let dq = pCurDqLayer;
    let iCurXy = dq.iMbXyIndex as usize;
    let mut iTopXy = 0usize;
    let mut iLeftXy = 0usize;
    let mut iLeftTopXy = 0usize;
    let mut iRightTopXy = 0usize;

    if na.iTopAvail != 0 {
        iTopXy = iCurXy - dq.iMbWidth as usize;
    }
    if na.iLeftAvail != 0 {
        iLeftXy = iCurXy - 1;
    }
    if na.iLeftTopAvail != 0 {
        iLeftTopXy = iCurXy - 1 - dq.iMbWidth as usize;
    }
    if na.iRightTopAvail != 0 {
        iRightTopXy = iCurXy + 1 - dq.iMbWidth as usize;
    }

    iDirect.fill(0);
    if na.iLeftAvail != 0 && IS_INTER(na.iLeftType) {
        let pDir = dq.grid.direct.get(iLeftXy);
        iDirect[6] = pDir[3];
        iDirect[12] = pDir[7];
        iDirect[18] = pDir[11];
        iDirect[24] = pDir[15];
    }
    if na.iLeftTopAvail != 0 && IS_INTER(na.iLeftTopType) {
        let pDir = dq.grid.direct.get(iLeftTopXy);
        iDirect[0] = pDir[15];
    }
    if na.iTopAvail != 0 && IS_INTER(na.iTopType) {
        let pDir = dq.grid.direct.get(iTopXy);
        iDirect[1] = pDir[12];
        iDirect[2] = pDir[13];
        iDirect[3] = pDir[14];
        iDirect[4] = pDir[15];
    }
    if na.iRightTopAvail != 0 && IS_INTER(na.iRightTopType) {
        let pDir = dq.grid.direct.get(iRightTopXy);
        iDirect[5] = pDir[12];
    }
}

pub fn WelsFillCacheConstrain0IntraNxN(
    pNeighAvail: &SWelsNeighAvail,
    pNonZeroCount: &mut [u8; 48],
    pIntraPredMode: &mut [i8; 48],
    pCurDqLayer: &DqLayerState,
) {
    {
        WelsFillCacheNonZeroCount(pNeighAvail, pNonZeroCount, Some(pCurDqLayer));

        let na = pNeighAvail;
        let dq = pCurDqLayer;
        let iCurXy = dq.iMbXyIndex;
        let mut iTopXy = 0;
        let mut iLeftXy = 0;

        if na.iTopAvail != 0 {
            iTopXy = iCurXy - dq.iMbWidth;
        }
        if na.iLeftAvail != 0 {
            iLeftXy = iCurXy - 1;
        }

        if na.iTopAvail != 0 && IS_INTRANxN(na.iTopType) {
            let pTopMode = dq.grid.intra_pred_mode.get(iTopXy as usize);
            pIntraPredMode[1..5].copy_from_slice(&pTopMode[..4]);
        } else {
            let iPred: i8 = if na.iTopAvail != 0 { 0x02 } else { -1 };
            for k in 0..4 {
                pIntraPredMode[1 + k] = iPred;
            }
        }

        if na.iLeftAvail != 0 && IS_INTRANxN(na.iLeftType) {
            let pLeftMode = dq.grid.intra_pred_mode.get(iLeftXy as usize);
            pIntraPredMode[0 + 8 * 1] = pLeftMode[4];
            pIntraPredMode[0 + 8 * 2] = pLeftMode[5];
            pIntraPredMode[0 + 8 * 3] = pLeftMode[6];
            pIntraPredMode[0 + 8 * 4] = pLeftMode[3];
        } else {
            let iPred: i8 = if na.iLeftAvail != 0 { 2 } else { -1 };
            pIntraPredMode[0 + 8 * 1] = iPred;
            pIntraPredMode[0 + 8 * 2] = iPred;
            pIntraPredMode[0 + 8 * 3] = iPred;
            pIntraPredMode[0 + 8 * 4] = iPred;
        }
    }
}

// ============================================================================
// Intra Mode Validation
// ============================================================================

/// Predicts the most probable mode for an Intra 4x4 sub-block.
pub fn PredIntra4x4Mode(pIntraPredMode: &mut [i8; 48], iIdx4: i32) -> i32 {
    {
        let scan = g_kuiScan8[iIdx4 as usize] as usize;
        let iTopMode = pIntraPredMode[scan - 8];
        let iLeftMode = pIntraPredMode[scan - 1];

        if iLeftMode == -1 || iTopMode == -1 {
            2
        } else {
            (iLeftMode.min(iTopMode)) as i32
        }
    }
}

#[inline(always)]
fn CHECK_I16_MODE(a: i8, b: i32, c: i32, d: i32) -> bool {
    let info = &g_ksI16PredInfo[a as usize];
    (a == info.iPredMode)
        && (b >= info.iLeftAvail as i32)
        && (c >= info.iTopAvail as i32)
        && (d >= info.iLeftTopAvail as i32)
}

#[inline(always)]
fn CHECK_CHROMA_MODE(a: i8, b: i32, c: i32, d: i32) -> bool {
    let info = &g_ksChromaPredInfo[a as usize];
    (a == info.iPredMode)
        && (b >= info.iLeftAvail as i32)
        && (c >= info.iTopAvail as i32)
        && (d >= info.iLeftTopAvail as i32)
}

#[inline(always)]
fn CHECK_I4_MODE(a: i8, b: i32, c: i32, d: i32) -> bool {
    let info = &g_ksI4PredInfo[a as usize];
    (a == info.iPredMode)
        && (b >= info.iLeftAvail as i32)
        && (c >= info.iTopAvail as i32)
        && (d >= info.iLeftTopAvail as i32)
}

pub fn CheckIntra16x16PredMode(uiSampleAvail: u8, pMode: &mut i8) -> i32 {
    {
        let iLeftAvail = (uiSampleAvail & 0x04) as i32;
        let bLeftTopAvail = (uiSampleAvail & 0x02) as i32;
        let iTopAvail = (uiSampleAvail & 0x01) as i32;

        if *pMode < 0 || *pMode > MAX_PRED_MODE_ID_I16x16 {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_I16x16_PRED_MODE);
        }

        if I16_PRED_DC == *pMode {
            if iLeftAvail != 0 && iTopAvail != 0 {
                return ERR_NONE;
            } else if iLeftAvail != 0 {
                *pMode = I16_PRED_DC_L;
            } else if iTopAvail != 0 {
                *pMode = I16_PRED_DC_T;
            } else {
                *pMode = I16_PRED_DC_128;
            }
        } else {
            let bModeAvail = CHECK_I16_MODE(*pMode, iLeftAvail, iTopAvail, bLeftTopAvail);
            if !bModeAvail {
                return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_I16x16_PRED_MODE);
            }
        }
        ERR_NONE
    }
}

pub fn CheckIntraChromaPredMode(uiSampleAvail: u8, pMode: &mut i8) -> i32 {
    {
        let iLeftAvail = (uiSampleAvail & 0x04) as i32;
        let bLeftTopAvail = (uiSampleAvail & 0x02) as i32;
        let iTopAvail = (uiSampleAvail & 0x01) as i32;

        if C_PRED_DC == *pMode {
            if iLeftAvail != 0 && iTopAvail != 0 {
                return ERR_NONE;
            } else if iLeftAvail != 0 {
                *pMode = C_PRED_DC_L;
            } else if iTopAvail != 0 {
                *pMode = C_PRED_DC_T;
            } else {
                *pMode = C_PRED_DC_128;
            }
        } else {
            let bModeAvail = CHECK_CHROMA_MODE(*pMode, iLeftAvail, iTopAvail, bLeftTopAvail);
            if !bModeAvail {
                return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_I_CHROMA_PRED_MODE);
            }
        }
        ERR_NONE
    }
}

pub fn CheckIntraNxNPredMode(pSampleAvail: &[i32], pMode: &mut i8, iIndex: i32, b8x8: bool) -> i32 {
    {
        // The scan index is a position in the caller's `[i32; 30]` cache, and every
        // offset below it is negative — `iIdx` is at least 7 for every entry of
        // `g_kuiCache30ScanIdx`.
        let iIdx = g_kuiCache30ScanIdx[iIndex as usize] as usize;

        let iLeftAvail = pSampleAvail[iIdx - 1];
        let iTopAvail = pSampleAvail[iIdx - 6];
        let bLeftTopAvail = pSampleAvail[iIdx - 7];
        let bRightTopAvail = pSampleAvail[iIdx - if b8x8 { 4 } else { 5 }];

        if *pMode < 0 || *pMode > MAX_PRED_MODE_ID_I4x4 {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INVALID_INTRA4X4_MODE);
        }

        let mut iFinalMode: i8;

        if I4_PRED_DC == *pMode {
            if iLeftAvail != 0 && iTopAvail != 0 {
                return *pMode as i32;
            } else if iLeftAvail != 0 {
                iFinalMode = I4_PRED_DC_L;
            } else if iTopAvail != 0 {
                iFinalMode = I4_PRED_DC_T;
            } else {
                iFinalMode = I4_PRED_DC_128;
            }
        } else {
            let bModeAvail = CHECK_I4_MODE(*pMode, iLeftAvail, iTopAvail, bLeftTopAvail);
            if !bModeAvail {
                return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INVALID_INTRA4X4_MODE);
            }

            iFinalMode = *pMode;

            if I4_PRED_DDL == iFinalMode && bRightTopAvail == 0 {
                iFinalMode = I4_PRED_DDL_TOP;
            } else if I4_PRED_VL == iFinalMode && bRightTopAvail == 0 {
                iFinalMode = I4_PRED_VL_TOP;
            }
        }
        iFinalMode as i32
    }
}

// ============================================================================
// Inverse Quantization and Transforms (IDCT)
// ============================================================================

/// 2x2 inverse Hadamard transform for 4:2:0 Chroma DC kept in `i64` so wide
/// levels (e.g. High-Profile CAVLC `level_prefix` 16..=19) and their sums do
/// not wrap in `i16` before H.264 8.5.11.2 dequantization scaling (`>> 1` / `>> 5`).
#[inline]
pub fn WelsChromaDcIdct(dc: &[i32; 4]) -> [i64; 4] {
    let iA = dc[0] as i64;
    let iB = dc[1] as i64;
    let iC = dc[2] as i64;
    let iD = dc[3] as i64;

    let iE = iA - iB;
    let iA_sum = iA + iB;
    let iB_sub = iC - iD;
    let iC_sum = iC + iD;

    [iA_sum + iC_sum, iE + iB_sub, iA_sum - iC_sum, iE - iB_sub]
}

#[cfg(test)]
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
        I16_LUMA_AC | I16_LUMA_DC => {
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
        // Reference to Table 7-2
        LUMA_DC_AC_INTRA_8 => {
            *pMBproperty = 6;
            *pResidualProperty = LUMA_DC_AC_8;
        }
        LUMA_DC_AC_INTER_8 => {
            *pMBproperty = 7;
            *pResidualProperty = LUMA_DC_AC_8;
        }
        _ => {}
    }
}

/// 4x4 inverse Hadamard + dequantization for Intra-16x16 Luma DC taking unscaled
/// `i32` levels (`dc[k]` for 4x4 sub-block `k` at `pBlock[k << 4]`), avoiding
/// premature `as i16` narrowing before the H.264 8.5.12.1 `>> 6` shift.
pub fn WelsLumaDcDequantIdct(
    dc: &[i32; 16],
    pBlock: &mut [i16],
    uiQp: u8,
    pCtx: &mut SliceCtx<'_>,
) {
    let kiQMul: i64 = if pCtx.bUseScalingList && pCtx.bDequantCoeff4x4Init {
        pCtx.pDequant_coeff_buffer4x4[0][uiQp as usize][0] as i64
    } else {
        (g_kuiDequantCoeff[uiQp as usize][0] as i64) << 4
    };

    const STRIDE: usize = 16;
    const X_BLK: [usize; 4] = [0, 1, 4, 5];
    const Y_BLK: [usize; 4] = [0, 2, 8, 10];
    const kiXOffset: [usize; 4] = [0, STRIDE, STRIDE << 2, 5 * STRIDE];
    const kiYOffset: [usize; 4] = [0, STRIDE << 1, STRIDE << 3, 10 * STRIDE];

    let mut iTemp = [0i64; 16];
    for i in 0..4 {
        let row = Y_BLK[i];
        let a = dc[row] as i64;
        let b = dc[row + X_BLK[2]] as i64;
        let c = dc[row + X_BLK[1]] as i64;
        let d = dc[row + X_BLK[3]] as i64;
        let kiI4 = i << 2;
        let kiZ0 = a + b;
        let kiZ1 = a - b;
        let kiZ2 = c - d;
        let kiZ3 = c + d;

        iTemp[kiI4] = kiZ0 + kiZ3;
        iTemp[1 + kiI4] = kiZ1 + kiZ2;
        iTemp[2 + kiI4] = kiZ1 - kiZ2;
        iTemp[3 + kiI4] = kiZ0 - kiZ3;
    }

    for i in 0..4 {
        let kiOffset = kiXOffset[i];
        let kiI4 = 4 + i;
        let kiZ0 = iTemp[i].wrapping_add(iTemp[4 + kiI4]);
        let kiZ1 = iTemp[i].wrapping_sub(iTemp[4 + kiI4]);
        let kiZ2 = iTemp[kiI4].wrapping_sub(iTemp[8 + kiI4]);
        let kiZ3 = iTemp[kiI4].wrapping_add(iTemp[8 + kiI4]);

        pBlock[kiOffset] = (kiZ0
            .wrapping_add(kiZ3)
            .wrapping_mul(kiQMul)
            .wrapping_add(1 << 5)
            >> 6) as i16;
        pBlock[kiYOffset[1] + kiOffset] = (kiZ1
            .wrapping_add(kiZ2)
            .wrapping_mul(kiQMul)
            .wrapping_add(1 << 5)
            >> 6) as i16;
        pBlock[kiYOffset[2] + kiOffset] = (kiZ1
            .wrapping_sub(kiZ2)
            .wrapping_mul(kiQMul)
            .wrapping_add(1 << 5)
            >> 6) as i16;
        pBlock[kiYOffset[3] + kiOffset] = (kiZ0
            .wrapping_sub(kiZ3)
            .wrapping_mul(kiQMul)
            .wrapping_add(1 << 5)
            >> 6) as i16;
    }
}

// ============================================================================
// CAVLC Residual Parsing & Decoding Implementation
// ============================================================================

static kpVlcTableMoreBitsCountList: [&[u8]; 3] = [
    &g_kuiVlcTableMoreBitsCount0,
    &g_kuiVlcTableMoreBitsCount1,
    &g_kuiVlcTableMoreBitsCount2,
];

#[cfg(test)]
#[inline(always)]
pub fn CavlcGetTrailingOnesAndTotalCoeff(
    uiTotalCoeff: &mut u8,
    uiTrailingOnes: &mut u8,
    pBitsCache: &mut SReadBitsCache<'_>,
    pVlcTable: &SVlcTable,
    bChromaDc: bool,
    nC: i8,
) -> i32 {
    let mut iUsedBits: i32 = 0;

    if bChromaDc {
        let uiValue = (pBitsCache.uiCache32Bit >> 24) as usize;
        let vlc_entry = pVlcTable.kpChromaCoeffTokenVlcTable[uiValue];
        let iIndexVlc = vlc_entry[0] as usize;
        let uiCount = vlc_entry[1] as u32;
        POP_BUFFER(pBitsCache, uiCount);
        iUsedBits += uiCount as i32;
        *uiTrailingOnes = g_kuiVlcTrailingOneTotalCoeffTable[iIndexVlc][0];
        *uiTotalCoeff = g_kuiVlcTrailingOneTotalCoeffTable[iIndexVlc][1];
    } else {
        let iNcMapIdx = g_kuiNcMapTable[nC as usize] as usize;
        if iNcMapIdx <= 2 {
            let uiValue = (pBitsCache.uiCache32Bit >> 24) as usize;
            if uiValue < g_kuiVlcTableNeedMoreBitsThread[iNcMapIdx] as usize {
                POP_BUFFER(pBitsCache, 8);
                iUsedBits += 8;
                let more_bits_shift = 32 - kpVlcTableMoreBitsCountList[iNcMapIdx][uiValue] as usize;
                let iIndexValue = (pBitsCache.uiCache32Bit >> more_bits_shift) as usize;
                let entry = pVlcTable.kpCoeffTokenVlcTable[iNcMapIdx + 1][uiValue][iIndexValue];
                let iIndexVlc = entry[0] as usize;
                let uiCount = entry[1] as u32;
                POP_BUFFER(pBitsCache, uiCount);
                iUsedBits += uiCount as i32;
                *uiTrailingOnes = g_kuiVlcTrailingOneTotalCoeffTable[iIndexVlc][0];
                *uiTotalCoeff = g_kuiVlcTrailingOneTotalCoeffTable[iIndexVlc][1];
            } else {
                let entry = pVlcTable.kpCoeffTokenVlcTable[0][iNcMapIdx][uiValue];
                let iIndexVlc = entry[0] as usize;
                let uiCount = entry[1] as u32;
                POP_BUFFER(pBitsCache, uiCount);
                iUsedBits += uiCount as i32;
                *uiTrailingOnes = g_kuiVlcTrailingOneTotalCoeffTable[iIndexVlc][0];
                *uiTotalCoeff = g_kuiVlcTrailingOneTotalCoeffTable[iIndexVlc][1];
            }
        } else {
            let uiValue = (pBitsCache.uiCache32Bit >> (32 - 6)) as usize;
            POP_BUFFER(pBitsCache, 6);
            iUsedBits += 6;
            let entry = pVlcTable.kpCoeffTokenVlcTable[0][3][uiValue];
            let iIndexVlc = entry[0] as usize;
            *uiTrailingOnes = g_kuiVlcTrailingOneTotalCoeffTable[iIndexVlc][0];
            *uiTotalCoeff = g_kuiVlcTrailingOneTotalCoeffTable[iIndexVlc][1];
        }
    }
    iUsedBits
}

#[cfg(test)]
#[inline(always)]
pub fn CavlcGetLevelVal(
    iLevel: &mut [i32; 16],
    pBitsCache: &mut SReadBitsCache<'_>,
    uiTotalCoeff: u8,
    uiTrailingOnes: u8,
    max_level_prefix: i32,
) -> i32 {
    let mut iUsedBits: i32 = 0;
    let t1 = (uiTrailingOnes as usize).min(3);
    for i in 0..t1 {
        iLevel[i] = 1 - ((pBitsCache.uiCache32Bit >> (30 - i)) & 0x02) as i32;
    }
    POP_BUFFER(pBitsCache, uiTrailingOnes as u32);
    iUsedBits += uiTrailingOnes as i32;

    let mut iSuffixLength: i32 = if uiTotalCoeff > 10 && uiTrailingOnes < 3 {
        1
    } else {
        0
    };

    // ITU-T H.264 9.2.2 / 9.2.2.1: support `level_prefix` up to `max_level_prefix`
    // (19 in High profile for 8-bit video), refilling across the 16-bit cache boundary
    // when needed. Departs from upstream `parse_mb_syn_cavlc.cpp:744-748`.
    for i in (uiTrailingOnes as usize)..(uiTotalCoeff as usize) {
        let mut iLevelPrefix: i32 = 0;
        loop {
            if pBitsCache.uiRemainBits <= 16 {
                SHIFT_BUFFER(pBitsCache);
            }
            let lz = pBitsCache.uiCache32Bit.leading_zeros() as i32;
            let avail = pBitsCache.uiRemainBits as i32;
            if lz < avail {
                POP_BUFFER(pBitsCache, (lz + 1) as u32);
                iUsedBits += lz + 1;
                iLevelPrefix += lz;
                break;
            }
            if avail >= 32 {
                return -1;
            }
            POP_BUFFER(pBitsCache, avail as u32);
            iUsedBits += avail;
            iLevelPrefix += avail;
            if iLevelPrefix > max_level_prefix {
                return -1;
            }
        }
        if iLevelPrefix > max_level_prefix {
            return -1;
        }

        let iSuffixLengthSize = if iLevelPrefix == 14 && iSuffixLength == 0 {
            4
        } else if iLevelPrefix >= 15 {
            iLevelPrefix - 3
        } else {
            iSuffixLength
        };

        let mut iLevelSuffix: i32 = 0;
        if iSuffixLengthSize > 0 {
            if pBitsCache.uiRemainBits <= 16 {
                SHIFT_BUFFER(pBitsCache);
            }
            iLevelSuffix = (pBitsCache.uiCache32Bit >> (32 - iSuffixLengthSize)) as i32;
            POP_BUFFER(pBitsCache, iSuffixLengthSize as u32);
            iUsedBits += iSuffixLengthSize;
        }

        let mut iLevelCode = (iLevelPrefix.min(15) << iSuffixLength) + iLevelSuffix;
        if iLevelPrefix >= 15 && iSuffixLength == 0 {
            iLevelCode += 15;
        }
        if iLevelPrefix >= 16 {
            iLevelCode += (1 << (iLevelPrefix - 3)) - 4096;
        }

        if i == (uiTrailingOnes as usize) && uiTrailingOnes < 3 {
            iLevelCode += 2;
        }
        let sign = -(iLevelCode & 0x01);
        let lev = (((iLevelCode + 2) >> 1) ^ sign) - sign;
        iLevel[i] = lev;

        if iSuffixLength == 0 {
            iSuffixLength = 1;
        }
        let iThreshold = 3 << (iSuffixLength - 1);
        if (lev > iThreshold || lev < -iThreshold) && iSuffixLength < 6 {
            iSuffixLength += 1;
        }
    }
    iUsedBits
}

#[cfg(test)]
#[inline(always)]
pub fn CavlcGetTotalZeros(
    iZerosLeft: &mut i32,
    pBitsCache: &mut SReadBitsCache<'_>,
    uiTotalCoeff: u8,
    pVlcTable: &SVlcTable,
    bChromaDc: bool,
) -> i32 {
    let mut iUsedBits: i32 = 0;
    let iTotalZeroVlcIdx = uiTotalCoeff as usize;
    let uiTableType: usize = if bChromaDc { 1 } else { 0 };

    let iCount = if bChromaDc {
        g_kuiTotalZerosBitNumChromaMap[iTotalZeroVlcIdx - 1] as usize
    } else {
        g_kuiTotalZerosBitNumMap[iTotalZeroVlcIdx - 1] as usize
    };

    if pBitsCache.uiRemainBits < iCount as u8 {
        SHIFT_BUFFER(pBitsCache);
    }
    let uiValue = (pBitsCache.uiCache32Bit >> (32 - iCount)) as usize;
    let entry = pVlcTable.kpTotalZerosTable[uiTableType][iTotalZeroVlcIdx - 1][uiValue];
    let consumed_bits = entry[1] as u32;
    POP_BUFFER(pBitsCache, consumed_bits);
    iUsedBits += consumed_bits as i32;
    *iZerosLeft = entry[0] as i32;
    iUsedBits
}

#[cfg(test)]
#[inline(always)]
pub fn CavlcGetRunBefore(
    iRun: &mut [i32; 16],
    pBitsCache: &mut SReadBitsCache<'_>,
    uiTotalCoeff: u8,
    pVlcTable: &SVlcTable,
    mut iZerosLeft: i32,
) -> i32 {
    let mut iUsedBits: i32 = 0;
    let total = uiTotalCoeff as usize;

    for i in 0..(total - 1) {
        if iZerosLeft > 0 {
            let uiCount = g_kuiZeroLeftBitNumMap[iZerosLeft as usize] as u32;
            if pBitsCache.uiRemainBits < uiCount as u8 {
                SHIFT_BUFFER(pBitsCache);
            }
            let uiValue = (pBitsCache.uiCache32Bit >> (32 - uiCount)) as usize;
            if iZerosLeft < 7 {
                let entry = pVlcTable.kpZeroTable[(iZerosLeft - 1) as usize][uiValue];
                let consumed = entry[1] as u32;
                POP_BUFFER(pBitsCache, consumed);
                iUsedBits += consumed as i32;
                iRun[i] = entry[0] as i32;
            } else {
                POP_BUFFER(pBitsCache, uiCount);
                iUsedBits += uiCount as i32;
                let entry = pVlcTable.kpZeroTable[6][uiValue];
                if entry[0] < 7 {
                    iRun[i] = entry[0] as i32;
                } else {
                    if pBitsCache.uiRemainBits < 16 {
                        SHIFT_BUFFER(pBitsCache);
                    }
                    let iPrefixBits = (pBitsCache.uiCache32Bit.leading_zeros() + 1) as i32;
                    iRun[i] = iPrefixBits + 6;
                    if iRun[i] > iZerosLeft {
                        return -1;
                    }
                    POP_BUFFER(pBitsCache, iPrefixBits as u32);
                    iUsedBits += iPrefixBits;
                }
            }
        } else {
            for j in i..total {
                iRun[j] = 0;
            }
            return iUsedBits;
        }
        iZerosLeft -= iRun[i];
    }
    iRun[total - 1] = iZerosLeft;
    iUsedBits
}

#[cfg(test)]
#[inline(always)]
pub fn WelsResidualBlockCavlc(
    pVlcTable: &SVlcTable,
    pNonZeroCountCache: &mut [u8; 48],
    buf: &[u8],
    pBs: &mut BsCursor,
    iIndex: i32,
    iMaxNumCoeff: i32,
    kpZigzagTable: &[u8],
    mut iResidualProperty: i32,
    pTCoeff: &mut [i16],
    uiQp: u8,
    pCtx: &mut SliceCtx<'_>,
) -> i32 {
    let mut iMbResProperty: i32 = 0;
    GetMbResProperty(&mut iMbResProperty, &mut iResidualProperty, true);

    let mut uiTotalCoeff: u8 = 0;
    let mut uiTrailingOnes: u8 = 0;
    let mut iUsedBits: i32 = 0;
    let iCurIdx = pBs.cavlc_bit_pos();
    if iCurIdx < 0 || iCurIdx > (pBs.bits() as isize - 1) {
        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_BS_INCOMPLETE);
    }
    let iCurIdx = iCurIdx as usize;
    let pBuf = buf.get(iCurIdx >> 3..).unwrap_or(&[]);
    let bChromaDc = CHROMA_DC == iResidualProperty;

    let uiCache32Bit = if let Some(&bytes) = pBuf.first_chunk::<4>() {
        u32::from_be_bytes(bytes)
    } else {
        let b0 = pBuf.first().copied().unwrap_or(0) as u32;
        let b1 = pBuf.get(1).copied().unwrap_or(0) as u32;
        let b2 = pBuf.get(2).copied().unwrap_or(0) as u32;
        let b3 = pBuf.get(3).copied().unwrap_or(0) as u32;
        (b0 << 24) | (b1 << 16) | (b2 << 8) | b3
    };

    let mut sReadBitsCache = SReadBitsCache {
        uiCache32Bit: uiCache32Bit << (iCurIdx & 0x07),
        uiRemainBits: 32 - (iCurIdx & 0x07) as u8,
        pBuf,
    };

    let iCurNonZeroCacheIdx = g_kuiCache48CountScan4Idx[iIndex as usize] as usize;
    let nA = pNonZeroCountCache[iCurNonZeroCacheIdx - 1] as i8;
    let nB = pNonZeroCountCache[iCurNonZeroCacheIdx - 8] as i8;
    let nC = wels_non_zero_count_average(nA, nB);

    iUsedBits += CavlcGetTrailingOnesAndTotalCoeff(
        &mut uiTotalCoeff,
        &mut uiTrailingOnes,
        &mut sReadBitsCache,
        pVlcTable,
        bChromaDc,
        nC,
    );

    if iResidualProperty != CHROMA_DC && iResidualProperty != I16_LUMA_DC {
        pNonZeroCountCache[iCurNonZeroCacheIdx] = uiTotalCoeff;
    }
    if 0 == uiTotalCoeff {
        pBs.advance_cavlc_bits(iUsedBits as isize);
        if pBs.cavlc_bit_pos() > (pBs.bits() as isize - 1) {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_BS_INCOMPLETE);
        }
        return ERR_NONE;
    }
    if uiTrailingOnes > 3 || uiTotalCoeff > 16 {
        return GENERATE_ERROR_NO(
            ERR_LEVEL_MB_DATA,
            ERR_INFO_CAVLC_INVALID_TOTAL_COEFF_OR_TRAILING_ONES,
        );
    }

    let mut iLevel = [0i32; 16];
    let mut iRun = [0i32; 16];

    // `pCtx->pDequant_coeff4x4[iMbResProperty][uiQp]` in parse_mb_syn_cavlc.cpp: the 4x4
    // table is indexed directly by the MB residual property (0..5); only the 8x8 table
    // is biased by 6.
    let use_custom_4x4 = pCtx.bUseScalingList && pCtx.bDequantCoeff4x4Init;
    let custom_dequant = &pCtx.pDequant_coeff_buffer4x4[iMbResProperty as usize][uiQp as usize];
    let default_dequant = &g_kuiDequantCoeff[uiQp as usize];

    let max_level_prefix = pCtx.active_sps().map_or(MAX_LEVEL_PREFIX, |sps| {
        max_level_prefix_for_profile(sps.uiProfileIdc)
    });
    let res = CavlcGetLevelVal(
        &mut iLevel,
        &mut sReadBitsCache,
        uiTotalCoeff,
        uiTrailingOnes,
        max_level_prefix,
    );
    if res == -1 {
        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_CAVLC_INVALID_LEVEL);
    }
    iUsedBits += res;

    let mut iZerosLeft: i32 = 0;
    if (uiTotalCoeff as i32) < iMaxNumCoeff {
        iUsedBits += CavlcGetTotalZeros(
            &mut iZerosLeft,
            &mut sReadBitsCache,
            uiTotalCoeff,
            pVlcTable,
            bChromaDc,
        );
    }

    if iZerosLeft < 0 || (iZerosLeft + uiTotalCoeff as i32) > iMaxNumCoeff {
        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_CAVLC_INVALID_ZERO_LEFT);
    }
    let res = CavlcGetRunBefore(
        &mut iRun,
        &mut sReadBitsCache,
        uiTotalCoeff,
        pVlcTable,
        iZerosLeft,
    );
    if res == -1 {
        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_CAVLC_INVALID_RUN_BEFORE);
    }
    iUsedBits += res;
    pBs.advance_cavlc_bits(iUsedBits as isize);
    if pBs.cavlc_bit_pos() > (pBs.bits() as isize - 1) {
        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_BS_INCOMPLETE);
    }
    let mut iCoeffNum: i32 = -1;

    if iResidualProperty == CHROMA_DC {
        // Keep Chroma DC levels in `i32`/`i64` through the 2x2 Hadamard and
        // dequantization shift (`>> 1` / `>> 5`), casting `as i16` only on the
        // final scaled output (ITU-T H.264 8.5.11).
        let mut dc = [0i32; 4];
        for i in (0..(uiTotalCoeff as usize)).rev() {
            iCoeffNum += iRun[i] + 1;
            let j = kpZigzagTable[iCoeffNum as usize] as usize;
            dc[j >> 4] = iLevel[i];
        }
        let h = WelsChromaDcIdct(&dc);
        let (mul0, shift) = if !use_custom_4x4 {
            (default_dequant[0] as i64, 1)
        } else {
            (custom_dequant[0] as i64, 5)
        };
        for j in 0..4 {
            let idx = kpZigzagTable[j] as usize;
            pTCoeff[idx] = (h[idx >> 4].wrapping_mul(mul0) >> shift) as i16;
        }
    } else if iResidualProperty == I16_LUMA_DC {
        // Keep Intra-16x16 Luma DC levels in `i32`/`i64` through the 4x4 Hadamard
        // and dequantization shift (`>> 6`), casting `as i16` only on the final
        // scaled output (ITU-T H.264 8.5.12.1).
        let mut dc = [0i32; 16];
        for i in (0..(uiTotalCoeff as usize)).rev() {
            iCoeffNum += iRun[i] + 1;
            let j = kpZigzagTable[iCoeffNum as usize] as usize;
            dc[j >> 4] = iLevel[i];
        }
        WelsLumaDcDequantIdct(&dc, pTCoeff, uiQp, pCtx);
    } else if !use_custom_4x4 {
        for i in (0..(uiTotalCoeff as usize)).rev() {
            iCoeffNum += iRun[i] + 1;
            let j = kpZigzagTable[iCoeffNum as usize] as usize;
            pTCoeff[j] = (iLevel[i] as i64 * default_dequant[j & 0x07] as i64) as i16;
        }
    } else {
        for i in (0..(uiTotalCoeff as usize)).rev() {
            iCoeffNum += iRun[i] + 1;
            let j = kpZigzagTable[iCoeffNum as usize] as usize;
            pTCoeff[j] = ((iLevel[i] as i64 * custom_dequant[j] as i64 + 8) >> 4) as i16;
        }
    }
    ERR_NONE
}

/// Compact compile-time flattened CAVLC VLC lookup tables (~4.7 KiB in `.rodata`).
///
/// Replaces the double-indirected slice arrays in [`SVlcTable`] and the secondary
/// `g_kuiVlcTrailingOneTotalCoeffTable` lookup on the hot path with fixed-shift,
/// power-of-two-sized arrays so every lookup is a single bounds-check-free load.
#[repr(C, align(64))]
struct FlatVlc {
    /// Packed primary `coeff_token` entries for `nC_idx` in `0..=3`, indexed by the
    /// top 8 bits of the MSB-aligned bitstream cache.
    /// Layout: `bits | (trailing_ones << 4) | (total_coeff << 8)`.
    /// `bits == 0` marks entries below `g_kuiVlcTableNeedMoreBitsThread` that fall
    /// back to the cold sub-table path. Row 3 (`nC >= 8`) always encodes `bits = 6`.
    coeff_token: [[u16; 256]; 4],
    /// Packed `coeff_token` entries for chroma DC (2x2), indexed by the top 8 bits.
    /// Same layout as `coeff_token`; every entry has `bits` in `1..=8`.
    chroma_dc_ct: [u16; 256],
    /// `total_zeros` for `total_coeff == 1` (9-bit table, indexed by top 9 bits).
    /// Layout: `total_zeros | (bits << 4)`.
    tz_tc1: [u8; 512],
    /// `total_zeros` for `total_coeff` in `2..=15`, padded to 64 entries (top 6 bits).
    /// Layout: `total_zeros | (bits << 4)`.
    tz_2_15: [[u8; 64]; 16],
    /// `run_before` for `zeros_left` in `0..=15` (row `0` is all zeros so `zeros_left == 0`
    /// is handled branchlessly with `bits = 0, run = 0`; rows `7..=15` replicate row 6),
    /// padded to 8 entries (top 3 bits). Layout: `run | (bits << 4)`; `run == 7`
    /// signals the unary escape path (only possible when `zeros_left >= 7`).
    run_before: [[u8; 8]; 16],
    /// `total_zeros` for chroma DC (`total_coeff` in `1..=3`), padded to 8 entries (top 3 bits).
    /// Layout: `total_zeros | (bits << 4)`.
    tz_chroma: [[u8; 8]; 4],
}

impl FlatVlc {
    const fn pack_ct(vlc_idx: u8, bits: u8) -> u16 {
        let pair = g_kuiVlcTrailingOneTotalCoeffTable[vlc_idx as usize];
        (bits as u16) | ((pair[0] as u16) << 4) | ((pair[1] as u16) << 8)
    }

    const fn fill_6bit(dst: &mut [u8; 64], src: &[[u8; 2]]) {
        let shift = 6 - src.len().trailing_zeros() as usize;
        let mut i = 0;
        while i < 64 {
            let e = src[i >> shift];
            dst[i] = e[0] | (e[1] << 4);
            i += 1;
        }
    }

    const fn fill_3bit(dst: &mut [u8; 8], src: &[[u8; 2]]) {
        let shift = 3 - src.len().trailing_zeros() as usize;
        let mut i = 0;
        while i < 8 {
            let e = src[i >> shift];
            dst[i] = e[0] | (e[1] << 4);
            i += 1;
        }
    }

    const fn build() -> Self {
        use crate::decoder::vlc_tables::*;
        let mut coeff_token = [[0u16; 256]; 4];
        let primary: [&[[u8; 2]; 256]; 3] = [&g_kuiVlcTable_0, &g_kuiVlcTable_1, &g_kuiVlcTable_2];
        let mut row = 0;
        while row < 3 {
            let thresh = g_kuiVlcTableNeedMoreBitsThread[row] as usize;
            let tbl = primary[row];
            let mut i = thresh;
            while i < 256 {
                coeff_token[row][i] = Self::pack_ct(tbl[i][0], tbl[i][1]);
                i += 1;
            }
            row += 1;
        }
        let mut i = 0;
        while i < 256 {
            coeff_token[3][i] = Self::pack_ct(g_kuiVlcTable_3[i >> 2][0], 6);
            i += 1;
        }

        let mut chroma_dc_ct = [0u16; 256];
        i = 0;
        while i < 256 {
            let e = g_kuiVlcChromaTable[i];
            let packed = Self::pack_ct(e[0], e[1]);
            assert!(((packed >> 4) & 3) <= 3 && (packed >> 8) <= 4);
            chroma_dc_ct[i] = packed;
            i += 1;
        }

        let mut tz_2_15 = [[0u8; 64]; 16];
        Self::fill_6bit(&mut tz_2_15[2], &g_kuiTotalZerosTable1);
        Self::fill_6bit(&mut tz_2_15[3], &g_kuiTotalZerosTable2);
        Self::fill_6bit(&mut tz_2_15[4], &g_kuiTotalZerosTable3);
        Self::fill_6bit(&mut tz_2_15[5], &g_kuiTotalZerosTable4);
        Self::fill_6bit(&mut tz_2_15[6], &g_kuiTotalZerosTable5);
        Self::fill_6bit(&mut tz_2_15[7], &g_kuiTotalZerosTable6);
        Self::fill_6bit(&mut tz_2_15[8], &g_kuiTotalZerosTable7);
        Self::fill_6bit(&mut tz_2_15[9], &g_kuiTotalZerosTable8);
        Self::fill_6bit(&mut tz_2_15[10], &g_kuiTotalZerosTable9);
        Self::fill_6bit(&mut tz_2_15[11], &g_kuiTotalZerosTable10);
        Self::fill_6bit(&mut tz_2_15[12], &g_kuiTotalZerosTable11);
        Self::fill_6bit(&mut tz_2_15[13], &g_kuiTotalZerosTable12);
        Self::fill_6bit(&mut tz_2_15[14], &g_kuiTotalZerosTable13);
        Self::fill_6bit(&mut tz_2_15[15], &g_kuiTotalZerosTable14);

        let mut tz_chroma = [[0u8; 8]; 4];
        Self::fill_3bit(&mut tz_chroma[1], &g_kuiTotalZerosChromaTable0);
        Self::fill_3bit(&mut tz_chroma[2], &g_kuiTotalZerosChromaTable1);
        Self::fill_3bit(&mut tz_chroma[3], &g_kuiTotalZerosChromaTable2);

        let mut run_before = [[0u8; 8]; 16];
        Self::fill_3bit(&mut run_before[1], &g_kuiZeroLeftTable0);
        Self::fill_3bit(&mut run_before[2], &g_kuiZeroLeftTable1);
        Self::fill_3bit(&mut run_before[3], &g_kuiZeroLeftTable2);
        Self::fill_3bit(&mut run_before[4], &g_kuiZeroLeftTable3);
        Self::fill_3bit(&mut run_before[5], &g_kuiZeroLeftTable4);
        Self::fill_3bit(&mut run_before[6], &g_kuiZeroLeftTable5);
        let mut r7 = [0u8; 8];
        Self::fill_3bit(&mut r7, &g_kuiZeroLeftTable6);
        let mut z = 7;
        while z < 16 {
            run_before[z] = r7;
            z += 1;
        }

        let mut tz_tc1 = [0u8; 512];
        i = 0;
        while i < 512 {
            let e = g_kuiTotalZerosTable0[i];
            assert!(e[0] <= 15 && e[1] <= 15);
            tz_tc1[i] = e[0] | (e[1] << 4);
            i += 1;
        }

        Self {
            coeff_token,
            chroma_dc_ct,
            tz_tc1,
            tz_2_15,
            run_before,
            tz_chroma,
        }
    }
}

static FLAT_VLC: FlatVlc = FlatVlc::build();

/// Compile-time mirror of `g_kuiZigzagScan` (verified equal in unit tests) used to
/// pack default 4x4 zigzag indices and dequant factors into one 64-byte line per QP.
const ZIGZAG4: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

#[repr(C, align(64))]
struct ZzDq4x4([[u32; 16]; 52]);

impl ZzDq4x4 {
    const fn build() -> Self {
        let mut tbl = [[0u32; 16]; 52];
        let mut qp = 0;
        while qp < 52 {
            let mut k = 0;
            while k < 16 {
                let j = ZIGZAG4[k] as usize;
                tbl[qp][k] = (j as u32) | ((g_kuiDequantCoeff[qp][j & 7] as u32) << 16);
                k += 1;
            }
            qp += 1;
        }
        Self(tbl)
    }
}

static ZZ_DQ_4X4: ZzDq4x4 = ZzDq4x4::build();

/// Compile-time mirror of `g_kuiZigzagScan8x8` (verified equal in unit tests) used to
/// pack default 8x8 zigzag indices and dequant factors, de-interleaved by CAVLC sub-block.
const ZIGZAG8: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

#[repr(C, align(64))]
struct ZzDq8x8([[[u32; 16]; 4]; 6]);

impl ZzDq8x8 {
    const fn build() -> Self {
        let mut tbl = [[[0u32; 16]; 4]; 6];
        let mut qp = 0;
        while qp < 6 {
            let mut sub = 0;
            while sub < 4 {
                let mut pos = 0;
                while pos < 16 {
                    let j = ZIGZAG8[(pos << 2) + sub] as usize;
                    let dq = g_kuiDequantCoeff8x8[qp][j];
                    assert!(dq <= 1024);
                    tbl[qp][sub][pos] = (j as u32) | ((dq as u32) << 16);
                    pos += 1;
                }
                sub += 1;
            }
            qp += 1;
        }
        Self(tbl)
    }
}

static ZZ_DQ_8X8: ZzDq8x8 = ZzDq8x8::build();

const _: () = {
    let mut i = 0;
    while i < g_kuiVlcTrailingOneTotalCoeffTable.len() {
        let [t1, tc] = g_kuiVlcTrailingOneTotalCoeffTable[i];
        assert!(t1 <= 3);
        assert!(tc <= 16);
        assert!(t1 <= tc);
        i += 1;
    }
    let mut r = 0;
    while r < 4 {
        let mut c = 0;
        while c < 256 {
            let e = FLAT_VLC.coeff_token[r][c];
            let bits = e & 0x0f;
            let t1 = (e >> 4) & 0x0f;
            let tc = e >> 8;
            if bits != 0 {
                assert!(bits <= 8);
                assert!(t1 <= 3);
                assert!(tc <= 16);
                assert!(t1 <= tc);
            } else {
                assert!(e == 0);
            }
            c += 1;
        }
        r += 1;
    }
    // 8-bit primary + <= 8-bit sub-table => every `coeff_token` is <= 16 bits.
    let mut t = 0;
    while t < kpVlcTableMoreBitsCountList.len() {
        let mut c = 0;
        while c < kpVlcTableMoreBitsCountList[t].len() {
            let more = kpVlcTableMoreBitsCountList[t][c] as usize;
            assert!(more <= 8);
            c += 1;
        }
        t += 1;
    }
};

/// Maps neighbor nonzero counts (`0..=16`, or negative when unavailable) directly to the
/// 4-row `FLAT_VLC.coeff_token` table index (`0..=3`), branchlessly.
#[inline(always)]
fn nc_idx_from_neighbors(na: i8, nb: i8) -> usize {
    let s = if (na | nb) >= 0 {
        (na as u8).wrapping_add(nb as u8)
    } else {
        (((na as i32).max(0) + (nb as i32).max(0)) as u8).wrapping_shl(1)
    };
    ((s > 2) as usize) + ((s > 6) as usize) + ((s > 14) as usize)
}

/// 64-bit MSB-aligned bitstream reader state handed between quad-block CAVLC loops.
///
/// Hot loops unpack `(cache, remain, rest)` into local value variables and sync back
/// through `&mut` only inside cold helpers so LLVM keeps all three in registers across
/// an entire 4-block (8x8) group.
///
/// Invariant: exact bit cursor is `((buf_len - rest.len()) as isize) * 8 - (remain as isize)`.
/// Calling `cavlc_ensure32!` guarantees `remain >= 32` whenever `rest.len() >= 4`; past
/// EOF unread bits read as zero (matching `SHIFT_BUFFER`) and `remain` may go negative
/// while `bit_pos()` stays exact. Whenever `rest.len() >= safe_rem_len`, we know
/// `bit_pos() <= limit_bit` without recomputing `bit_pos()`.
pub(crate) struct CavlcBitReader<'a> {
    cache: u64,
    remain: i32,
    rest: &'a [u8],
    buf_len: usize,
    limit_bit: isize,
    safe_rem_len: usize,
}

impl<'a> CavlcBitReader<'a> {
    #[inline(always)]
    fn new(buf: &'a [u8], cur_bit: usize, limit_bit: isize) -> Self {
        let byte_idx = cur_bit >> 3;
        let bit_off = (cur_bit & 7) as u32;
        let buf_len = buf.len();
        let safe_rem_len = if limit_bit < 0 || buf_len == 0 {
            usize::MAX
        } else {
            let safe_byte = ((limit_bit as usize) >> 3).min(buf_len - 1);
            buf_len - safe_byte
        };
        if let Some((&chunk, tail)) = buf.get(byte_idx..).and_then(|s| s.split_first_chunk::<8>()) {
            Self {
                cache: u64::from_be_bytes(chunk) << bit_off,
                remain: 64 - bit_off as i32,
                rest: tail,
                buf_len,
                limit_bit,
                safe_rem_len,
            }
        } else {
            Self::new_cold(buf, cur_bit, byte_idx, bit_off, limit_bit, safe_rem_len)
        }
    }

    #[cold]
    #[inline(never)]
    fn new_cold(
        buf: &'a [u8],
        cur_bit: usize,
        byte_idx: usize,
        bit_off: u32,
        limit_bit: isize,
        safe_rem_len: usize,
    ) -> Self {
        let mut bytes = [0u8; 8];
        let loaded = buf.len().saturating_sub(byte_idx).min(8);
        if loaded > 0 {
            bytes[..loaded].copy_from_slice(&buf[byte_idx..byte_idx + loaded]);
        }
        let end = (byte_idx + loaded).min(buf.len());
        let remain = (((end as isize) << 3) - cur_bit as isize).max(i32::MIN as isize) as i32;
        Self {
            cache: u64::from_be_bytes(bytes) << bit_off,
            remain,
            rest: &buf[end..],
            buf_len: buf.len(),
            limit_bit,
            safe_rem_len,
        }
    }

    #[inline(always)]
    fn bit_pos(&self) -> isize {
        (((self.buf_len - self.rest.len()) as isize) << 3) - (self.remain as isize)
    }
}

#[cold]
#[inline(never)]
fn cavlc_refill_cold(br: &mut CavlcBitReader<'_>) {
    let rest = br.rest;
    if rest.is_empty() {
        return;
    }
    let n = rest.len().min(4);
    let mut bytes = [0u8; 4];
    bytes[..n].copy_from_slice(&rest[..n]);
    let w = u32::from_be_bytes(bytes) as u64;
    let remain = br.remain;
    if (0..=32).contains(&remain) {
        br.cache |= w << (32 - remain) as u32;
    }
    br.remain = remain + (n as i32) * 8;
    br.rest = &rest[n..];
}

#[cold]
#[inline(never)]
fn cavlc_is_eof_cold(br: &CavlcBitReader<'_>, remain: i32, rest_len: usize) -> bool {
    (((br.buf_len - rest_len) as isize) << 3) - (remain as isize) > br.limit_bit
}

macro_rules! cavlc_ensure_n {
    ($br:ident, $cache:ident, $remain:ident, $rest:ident, $min_bits:expr) => {
        if $remain < $min_bits {
            if let Some((&chunk, tail)) = $rest.split_first_chunk::<4>() {
                $cache |= (u32::from_be_bytes(chunk) as u64).wrapping_shl((32 - $remain) as u32);
                $remain += 32;
                $rest = tail;
            } else {
                $br.cache = $cache;
                $br.remain = $remain;
                $br.rest = $rest;
                cavlc_refill_cold($br);
                $cache = $br.cache;
                $remain = $br.remain;
                $rest = $br.rest;
            }
        }
    };
}

macro_rules! cavlc_ensure32 {
    ($br:ident, $cache:ident, $remain:ident, $rest:ident) => {
        cavlc_ensure_n!($br, $cache, $remain, $rest, 32)
    };
}

macro_rules! cavlc_check_eof {
    ($br:ident, $remain:ident, $rest:ident, $lbl:lifetime) => {
        if $rest.len() < $br.safe_rem_len && cavlc_is_eof_cold($br, $remain, $rest.len()) {
            break $lbl GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_BS_INCOMPLETE);
        }
    };
}

#[cold]
#[inline(never)]
fn cavlc_read_ct_sub_cold(
    br: &mut CavlcBitReader<'_>,
    pVlcTable: &SVlcTable,
    nc_idx: usize,
    val: usize,
) -> u16 {
    let mut cache = br.cache.wrapping_shl(8);
    let mut remain = br.remain - 8;
    let more = kpVlcTableMoreBitsCountList[nc_idx][val] as u32;
    let sub_idx = (cache >> (64 - more)) as usize;
    let entry = pVlcTable.kpCoeffTokenVlcTable[nc_idx + 1][val][sub_idx];
    let count = entry[1] as u32;
    cache = cache.wrapping_shl(count);
    remain -= count as i32;
    br.cache = cache;
    br.remain = remain;
    let pair = g_kuiVlcTrailingOneTotalCoeffTable[entry[0] as usize];
    (pair[0] as u16) | ((pair[1] as u16) << 8)
}

macro_rules! cavlc_read_ct {
    ($br:ident, $cache:ident, $remain:ident, $rest:ident, $vlc:expr, $na:expr, $nb:expr) => {{
        let nc_idx = nc_idx_from_neighbors($na, $nb);
        cavlc_ensure32!($br, $cache, $remain, $rest);
        let val = ($cache >> 56) as usize;
        let e = FLAT_VLC.coeff_token[nc_idx][val];
        let bits = (e & 0x0f) as u32;
        if bits != 0 {
            $cache = $cache.wrapping_shl(bits);
            $remain -= bits as i32;
            (((e >> 4) & 3) as usize, (e >> 8) as usize)
        } else {
            $br.cache = $cache;
            $br.remain = $remain;
            let packed = cavlc_read_ct_sub_cold($br, $vlc, nc_idx, val);
            $cache = $br.cache;
            $remain = $br.remain;
            ((packed & 0xff) as usize, (packed >> 8) as usize)
        }
    }};
}

macro_rules! cavlc_read_ct_packed {
    ($br:ident, $cache:ident, $remain:ident, $rest:ident, $vlc:expr, $na:expr, $nb:expr) => {{
        let nc_idx = nc_idx_from_neighbors($na, $nb);
        cavlc_ensure32!($br, $cache, $remain, $rest);
        let val = ($cache >> 56) as usize;
        let e = FLAT_VLC.coeff_token[nc_idx][val];
        let bits = (e & 0x0f) as u32;
        if bits != 0 {
            $cache = $cache.wrapping_shl(bits);
            $remain -= bits as i32;
            (e >> 4) as usize
        } else {
            $br.cache = $cache;
            $br.remain = $remain;
            let packed = cavlc_read_ct_sub_cold($br, $vlc, nc_idx, val);
            $cache = $br.cache;
            $remain = $br.remain;
            (((packed >> 8) as usize).min(16) << 4) | ((packed & 3) as usize)
        }
    }};
}

#[cold]
#[inline(never)]
fn cavlc_decode_level_escape_cold(
    br: &mut CavlcBitReader<'_>,
    suffix_len: u32,
    max_level_prefix: i32,
) -> Option<i32> {
    let mut cache = br.cache;
    let mut remain = br.remain;
    let mut rest = br.rest;
    // Callers only ensure 16–20 bits on the fast path; refill to >= 32 before
    // counting leading zeros so prefixes up to `MAX_LEVEL_PREFIX_HIGH` (19) are exact.
    cavlc_ensure32!(br, cache, remain, rest);
    let lz = cache.leading_zeros();
    let prefix = lz as i32;
    if prefix > max_level_prefix {
        br.cache = cache;
        br.remain = remain;
        br.rest = rest;
        return None;
    }
    cache = cache.wrapping_shl(lz + 1);
    remain -= (lz + 1) as i32;
    let suffix_bits = if prefix == 14 && suffix_len == 0 {
        4u32
    } else if prefix >= 15 {
        (prefix - 3) as u32
    } else {
        suffix_len
    };
    let mut suffix = 0i32;
    if suffix_bits > 0 {
        cavlc_ensure32!(br, cache, remain, rest);
        suffix = (cache >> (64 - suffix_bits)) as i32;
        cache = cache.wrapping_shl(suffix_bits);
        remain -= suffix_bits as i32;
    }
    br.cache = cache;
    br.remain = remain;
    br.rest = rest;
    let mut lc = (prefix.min(15) << suffix_len) + suffix;
    if prefix >= 15 && suffix_len == 0 {
        lc += 15;
    }
    if prefix >= 16 {
        lc += (1 << (prefix - 3)) - 4096;
    }
    Some(lc)
}

macro_rules! cavlc_decode_levels_reg {
    ($br:ident, $cache:ident, $remain:ident, $rest:ident, $levels:ident, $tc:expr, $t1:expr, $max_lp:expr, $lbl:lifetime) => {{
        // Branchless 3-element write avoids LLVM's masked SSE2 auto-vectorization of `0..t1`.
        // Caller just read `coeff_token` (<= 16 bits after `ensure32`), so `remain >= 16 >= 3`.
        $levels[0] = (1 - (($cache >> 62) & 0x02) as i32) as _;
        $levels[1] = (1 - (($cache >> 61) & 0x02) as i32) as _;
        $levels[2] = (1 - (($cache >> 60) & 0x02) as i32) as _;
        $cache = $cache.wrapping_shl($t1 as u32);
        $remain -= $t1 as i32;

        if $t1 < $tc {
            // Peel the first non-trailing-one level (`i == t1`) so the loop below
            // always runs with `suffix_len` in `1..=6` and `first_inc == 0`.
            let s0: u32 = if $tc > 10 && $t1 < 3 { 1 } else { 0 };
            let first_inc: i32 = if $t1 < 3 { 2 } else { 0 };
            // `lz0 < 14` and `s0 <= 1` consume at most 15 bits (16 ensures exact
            // `lz0 < 14` classification).
            cavlc_ensure_n!($br, $cache, $remain, $rest, 16);
            let lz0 = $cache.leading_zeros();
            // For `sl1 = 1`, `lc0 >= 6` iff: `lz0 >= 2` when `s0 == 1` (`first_inc == 2`),
            // `lz0 >= 4` when `s0 == 0 && t1 < 3`, and `lz0 >= 6` when `s0 == 0 && t1 == 3`.
            // Escapes (`lz0 >= 14`) always satisfy `lc0 >= 14 >= 6`.
            let thresh0: u32 = if s0 != 0 { 2 } else if $t1 < 3 { 4 } else { 6 };
            let mut suffix_len: u32 = 1 + (lz0 >= thresh0) as u32;
            let mut lc0 = if lz0 < 14 {
                let total = lz0 + 1 + s0;
                let top = ($cache >> (64 - total)) as i32;
                $cache = $cache.wrapping_shl(total);
                $remain -= total as i32;
                ((lz0 as i32) - 1).wrapping_shl(s0) + top
            } else {
                $br.cache = $cache;
                $br.remain = $remain;
                $br.rest = $rest;
                match cavlc_decode_level_escape_cold($br, s0, $max_lp) {
                    Some(v) => {
                        $cache = $br.cache;
                        $remain = $br.remain;
                        $rest = $br.rest;
                        v
                    }
                    None => break $lbl GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_CAVLC_INVALID_LEVEL),
                }
            };
            lc0 += first_inc;
            let sign0 = -(lc0 & 1);
            $levels[$t1] = ((((lc0 + 2) >> 1) ^ sign0) - sign0) as _;

            for i in ($t1 + 1)..$tc {
                // `lz < 14` and `suffix_len <= 6` consume at most 20 bits.
                cavlc_ensure_n!($br, $cache, $remain, $rest, 20);
                let lz = $cache.leading_zeros();
                let lc = if lz < 14 {
                    // Since bit `63 - lz` is 1 and higher bits are 0, shifting right by
                    // `64 - (lz + 1 + suffix_len)` yields `(1 << suffix_len) + suffix`.
                    let total = lz + 1 + suffix_len;
                    let top = ($cache >> (64 - total)) as i32;
                    $cache = $cache.wrapping_shl(total);
                    $remain -= total as i32;
                    ((lz as i32) - 1).wrapping_shl(suffix_len) + top
                } else {
                    $br.cache = $cache;
                    $br.remain = $remain;
                    $br.rest = $rest;
                    match cavlc_decode_level_escape_cold($br, suffix_len, $max_lp) {
                        Some(v) => {
                            $cache = $br.cache;
                            $remain = $br.remain;
                            $rest = $br.rest;
                            v
                        }
                        None => break $lbl GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_CAVLC_INVALID_LEVEL),
                    }
                };
                // With `suffix_len >= 1` and `first_inc == 0`, `lc = (lz << s) + suffix`
                // (`0 <= suffix < 1 << s`), so `|lev| > 3 << (s - 1)` iff `lc >= 3 << s`
                // iff `lz >= 3` (also true for every escape `lz >= 14`).
                suffix_len = (suffix_len + (lz >= 3) as u32).min(6);
                let sign = -(lc & 1);
                $levels[i] = ((((lc + 2) >> 1) ^ sign) - sign) as _;
            }
        }
    }};
}

macro_rules! cavlc_read_tz_luma {
    ($br:ident, $cache:ident, $remain:ident, $rest:ident, $tc:expr) => {{
        // Exact DP over H.264 Table 9-10 for `tc + zeros_left <= 16`: `total_zeros`
        // uses `<= 6` bits for `tc >= 2` (`<= 9` for `tc == 1`, zero `run_before` codes),
        // and all non-escape `run_before` codes combined use `<= 24` bits (peak: `tc=9,
        // zeros_left=7`). Ensuring 30 bits here removes every refill from the scatter loop.
        cavlc_ensure_n!($br, $cache, $remain, $rest, 30);
        if $tc == 1 {
            let e = FLAT_VLC.tz_tc1[($cache >> 55) as usize];
            $cache = $cache.wrapping_shl((e >> 4) as u32);
            $remain -= (e >> 4) as i32;
            (e & 0x0f) as usize
        } else {
            let e = FLAT_VLC.tz_2_15[$tc & 15][($cache >> 58) as usize];
            $cache = $cache.wrapping_shl((e >> 4) as u32);
            $remain -= (e >> 4) as i32;
            (e & 0x0f) as usize
        }
    }};
}

#[cold]
#[inline(never)]
fn cavlc_run_before_escape_cold(br: &mut CavlcBitReader<'_>, zeros_left: usize) -> i32 {
    let mut cache = br.cache;
    let mut remain = br.remain;
    let mut rest = br.rest;
    cavlc_ensure32!(br, cache, remain, rest);
    let prefix_bits = cache.leading_zeros() as usize + 1;
    let run = prefix_bits + 6;
    if run > zeros_left {
        return -1;
    }
    br.cache = cache.wrapping_shl(prefix_bits as u32);
    br.remain = remain - prefix_bits as i32;
    br.rest = rest;
    run as i32
}

macro_rules! cavlc_scatter_down_reg {
    ($br:ident, $cache:ident, $remain:ident, $rest:ident, $levels:ident, $tc:expr, $zeros_left:expr, $pos_off:expr, $lbl:lifetime, $emit:expr) => {{
        let tc: usize = $tc;
        let last = tc - 1;
        let mut zeros_left: usize = $zeros_left;
        let mut pos = $pos_off + last + zeros_left;
        let mut emit = $emit;
        let mut i = 0usize;
        while i < last && zeros_left != 0 {
            emit(pos, $levels[i & 15]);
            // Caller ensured enough buffered bits for all non-escape `run_before` codes
            // (<= 24 bits for luma, <= 2 for chroma DC) when decoding `total_zeros`, and
            // `cavlc_run_before_escape_cold` refills to >= 32 bits before consuming <= 9.
            let e = FLAT_VLC.run_before[zeros_left & 15][($cache >> 61) as usize];
            $cache = $cache.wrapping_shl((e >> 4) as u32);
            $remain -= (e >> 4) as i32;
            let mut run = (e & 0x0f) as usize;
            if run >= 7 {
                $br.cache = $cache;
                $br.remain = $remain;
                $br.rest = $rest;
                let rv = cavlc_run_before_escape_cold($br, zeros_left);
                if rv < 0 {
                    break $lbl GENERATE_ERROR_NO(
                        ERR_LEVEL_MB_DATA,
                        ERR_INFO_CAVLC_INVALID_RUN_BEFORE,
                    );
                }
                $cache = $br.cache;
                $remain = $br.remain;
                $rest = $br.rest;
                run = rv as usize;
            }
            zeros_left -= run;
            pos -= run + 1;
            i += 1;
        }
        while i < tc {
            emit(pos, $levels[i & 15]);
            pos = pos.wrapping_sub(1);
            i += 1;
        }
    }};
}

#[cfg(test)]
const QUAD_NZC_OFF: [usize; 4] = [0, 1, 8, 9];

#[inline(always)]
const fn pack_quad_4x4(
    nzc_base: usize,
    zz_off: usize,
    max_num: usize,
    max_level_prefix: i32,
) -> u32 {
    (nzc_base as u32)
        | ((zz_off as u32) << 8)
        | ((max_num as u32) << 16)
        | ((max_level_prefix as u32) << 24)
}

#[cfg_attr(all(target_arch = "x86_64", not(feature = "scalar")), cold)]
#[inline(never)]
fn decode_cavlc_4x4_quad_default_fallback(
    br: &mut CavlcBitReader<'_>,
    pVlcTable: &SVlcTable,
    nzc: &mut [u8; 48],
    zz_dq: &[u32; 16],
    blk64: &mut [i16; 64],
    meta: u32,
) -> i32 {
    decode_cavlc_4x4_quad_default_body(br, pVlcTable, nzc, zz_dq, blk64, meta)
}

#[inline(always)]
fn decode_cavlc_4x4_quad_default(
    br: &mut CavlcBitReader<'_>,
    pVlcTable: &SVlcTable,
    nzc: &mut [u8; 48],
    zz_dq: &[u32; 16],
    blk64: &mut [i16; 64],
    meta: u32,
) -> i32 {
    #[cfg(all(target_arch = "x86_64", not(feature = "scalar")))]
    if let Some(tok) = crate::simd::tokens::Bmi2LzcntToken::try_fast_enabled() {
        return crate::simd::bmi2_dispatch::cavlc_4x4_quad(br, pVlcTable, nzc, zz_dq, blk64, meta, tok);
    }
    decode_cavlc_4x4_quad_default_fallback(br, pVlcTable, nzc, zz_dq, blk64, meta)
}

#[inline(always)]
pub(crate) fn decode_cavlc_4x4_quad_default_body(
    br: &mut CavlcBitReader<'_>,
    pVlcTable: &SVlcTable,
    nzc: &mut [u8; 48],
    zz_dq: &[u32; 16],
    blk64: &mut [i16; 64],
    meta: u32,
) -> i32 {
    let nzc_base = ((meta & 0xff) as usize).clamp(8, 38);
    let zz_off = ((meta >> 8) & 0xff) as usize;
    let max_num = ((meta >> 16) & 0xff) as usize;

    let mut cache = br.cache;
    let mut remain = br.remain;
    let mut rest = br.rest;
    let mut levels = [0i16; 16];

    let ret = 'quad: {
        for q in 0..4usize {
            let nzc_idx = nzc_base + ((q & 1) | ((q & 2) << 2));
            let tc_t1 = cavlc_read_ct_packed!(
                br,
                cache,
                remain,
                rest,
                pVlcTable,
                nzc[nzc_idx - 1] as i8,
                nzc[nzc_idx - 8] as i8
            );
            let tc = tc_t1 >> 4;
            nzc[nzc_idx] = tc as u8;
            if tc_t1 != 0 {
                if tc_t1 == 0x11 {
                    // `coeff_token` consumed <= 16 bits after `ensure32`, so `remain >= 16 >= 1 + 9`.
                    let neg = (cache as i64) < 0;
                    cache = cache.wrapping_shl(1);
                    remain -= 1;
                    let tz = if 1 < max_num {
                        let e = FLAT_VLC.tz_tc1[(cache >> 55) as usize];
                        cache = cache.wrapping_shl((e >> 4) as u32);
                        remain -= (e >> 4) as i32;
                        (e & 0x0f) as usize
                    } else {
                        0
                    };
                    if tz + 1 > max_num {
                        break 'quad GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_CAVLC_INVALID_ZERO_LEFT);
                    }
                    let p = zz_dq[(zz_off + tz) & 15];
                    let dq = (p >> 16) as i16;
                    blk64[(q << 4) | (p & 15) as usize] = if neg { dq.wrapping_neg() } else { dq };
                } else {
                    let t1 = tc_t1 & 3;
                    let tc = tc.min(16);
                    cavlc_decode_levels_reg!(br, cache, remain, rest, levels, tc, t1, (meta >> 24) as i32, 'quad);
                    let zeros_left = if tc < max_num {
                        cavlc_read_tz_luma!(br, cache, remain, rest, tc)
                    } else {
                        0
                    };
                    if zeros_left + tc > max_num {
                        break 'quad GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_CAVLC_INVALID_ZERO_LEFT);
                    }
                    let blk: &mut [i16; 16] = (&mut blk64[(q << 4)..((q + 1) << 4)]).try_into().unwrap();
                    cavlc_scatter_down_reg!(br, cache, remain, rest, levels, tc, zeros_left, zz_off, 'quad, |pos: usize, lev: i16| {
                        let p = zz_dq[pos & 15];
                        blk[(p & 15) as usize] = lev.wrapping_mul((p >> 16) as i16);
                    });
                }
            }
            cavlc_check_eof!(br, remain, rest, 'quad);
        }
        ERR_NONE
    };

    br.cache = cache;
    br.remain = remain;
    br.rest = rest;
    ret
}

#[cold]
#[inline(never)]
fn decode_cavlc_4x4_quad_custom(
    br: &mut CavlcBitReader<'_>,
    pVlcTable: &SVlcTable,
    nzc: &mut [u8; 48],
    dequant: &[u32; 16],
    blk64: &mut [i16; 64],
    meta: u32,
) -> i32 {
    let nzc_base = ((meta & 0xff) as usize).clamp(8, 38);
    let zz_off = ((meta >> 8) & 0xff) as usize;
    let max_num = ((meta >> 16) & 0xff) as usize;

    let mut cache = br.cache;
    let mut remain = br.remain;
    let mut rest = br.rest;
    let mut levels = [0i32; 16];

    let ret = 'quad: {
        for q in 0..4usize {
            let nzc_idx = nzc_base + ((q & 1) | ((q & 2) << 2));
            let (t1, tc) = cavlc_read_ct!(
                br,
                cache,
                remain,
                rest,
                pVlcTable,
                nzc[nzc_idx - 1] as i8,
                nzc[nzc_idx - 8] as i8
            );
            nzc[nzc_idx] = tc as u8;
            if tc != 0 {
                if t1 > 3 || tc > 16 {
                    break 'quad GENERATE_ERROR_NO(
                        ERR_LEVEL_MB_DATA,
                        ERR_INFO_CAVLC_INVALID_TOTAL_COEFF_OR_TRAILING_ONES,
                    );
                }
                cavlc_decode_levels_reg!(br, cache, remain, rest, levels, tc, t1, (meta >> 24) as i32, 'quad);
                let zeros_left = if tc < max_num {
                    cavlc_read_tz_luma!(br, cache, remain, rest, tc)
                } else {
                    0
                };
                if zeros_left + tc > max_num {
                    break 'quad GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_CAVLC_INVALID_ZERO_LEFT);
                }
                let blk: &mut [i16; 16] = (&mut blk64[(q << 4)..((q + 1) << 4)]).try_into().unwrap();
                cavlc_scatter_down_reg!(br, cache, remain, rest, levels, tc, zeros_left, zz_off, 'quad, |pos: usize, lev: i32| {
                    let j = (g_kuiZigzagScan[pos & 15] & 15) as usize;
                    blk[j] = ((lev as i64 * dequant[j] as i64 + 8) >> 4) as i16;
                });
            }
            cavlc_check_eof!(br, remain, rest, 'quad);
        }
        ERR_NONE
    };

    br.cache = cache;
    br.remain = remain;
    br.rest = rest;
    ret
}

#[cfg_attr(all(target_arch = "x86_64", not(feature = "scalar")), cold)]
#[inline(never)]
fn decode_cavlc_8x8_quad_default_fallback(
    br: &mut CavlcBitReader<'_>,
    pVlcTable: &SVlcTable,
    nzc: &mut [u8; 48],
    zz_dq: &[[u32; 16]; 4],
    blk64: &mut [i16; 64],
    meta: u32,
) -> i32 {
    decode_cavlc_8x8_quad_default_body(br, pVlcTable, nzc, zz_dq, blk64, meta)
}

#[inline(always)]
fn decode_cavlc_8x8_quad_default(
    br: &mut CavlcBitReader<'_>,
    pVlcTable: &SVlcTable,
    nzc: &mut [u8; 48],
    zz_dq: &[[u32; 16]; 4],
    blk64: &mut [i16; 64],
    meta: u32,
) -> i32 {
    #[cfg(all(target_arch = "x86_64", not(feature = "scalar")))]
    if let Some(tok) = crate::simd::tokens::Bmi2LzcntToken::try_fast_enabled() {
        return crate::simd::bmi2_dispatch::cavlc_8x8_quad(br, pVlcTable, nzc, zz_dq, blk64, meta, tok);
    }
    decode_cavlc_8x8_quad_default_fallback(br, pVlcTable, nzc, zz_dq, blk64, meta)
}

#[inline(always)]
pub(crate) fn decode_cavlc_8x8_quad_default_body(
    br: &mut CavlcBitReader<'_>,
    pVlcTable: &SVlcTable,
    nzc: &mut [u8; 48],
    zz_dq: &[[u32; 16]; 4],
    blk64: &mut [i16; 64],
    meta: u32,
) -> i32 {
    let nzc_base = ((meta & 0xff) as usize).clamp(8, 38);
    let qp_div6 = ((meta >> 8) & 0x0f).min(8);
    let max_num = ((meta >> 16) & 0xff) as usize;

    let mut cache = br.cache;
    let mut remain = br.remain;
    let mut rest = br.rest;
    let mut levels = [0i32; 16];

    let ret = 'quad: {
        for idx4x4 in 0..4usize {
            let nzc_idx = nzc_base + ((idx4x4 & 1) | ((idx4x4 & 2) << 2));
            let tc_t1 = cavlc_read_ct_packed!(
                br,
                cache,
                remain,
                rest,
                pVlcTable,
                nzc[nzc_idx - 1] as i8,
                nzc[nzc_idx - 8] as i8
            );
            let tc = tc_t1 >> 4;
            nzc[nzc_idx] = tc as u8;
            if tc_t1 != 0 {
                let sub_zz_dq = &zz_dq[idx4x4];
                if tc_t1 == 0x11 {
                    let neg = (cache as i64) < 0;
                    cache = cache.wrapping_shl(1);
                    remain -= 1;
                    let tz = if 1 < max_num {
                        let e = FLAT_VLC.tz_tc1[(cache >> 55) as usize];
                        cache = cache.wrapping_shl((e >> 4) as u32);
                        remain -= (e >> 4) as i32;
                        (e & 0x0f) as usize
                    } else {
                        0
                    };
                    if tz + 1 > max_num {
                        break 'quad GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_CAVLC_INVALID_ZERO_LEFT);
                    }
                    let p = sub_zz_dq[tz & 15];
                    let j = (p & 63) as usize;
                    let d = (p >> 16) as i32;
                    let signed_d = if neg { -d } else { d };
                    blk64[j] = if qp_div6 >= 6 {
                        signed_d.wrapping_shl(qp_div6 - 6) as i16
                    } else {
                        ((signed_d + (1i32 << (5 - qp_div6))) >> (6 - qp_div6)) as i16
                    };
                } else {
                    let t1 = tc_t1 & 3;
                    let tc = tc.min(16);
                    cavlc_decode_levels_reg!(br, cache, remain, rest, levels, tc, t1, (meta >> 24) as i32, 'quad);
                    let zeros_left = if tc < max_num {
                        cavlc_read_tz_luma!(br, cache, remain, rest, tc)
                    } else {
                        0
                    };
                    if zeros_left + tc > max_num {
                        break 'quad GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_CAVLC_INVALID_ZERO_LEFT);
                    }
                    if qp_div6 >= 6 {
                        let shift = qp_div6 - 6;
                        cavlc_scatter_down_reg!(br, cache, remain, rest, levels, tc, zeros_left, 0, 'quad, |pos: usize, lev: i32| {
                            let p = sub_zz_dq[pos & 15];
                            let j = (p & 63) as usize;
                            let dq = (p >> 16) as i32;
                            blk64[j] = lev.wrapping_mul(dq).wrapping_shl(shift) as i16;
                        });
                    } else {
                        let round = 1i32 << (5 - qp_div6);
                        let shift = 6 - qp_div6;
                        cavlc_scatter_down_reg!(br, cache, remain, rest, levels, tc, zeros_left, 0, 'quad, |pos: usize, lev: i32| {
                            let p = sub_zz_dq[pos & 15];
                            let j = (p & 63) as usize;
                            let dq = (p >> 16) as i32;
                            blk64[j] = (lev.wrapping_mul(dq).wrapping_add(round) >> shift) as i16;
                        });
                    }
                }
            }
            cavlc_check_eof!(br, remain, rest, 'quad);
        }
        ERR_NONE
    };

    br.cache = cache;
    br.remain = remain;
    br.rest = rest;
    ret
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_cavlc_8x8_quads_slow(
    pCtx: &SliceCtx<'_>,
    br: &mut CavlcBitReader<'_>,
    pVlcTable: &SVlcTable,
    pNonZeroCount: &mut [u8; 48],
    scaled_tcoeff_mb: &mut [i16],
    use_custom: bool,
    is_intra: bool,
    luma_qp: u8,
    uiCbpL: u32,
    iScanIdxStart: usize,
    max_num: usize,
    max_level_prefix: i32,
) -> i32 {
    let prop_idx = if is_intra { 0 } else { 1 };
    let dq8x8: &[u16; 64] = if use_custom {
        &pCtx.pDequant_coeff_buffer8x8[prop_idx][luma_qp as usize]
    } else {
        &g_kuiDequantCoeff8x8[luma_qp as usize]
    };
    for q in 0..4usize {
        let nzc_base = LUMA_QUAD_NZC_BASE[q];
        if (uiCbpL & (1 << q)) != 0 {
            let blk64: &mut [i16; 64] = (&mut scaled_tcoeff_mb[(q << 6)..((q + 1) << 6)])
                .try_into()
                .unwrap();
            *blk64 = [0; 64];
            let meta = (nzc_base as u64)
                | ((iScanIdxStart as u64) << 8)
                | ((max_num as u64) << 16)
                | ((luma_qp as u64) << 24)
                | ((max_level_prefix as u64) << 32);
            let r = decode_cavlc_8x8_quad_custom(br, pVlcTable, pNonZeroCount, dq8x8, blk64, meta);
            if r != ERR_NONE {
                return r;
            }
        } else {
            pNonZeroCount[nzc_base] = 0;
            pNonZeroCount[nzc_base + 1] = 0;
            pNonZeroCount[nzc_base + 8] = 0;
            pNonZeroCount[nzc_base + 9] = 0;
        }
    }
    ERR_NONE
}

#[cold]
#[inline(never)]
fn decode_cavlc_8x8_quad_custom(
    br: &mut CavlcBitReader<'_>,
    pVlcTable: &SVlcTable,
    nzc: &mut [u8; 48],
    dequant: &[u16; 64],
    blk64: &mut [i16; 64],
    meta: u64,
) -> i32 {
    let nzc_base = ((meta & 0xff) as usize).clamp(8, 38);
    let scan_start = ((meta >> 8) & 0xff) as usize;
    let max_num = ((meta >> 16) & 0xff) as usize;
    let qp = ((meta >> 24) & 0xff) as i32;
    let max_lp = ((meta >> 32) & 0xff) as i32;
    let qp_div6 = qp / 6;

    let mut cache = br.cache;
    let mut remain = br.remain;
    let mut rest = br.rest;
    let mut levels = [0i32; 16];

    let ret = 'quad: {
        for idx4x4 in 0..4usize {
            let nzc_idx = nzc_base + ((idx4x4 & 1) | ((idx4x4 & 2) << 2));
            let (t1, tc) = cavlc_read_ct!(
                br,
                cache,
                remain,
                rest,
                pVlcTable,
                nzc[nzc_idx - 1] as i8,
                nzc[nzc_idx - 8] as i8
            );
            nzc[nzc_idx] = tc as u8;
            if tc != 0 {
                if tc == 1 && t1 == 1 {
                    let neg = (cache as i64) < 0;
                    cache = cache.wrapping_shl(1);
                    remain -= 1;
                    let tz = if 1 < max_num {
                        let e = FLAT_VLC.tz_tc1[(cache >> 55) as usize];
                        cache = cache.wrapping_shl((e >> 4) as u32);
                        remain -= (e >> 4) as i32;
                        (e & 0x0f) as usize
                    } else {
                        0
                    };
                    if tz + 1 > max_num {
                        break 'quad GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_CAVLC_INVALID_ZERO_LEFT);
                    }
                    let j = (g_kuiZigzagScan8x8[(scan_start + (tz << 2) + idx4x4) & 63] & 63) as usize;
                    let d = dequant[j] as i32;
                    let signed_d = if neg { -d } else { d };
                    blk64[j] = if qp >= 36 {
                        (signed_d << (qp_div6 - 6)) as i16
                    } else {
                        ((signed_d + (1i32 << (5 - qp_div6))) >> (6 - qp_div6)) as i16
                    };
                } else {
                    if t1 > 3 || tc > 16 {
                        break 'quad GENERATE_ERROR_NO(
                            ERR_LEVEL_MB_DATA,
                            ERR_INFO_CAVLC_INVALID_TOTAL_COEFF_OR_TRAILING_ONES,
                        );
                    }
                    cavlc_decode_levels_reg!(br, cache, remain, rest, levels, tc, t1, max_lp, 'quad);
                    let zeros_left = if tc < max_num {
                        cavlc_read_tz_luma!(br, cache, remain, rest, tc)
                    } else {
                        0
                    };
                    if zeros_left + tc > max_num {
                        break 'quad GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_CAVLC_INVALID_ZERO_LEFT);
                    }
                    if qp >= 36 {
                        let shift = qp_div6 - 6;
                        cavlc_scatter_down_reg!(br, cache, remain, rest, levels, tc, zeros_left, 0, 'quad, |pos: usize, lev: i32| {
                            let j = (g_kuiZigzagScan8x8[(scan_start + (pos << 2) + idx4x4) & 63] & 63) as usize;
                            blk64[j] = ((lev as i64 * dequant[j] as i64) << shift) as i16;
                        });
                    } else {
                        let round = 1i64 << (5 - qp_div6);
                        let shift = 6 - qp_div6;
                        cavlc_scatter_down_reg!(br, cache, remain, rest, levels, tc, zeros_left, 0, 'quad, |pos: usize, lev: i32| {
                            let j = (g_kuiZigzagScan8x8[(scan_start + (pos << 2) + idx4x4) & 63] & 63) as usize;
                            blk64[j] = ((lev as i64 * dequant[j] as i64 + round) >> shift) as i16;
                        });
                    }
                }
            }
            cavlc_check_eof!(br, remain, rest, 'quad);
        }
        ERR_NONE
    };

    br.cache = cache;
    br.remain = remain;
    br.rest = rest;
    ret
}

#[inline(never)]
fn cavlc_block_i16_dc(
    br: &mut CavlcBitReader<'_>,
    pVlcTable: &SVlcTable,
    nzc: &[u8; 48],
    max_lp: i32,
    luma_qp: u8,
    scaled_tcoeff_mb: &mut [i16; 384],
    pCtx: &mut SliceCtx<'_>,
) -> i32 {
    let mut cache = br.cache;
    let mut remain = br.remain;
    let mut rest = br.rest;
    let mut dc = [0i32; 16];

    let (ret, has_dc) = 'blk: {
        let nzc_idx = g_kuiCache48CountScan4Idx[0] as usize;
        let (t1, tc) = cavlc_read_ct!(
            br,
            cache,
            remain,
            rest,
            pVlcTable,
            nzc[nzc_idx - 1] as i8,
            nzc[nzc_idx - 8] as i8
        );
        if tc == 0 {
            if rest.len() < br.safe_rem_len && cavlc_is_eof_cold(br, remain, rest.len()) {
                break 'blk (GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_BS_INCOMPLETE), false);
            }
            break 'blk (ERR_NONE, false);
        }
        if t1 > 3 || tc > 16 {
            break 'blk (
                GENERATE_ERROR_NO(
                    ERR_LEVEL_MB_DATA,
                    ERR_INFO_CAVLC_INVALID_TOTAL_COEFF_OR_TRAILING_ONES,
                ),
                false,
            );
        }
        let mut levels = [0i32; 16];
        let r = 'inner: {
            cavlc_decode_levels_reg!(br, cache, remain, rest, levels, tc, t1, max_lp, 'inner);
            let zeros_left = if tc < 16 {
                cavlc_read_tz_luma!(br, cache, remain, rest, tc)
            } else {
                0
            };
            if zeros_left + tc > 16 {
                break 'inner GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_CAVLC_INVALID_ZERO_LEFT);
            }
            cavlc_scatter_down_reg!(br, cache, remain, rest, levels, tc, zeros_left, 0, 'inner, |pos: usize, lev: i32| {
                let slot = ((g_kuiLumaDcZigzagScan[pos & 15] >> 4) & 15) as usize;
                dc[slot] = lev;
            });
            cavlc_check_eof!(br, remain, rest, 'inner);
            ERR_NONE
        };
        (r, r == ERR_NONE)
    };

    br.cache = cache;
    br.remain = remain;
    br.rest = rest;
    if has_dc {
        WelsLumaDcDequantIdct(&dc, scaled_tcoeff_mb, luma_qp, pCtx);
    }
    ret
}

#[cfg_attr(all(target_arch = "x86_64", not(feature = "scalar")), cold)]
#[inline(never)]
fn cavlc_block_chroma_dc_fallback(
    br: &mut CavlcBitReader<'_>,
    max_lp: i32,
    mul0: i64,
    shift: u32,
    blk64: &mut [i16; 64],
) -> i32 {
    cavlc_block_chroma_dc_body(br, max_lp, mul0, shift, blk64)
}

#[inline(always)]
fn cavlc_block_chroma_dc(
    br: &mut CavlcBitReader<'_>,
    max_lp: i32,
    mul0: i64,
    shift: u32,
    blk64: &mut [i16; 64],
) -> i32 {
    #[cfg(all(target_arch = "x86_64", not(feature = "scalar")))]
    if let Some(tok) = crate::simd::tokens::Bmi2LzcntToken::try_fast_enabled() {
        return crate::simd::bmi2_dispatch::cavlc_chroma_dc(br, max_lp, mul0, shift, blk64, tok);
    }
    cavlc_block_chroma_dc_fallback(br, max_lp, mul0, shift, blk64)
}

#[inline(always)]
pub(crate) fn cavlc_block_chroma_dc_body(
    br: &mut CavlcBitReader<'_>,
    max_lp: i32,
    mul0: i64,
    shift: u32,
    blk64: &mut [i16; 64],
) -> i32 {
    let mut cache = br.cache;
    let mut remain = br.remain;
    let mut rest = br.rest;
    let mut dc = [0i32; 4];

    let ret = 'blk: {
        cavlc_ensure32!(br, cache, remain, rest);
        let e = FLAT_VLC.chroma_dc_ct[(cache >> 56) as usize];
        let bits = (e & 0x0f) as u32;
        cache = cache.wrapping_shl(bits);
        remain -= bits as i32;
        let t1 = ((e >> 4) & 3) as usize;
        let tc = (e >> 8) as usize;
        if tc == 0 {
            cavlc_check_eof!(br, remain, rest, 'blk);
            br.cache = cache;
            br.remain = remain;
            br.rest = rest;
            return ERR_NONE;
        }
        if t1 > 3 || tc > 4 {
            break 'blk GENERATE_ERROR_NO(
                ERR_LEVEL_MB_DATA,
                ERR_INFO_CAVLC_INVALID_TOTAL_COEFF_OR_TRAILING_ONES,
            );
        }
        let mut levels = [0i32; 4];
        cavlc_decode_levels_reg!(br, cache, remain, rest, levels, tc, t1, max_lp, 'blk);
        let zeros_left = if tc < 4 {
            // `tz_chroma` is <= 3 bits; all chroma DC `run_before` codes sum to <= 2 bits.
            cavlc_ensure_n!(br, cache, remain, rest, 5);
            let ze = FLAT_VLC.tz_chroma[tc & 3][(cache >> 61) as usize];
            cache = cache.wrapping_shl((ze >> 4) as u32);
            remain -= (ze >> 4) as i32;
            (ze & 0x0f) as usize
        } else {
            0
        };
        if zeros_left + tc > 4 {
            break 'blk GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_CAVLC_INVALID_ZERO_LEFT);
        }
        // Chroma DC has `tc <= 4` and `zeros_left <= 3`, so `run_before` never escapes (`run <= 3`).
        let mut zl = zeros_left;
        let mut pos = tc - 1 + zl;
        for i in 0..(tc - 1) {
            dc[pos & 3] = levels[i];
            let re = FLAT_VLC.run_before[zl & 3][(cache >> 61) as usize];
            cache = cache.wrapping_shl((re >> 4) as u32);
            remain -= (re >> 4) as i32;
            let run = (re & 0x03) as usize;
            zl -= run;
            pos -= run + 1;
        }
        dc[pos & 3] = levels[tc - 1];
        cavlc_check_eof!(br, remain, rest, 'blk);
        ERR_NONE
    };

    br.cache = cache;
    br.remain = remain;
    br.rest = rest;
    if ret != ERR_NONE {
        return ret;
    }
    let h = WelsChromaDcIdct(&dc);
    for k in 0..4 {
        let idx = g_kuiChromaDcScan[k] as usize;
        blk64[idx] = (h[idx >> 4].wrapping_mul(mul0) >> shift) as i16;
    }
    ERR_NONE
}

#[cfg(test)]
fn cavlc_decode_levels(
    br: &mut CavlcBitReader<'_>,
    levels: &mut [i32; 16],
    tc: usize,
    t1: usize,
    max_level_prefix: i32,
) -> bool {
    let mut cache = br.cache;
    let mut remain = br.remain;
    let mut rest = br.rest;
    let r = 't: {
        cavlc_decode_levels_reg!(br, cache, remain, rest, levels, tc, t1, max_level_prefix, 't);
        ERR_NONE
    };
    br.cache = cache;
    br.remain = remain;
    br.rest = rest;
    r == ERR_NONE
}

#[inline(always)]
fn copy_nzc_4(dst: &mut [i8; 24], at: usize, src: &[u8; 48], from: usize) {
    let s = &src[from..from + 4];
    dst[at..at + 4].copy_from_slice(&[s[0] as i8, s[1] as i8, s[2] as i8, s[3] as i8]);
}

#[inline(always)]
fn copy_nzc_2(dst: &mut [i8; 24], at: usize, src: &[u8; 48], from: usize) {
    let s = &src[from..from + 2];
    dst[at..at + 2].copy_from_slice(&[s[0] as i8, s[1] as i8]);
}

const LUMA_QUAD_NZC_BASE: [usize; 4] = [9, 11, 25, 27];
const CHROMA_QUAD_NZC_BASE: [usize; 2] = [14, 38];

/// Shared CAVLC residual decode for all luma and chroma blocks of one macroblock.
///
/// Uses a 64-bit MB-scoped bit cache unpacked into registers inside quad-block
/// helpers (4x4 default/custom and 8x8), compile-time flattened VLC tables,
/// hoisted SPS/dequant metadata, branchless trailing-ones and level decoding,
/// and fused downward `run_before` scatter.
pub fn decode_mb_cavlc_residual(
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
    let iMbXy = dq.iMbXyIndex as usize;
    let mb_type = pDec.pMbType.as_slice()[iMbXy];
    let has_chroma = uiCbpC == 1 || uiCbpC == 2;
    let start_bit = pBs.cavlc_bit_pos();
    let limit_bit = pBs.bits() as isize - 1;
    let will_read = mb_type == MB_TYPE_INTRA16x16 || (uiCbpL & 0x0f) != 0 || has_chroma;
    if will_read && (start_bit < 0 || start_bit > limit_bit) {
        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_BS_INCOMPLETE);
    }

    let is_intra = IS_INTRA(mb_type);
    let luma_qp = (dq.grid.luma_qp.as_slice()[iMbXy] as u8).min(51);
    let chroma_qp = dq.grid.chroma_qp.as_slice()[iMbXy];
    let is_8x8 = mb_type != MB_TYPE_INTRA16x16 && dq.grid.transform_size8x8_flag.as_slice()[iMbXy];
    let tcoeff_idx = dq.tcoeff_index(iMbXy);
    let pNzc = &mut dq.grid.nzc.as_mut_slice()[iMbXy];
    let scaled_tcoeff_mb = &mut dq.grid.scaled_tcoeff.as_mut_slice()[tcoeff_idx];

    let use_custom = pCtx.bUseScalingList && pCtx.bDequantCoeff4x4Init;
    let max_level_prefix = pCtx.active_sps().map_or(MAX_LEVEL_PREFIX, |sps| {
        max_level_prefix_for_profile(sps.uiProfileIdc)
    });
    let mut br = CavlcBitReader::new(buf, start_bit.max(0) as usize, limit_bit);

    let ret = 'decode: {
        if mb_type == MB_TYPE_INTRA16x16 {
            scaled_tcoeff_mb[..256].fill(0);
            let r = cavlc_block_i16_dc(
                &mut br,
                pVlcTable,
                pNonZeroCount,
                max_level_prefix,
                luma_qp,
                scaled_tcoeff_mb,
                pCtx,
            );
            if r != ERR_NONE {
                break 'decode r;
            }
            if uiCbpL != 0 {
                let zz_off = iScanIdxStart.max(1);
                let max_num = if iScanIdxEnd >= zz_off {
                    iScanIdxEnd - zz_off + 1
                } else {
                    0
                };
                for q in 0..4usize {
                    let blk64: &mut [i16; 64] = (&mut scaled_tcoeff_mb[(q << 6)..((q + 1) << 6)])
                        .try_into()
                        .unwrap();
                    let meta =
                        pack_quad_4x4(LUMA_QUAD_NZC_BASE[q], zz_off, max_num, max_level_prefix);
                    let r = if !use_custom {
                        decode_cavlc_4x4_quad_default(
                            &mut br,
                            pVlcTable,
                            pNonZeroCount,
                            &ZZ_DQ_4X4.0[luma_qp as usize],
                            blk64,
                            meta,
                        )
                    } else {
                        decode_cavlc_4x4_quad_custom(
                            &mut br,
                            pVlcTable,
                            pNonZeroCount,
                            &pCtx.pDequant_coeff_buffer4x4[0][luma_qp as usize],
                            blk64,
                            meta,
                        )
                    };
                    if r != ERR_NONE {
                        break 'decode r;
                    }
                }
                copy_nzc_4(pNzc, 0, pNonZeroCount, 1 + 8);
                copy_nzc_4(pNzc, 4, pNonZeroCount, 1 + 8 * 2);
                copy_nzc_4(pNzc, 8, pNonZeroCount, 1 + 8 * 3);
                copy_nzc_4(pNzc, 12, pNonZeroCount, 1 + 8 * 4);
            }
        } else {
            let max_num = if iScanIdxEnd >= iScanIdxStart {
                iScanIdxEnd - iScanIdxStart + 1
            } else {
                0
            };
            if is_8x8 {
                if !use_custom && iScanIdxStart == 0 {
                    let qp_div6 = (luma_qp / 6) as usize;
                    let zz_dq = &ZZ_DQ_8X8.0[(luma_qp as usize) - qp_div6 * 6];
                    for q in 0..4usize {
                        let nzc_base = LUMA_QUAD_NZC_BASE[q];
                        if (uiCbpL & (1 << q)) != 0 {
                            let blk64: &mut [i16; 64] =
                                (&mut scaled_tcoeff_mb[(q << 6)..((q + 1) << 6)])
                                    .try_into()
                                    .unwrap();
                            *blk64 = [0; 64];
                            let meta = pack_quad_4x4(nzc_base, qp_div6, max_num, max_level_prefix);
                            let r = decode_cavlc_8x8_quad_default(
                                &mut br,
                                pVlcTable,
                                pNonZeroCount,
                                zz_dq,
                                blk64,
                                meta,
                            );
                            if r != ERR_NONE {
                                break 'decode r;
                            }
                        } else {
                            pNonZeroCount[nzc_base] = 0;
                            pNonZeroCount[nzc_base + 1] = 0;
                            pNonZeroCount[nzc_base + 8] = 0;
                            pNonZeroCount[nzc_base + 9] = 0;
                        }
                    }
                } else {
                    let r = decode_cavlc_8x8_quads_slow(
                        pCtx,
                        &mut br,
                        pVlcTable,
                        pNonZeroCount,
                        scaled_tcoeff_mb,
                        use_custom,
                        is_intra,
                        luma_qp,
                        uiCbpL,
                        iScanIdxStart,
                        max_num,
                        max_level_prefix,
                    );
                    if r != ERR_NONE {
                        break 'decode r;
                    }
                }
            } else {
                let prop_idx = if is_intra { 0 } else { 3 };
                for q in 0..4usize {
                    let nzc_base = LUMA_QUAD_NZC_BASE[q];
                    if (uiCbpL & (1 << q)) != 0 {
                        let blk64: &mut [i16; 64] =
                            (&mut scaled_tcoeff_mb[(q << 6)..((q + 1) << 6)])
                                .try_into()
                                .unwrap();
                        *blk64 = [0; 64];
                        let meta = pack_quad_4x4(nzc_base, iScanIdxStart, max_num, max_level_prefix);
                        let r = if !use_custom {
                            decode_cavlc_4x4_quad_default(
                                &mut br,
                                pVlcTable,
                                pNonZeroCount,
                                &ZZ_DQ_4X4.0[luma_qp as usize],
                                blk64,
                                meta,
                            )
                        } else {
                            decode_cavlc_4x4_quad_custom(
                                &mut br,
                                pVlcTable,
                                pNonZeroCount,
                                &pCtx.pDequant_coeff_buffer4x4[prop_idx][luma_qp as usize],
                                blk64,
                                meta,
                            )
                        };
                        if r != ERR_NONE {
                            break 'decode r;
                        }
                    } else {
                        pNonZeroCount[nzc_base] = 0;
                        pNonZeroCount[nzc_base + 1] = 0;
                        pNonZeroCount[nzc_base + 8] = 0;
                        pNonZeroCount[nzc_base + 9] = 0;
                    }
                }
            }
            copy_nzc_4(pNzc, 0, pNonZeroCount, 1 + 8);
            copy_nzc_4(pNzc, 4, pNonZeroCount, 1 + 8 * 2);
            copy_nzc_4(pNzc, 8, pNonZeroCount, 1 + 8 * 3);
            copy_nzc_4(pNzc, 12, pNonZeroCount, 1 + 8 * 4);
        }

        if has_chroma {
            let prop_base = if is_intra { 1 } else { 4 };
            let c_qp = [(chroma_qp[0] as u8).min(51), (chroma_qp[1] as u8).min(51)];
            let (cb_slice, cr_slice) = scaled_tcoeff_mb[256..384].split_at_mut(64);
            let cb64: &mut [i16; 64] = cb_slice.try_into().unwrap();
            let cr64: &mut [i16; 64] = cr_slice.try_into().unwrap();
            *cb64 = [0; 64];
            *cr64 = [0; 64];
            let planes: [&mut [i16; 64]; 2] = [cb64, cr64];
            for i in 0..2usize {
                let qp = c_qp[i] as usize;
                let (mul0, shift) = if !use_custom {
                    (g_kuiDequantCoeff[qp][0] as i64, 1u32)
                } else {
                    (pCtx.pDequant_coeff_buffer4x4[prop_base + i][qp][0] as i64, 5u32)
                };
                let r = cavlc_block_chroma_dc(&mut br, max_level_prefix, mul0, shift, planes[i]);
                if r != ERR_NONE {
                    break 'decode r;
                }
            }
            if uiCbpC == 2 {
                let zz_off = iScanIdxStart.max(1);
                let max_num = if iScanIdxEnd >= zz_off {
                    iScanIdxEnd - zz_off + 1
                } else {
                    0
                };
                for i in 0..2usize {
                    let qp = c_qp[i] as usize;
                    let meta =
                        pack_quad_4x4(CHROMA_QUAD_NZC_BASE[i], zz_off, max_num, max_level_prefix);
                    let r = if !use_custom {
                        decode_cavlc_4x4_quad_default(
                            &mut br,
                            pVlcTable,
                            pNonZeroCount,
                            &ZZ_DQ_4X4.0[qp],
                            planes[i],
                            meta,
                        )
                    } else {
                        decode_cavlc_4x4_quad_custom(
                            &mut br,
                            pVlcTable,
                            pNonZeroCount,
                            &pCtx.pDequant_coeff_buffer4x4[prop_base + i][qp],
                            planes[i],
                            meta,
                        )
                    };
                    if r != ERR_NONE {
                        break 'decode r;
                    }
                }
                copy_nzc_2(pNzc, 16, pNonZeroCount, 6 + 8);
                copy_nzc_2(pNzc, 20, pNonZeroCount, 6 + 8 * 2);
                copy_nzc_2(pNzc, 18, pNonZeroCount, 6 + 8 * 4);
                copy_nzc_2(pNzc, 22, pNonZeroCount, 6 + 8 * 5);
            }
        }
        ERR_NONE
    };

    if will_read {
        pBs.advance_cavlc_bits(br.bit_pos() - start_bit);
    }
    ret
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::decoder_context::SWelsDecoderContext;

    #[test]
    fn test_non_zero_count_average() {
        assert_eq!(wels_non_zero_count_average(3, 2), 3);
        assert_eq!(wels_non_zero_count_average(-1, 4), 4);
        assert_eq!(wels_non_zero_count_average(2, -1), 2);
        assert_eq!(wels_non_zero_count_average(-1, -1), 0);
    }

    #[test]
    fn test_pred_intra_4x4_mode() {
        let mut modes = [0i8; 48];
        // Set top and left modes
        modes[9 - 8] = 3; // Top
        modes[9 - 1] = 1; // Left
        {
            let res = PredIntra4x4Mode(&mut modes, 0);
            assert_eq!(res, 1);
        }
    }

    #[test]
    fn test_check_intra16x16_pred_mode() {
        let mut mode: i8 = I16_PRED_DC;
        {
            let err = CheckIntra16x16PredMode(0x04, &mut mode);
            assert_eq!(err, ERR_NONE);
            assert_eq!(mode, I16_PRED_DC_L);
        }
    }

    #[test]
    fn test_chroma_dc_idct() {
        // iA=10, iB=2, iC=4, iD=1 -> iE=8, iA=12, iB=3, iC=5
        // h = [12+5, 8+3, 12-5, 8-3] = [17, 11, 7, 5]
        assert_eq!(WelsChromaDcIdct(&[10, 2, 4, 1]), [17, 11, 7, 5]);
        assert_eq!(
            WelsChromaDcIdct(&[10_000, 10_000, 10_000, 10_000]),
            [40_000, 0, 0, 0]
        );
    }

    #[test]
    fn test_cavlc_zero_coeff_block_decoding() {
        let buf = [0u8; 16];
        // `init` primes the accumulator, and `start_cavlc` projects it to bit
        // position 0 — `(4 << 3) - (16 - (-16))`.
        let mut bs = BsCursor::init(&buf, 128).unwrap();
        bs.start_cavlc();
        assert_eq!(bs.cavlc_bit_pos(), 0);
        let mut non_zero_cache = [0u8; 48];
        let mut coeffs = [0i16; 16];
        let zigzag = [0u8; 16];
        let mut vlc_table = SVlcTable {
            kpCoeffTokenVlcTable: [[&[]; 8]; 4],
            kpChromaCoeffTokenVlcTable: &[],
            kpZeroTable: [&[]; 7],
            kpTotalZerosTable: [[&[]; 15]; 2],
        };
        InitVlcTable(&mut vlc_table);

        {
            let mut ctx = SWelsDecoderContext::new_boxed();
            let mut view = crate::decoder::decoder_context::test_slice_ctx(&mut ctx, &vlc_table);
            let res = WelsResidualBlockCavlc(
                view.pVlcTable,
                &mut non_zero_cache,
                &buf,
                &mut bs,
                0,
                16,
                &zigzag,
                0,
                &mut coeffs,
                26,
                &mut view,
            );
            assert_eq!(res, ERR_NONE);
            assert_eq!(non_zero_cache[g_kuiCache48CountScan4Idx[0] as usize], 0);
        }
    }

    #[test]
    fn test_cavlc_truncated_buffer_does_not_panic() {
        let buf = [0u8; 2];
        let mut bs = BsCursor::init(&buf, 8).unwrap();
        bs.start_cavlc();
        let mut non_zero_cache = [0u8; 48];
        let mut coeffs = [0i16; 64];
        let zigzag = [0u8; 64];
        let mut vlc_table = SVlcTable {
            kpCoeffTokenVlcTable: [[&[]; 8]; 4],
            kpChromaCoeffTokenVlcTable: &[],
            kpZeroTable: [&[]; 7],
            kpTotalZerosTable: [[&[]; 15]; 2],
        };
        InitVlcTable(&mut vlc_table);

        let mut ctx = SWelsDecoderContext::new_boxed();
        let mut view = crate::decoder::decoder_context::test_slice_ctx(&mut ctx, &vlc_table);
        let res = WelsResidualBlockCavlc(
            view.pVlcTable,
            &mut non_zero_cache,
            &buf,
            &mut bs,
            0,
            16,
            &zigzag,
            0,
            &mut coeffs,
            26,
            &mut view,
        );
        assert_ne!(res, ERR_NONE);
        bs.end_cavlc(&buf);
    }

    /// For every coeff-token bucket, the number of bits the parser reads
    /// to form the index is exactly `log2` of the table it then indexes, so the
    /// largest representable index is the last element. The same for the
    /// total-zeros rows and the zero-left rows, whose widths come from
    /// `g_kuiTotalZerosBitNumMap` / `g_kuiTotalZerosBitNumChromaMap` /
    /// `g_kuiZeroLeftBitNumMap`.
    #[test]
    fn vlc_sub_tables_are_exactly_as_wide_as_their_index() {
        let mut t = SVlcTable {
            kpCoeffTokenVlcTable: [[&[]; 8]; 4],
            kpChromaCoeffTokenVlcTable: &[],
            kpZeroTable: [&[]; 7],
            kpTotalZerosTable: [[&[]; 15]; 2],
        };
        InitVlcTable(&mut t);

        // Coeff-token, the more-bits path: `[iNcMapIdx + 1][bucket]` is indexed by
        // `g_kuiVlcTableMoreBitsCount{idx}[bucket]` bits.
        let counts: [&[u8]; 3] = [
            &g_kuiVlcTableMoreBitsCount0,
            &g_kuiVlcTableMoreBitsCount1,
            &g_kuiVlcTableMoreBitsCount2,
        ];
        for idx in 0..3usize {
            let threshold = g_kuiVlcTableNeedMoreBitsThread[idx] as usize;
            assert_eq!(
                threshold,
                counts[idx].len(),
                "bucket count for nc map {idx}"
            );
            for bucket in 0..threshold {
                let bits = counts[idx][bucket] as usize;
                assert_eq!(
                    1usize << bits,
                    t.kpCoeffTokenVlcTable[idx + 1][bucket].len(),
                    "coeff-token sub-table [{}][{bucket}] is not 2^{bits}",
                    idx + 1
                );
            }
        }
        // Coeff-token, the direct path: eight bits for nc maps 0-2, six for 3.
        for idx in 0..3usize {
            assert_eq!(
                1usize << 8,
                t.kpCoeffTokenVlcTable[0][idx].len(),
                "direct table {idx}"
            );
        }
        assert_eq!(
            1usize << 6,
            t.kpCoeffTokenVlcTable[0][3].len(),
            "direct table 3"
        );
        assert_eq!(
            1usize << 8,
            t.kpChromaCoeffTokenVlcTable.len(),
            "chroma coeff-token"
        );

        // Total zeros: row `i` is read with `g_kuiTotalZerosBitNumMap[i]` bits.
        for i in 0..15usize {
            assert_eq!(
                1usize << g_kuiTotalZerosBitNumMap[i],
                t.kpTotalZerosTable[0][i].len(),
                "total-zeros row {i}"
            );
        }
        for i in 0..3usize {
            assert_eq!(
                1usize << g_kuiTotalZerosBitNumChromaMap[i],
                t.kpTotalZerosTable[1][i].len(),
                "total-zeros chroma row {i}"
            );
        }

        // Zero-left: row `z - 1` is read with `g_kuiZeroLeftBitNumMap[z]` bits, for
        // `z` in 1..=6; row 6 serves every `z >= 7` and is read with the width of
        // the largest of them, which the map holds constant from 3 upward.
        for z in 1..=6usize {
            assert_eq!(
                1usize << g_kuiZeroLeftBitNumMap[z],
                t.kpZeroTable[z - 1].len(),
                "zero-left row {}",
                z - 1
            );
        }
        for z in 7..16usize {
            assert_eq!(
                g_kuiZeroLeftBitNumMap[z], g_kuiZeroLeftBitNumMap[7],
                "zero-left width is not constant above 6"
            );
        }
        assert_eq!(
            1usize << g_kuiZeroLeftBitNumMap[7],
            t.kpZeroTable[6].len(),
            "zero-left row 6"
        );
    }

    struct BitPacker {
        bytes: Vec<u8>,
        bit_pos: usize,
    }

    impl BitPacker {
        fn new() -> Self {
            Self {
                bytes: vec![0u8; 64],
                bit_pos: 0,
            }
        }

        fn push_bits(&mut self, val: u32, count: usize) {
            for b in (0..count).rev() {
                let bit = ((val >> b) & 1) as u8;
                self.bytes[self.bit_pos >> 3] |= bit << (7 - (self.bit_pos & 7));
                self.bit_pos += 1;
            }
        }

        fn push_prefix_and_suffix(&mut self, prefix: usize, suffix: u32, suffix_bits: usize) {
            for _ in 0..prefix {
                self.push_bits(0, 1);
            }
            self.push_bits(1, 1);
            self.push_bits(suffix, suffix_bits);
        }

        fn cache_at(&self, start_bit: usize) -> SReadBitsCache<'_> {
            let pBuf = &self.bytes[start_bit >> 3..];
            let word = u32::from_be_bytes([pBuf[0], pBuf[1], pBuf[2], pBuf[3]]);
            SReadBitsCache {
                uiCache32Bit: word << (start_bit & 7),
                uiRemainBits: 32 - (start_bit & 7) as u8,
                pBuf,
            }
        }
    }

    #[test]
    fn test_cavlc_get_level_val_prefixes_suffix0_and_suffix6() {
        // suffixLength == 0 (single coefficient, trailingOnes == 0 => +2 offset).
        let suffix0_cases = [
            (14usize, 0b1010u32, 4usize, 14i32, 19i32),
            (15, 0x123, 12, -162, 28),
            (16, 0x0abc, 13, 3439, 30),
            (19, 0x8001, 16, -47121, 36),
        ];
        for (prefix, suffix, suffix_bits, expected_lev, expected_bits) in suffix0_cases {
            let mut packer = BitPacker::new();
            packer.push_prefix_and_suffix(prefix, suffix, suffix_bits);
            let mut cache = packer.cache_at(0);
            let mut levels = [0i32; 16];
            let used = CavlcGetLevelVal(&mut levels, &mut cache, 1, 0, MAX_LEVEL_PREFIX_HIGH);
            assert_eq!(
                used, expected_bits,
                "used bits at prefix={prefix}, suffixLength=0"
            );
            assert_eq!(
                levels[0], expected_lev,
                "level at prefix={prefix}, suffixLength=0"
            );
        }

        // suffixLength == 6: 5 warm-up coefficients bump suffixLength 0->2->3->4->5->6,
        // then the 6th coefficient is decoded at suffixLength == 6.
        let suffix6_cases = [
            (14usize, 0b101010u32, 6usize, 470i32),
            (15, 0x123, 12, -626),
            (16, 0x1555, 13, -5259),
            (19, 0x0042, 16, 31234),
        ];
        for (prefix, suffix, suffix_bits, expected_lev) in suffix6_cases {
            let mut packer = BitPacker::new();
            // i = 0 (suffixLength 0 -> 2): prefix=6 => levelCode=6+2=8 => lev=5 (> 3)
            packer.push_prefix_and_suffix(6, 0, 0);
            // i = 1..=4 (suffixLength s -> s+1 for s in 2..=5): prefix=6, suffix=0 => lev=(6<<(s-1))+1 > 3<<(s-1)
            for s in 2..=5 {
                packer.push_prefix_and_suffix(6, 0, s);
            }
            // i = 5 (suffixLength == 6)
            packer.push_prefix_and_suffix(prefix, suffix, suffix_bits);

            let mut cache = packer.cache_at(0);
            let mut levels = [0i32; 16];
            let used = CavlcGetLevelVal(&mut levels, &mut cache, 6, 0, MAX_LEVEL_PREFIX_HIGH);
            assert_eq!(
                used, packer.bit_pos as i32,
                "used bits at prefix={prefix}, suffixLength=6"
            );
            assert_eq!(
                levels[5], expected_lev,
                "level at prefix={prefix}, suffixLength=6"
            );
        }
    }

    #[test]
    fn test_cavlc_get_level_val_refill_straddle_and_profile_caps() {
        // Start at bit offset 7 (uiRemainBits == 25), consume an 8-bit first coeff
        // (prefix=6, suffix=0 at suffixLength=0 => 7 bits? Use prefix=7 => 8 bits) so
        // uiRemainBits == 17, then read prefix=19 (20 bits), straddling SHIFT_BUFFER.
        let mut packer = BitPacker::new();
        packer.push_bits(0b101_0101, 7);
        packer.push_prefix_and_suffix(7, 0, 0); // 8 bits -> uiRemainBits drops from 25 to 17; lev=+5 => suffixLength=2
        packer.push_prefix_and_suffix(19, 0xbeef, 16); // 20-bit prefix straddles refill + 16-bit suffix

        let mut cache = packer.cache_at(7);
        let mut levels = [0i32; 16];
        let used = CavlcGetLevelVal(&mut levels, &mut cache, 2, 0, MAX_LEVEL_PREFIX_HIGH);
        assert_eq!(used, 8 + 20 + 16);
        // At suffixLength == 2, prefix=19, suffix=0xbeef (48879):
        // levelCode = (15 << 2) + 48879 + (65536 - 4096) = 60 + 48879 + 61440 = 110379 (odd)
        // lev = -((110379 + 2) >> 1) = -55190.
        assert_eq!(levels[0], -5);
        assert_eq!(levels[1], -55190);

        // Prefix 16 is rejected when the profile cap is 15 (non-High profiles).
        let mut p16 = BitPacker::new();
        p16.push_prefix_and_suffix(16, 0, 13);
        let mut cache_non_high = p16.cache_at(0);
        assert_eq!(
            CavlcGetLevelVal(
                &mut levels,
                &mut cache_non_high,
                1,
                0,
                max_level_prefix_for_profile(66)
            ),
            -1
        );
        assert_eq!(max_level_prefix_for_profile(77), 15);
        assert_eq!(max_level_prefix_for_profile(100), 19);

        // Prefix 20 (> 19) is rejected even in High profile.
        let mut p20 = BitPacker::new();
        p20.push_prefix_and_suffix(20, 0, 16);
        let mut cache_over = p20.cache_at(0);
        assert_eq!(
            CavlcGetLevelVal(&mut levels, &mut cache_over, 1, 0, MAX_LEVEL_PREFIX_HIGH),
            -1
        );
    }

    #[test]
    fn test_cavlc_dc_blocks_no_premature_i16_truncation() {
        use crate::decoder::decode_slice::{g_kuiChromaDcScan, g_kuiLumaDcZigzagScan};
        use crate::decoder::decoder_context::SpsRef;

        let mut vlc_table = SVlcTable {
            kpCoeffTokenVlcTable: [[&[]; 8]; 4],
            kpChromaCoeffTokenVlcTable: &[],
            kpZeroTable: [&[]; 7],
            kpTotalZerosTable: [[&[]; 15]; 2],
        };
        InitVlcTable(&mut vlc_table);

        let make_ctx = || {
            let mut ctx = SWelsDecoderContext::new_boxed();
            ctx.sSpsPpsCtx.sSpsBuffer[0].uiProfileIdc = 100; // High profile
            ctx.active_sps = Some(SpsRef {
                id: 0,
                subset: false,
            });
            ctx.bUseScalingList = true;
            ctx.bDequantCoeff4x4Init = true;
            // QP = 0 with custom scaling-list entry 1 -> `mul0 = 1 * 10 = 10`.
            ctx.pDequant_coeff_buffer4x4[0][0][0] = 10; // I16_LUMA_DC
            ctx.pDequant_coeff_buffer4x4[1][0][0] = 10; // CHROMA_DC_U
            ctx
        };

        // 1. I16_LUMA_DC: single level -47,121 (prefix=19, suffix=0x8001) at QP=0, mul0=10.
        // Exact H.264 8.5.12.1 scaled DC is (-47121 * 10 + 32) >> 6 == -7363 (not +2877).
        {
            let mut packer = BitPacker::new();
            packer.push_bits(0b000101, 6); // nC=0 coeff_token: TotalCoeff=1, TrailingOnes=0
            packer.push_prefix_and_suffix(19, 0x8001, 16); // iLevel[0] = -47121
            packer.push_bits(0b1, 1); // total_zeros = 0 (TotalCoeff=1)
            let mut bs = BsCursor::init(&packer.bytes, (packer.bytes.len() * 8) as i32).unwrap();
            bs.start_cavlc();

            let mut ctx = make_ctx();
            let mut view = crate::decoder::decoder_context::test_slice_ctx(&mut ctx, &vlc_table);
            let mut nzc = [0u8; 48];
            let mut coeffs = [0i16; 256];
            let ret = WelsResidualBlockCavlc(
                view.pVlcTable,
                &mut nzc,
                &packer.bytes,
                &mut bs,
                0,
                16,
                &g_kuiLumaDcZigzagScan,
                I16_LUMA_DC,
                &mut coeffs,
                0,
                &mut view,
            );
            assert_eq!(ret, ERR_NONE);
            for blk in 0..16 {
                assert_eq!(coeffs[blk << 4], -7363, "luma DC block {blk}");
            }
        }

        // 2. CHROMA_DC: single level -47,121 (prefix=19, suffix=0x8001) at QP=0, mul0=10.
        // Exact H.264 8.5.11 scaled DC is (-47121 * 10) >> 5 == -14726 (not +5754).
        {
            let mut packer = BitPacker::new();
            packer.push_bits(0b000111, 6); // Chroma DC coeff_token: TotalCoeff=1, TrailingOnes=0
            packer.push_prefix_and_suffix(19, 0x8001, 16); // iLevel[0] = -47121
            packer.push_bits(0b1, 1); // Chroma DC total_zeros = 0 (TotalCoeff=1)
            let mut bs = BsCursor::init(&packer.bytes, (packer.bytes.len() * 8) as i32).unwrap();
            bs.start_cavlc();

            let mut ctx = make_ctx();
            let mut view = crate::decoder::decoder_context::test_slice_ctx(&mut ctx, &vlc_table);
            let mut nzc = [0u8; 48];
            let mut coeffs = [0i16; 64];
            let ret = WelsResidualBlockCavlc(
                view.pVlcTable,
                &mut nzc,
                &packer.bytes,
                &mut bs,
                16,
                4,
                &g_kuiChromaDcScan,
                CHROMA_DC_U,
                &mut coeffs,
                0,
                &mut view,
            );
            assert_eq!(ret, ERR_NONE);
            for &idx in &g_kuiChromaDcScan {
                assert_eq!(coeffs[idx as usize], -14726, "chroma DC slot {idx}");
            }
        }

        // 3. CHROMA_DC: four levels of +10,000 (prefix=17) whose 2x2 Hadamard sum
        // 40,000 overflows `i16` before `>> 5`, yet scales cleanly to (40000 * 10) >> 5 == 12500.
        {
            let mut packer = BitPacker::new();
            packer.push_bits(0b000010, 6); // Chroma DC coeff_token: TotalCoeff=4, TrailingOnes=0
            // suffixLength progresses 0 -> 2 -> 3 -> 4; each encodes levelCode 19998 -> +10000.
            packer.push_prefix_and_suffix(17, 7678, 14);
            packer.push_prefix_and_suffix(17, 7650, 14);
            packer.push_prefix_and_suffix(17, 7590, 14);
            packer.push_prefix_and_suffix(17, 7470, 14);
            // TotalCoeff == 4 (iMaxNumCoeff), so total_zeros and run_before are omitted.
            let mut bs = BsCursor::init(&packer.bytes, (packer.bytes.len() * 8) as i32).unwrap();
            bs.start_cavlc();

            let mut ctx = make_ctx();
            let mut view = crate::decoder::decoder_context::test_slice_ctx(&mut ctx, &vlc_table);
            let mut nzc = [0u8; 48];
            let mut coeffs = [0i16; 64];
            let ret = WelsResidualBlockCavlc(
                view.pVlcTable,
                &mut nzc,
                &packer.bytes,
                &mut bs,
                16,
                4,
                &g_kuiChromaDcScan,
                CHROMA_DC_U,
                &mut coeffs,
                0,
                &mut view,
            );
            assert_eq!(ret, ERR_NONE);
            assert_eq!(coeffs[0], 12500);
            assert_eq!(coeffs[16], 0);
            assert_eq!(coeffs[32], 0);
            assert_eq!(coeffs[48], 0);
        }
    }

    #[test]
    fn flat_vlc_and_64bit_reader_match_svlc_table() {
        let mut t = SVlcTable {
            kpCoeffTokenVlcTable: [[&[]; 8]; 4],
            kpChromaCoeffTokenVlcTable: &[],
            kpZeroTable: [&[]; 7],
            kpTotalZerosTable: [[&[]; 15]; 2],
        };
        InitVlcTable(&mut t);

        // coeff_token primary rows 0..3 and chroma DC
        for row in 0..3 {
            let thresh = g_kuiVlcTableNeedMoreBitsThread[row] as usize;
            for v in 0..256 {
                let e = FLAT_VLC.coeff_token[row][v];
                if v < thresh {
                    assert_eq!(e, 0);
                } else {
                    let raw = t.kpCoeffTokenVlcTable[0][row][v];
                    let pair = g_kuiVlcTrailingOneTotalCoeffTable[raw[0] as usize];
                    assert_eq!((e & 0x0f) as u8, raw[1]);
                    assert_eq!(((e >> 4) & 3) as u8, pair[0]);
                    assert_eq!((e >> 8) as u8, pair[1]);
                }
            }
        }
        for v in 0..256 {
            let e = FLAT_VLC.coeff_token[3][v];
            let raw = t.kpCoeffTokenVlcTable[0][3][v >> 2];
            let pair = g_kuiVlcTrailingOneTotalCoeffTable[raw[0] as usize];
            assert_eq!(e & 0x0f, 6);
            assert_eq!(((e >> 4) & 3) as u8, pair[0]);
            assert_eq!((e >> 8) as u8, pair[1]);

            let ce = FLAT_VLC.chroma_dc_ct[v];
            let craw = t.kpChromaCoeffTokenVlcTable[v];
            let cpair = g_kuiVlcTrailingOneTotalCoeffTable[craw[0] as usize];
            assert_eq!((ce & 0x0f) as u8, craw[1]);
            assert_eq!(((ce >> 4) & 3) as u8, cpair[0]);
            assert_eq!((ce >> 8) as u8, cpair[1]);
        }

        // total_zeros 2..=15 and chroma 1..=3
        for tc in 2..=15 {
            let w = g_kuiTotalZerosBitNumMap[tc - 1] as usize;
            for v in 0..64 {
                let e = FLAT_VLC.tz_2_15[tc][v];
                let raw = t.kpTotalZerosTable[0][tc - 1][v >> (6 - w)];
                assert_eq!(e & 0x0f, raw[0]);
                assert_eq!(e >> 4, raw[1]);
            }
        }
        for tc in 1..=3 {
            let w = g_kuiTotalZerosBitNumChromaMap[tc - 1] as usize;
            for v in 0..8 {
                let e = FLAT_VLC.tz_chroma[tc][v];
                let raw = t.kpTotalZerosTable[1][tc - 1][v >> (3 - w)];
                assert_eq!(e & 0x0f, raw[0]);
                assert_eq!(e >> 4, raw[1]);
            }
        }

        // run_before 1..=15
        for z in 1..=15 {
            let row = (z - 1).min(6);
            let w = g_kuiZeroLeftBitNumMap[z] as usize;
            for v in 0..8 {
                let e = FLAT_VLC.run_before[z][v];
                let raw = t.kpZeroTable[row][v >> (3 - w)];
                assert_eq!(e & 0x0f, raw[0]);
                assert_eq!(e >> 4, raw[1]);
            }
        }

        // CavlcBitReader + cavlc_decode_levels across every bit phase 0..8 and escape prefix 19
        for off in 0..8usize {
            let mut packer = BitPacker::new();
            packer.push_bits(0b1010_1010, off);
            packer.push_prefix_and_suffix(7, 0, 0);
            packer.push_prefix_and_suffix(19, 0xbeef, 16);
            packer.push_prefix_and_suffix(14, 0b1010, 4);
            let mut br = CavlcBitReader::new(&packer.bytes, off, (packer.bytes.len() * 8) as isize);
            let mut fast_levels = [0i32; 16];
            assert!(cavlc_decode_levels(&mut br, &mut fast_levels, 3, 0, MAX_LEVEL_PREFIX_HIGH));
            let mut old_cache = packer.cache_at(off);
            let mut old_levels = [0i32; 16];
            let used = CavlcGetLevelVal(&mut old_levels, &mut old_cache, 3, 0, MAX_LEVEL_PREFIX_HIGH);
            assert_eq!(br.bit_pos() - off as isize, used as isize);
            assert_eq!(fast_levels[..3], old_levels[..3]);
        }

        // Quad nzc base offsets match g_kuiCache48CountScan4Idx[0..24].
        for q in 0..4 {
            for k in 0..4 {
                assert_eq!(
                    LUMA_QUAD_NZC_BASE[q] + QUAD_NZC_OFF[k],
                    g_kuiCache48CountScan4Idx[q * 4 + k] as usize
                );
            }
        }
        for c in 0..2 {
            for k in 0..4 {
                assert_eq!(
                    CHROMA_QUAD_NZC_BASE[c] + QUAD_NZC_OFF[k],
                    g_kuiCache48CountScan4Idx[16 + c * 4 + k] as usize
                );
            }
        }

        // Branchless level_code identity for all lz in 0..14 and suffix_len in 0..=6.
        for lz in 0..14u32 {
            for sl in 0..=6u32 {
                let total = lz + 1 + sl;
                for suffix in 0..(1u32 << sl) {
                    let cache = ((1u64 << sl) | (suffix as u64)) << (64 - total);
                    assert_eq!(cache.leading_zeros(), lz);
                    let top = (cache >> (64 - total)) as i32;
                    let fast = ((lz as i32) - 1).wrapping_shl(sl) + top;
                    let expected = ((lz as i32) << sl) + suffix as i32;
                    assert_eq!(fast, expected);
                }
            }
        }

        // Quad helper tc==1 && t1==1 (+1 and -1) fast path + tc==0 parity against legacy.
        let mut packer = BitPacker::new();
        packer.push_bits(0b01, 2); // nC=0: tc=1, t1=1
        packer.push_bits(0b0, 1); // sign = +1
        packer.push_bits(0b011, 3); // tc=1 total_zeros = 1 (zigzag[1] = 1)
        packer.push_bits(0b01, 2); // nC=1: tc=1, t1=1
        packer.push_bits(0b1, 1); // sign = -1
        packer.push_bits(0b1, 1); // tc=1 total_zeros = 0 (zigzag[0] = 0)
        packer.push_bits(0b1, 1); // tc=0
        packer.push_bits(0b1, 1); // tc=0
        let mut br = CavlcBitReader::new(&packer.bytes, 0, (packer.bytes.len() * 8) as isize);
        let mut nzc = [0u8; 48];
        let mut blk64 = [0i16; 64];
        let meta = pack_quad_4x4(9, 0, 16, MAX_LEVEL_PREFIX_HIGH);
        assert_eq!(
            decode_cavlc_4x4_quad_default(&mut br, &t, &mut nzc, &ZZ_DQ_4X4.0[26], &mut blk64, meta),
            ERR_NONE
        );
        assert_eq!(nzc[9], 1);
        assert_eq!(nzc[10], 1);
        assert_eq!(nzc[17], 0);
        assert_eq!(nzc[18], 0);
        assert_eq!(blk64[1], g_kuiDequantCoeff[26][1] as i16);
        assert_eq!(blk64[16], -(g_kuiDequantCoeff[26][0] as i16));
    }

    #[test]
    fn test_nc_idx_and_zz_dq_4x4() {
        for na in -1..=16i8 {
            for nb in -1..=16i8 {
                let nc = wels_non_zero_count_average(na, nb) as usize;
                assert_eq!(nc_idx_from_neighbors(na, nb), g_kuiNcMapTable[nc] as usize);
            }
        }
        assert_eq!(ZIGZAG4, g_kuiZigzagScan);
        for qp in 0..52 {
            for k in 0..16 {
                let p = ZZ_DQ_4X4.0[qp][k];
                let j = g_kuiZigzagScan[k] as usize;
                assert_eq!((p & 15) as usize, j);
                assert_eq!((p >> 16) as u16, g_kuiDequantCoeff[qp][j & 7]);
            }
        }
        for i in 0..512 {
            let e = FLAT_VLC.tz_tc1[i];
            let raw = crate::decoder::vlc_tables::g_kuiTotalZerosTable0[i];
            assert_eq!(e & 0x0f, raw[0]);
            assert_eq!(e >> 4, raw[1]);
        }
    }

    #[test]
    fn test_run_before_max_bits_matches_single_refill_bound() {
        // Verify every `tz_2_15` entry has `bits <= 6` and `tc + tz <= 16`.
        for tc in 2..=15usize {
            for idx in 0..64usize {
                let e = FLAT_VLC.tz_2_15[tc][idx];
                let tz = (e & 0x0f) as usize;
                let bits = (e >> 4) as usize;
                assert!(bits <= 6, "tc={tc} idx={idx} bits={bits}");
                assert!(tc + tz <= 16, "tc={tc} idx={idx} tz={tz}");
            }
        }
        // Exact DP for worst-case total bits of non-escape `run_before` codes.
        let mut dp = [[0usize; 16]; 16];
        for rem in 1..=15 {
            for zl in 1..=15 {
                let mut best = 0;
                for &e in &FLAT_VLC.run_before[zl] {
                    let run = (e & 0x0f) as usize;
                    let bits = (e >> 4) as usize;
                    if run == 7 {
                        best = best.max(bits);
                    } else {
                        assert!(run <= zl, "zl={zl} run={run}");
                        best = best.max(bits + dp[rem - 1][zl - run]);
                    }
                }
                dp[rem][zl] = best;
            }
        }
        let mut max_luma = 0;
        let mut max_post_esc = 0;
        for tc in 2..=15 {
            for zl in 1..=(16 - tc) {
                max_luma = max_luma.max(dp[tc - 1][zl]);
                if tc - 1 >= 1 && zl > 7 && tc + zl <= 16 {
                    max_post_esc = max_post_esc.max(dp[tc - 2][zl - 7]);
                }
            }
        }
        assert_eq!(max_luma, 24);
        assert!(max_post_esc <= 23, "max_post_esc={max_post_esc}");
        let mut max_chroma = 0;
        for tc in 2..=3 {
            for zl in 1..=(4 - tc) {
                max_chroma = max_chroma.max(dp[tc - 1][zl]);
            }
        }
        for tc in 1..=3usize {
            for idx in 0..8usize {
                let e = FLAT_VLC.tz_chroma[tc][idx];
                let tz = (e & 0x0f) as usize;
                let bits = (e >> 4) as usize;
                assert!(bits <= 3, "chroma tc={tc} idx={idx} bits={bits}");
                assert!(tc + tz <= 4, "chroma tc={tc} idx={idx} tz={tz}");
            }
        }
        assert!(max_chroma <= 2, "max_chroma={max_chroma}");
    }

    #[test]
    fn test_exp17_cavlc_tables_and_nc_idx() {
        assert_eq!(ZIGZAG8, g_kuiZigzagScan8x8);
        assert_eq!(FLAT_VLC.run_before[0], [0u8; 8]);
        for qp in 0..52usize {
            let rem = qp % 6;
            for sub in 0..4usize {
                for pos in 0..16usize {
                    let k = (pos << 2) + sub;
                    let j = g_kuiZigzagScan8x8[k] as usize;
                    let packed = ZZ_DQ_8X8.0[rem][sub][pos];
                    assert_eq!((packed & 63) as usize, j, "qp={qp} k={k}");
                    assert_eq!((packed >> 16) as u16, g_kuiDequantCoeff8x8[qp][j], "qp={qp} k={k}");
                }
            }
        }
        for na in i8::MIN..=i8::MAX {
            for nb in i8::MIN..=i8::MAX {
                let a = na as i32;
                let b = nb as i32;
                let nc = if (a | b) >= 0 { (a + b + 1) >> 1 } else { a.max(b).max(0) } as usize;
                let expected = g_kuiNcMapTable[nc.min(g_kuiNcMapTable.len() - 1)] as usize;
                assert_eq!(nc_idx_from_neighbors(na, nb), expected, "na={na} nb={nb}");
            }
        }
        // Exhaustive check of `3u32 << sl1` suffix_len transition against H.264 spec rule.
        for start_sl in 0..=6u32 {
            for lc in 0..=200i32 {
                let sign = -(lc & 1);
                let lev = (((lc + 2) >> 1) ^ sign) - sign;
                let sl1 = start_sl.max(1);
                let sl_new = sl1 + ((lc as u32) >= (3u32 << sl1) && sl1 < 6) as u32;
                let mut sl_ref = start_sl;
                sl_ref += (sl_ref == 0) as u32;
                let thresh = 3u32 << (sl_ref - 1);
                sl_ref += (lev.unsigned_abs() > thresh && sl_ref < 6) as u32;
                assert_eq!(sl_new, sl_ref, "start_sl={start_sl} lc={lc}");
            }
            let lc = 127_952i32;
            let lev = (lc + 2) >> 1;
            let sl1 = start_sl.max(1);
            let sl_new = sl1 + ((lc as u32) >= (3u32 << sl1) && sl1 < 6) as u32;
            let mut sl_ref = start_sl;
            sl_ref += (sl_ref == 0) as u32;
            let thresh = 3u32 << (sl_ref - 1);
            sl_ref += (lev.unsigned_abs() > thresh && sl_ref < 6) as u32;
            assert_eq!(sl_new, sl_ref, "start_sl={start_sl} lc={lc}");
        }
        // Verify `i32` 8x8 default dequant matches `i64` across full H.264 High profile range.
        for qp in 0..52usize {
            let qp_div6 = (qp / 6) as u32;
            let dq = 928i32;
            for lev in [-63_977i32, -4096, -1, 0, 1, 4096, 63_977] {
                let got = if qp_div6 >= 6 {
                    lev.wrapping_mul(dq).wrapping_shl(qp_div6 - 6) as i16
                } else {
                    (lev.wrapping_mul(dq).wrapping_add(1i32 << (5 - qp_div6)) >> (6 - qp_div6)) as i16
                };
                let want = if qp >= 36 {
                    ((lev as i64 * dq as i64) << (qp_div6 - 6)) as i16
                } else {
                    ((lev as i64 * dq as i64 + (1i64 << (5 - qp_div6))) >> (6 - qp_div6)) as i16
                };
                assert_eq!(got, want, "qp={qp} lev={lev}");
            }
        }
    }

    #[test]
    fn test_exp19_cavlc_cold_sync_and_chroma_dc() {
        // 1. `cavlc_refill_cold` preserves `bit_pos()` and zero-pads tails of 0..=4 bytes.
        let tail_src = [0xabu8, 0xcdu8, 0xefu8, 0x12u8];
        for n in 0..=4usize {
            let mut br = CavlcBitReader {
                cache: 0x8000_0000_0000_0000,
                remain: 16,
                rest: &tail_src[..n],
                buf_len: 10,
                limit_bit: 80,
                safe_rem_len: 1,
            };
            let before = br.bit_pos();
            cavlc_refill_cold(&mut br);
            assert_eq!(br.bit_pos(), before, "n={n}");
            assert_eq!(br.remain, 16 + (n as i32) * 8, "n={n}");
            assert!(br.rest.is_empty(), "n={n}");
            let mut pad = [0u8; 4];
            pad[..n].copy_from_slice(&tail_src[..n]);
            let want = 0x8000_0000_0000_0000u64 | ((u32::from_be_bytes(pad) as u64) << 16);
            assert_eq!(br.cache, want, "n={n}");
        }

        // 2. `cavlc_is_eof_cold` matches exact `limit_bit` boundary.
        let buf = [0u8; 8];
        let br_ok = CavlcBitReader::new(&buf, 0, 12);
        assert!(!cavlc_is_eof_cold(&br_ok, 52, 0)); // bit_pos = 12 == limit_bit
        assert!(cavlc_is_eof_cold(&br_ok, 51, 0));  // bit_pos = 13 > limit_bit
        let br_neg = CavlcBitReader::new(&buf, 0, -1);
        assert_eq!(br_neg.safe_rem_len, usize::MAX);
        assert!(cavlc_is_eof_cold(&br_neg, br_neg.remain, br_neg.rest.len()));

        // 3. `cavlc_read_ct_sub_cold` matches `g_kuiVlcTrailingOneTotalCoeffTable` across subtables.
        let mut vlc = SVlcTable {
            kpCoeffTokenVlcTable: [[&[]; 8]; 4],
            kpChromaCoeffTokenVlcTable: &[],
            kpZeroTable: [&[]; 7],
            kpTotalZerosTable: [[&[]; 15]; 2],
        };
        InitVlcTable(&mut vlc);
        for nc_idx in 0..3usize {
            let mut tested = 0usize;
            for val in 0..8usize {
                if (FLAT_VLC.coeff_token[nc_idx][val] & 0x0f) != 0 {
                    continue;
                }
                let more = kpVlcTableMoreBitsCountList[nc_idx][val] as usize;
                let sub_idx = (1usize << more) - 1;
                let entry = vlc.kpCoeffTokenVlcTable[nc_idx + 1][val][sub_idx];
                let mut p = BitPacker::new();
                p.push_bits(val as u32, 8);
                p.push_bits(sub_idx as u32, more);
                let mut br = CavlcBitReader::new(&p.bytes, 0, 512);
                let packed = cavlc_read_ct_sub_cold(&mut br, &vlc, nc_idx, val);
                let pair = g_kuiVlcTrailingOneTotalCoeffTable[entry[0] as usize];
                assert_eq!(packed & 0xff, pair[0] as u16, "nc={nc_idx} val={val}");
                assert_eq!(packed >> 8, pair[1] as u16, "nc={nc_idx} val={val}");
                assert_eq!(br.bit_pos(), 8 + entry[1] as isize, "nc={nc_idx} val={val}");
                tested += 1;
            }
            assert!(tested > 0, "nc={nc_idx}");
        }

        // 4. `cavlc_decode_level_escape_cold` via `cavlc_decode_levels`: valid & cap rejection.
        let mut p_esc = BitPacker::new();
        p_esc.push_prefix_and_suffix(14, 0b1010, 4);
        p_esc.push_prefix_and_suffix(16, 0x0abc, 13);
        let mut br_esc = CavlcBitReader::new(&p_esc.bytes, 0, 512);
        let mut levels = [0i32; 16];
        assert!(cavlc_decode_levels(&mut br_esc, &mut levels, 2, 0, MAX_LEVEL_PREFIX_HIGH));
        assert_eq!(levels[0], 14);
        assert_eq!(br_esc.bit_pos(), p_esc.bit_pos as isize);

        let mut p_cap = BitPacker::new();
        p_cap.push_prefix_and_suffix(16, 0, 13);
        let mut br_cap = CavlcBitReader::new(&p_cap.bytes, 0, 512);
        assert!(!cavlc_decode_levels(&mut br_cap, &mut levels, 1, 0, 15));
        assert_eq!(br_cap.bit_pos(), 0);

        // 5. `cavlc_run_before_escape_cold`: valid escape & overflow preserves `bit_pos()`.
        let mut p_rb = BitPacker::new();
        p_rb.push_bits(0b1, 1);   // run = 7
        p_rb.push_bits(0b001, 3); // run = 9
        let mut br_rb = CavlcBitReader::new(&p_rb.bytes, 0, 512);
        assert_eq!(cavlc_run_before_escape_cold(&mut br_rb, 7), 7);
        assert_eq!(br_rb.bit_pos(), 1);
        assert_eq!(cavlc_run_before_escape_cold(&mut br_rb, 8), -1); // 9 > 8
        assert_eq!(br_rb.bit_pos(), 1);
        assert_eq!(cavlc_run_before_escape_cold(&mut br_rb, 9), 9);
        assert_eq!(br_rb.bit_pos(), 4);

        // 6. `cavlc_block_chroma_dc` escape-free scatter & EOF across `tc = 0..=4`.
        let find_ct = |want_t1: usize, want_tc: usize| -> (u32, usize) {
            for (idx, &e) in FLAT_VLC.chroma_dc_ct.iter().enumerate() {
                let bits = (e & 0x0f) as usize;
                if bits > 0 && ((e >> 4) & 3) as usize == want_t1 && (e >> 8) as usize == want_tc {
                    return ((idx >> (8 - bits)) as u32, bits);
                }
            }
            unreachable!("chroma_dc_ct t1={want_t1} tc={want_tc}");
        };
        let find_tz = |tc: usize, want_tz: usize| -> (u32, usize) {
            for (idx, &e) in FLAT_VLC.tz_chroma[tc].iter().enumerate() {
                let bits = (e >> 4) as usize;
                if bits > 0 && (e & 0x0f) as usize == want_tz {
                    return ((idx >> (3 - bits)) as u32, bits);
                }
            }
            unreachable!("tz_chroma tc={tc} tz={want_tz}");
        };
        let find_rb = |zl: usize, want_run: usize| -> (u32, usize) {
            for (idx, &e) in FLAT_VLC.run_before[zl].iter().enumerate() {
                let bits = (e >> 4) as usize;
                if (e & 0x0f) as usize == want_run {
                    return (if bits == 0 { 0 } else { (idx >> (3 - bits)) as u32 }, bits);
                }
            }
            unreachable!("run_before zl={zl} run={want_run}");
        };
        // Exhaustively test `tc = 0`, `tc = 1..=3` (all-t1 with every valid `run` vector), and `tc = 4`.
        let cases: &[(&[i32], usize, &[usize])] = &[
            (&[], 0, &[]),
            (&[1], 0, &[]),
            (&[-1], 3, &[]),
            (&[1, -1], 2, &[0]),
            (&[1, -1], 2, &[1]),
            (&[-1, 1], 2, &[2]),
            (&[1, -1, 1], 1, &[0, 0]),
            (&[1, -1, 1], 1, &[0, 1]),
            (&[-1, -1, 1], 1, &[1, 0]),
            (&[1, -1, 1, -2], 0, &[0, 0, 0]),
        ];
        for &(levs, zl, runs) in cases {
            let tc = levs.len();
            let t1 = tc.min(3);
            let mut p = BitPacker::new();
            let (ct_c, ct_b) = find_ct(t1, tc);
            p.push_bits(ct_c, ct_b);
            for &l in &levs[..t1] {
                p.push_bits((l < 0) as u32, 1);
            }
            if tc == 4 {
                // `t1 == 3`, so `first_inc == 0`; `lev = -2` => `lc = 3` (prefix 3, `0001`).
                p.push_prefix_and_suffix(3, 0, 0);
            }
            if tc > 0 && tc < 4 {
                let (tz_c, tz_b) = find_tz(tc, zl);
                p.push_bits(tz_c, tz_b);
            }
            let mut cur_zl = zl;
            for &r in runs {
                let (rc, rb) = find_rb(cur_zl, r);
                p.push_bits(rc, rb);
                cur_zl -= r;
            }
            let end_bit = p.bit_pos as isize;
            let mut blk = [0i16; 64];
            let mut br = CavlcBitReader::new(&p.bytes, 0, end_bit);
            assert_eq!(cavlc_block_chroma_dc(&mut br, 15, 10, 1, &mut blk), ERR_NONE);
            assert_eq!(br.bit_pos(), end_bit);
            let mut dc = [0i32; 4];
            if tc > 0 {
                let mut pos = tc - 1 + zl;
                for i in 0..tc {
                    dc[pos] = levs[i];
                    if i + 1 < tc {
                        pos -= runs[i] + 1;
                    }
                }
            }
            let h = WelsChromaDcIdct(&dc);
            for k in 0..4 {
                let idx = g_kuiChromaDcScan[k] as usize;
                assert_eq!(blk[idx], (h[idx >> 4] * 10 >> 1) as i16, "tc={tc} zl={zl} runs={runs:?}");
            }
            if end_bit > 0 {
                let mut blk_e = [0i16; 64];
                let mut br_e = CavlcBitReader::new(&p.bytes, 0, end_bit - 1);
                assert_eq!(
                    cavlc_block_chroma_dc(&mut br_e, 15, 10, 1, &mut blk_e),
                    GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_BS_INCOMPLETE)
                );
            }
        }

        // 7. Unified `cavlc_check_eof!` in `decode_cavlc_4x4_quad_default` (`tc=0`, `tc=1/t1=1`).
        let mut pq = BitPacker::new();
        // `nc = 0`: `tc=0` is `1` (1 bit); `tc=1,t1=1` is `01` (2 bits) + sign `1` (-1) + `tz=0` (`1`, 1 bit).
        pq.push_bits(0b1, 1);
        pq.push_bits(0b01, 2);
        pq.push_bits(0b1, 1);
        pq.push_bits(0b1, 1);
        pq.push_bits(0b1, 1);
        pq.push_bits(0b1, 1);
        let q_end = pq.bit_pos as isize;
        let meta = pack_quad_4x4(9, 0, 16, 15);
        let mut nzc = [0u8; 48];
        let mut blk64 = [0i16; 64];
        let mut brq = CavlcBitReader::new(&pq.bytes, 0, q_end);
        assert_eq!(
            decode_cavlc_4x4_quad_default(&mut brq, &vlc, &mut nzc, &ZZ_DQ_4X4.0[0], &mut blk64, meta),
            ERR_NONE
        );
        assert_eq!(brq.bit_pos(), q_end);
        assert_eq!([nzc[9], nzc[10], nzc[17], nzc[18]], [0, 1, 0, 0]);
        assert_eq!(blk64[16], -((ZZ_DQ_4X4.0[0][0] >> 16) as i16));
        let mut brq_e = CavlcBitReader::new(&pq.bytes, 0, q_end - 1);
        assert_eq!(
            decode_cavlc_4x4_quad_default(&mut brq_e, &vlc, &mut [0u8; 48], &ZZ_DQ_4X4.0[0], &mut [0i16; 64], meta),
            GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_BS_INCOMPLETE)
        );
    }

    #[test]
    fn test_cavlc_levels_peeled_and_packed_ct_parity() {
        // 1. Exhaustive parity of peeled `thresh0` and loop `lz >= 3` suffix-length updates
        //    against the H.264 9.2.2 rule `|lev| > 3 << (sl - 1)` (after `sl = sl.max(1)`).
        for t1 in 0..=3usize {
            for tc in (t1 + 1)..=16usize {
                let s0: u32 = if tc > 10 && t1 < 3 { 1 } else { 0 };
                let first_inc: i32 = if t1 < 3 { 2 } else { 0 };
                let thresh0: u32 = if s0 != 0 { 2 } else if t1 < 3 { 4 } else { 6 };
                for lz0 in 0..=19u32 {
                    let suf_bits = if lz0 < 14 {
                        s0
                    } else if lz0 == 14 && s0 == 0 {
                        4
                    } else if lz0 >= 15 {
                        lz0 - 3
                    } else {
                        s0
                    };
                    let max_suf = (1u32 << suf_bits) - 1;
                    for suf in [0, 1.min(max_suf), max_suf] {
                        let mut lc = if lz0 < 14 {
                            ((lz0 as i32) << s0) + suf as i32
                        } else {
                            let mut v = ((lz0.min(15) as i32) << s0) + suf as i32;
                            if lz0 >= 15 && s0 == 0 {
                                v += 15;
                            }
                            if lz0 >= 16 {
                                v += (1 << (lz0 - 3)) - 4096;
                            }
                            v
                        };
                        lc += first_inc;
                        let abs_lev = (lc + 2) >> 1;
                        let expected = 1 + (abs_lev > 3) as u32;
                        let got = 1 + (lz0 >= thresh0) as u32;
                        assert_eq!(got, expected, "t1={t1} tc={tc} lz0={lz0} suf={suf}");
                    }
                }
            }
        }
        for s in 1..=6u32 {
            for lz in 0..=19u32 {
                let suf_bits = if lz < 14 { s } else if lz == 14 { s } else { lz - 3 };
                let max_suf = (1u32 << suf_bits) - 1;
                for suf in [0, max_suf] {
                    let lc = if lz < 14 {
                        ((lz as i32) << s) + suf as i32
                    } else {
                        let mut v = ((lz.min(15) as i32) << s) + suf as i32;
                        if lz >= 16 {
                            v += (1 << (lz - 3)) - 4096;
                        }
                        v
                    };
                    let abs_lev = (lc + 2) >> 1;
                    let expected = if abs_lev > (3 << (s - 1)) && s < 6 { s + 1 } else { s };
                    let got = (s + (lz >= 3) as u32).min(6);
                    assert_eq!(got, expected, "s={s} lz={lz} suf={suf}");
                }
            }
        }

        // 2. `cavlc_decode_levels` parity across `remain = 16` (no-refill `lz0 = 13`,
        //    escape-refill `lz0 = 16`, and `lz1 = 16` after `lz0 = 13`) plus cap rejection.
        let mut pe = BitPacker::new();
        pe.push_prefix_and_suffix(13, 0, 0); // 14 bits -> s becomes 2
        pe.push_prefix_and_suffix(14, 0b11, 2); // 17 bits -> escape at remain = 20..31, s becomes 3
        pe.push_prefix_and_suffix(16, 0x0155, 13); // 30 bits -> high-profile escape
        pe.push_prefix_and_suffix(0, 0b0101, 4); // 5 bits -> s = 4
        let raw = &pe.bytes;
        let mut ref_br = CavlcBitReader::new(raw, 0, (raw.len() as isize) * 8 - 1);
        let mut ref_levels = [0i32; 16];
        assert!(cavlc_decode_levels(&mut ref_br, &mut ref_levels, 4, 0, MAX_LEVEL_PREFIX_HIGH));
        assert_eq!(ref_br.bit_pos(), pe.bit_pos as isize);
        for split_bytes in 2..=4usize {
            let mut cache = 0u64;
            for b in 0..split_bytes {
                cache |= (raw[b] as u64) << (56 - b * 8);
            }
            let mut br = CavlcBitReader {
                cache,
                remain: (split_bytes * 8) as i32,
                rest: &raw[split_bytes..],
                buf_len: raw.len(),
                limit_bit: (raw.len() as isize) * 8 - 1,
                safe_rem_len: 1,
            };
            let mut levels = [0i32; 16];
            assert!(cavlc_decode_levels(&mut br, &mut levels, 4, 0, MAX_LEVEL_PREFIX_HIGH));
            assert_eq!(br.bit_pos(), pe.bit_pos as isize, "split={split_bytes}");
            assert_eq!(&levels[..4], &ref_levels[..4], "split={split_bytes}");
        }

        // First-level escape (`lz0 = 16`) split right at `remain = 16` + cap rejection (`bit_pos` preserved).
        let mut p16 = BitPacker::new();
        p16.push_prefix_and_suffix(16, 0x00ab, 13);
        let r16 = &p16.bytes;
        let mut br_ok = CavlcBitReader {
            cache: (u16::from_be_bytes([r16[0], r16[1]]) as u64) << 48,
            remain: 16,
            rest: &r16[2..],
            buf_len: r16.len(),
            limit_bit: (r16.len() as isize) * 8 - 1,
            safe_rem_len: 1,
        };
        let mut levels = [0i32; 16];
        assert!(cavlc_decode_levels(&mut br_ok, &mut levels, 1, 0, MAX_LEVEL_PREFIX_HIGH));
        assert_eq!(br_ok.bit_pos(), p16.bit_pos as isize);
        let mut br_rej = CavlcBitReader {
            cache: (u16::from_be_bytes([r16[0], r16[1]]) as u64) << 48,
            remain: 16,
            rest: &r16[2..],
            buf_len: r16.len(),
            limit_bit: (r16.len() as isize) * 8 - 1,
            safe_rem_len: 1,
        };
        assert!(!cavlc_decode_levels(&mut br_rej, &mut levels, 1, 0, MAX_LEVEL_PREFIX));
        assert_eq!(br_rej.bit_pos(), 0);
    }
}
