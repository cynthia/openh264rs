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

//! # H.264 / AVC and SVC NAL Unit and Access Unit Parser
//!
//! `codec/decoder/core/inc/nalu.h`, `codec/decoder/core/inc/au_parser.h`,
//! `codec/decoder/core/src/au_parser.cpp`.
//!
//! This module provides:
//! 1. In-memory data structures for H.264 Network Abstraction Layer (NAL) units ([`SNalUnit`])
//!    and Access Units ([`SAccessUnit`]).
//! 2. NAL header parsing and SVC extension unpacking ([`ParseNalHeader`], [`DecodeNalHeaderExt`]).
//!    (Annex B start-code scanning is `split_annexb_units` in `lib.rs`.)
//! 3. Access Unit (AU) boundary detection algorithms ([`CheckAccessUnitBoundary`], [`CheckAccessUnitBoundaryExt`]).
//! 4. Syntactic Parameter Set parsers for Sequence Parameter Sets ([`ParseSps`], [`DecodeSpsSvcExt`]),
//!    Picture Parameter Sets ([`ParsePps`]), Video Usability Information ([`ParseVui`]),
//!    and frequency scaling matrices ([`ParseScalingList`], [`SetScalingListValue`]).
//! 5. Access-unit NAL node storage ([`TagAccessUnits::with_nodes`], [`MemGetNextNal`]).

use crate::decoder::bit_stream::*;
use crate::decoder::dec_golomb::*;
use crate::decoder::decoder_context::*;
use crate::decoder::error_concealment::*;
use crate::decoder::parameter_sets::*;

// Explicit imports to resolve glob ambiguities
use crate::decoder::bit_stream::BsReader;
use crate::decoder::error_code::*;
use crate::safe::bits::{BsCursor, BsWriter};

use crate::decoder::dec_golomb::{BsGetBits, BsGetOneBit, BsGetSe, BsGetUe};
use crate::decoder::decoder_context::{
    MAX_LAYER_NUM, SPosOffset, SWelsDecoderContext, SpsRef, active_pps, active_sps, sps_of,
};
use crate::decoder::parameter_sets::{
    MAX_MB_SIZE, MAX_PPS_COUNT, MAX_SLICEGROUP_IDS, MAX_SPS_COUNT, SLevelLimits, SPps, SSps,
    SSubsetSps,
};
use crate::decoder::slice::{
    MAX_MMCO_COUNT, MAX_REF_PIC_COUNT, MMCO_END, MMCO_LONG2UNUSED, MMCO_SHORT2UNUSED,
    SRefBasePicMarking, SSliceHeader, SSliceHeaderExt,
};

// ============================================================================
// Constants and Syntax Limits
// ============================================================================

pub const MAX_NAL_UNIT_NUM_IN_AU: usize = 32;
pub const NAL_UNIT_HEADER_EXT_SIZE: usize = 3;
pub const SPS_PPS_BS_SIZE: usize = 128;

pub const SPS_LOG2_MAX_FRAME_NUM_MINUS4_MAX: u32 = 12;
pub const SPS_LOG2_MAX_PIC_ORDER_CNT_LSB_MINUS4_MAX: u32 = 12;
pub const SPS_NUM_REF_FRAMES_IN_PIC_ORDER_CNT_CYCLE_MAX: u32 = 255;
pub const SPS_MAX_NUM_REF_FRAMES_MAX_VAL: u32 = 16;

pub const PPS_PIC_INIT_QP_QS_MIN: i32 = 0;
pub const PPS_PIC_INIT_QP_QS_MAX: i32 = 51;
pub const PPS_CHROMA_QP_INDEX_OFFSET_MIN: i32 = -12;
pub const PPS_CHROMA_QP_INDEX_OFFSET_MAX: i32 = 12;

pub const SCALING_LIST_DELTA_SCALE_MIN: i32 = -128;
pub const SCALING_LIST_DELTA_SCALE_MAX: i32 = 127;

pub const LOG2_MAX_FRAME_NUM_OFFSET: u32 = 4;
pub const LOG2_MAX_PIC_ORDER_CNT_LSB_OFFSET: i32 = 4;
pub const PIC_WIDTH_IN_MBS_OFFSET: i32 = 1;
pub const PIC_HEIGHT_IN_MAP_UNITS_OFFSET: i32 = 1;
pub const NUM_SLICE_GROUPS_OFFSET: u32 = 1;
pub const RUN_LENGTH_OFFSET: u32 = 1;
pub const NUM_REF_IDX_L0_DEFAULT_ACTIVE_OFFSET: u32 = 1;
pub const NUM_REF_IDX_L1_DEFAULT_ACTIVE_OFFSET: u32 = 1;
pub const PIC_INIT_QP_OFFSET: i32 = 26;
pub const PIC_INIT_QS_OFFSET: i32 = 26;

pub const dsBitstreamError: i32 = 0x04;
pub const dsNoParamSets: i32 = 0x10;
pub const dsOutOfMemory: i32 = 0x4000;

// Re-exported so the parser and `WriteBackActiveParameters` agree on the bits
// (`decoder_context.h`: PPS = 1, SPS = 2, SUBSETSPS = 4).
pub use crate::decoder::decode_slice::{g_kuiZigzagScan, g_kuiZigzagScan8x8};
pub use crate::decoder::decoder_core::{OVERWRITE_PPS, OVERWRITE_SPS, OVERWRITE_SUBSETSPS};
use crate::decoder::decoder_core::{WELS_LOG_ERROR, WELS_LOG_WARNING, WelsLog};

pub const EXTENDED_SAR: u8 = 255;
pub const NRI_PRI_LOWEST: u8 = 0;

// ============================================================================
// NAL Unit Enumerations & Structures
// ============================================================================

/// H.264 NAL Unit Types (0 to 31).
///
/// Matches `enum EWelsNalUnitType` in `codec/common/inc/wels_common_defs.h`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub enum EWelsNalUnitType {
    #[default]
    NAL_UNIT_UNSPEC_0 = 0,
    NAL_UNIT_CODED_SLICE = 1,
    NAL_UNIT_CODED_SLICE_DPA = 2,
    NAL_UNIT_CODED_SLICE_DPB = 3,
    NAL_UNIT_CODED_SLICE_DPC = 4,
    NAL_UNIT_CODED_SLICE_IDR = 5,
    NAL_UNIT_SEI = 6,
    NAL_UNIT_SPS = 7,
    NAL_UNIT_PPS = 8,
    NAL_UNIT_AU_DELIMITER = 9,
    NAL_UNIT_END_OF_SEQ = 10,
    NAL_UNIT_END_OF_STR = 11,
    NAL_UNIT_FILLER_DATA = 12,
    NAL_UNIT_SPS_EXT = 13,
    NAL_UNIT_PREFIX = 14,
    NAL_UNIT_SUBSET_SPS = 15,
    NAL_UNIT_RESV_16 = 16,
    NAL_UNIT_RESV_17 = 17,
    NAL_UNIT_RESV_18 = 18,
    NAL_UNIT_AUX_CODED_SLICE = 19,
    NAL_UNIT_CODED_SLICE_EXT = 20,
    NAL_UNIT_RESV_21 = 21,
    NAL_UNIT_RESV_22 = 22,
    NAL_UNIT_RESV_23 = 23,
    NAL_UNIT_UNSPEC_24 = 24,
    NAL_UNIT_UNSPEC_25 = 25,
    NAL_UNIT_UNSPEC_26 = 26,
    NAL_UNIT_UNSPEC_27 = 27,
    NAL_UNIT_UNSPEC_28 = 28,
    NAL_UNIT_UNSPEC_29 = 29,
    NAL_UNIT_UNSPEC_30 = 30,
    NAL_UNIT_UNSPEC_31 = 31,
}

#[inline(always)]
pub fn IS_SEI_NAL(t: EWelsNalUnitType) -> bool {
    t == EWelsNalUnitType::NAL_UNIT_SEI
}

#[inline(always)]
pub fn IS_SPS_NAL(t: EWelsNalUnitType) -> bool {
    // SPS only (`wels_common_defs.h:146`): the subset-SPS is *not* in it, and
    // `IS_PARAM_SETS_NALS` (`:145`) is the macro that takes all three.
    t == EWelsNalUnitType::NAL_UNIT_SPS
}

#[inline(always)]
pub fn IS_SUBSET_SPS_NAL(t: EWelsNalUnitType) -> bool {
    t == EWelsNalUnitType::NAL_UNIT_SUBSET_SPS
}

#[inline(always)]
pub fn IS_AU_DELIMITER_NAL(t: EWelsNalUnitType) -> bool {
    t == EWelsNalUnitType::NAL_UNIT_AU_DELIMITER
}

#[inline(always)]
pub fn IS_PARAM_SETS_NALS(t: EWelsNalUnitType) -> bool {
    t == EWelsNalUnitType::NAL_UNIT_SPS
        || t == EWelsNalUnitType::NAL_UNIT_SUBSET_SPS
        || t == EWelsNalUnitType::NAL_UNIT_PPS
}

#[inline(always)]
pub fn IS_VCL_NAL_AVC_BASE(t: EWelsNalUnitType) -> bool {
    t == EWelsNalUnitType::NAL_UNIT_CODED_SLICE || t == EWelsNalUnitType::NAL_UNIT_CODED_SLICE_IDR
}

#[inline(always)]
pub fn IS_NEW_INTRODUCED_SVC_NAL(t: EWelsNalUnitType) -> bool {
    t == EWelsNalUnitType::NAL_UNIT_PREFIX || t == EWelsNalUnitType::NAL_UNIT_CODED_SLICE_EXT
}

/// 1-byte standard NAL unit header.
///
/// Matches `TagNalUnitHeader` / `SNalUnitHeader` in `codec/common/inc/wels_common_basis.h`.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct TagNalUnitHeader {
    pub uiForbiddenZeroBit: u8,
    pub uiNalRefIdc: u8,
    pub eNalUnitType: EWelsNalUnitType,
}

pub type SNalUnitHeader = TagNalUnitHeader;

/// Extended NAL unit header containing standard AVC and SVC extension parameters.
///
/// Matches `TagNalUnitHeaderExt` / `SNalUnitHeaderExt` in `codec/common/inc/wels_common_basis.h`.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct TagNalUnitHeaderExt {
    pub sNalUnitHeader: SNalUnitHeader,
    pub bIdrFlag: bool,
    pub uiPriorityId: u8,
    pub bNoInterLayerPredFlag: bool,
    pub uiDependencyId: u8,
    pub uiQualityId: u8,
    pub uiTemporalId: u8,
    pub bUseRefBasePicFlag: bool,
    pub bDiscardableFlag: bool,
    pub bOutputFlag: bool,
    pub uiReservedThree2Bits: u8,
    pub uiLayerDqId: u8,
}

pub type SNalUnitHeaderExt = TagNalUnitHeaderExt;

/// Video Coding Layer (VCL) slice payload representation.
///
/// The payload's identity is [`sSliceBitsRead`](Self::sSliceBitsRead)'s `start`
/// offset into the decoder's `sRawData` — the **RBSP**, which is what the
/// slice reader wants. [`iNalPos`](Self::iNalPos) is the other one: the offset into
/// `sSavedData` of this NAL's **EBSP**, which is what parse-only hands out.
#[derive(Clone, Default)]
pub struct SVclNal {
    pub sSliceHeaderExt: SSliceHeaderExt,
    pub sSliceBitsRead: BsReader,
    /// `pNalPos` (`nalu.h:54`) as an offset into `sSavedData`, written by
    /// [`ParseNalHeader`]'s parse-only arm and read by `DecodeFrameConstruction`'s.
    /// Meaningless outside parse-only mode, where nothing writes `sSavedData`.
    pub iNalPos: usize,
    pub iNalLength: i32,
    pub bSliceHeaderExtFlag: bool,
}

/// Prefix NAL unit syntax elements (NAL type 14).
///
/// Matches `TagPrefixNalUnit` / `SPrefixNalUnit` in `codec/decoder/core/inc/nal_prefix.h`.
#[derive(Clone, Default)]
pub struct TagPrefixNalUnit {
    pub sRefPicBaseMarking: SRefBasePicMarking,
    pub bStoreRefBasePicFlag: bool,
    pub bPrefixNalUnitAdditionalExtFlag: bool,
    pub bPrefixNalUnitExtFlag: bool,
    pub bPrefixNalCorrectFlag: bool,
}

pub type SPrefixNalUnit = TagPrefixNalUnit;

/// The payload inside [`SNalUnit`] — the C++'s
/// `union { SVclNal sVclNal; SPrefixNalUnit sPrefixNal; }` as a struct. The NAL type in
/// `sNalHeaderExt` is the discriminant.
#[derive(Clone, Default)]
pub struct SNalData {
    pub sVclNal: SVclNal,
    pub sPrefixNal: SPrefixNalUnit,
}

/// In-memory representation of an individual NAL Unit.
///
/// Matches `TagNalUnit` / `SNalUnit` in `codec/decoder/core/inc/nalu.h`.
#[derive(Clone)]
pub struct TagNalUnit {
    pub sNalHeaderExt: SNalUnitHeaderExt,
    pub sNalData: SNalData,
    pub uiTimeStamp: u64,
}

pub type SNalUnit = TagNalUnit;

impl Default for TagNalUnit {
    fn default() -> Self {
        Self {
            sNalHeaderExt: SNalUnitHeaderExt::default(),
            sNalData: SNalData::default(),
            uiTimeStamp: 0,
        }
    }
}

/// Container structure for an entire Access Unit (AU).
///
/// Matches `TagAccessUnits` / `SAccessUnit` in `codec/decoder/core/inc/nalu.h`.
pub struct TagAccessUnits {
    /// The NAL nodes. One node per `Box`, so a node's address stays valid across a
    /// growth of the list.
    pub nal_units: Vec<Box<SNalUnit>>,
    pub uiAvailUnitsNum: u32,
    pub uiActualUnitsNum: u32,
    pub uiStartPos: u32,
    pub uiEndPos: u32,
    pub bCompletedAuFlag: bool,
}

pub type SAccessUnit = TagAccessUnits;

impl Default for TagAccessUnits {
    fn default() -> Self {
        Self {
            nal_units: Vec::new(),
            uiAvailUnitsNum: 0,
            uiActualUnitsNum: 0,
            uiStartPos: 0,
            uiEndPos: 0,
            bCompletedAuFlag: false,
        }
    }
}

impl TagAccessUnits {
    /// An access unit with `count` zeroed NAL nodes.
    pub fn with_nodes(count: usize) -> Box<Self> {
        let mut au = Box::new(Self::default());
        au.nal_units.reserve_exact(count);
        for _ in 0..count {
            au.nal_units.push(Box::new(SNalUnit::default()));
        }
        au
    }

    /// Number of nodes — the old `uiCountUnitsNum`.
    #[inline]
    pub fn count(&self) -> u32 {
        self.nal_units.len() as u32
    }

    /// Node `i`, mutably — the C's `pNalUnitsList[i]`.
    ///
    /// # Panics
    /// If `i` is out of range.
    #[cfg(test)]
    #[inline]
    pub fn nal(&mut self, i: usize) -> &mut SNalUnit {
        let len = self.nal_units.len();
        assert!(i < len, "NAL unit {i} outside an access unit of {len}");
        &mut self.nal_units[i]
    }

    /// Shared form of [`node_mut`](Self::node_mut), or `None` past the end of the list.
    #[inline]
    pub fn node(&self, i: usize) -> Option<&SNalUnit> {
        self.nal_units.get(i).map(|n| &**n)
    }

    /// [`node`](Self::node)'s mutable form.
    #[inline]
    pub fn node_mut(&mut self, i: usize) -> Option<&mut SNalUnit> {
        self.nal_units.get_mut(i).map(|n| &mut **n)
    }
}

// ============================================================================
// Lookup Tables
// ============================================================================

/// Global level limits table for H.264 validation — `g_ksLevelLimits`,
/// `codec/common/src/common_tables.cpp:345`.
///
/// Three columns are **not** in the H.264 Table A-1 units: `uiMaxDPBMbs` is `MaxDpbMbs`
/// in macroblocks, not `MaxDPB` in units of 1024 bytes; `iMinVmv`/`iMaxVmv` are
/// `MaxVmvR` in quarter-pel units, not luma samples; and `iMaxMvsPer2Mb` is `0x7fff`
/// (unlimited) below level 3.0 rather than a sentinel. The spec's columns would make
/// the decoder MV-range check and the encoder's
/// `WelsCheckRefFrameLimitationLevelIdcFirst` reject conforming input.
pub const g_ksLevelLimits: [SLevelLimits; 17] = [
    SLevelLimits {
        uiLevelIdc: 10,
        uiMaxMBPS: 1485,
        uiMaxFS: 99,
        uiMaxDPBMbs: 396,
        uiMaxBR: 64,
        uiMaxCPB: 175,
        iMinVmv: -256,
        iMaxVmv: 255,
        uiMinCR: 2,
        iMaxMvsPer2Mb: 0x7fff,
    },
    SLevelLimits {
        uiLevelIdc: 9,
        uiMaxMBPS: 1485,
        uiMaxFS: 99,
        uiMaxDPBMbs: 396,
        uiMaxBR: 128,
        uiMaxCPB: 350,
        iMinVmv: -256,
        iMaxVmv: 255,
        uiMinCR: 2,
        iMaxMvsPer2Mb: 0x7fff,
    },
    SLevelLimits {
        uiLevelIdc: 11,
        uiMaxMBPS: 3000,
        uiMaxFS: 396,
        uiMaxDPBMbs: 900,
        uiMaxBR: 192,
        uiMaxCPB: 500,
        iMinVmv: -512,
        iMaxVmv: 511,
        uiMinCR: 2,
        iMaxMvsPer2Mb: 0x7fff,
    },
    SLevelLimits {
        uiLevelIdc: 12,
        uiMaxMBPS: 6000,
        uiMaxFS: 396,
        uiMaxDPBMbs: 2376,
        uiMaxBR: 384,
        uiMaxCPB: 1000,
        iMinVmv: -512,
        iMaxVmv: 511,
        uiMinCR: 2,
        iMaxMvsPer2Mb: 0x7fff,
    },
    SLevelLimits {
        uiLevelIdc: 13,
        uiMaxMBPS: 11880,
        uiMaxFS: 396,
        uiMaxDPBMbs: 2376,
        uiMaxBR: 768,
        uiMaxCPB: 2000,
        iMinVmv: -512,
        iMaxVmv: 511,
        uiMinCR: 2,
        iMaxMvsPer2Mb: 0x7fff,
    },
    SLevelLimits {
        uiLevelIdc: 20,
        uiMaxMBPS: 11880,
        uiMaxFS: 396,
        uiMaxDPBMbs: 2376,
        uiMaxBR: 2000,
        uiMaxCPB: 2000,
        iMinVmv: -512,
        iMaxVmv: 511,
        uiMinCR: 2,
        iMaxMvsPer2Mb: 0x7fff,
    },
    SLevelLimits {
        uiLevelIdc: 21,
        uiMaxMBPS: 19800,
        uiMaxFS: 792,
        uiMaxDPBMbs: 4752,
        uiMaxBR: 4000,
        uiMaxCPB: 4000,
        iMinVmv: -1024,
        iMaxVmv: 1023,
        uiMinCR: 2,
        iMaxMvsPer2Mb: 0x7fff,
    },
    SLevelLimits {
        uiLevelIdc: 22,
        uiMaxMBPS: 20250,
        uiMaxFS: 1620,
        uiMaxDPBMbs: 8100,
        uiMaxBR: 4000,
        uiMaxCPB: 4000,
        iMinVmv: -1024,
        iMaxVmv: 1023,
        uiMinCR: 2,
        iMaxMvsPer2Mb: 0x7fff,
    },
    SLevelLimits {
        uiLevelIdc: 30,
        uiMaxMBPS: 40500,
        uiMaxFS: 1620,
        uiMaxDPBMbs: 8100,
        uiMaxBR: 10000,
        uiMaxCPB: 10000,
        iMinVmv: -1024,
        iMaxVmv: 1023,
        uiMinCR: 2,
        iMaxMvsPer2Mb: 32,
    },
    SLevelLimits {
        uiLevelIdc: 31,
        uiMaxMBPS: 108000,
        uiMaxFS: 3600,
        uiMaxDPBMbs: 18000,
        uiMaxBR: 14000,
        uiMaxCPB: 14000,
        iMinVmv: -2048,
        iMaxVmv: 2047,
        uiMinCR: 4,
        iMaxMvsPer2Mb: 16,
    },
    SLevelLimits {
        uiLevelIdc: 32,
        uiMaxMBPS: 216000,
        uiMaxFS: 5120,
        uiMaxDPBMbs: 20480,
        uiMaxBR: 20000,
        uiMaxCPB: 20000,
        iMinVmv: -2048,
        iMaxVmv: 2047,
        uiMinCR: 4,
        iMaxMvsPer2Mb: 16,
    },
    SLevelLimits {
        uiLevelIdc: 40,
        uiMaxMBPS: 245760,
        uiMaxFS: 8192,
        uiMaxDPBMbs: 32768,
        uiMaxBR: 20000,
        uiMaxCPB: 25000,
        iMinVmv: -2048,
        iMaxVmv: 2047,
        uiMinCR: 4,
        iMaxMvsPer2Mb: 16,
    },
    SLevelLimits {
        uiLevelIdc: 41,
        uiMaxMBPS: 245760,
        uiMaxFS: 8192,
        uiMaxDPBMbs: 32768,
        uiMaxBR: 50000,
        uiMaxCPB: 62500,
        iMinVmv: -2048,
        iMaxVmv: 2047,
        uiMinCR: 2,
        iMaxMvsPer2Mb: 16,
    },
    SLevelLimits {
        uiLevelIdc: 42,
        uiMaxMBPS: 522240,
        uiMaxFS: 8704,
        uiMaxDPBMbs: 34816,
        uiMaxBR: 50000,
        uiMaxCPB: 62500,
        iMinVmv: -2048,
        iMaxVmv: 2047,
        uiMinCR: 2,
        iMaxMvsPer2Mb: 16,
    },
    SLevelLimits {
        uiLevelIdc: 50,
        uiMaxMBPS: 589824,
        uiMaxFS: 22080,
        uiMaxDPBMbs: 110400,
        uiMaxBR: 135000,
        uiMaxCPB: 135000,
        iMinVmv: -2048,
        iMaxVmv: 2047,
        uiMinCR: 2,
        iMaxMvsPer2Mb: 16,
    },
    SLevelLimits {
        uiLevelIdc: 51,
        uiMaxMBPS: 983040,
        uiMaxFS: 36864,
        uiMaxDPBMbs: 184320,
        uiMaxBR: 240000,
        uiMaxCPB: 240000,
        iMinVmv: -2048,
        iMaxVmv: 2047,
        uiMinCR: 2,
        iMaxMvsPer2Mb: 16,
    },
    SLevelLimits {
        uiLevelIdc: 52,
        uiMaxMBPS: 2073600,
        uiMaxFS: 36864,
        uiMaxDPBMbs: 184320,
        uiMaxBR: 240000,
        uiMaxCPB: 240000,
        iMinVmv: -2048,
        iMaxVmv: 2047,
        uiMinCR: 2,
        iMaxMvsPer2Mb: 16,
    },
];

/// Default dequantization scaling list matrix for 4x4 blocks.
pub const g_kuiDequantScaling4x4Default: [[u8; 16]; 2] = [
    [
        6, 13, 20, 28, 13, 20, 28, 32, 20, 28, 32, 37, 28, 32, 37, 42,
    ],
    [
        10, 14, 20, 24, 14, 20, 24, 27, 20, 24, 27, 30, 24, 27, 30, 34,
    ],
];

/// Default dequantization scaling list matrix for 8x8 blocks.
pub const g_kuiDequantScaling8x8Default: [[u8; 64]; 2] = [
    [
        6, 10, 13, 16, 18, 23, 25, 27, 10, 11, 16, 18, 23, 25, 27, 29, 13, 16, 18, 23, 25, 27, 29,
        31, 16, 18, 23, 25, 27, 29, 31, 33, 18, 23, 25, 27, 29, 31, 33, 36, 23, 25, 27, 29, 31, 33,
        36, 38, 25, 27, 29, 31, 33, 36, 38, 40, 27, 29, 31, 33, 36, 38, 40, 42,
    ],
    [
        9, 13, 15, 17, 19, 21, 22, 24, 13, 13, 17, 19, 21, 22, 24, 25, 15, 17, 19, 21, 22, 24, 25,
        27, 17, 19, 21, 22, 24, 25, 27, 28, 19, 21, 22, 24, 25, 27, 28, 30, 21, 22, 24, 25, 27, 28,
        30, 32, 22, 24, 25, 27, 28, 30, 32, 33, 24, 25, 27, 28, 30, 32, 33, 35,
    ],
];

// ============================================================================
// Bitstream Parsing & Access Unit Parser Implementation
// ============================================================================

/// Equality of two POD parameter-set structs, standing in for the `memcmp`
/// guards in `ParseSps` / `ParsePps` (`au_parser.cpp`).
fn bytes_equal<T: PartialEq>(a: &T, b: &T) -> bool {
    a == b
}

fn bytes_copy<T: Copy>(dst: &mut T, src: &T) {
    *dst = *src;
}

/// Decodes the 3-byte SVC NAL Unit Header Extension.
///
/// Every caller passes exactly [`NAL_UNIT_HEADER_EXT_SIZE`] bytes behind its own
/// `iNalSize` guard.
pub fn DecodeNalHeaderExt(pNal: &mut SNalUnit, src: &[u8]) {
    let pHeaderExt = &mut pNal.sNalHeaderExt;

    let mut uiCurByte = src[0];
    pHeaderExt.bIdrFlag = (uiCurByte & 0x40) != 0;
    pHeaderExt.uiPriorityId = uiCurByte & 0x3F;

    uiCurByte = src[1];
    pHeaderExt.bNoInterLayerPredFlag = (uiCurByte >> 7) != 0;
    pHeaderExt.uiDependencyId = (uiCurByte & 0x70) >> 4;
    pHeaderExt.uiQualityId = uiCurByte & 0x0F;

    uiCurByte = src[2];
    pHeaderExt.uiTemporalId = uiCurByte >> 5;
    pHeaderExt.bUseRefBasePicFlag = (uiCurByte & 0x10) != 0;
    pHeaderExt.bDiscardableFlag = (uiCurByte & 0x08) != 0;
    pHeaderExt.bOutputFlag = (uiCurByte & 0x04) != 0;
    pHeaderExt.uiReservedThree2Bits = uiCurByte & 0x03;
    pHeaderExt.uiLayerDqId = (pHeaderExt.uiDependencyId << 4) | pHeaderExt.uiQualityId;
}

/// The RBSP's size in bits: `(len << 3) - trailing_bits(last byte)`, and **zero for
/// an empty payload**.
///
/// `size >= 1` is tested before any index is formed. A zero bit size flows into the
/// caller's `DecInitBits` failure branch, which rejects `(0 + 7) >> 3 == 0` as
/// `ERR_INFO_INVALID_ACCESS`.
fn rbsp_bit_size(bytes: &[u8], start: usize, size: i32) -> i32 {
    if size < 1 {
        return 0;
    }
    (size << 3) - crate::safe::bits::trailing_bits(bytes[start + size as usize - 1])
}

/// **Parse-only's SPS cache** (`au_parser.cpp:1173-1190`) — the escaped SPS
/// NAL, verbatim, with the start code normalised to the four-byte form.
///
/// `DecodeFrameConstruction` prepends it to every IDR, so a parse-only consumer gets
/// the parameter sets whether or not the source stream repeated them.
fn parse_only_write_sps(pSpsBs: &mut SSpsBsInfo, iSpsId: i32, kpSrcNal: &[u8]) {
    pSpsBs.iSpsId = iSpsId;
    let iActualLen = actual_len_without_trailing_zeros(kpSrcNal);
    let mut uiLen = iActualLen;
    // "unify start code as 0x0001": the caller's window starts `00 00 01`, so the
    // leading zero that makes it `00 00 00 01` is prepended here.
    let iStartDeltaByte = usize::from(
        kpSrcNal.len() >= 3 && kpSrcNal[0] == 0 && kpSrcNal[1] == 0 && kpSrcNal[2] == 1,
    );
    if iStartDeltaByte == 1 {
        pSpsBs.pSpsBsBuf[0] = 0x0;
        uiLen += 1;
    }
    pSpsBs.pSpsBsBuf[iStartDeltaByte..iStartDeltaByte + iActualLen]
        .copy_from_slice(&kpSrcNal[..iActualLen]);
    pSpsBs.uiSpsBsLen = uiLen as u16;
}

/// **Parse-only's subset-SPS rewrite** (`au_parser.cpp:1191-1256`) — a
/// subset SPS re-encoded as a *plain* Main-profile SPS, because what parse-only hands
/// out is an AVC bitstream and a plain decoder cannot read NAL type 15.
///
/// It pairs with the slice-extension arm of [`parse_only_capture_vcl`], which strips
/// the SVC header off the slices; between them an SVC access unit comes out as AVC.
/// `profile_idc` is forced to 77 and the VUI, the scaling lists and the SVC extension
/// are dropped; only the syntax elements written below survive.
///
/// The writer is bounded by the buffer it writes into, so a rewrite that does not fit is
/// refused (`false`) rather than truncated.
fn parse_only_write_subset_sps(pSpsBs: &mut SSpsBsInfo, pSps: &SSps) -> bool {
    use crate::encoder::vlc_encoder::{
        BsRbspTrailingBits, BsWriteBits, BsWriteOneBit, BsWriteSE, BsWriteUE,
    };
    pSpsBs.iSpsId = pSps.iSpsId;
    pSpsBs.pSpsBsBuf[0] = 0x00;
    pSpsBs.pSpsBsBuf[1] = 0x00;
    pSpsBs.pSpsBsBuf[2] = 0x00;
    pSpsBs.pSpsBsBuf[3] = 0x01;
    pSpsBs.pSpsBsBuf[4] = 0x67; // nal_ref_idc 3, nal_unit_type 7 (SPS)

    // The four bytes past `SPS_PPS_BS_SIZE` are the writer's flush headroom.
    let mut rbsp = [0u8; SPS_PPS_BS_SIZE + 4];
    let mut bs = BsWriter::new();
    let buf = &mut rbsp[..];

    BsWriteBits(buf, &mut bs, 8, 77); // profile_idc, forced to Main
    // Upstream `au_parser.cpp:1211-1215` leaves `bConstraintSet0..3Flag` zeroed
    // and writes `0000` for constraint_set4/5 + reserved_zero_2bits.
    BsWriteBits(buf, &mut bs, 8, 0);
    BsWriteBits(buf, &mut bs, 8, pSps.uiLevelIdc as u32);
    BsWriteUE(buf, &mut bs, pSps.iSpsId as u32);
    BsWriteUE(buf, &mut bs, pSps.uiLog2MaxFrameNum.wrapping_sub(4));
    BsWriteUE(buf, &mut bs, pSps.uiPocType);
    if pSps.uiPocType == 0 {
        BsWriteUE(buf, &mut bs, (pSps.iLog2MaxPocLsb - 4) as u32);
    } else if pSps.uiPocType == 1 {
        BsWriteOneBit(buf, &mut bs, u32::from(pSps.bDeltaPicOrderAlwaysZeroFlag));
        BsWriteSE(buf, &mut bs, pSps.iOffsetForNonRefPic);
        BsWriteSE(buf, &mut bs, pSps.iOffsetForTopToBottomField);
        BsWriteUE(buf, &mut bs, pSps.iNumRefFramesInPocCycle as u32);
        for i in 0..pSps.iNumRefFramesInPocCycle as usize {
            BsWriteSE(buf, &mut bs, pSps.iOffsetForRefFrame[i]);
        }
    }
    BsWriteUE(buf, &mut bs, pSps.iNumRefFrames as u32);
    BsWriteOneBit(
        buf,
        &mut bs,
        u32::from(pSps.bGapsInFrameNumValueAllowedFlag),
    );
    // The SPS parse has already refused a zero width or height, so these cannot
    // underflow.
    BsWriteUE(buf, &mut bs, pSps.iMbWidth.wrapping_sub(1));
    BsWriteUE(buf, &mut bs, pSps.iMbHeight.wrapping_sub(1));
    BsWriteOneBit(buf, &mut bs, u32::from(pSps.bFrameMbsOnlyFlag));
    if !pSps.bFrameMbsOnlyFlag {
        BsWriteOneBit(buf, &mut bs, u32::from(pSps.bMbaffFlag));
    }
    BsWriteOneBit(buf, &mut bs, u32::from(pSps.bDirect8x8InferenceFlag));
    BsWriteOneBit(buf, &mut bs, u32::from(pSps.bFrameCroppingFlag));
    if pSps.bFrameCroppingFlag {
        BsWriteUE(buf, &mut bs, pSps.sFrameCrop.iLeftOffset as u32);
        BsWriteUE(buf, &mut bs, pSps.sFrameCrop.iRightOffset as u32);
        BsWriteUE(buf, &mut bs, pSps.sFrameCrop.iTopOffset as u32);
        BsWriteUE(buf, &mut bs, pSps.sFrameCrop.iBottomOffset as u32);
    }
    BsWriteOneBit(buf, &mut bs, 0); // vui_parameters_present_flag
    BsRbspTrailingBits(buf, &mut bs);

    let iRbspSize = bs.pos();
    let dst = &mut pSpsBs.pSpsBsBuf[5..];
    let written = rbsp_to_ebsp(&rbsp[..iRbspSize], dst);
    // `rbsp_to_ebsp` stops at the end of its destination, so a full destination is
    // indistinguishable from a truncated one and both are refused.
    if written >= dst.len() {
        return false;
    }
    // `uiSpsBsLen` is the **escaped** length, which is what `DecodeFrameConstruction`
    // copies out.
    pSpsBs.uiSpsBsLen = (written + 5) as u16;
    true
}

/// **Parse-only's PPS cache** (`au_parser.cpp:1478-1493`). The plain SPS
/// arm's twin; a PPS needs no rewriting, because its syntax is the same in AVC and
/// SVC.
fn parse_only_write_pps(pPpsBs: &mut SPpsBsInfo, uiPpsId: i32, kpSrcNal: &[u8]) {
    pPpsBs.iPpsId = uiPpsId;
    let iActualLen = actual_len_without_trailing_zeros(kpSrcNal);
    let mut uiLen = iActualLen;
    let iStartDeltaByte = usize::from(
        kpSrcNal.len() >= 3 && kpSrcNal[0] == 0 && kpSrcNal[1] == 0 && kpSrcNal[2] == 1,
    );
    if iStartDeltaByte == 1 {
        pPpsBs.pPpsBsBuf[0] = 0x0;
        uiLen += 1;
    }
    pPpsBs.pPpsBsBuf[iStartDeltaByte..iStartDeltaByte + iActualLen]
        .copy_from_slice(&kpSrcNal[..iActualLen]);
    pPpsBs.uiPpsBsLen = uiLen as u16;
}

/// The "remove final trailing 0 bytes" loop (`au_parser.cpp:325-328`, `:361-364`,
/// `:1176-1179`, `:1482-1485` — four copies, one behaviour), floored at 0 so an
/// all-zero NAL yields a length of zero rather than walking off the front.
fn actual_len_without_trailing_zeros(src: &[u8]) -> usize {
    let mut n = src.len();
    while n > 0 && src[n - 1] == 0 {
        n -= 1;
    }
    n
}

/// **Parse-only's VCL capture** — `au_parser.cpp:324-357` (the
/// slice-extension arm) and `:359-382` (the plain arm).
///
/// What it produces is the NAL the *caller* gets back: escaped bytes, a four-byte
/// start code, and — for a slice-extension NAL — the SVC three-byte header removed
/// and the NAL type rewritten to 1 or 5, so an SVC slice comes out as the AVC slice
/// a plain decoder can read. Returns `(offset into sSavedData, iNalLength)`.
///
/// The rewritten NAL type byte is computed and copied out; the caller's input buffer is
/// left exactly as it was handed in.
fn parse_only_capture_vcl(
    saved: &mut RawDataBuffer,
    kpSrcNal: &[u8],
    bExtensionFlag: bool,
    bIdrFlag: bool,
) -> Option<(usize, i32)> {
    let iActualLen = actual_len_without_trailing_zeros(kpSrcNal);

    if bExtensionFlag {
        // `iCurrStartByte` indexes the NAL header byte: 4 behind `00 00 00 01`, 3
        // behind `00 00 01`. The caller normalises to the three-byte form.
        let iCurrStartByte =
            if kpSrcNal.len() >= 3 && kpSrcNal[0] == 0 && kpSrcNal[1] == 0 && kpSrcNal[2] == 1 {
                3usize
            } else {
                4usize
            };
        let iOffset = iCurrStartByte + 1 + NAL_UNIT_HEADER_EXT_SIZE;
        if iActualLen <= iOffset {
            // Degenerate NAL: there is nothing to capture.
            return None;
        }
        let mut iNalLength = (iActualLen - NAL_UNIT_HEADER_EXT_SIZE) as i32;
        if iCurrStartByte == 3 {
            iNalLength += 1;
        }
        // `:346-351` — the AVC-ification, computed rather than written back.
        let hdr = (kpSrcNal[iCurrStartByte] & 0xE0) | if bIdrFlag { 0x05 } else { 0x01 };
        let iWriteLen = 5 + (iActualLen - iOffset);
        if !saved.wrap_for(iWriteLen) {
            return None;
        }
        let pos = saved.append_raw(&[0x00, 0x00, 0x00, 0x01, hdr]);
        saved.append_raw(&kpSrcNal[iOffset..iActualLen]);
        Some((pos, iNalLength))
    } else {
        let iStartDeltaByte = usize::from(
            kpSrcNal.len() >= 3 && kpSrcNal[0] == 0 && kpSrcNal[1] == 0 && kpSrcNal[2] == 1,
        );
        if iActualLen == 0 {
            return None;
        }
        let iWriteLen = iStartDeltaByte + iActualLen;
        if !saved.wrap_for(iWriteLen) {
            return None;
        }
        let iNalLength = (iActualLen + iStartDeltaByte) as i32;
        let pos = saved.cur();
        if iStartDeltaByte == 1 {
            saved.append_raw(&[0x00]);
        }
        saved.append_raw(&kpSrcNal[..iActualLen]);
        Some((pos, iNalLength))
    }
}

/// Parses the NAL unit header byte, checks parameter set existence, and routes
/// the NAL unit to the appropriate syntactic decoder.
///
/// The payload's identity is an **offset into `sRawData`** (`kiRbspStart`, minted by
/// `RawDataBuffer::append_ebsp_stripped`), and the return is the offset past the
/// consumed headers, or `None` for a rejected NAL.
///
/// `kpSrcNal` is this NAL's **escaped** bytes (`au_parser.cpp:265`), start code included
/// and normalised to the three-byte form. Only the parse-only capture below reads it;
/// the RBSP in `sRawData` is what everything else reads.
pub fn ParseNalHeader(
    pCtx: &mut SWelsDecoderContext,
    pNalUnitHeader: &mut SNalUnitHeader,
    kiRbspStart: usize,
    iSrcRbspLen: i32,
    kpSrcNal: &[u8],
    pConsumedBytes: &mut i32,
) -> Option<usize> {
    let mut iNal = kiRbspStart;
    let mut iNalSize = iSrcRbspLen;

    pNalUnitHeader.eNalUnitType = EWelsNalUnitType::NAL_UNIT_UNSPEC_0;

    // Remove consecutive ZERO bytes at the end of current NAL in reverse order
    let mut iIndex = iSrcRbspLen - 1;
    while iIndex >= 0 {
        if pCtx.sRawData.bytes()[kiRbspStart + iIndex as usize] == 0 {
            iNalSize -= 1;
            *pConsumedBytes += 1;
            iIndex -= 1;
        } else {
            break;
        }
    }

    pNalUnitHeader.uiForbiddenZeroBit = pCtx.sRawData.bytes()[iNal] >> 7;
    if pNalUnitHeader.uiForbiddenZeroBit != 0 {
        pCtx.iErrorCode |= dsBitstreamError;
        return None;
    }

    pNalUnitHeader.uiNalRefIdc = (pCtx.sRawData.bytes()[iNal] >> 5) & 0x03;
    pNalUnitHeader.eNalUnitType = match pCtx.sRawData.bytes()[iNal] & 0x1F {
        0 => EWelsNalUnitType::NAL_UNIT_UNSPEC_0,
        1 => EWelsNalUnitType::NAL_UNIT_CODED_SLICE,
        2 => EWelsNalUnitType::NAL_UNIT_CODED_SLICE_DPA,
        3 => EWelsNalUnitType::NAL_UNIT_CODED_SLICE_DPB,
        4 => EWelsNalUnitType::NAL_UNIT_CODED_SLICE_DPC,
        5 => EWelsNalUnitType::NAL_UNIT_CODED_SLICE_IDR,
        6 => EWelsNalUnitType::NAL_UNIT_SEI,
        7 => EWelsNalUnitType::NAL_UNIT_SPS,
        8 => EWelsNalUnitType::NAL_UNIT_PPS,
        9 => EWelsNalUnitType::NAL_UNIT_AU_DELIMITER,
        10 => EWelsNalUnitType::NAL_UNIT_END_OF_SEQ,
        11 => EWelsNalUnitType::NAL_UNIT_END_OF_STR,
        12 => EWelsNalUnitType::NAL_UNIT_FILLER_DATA,
        13 => EWelsNalUnitType::NAL_UNIT_SPS_EXT,
        14 => EWelsNalUnitType::NAL_UNIT_PREFIX,
        15 => EWelsNalUnitType::NAL_UNIT_SUBSET_SPS,
        19 => EWelsNalUnitType::NAL_UNIT_AUX_CODED_SLICE,
        20 => EWelsNalUnitType::NAL_UNIT_CODED_SLICE_EXT,
        _ => EWelsNalUnitType::NAL_UNIT_UNSPEC_0,
    };
    pCtx.sCurNalHead = *pNalUnitHeader;

    iNal += 1;
    iNalSize -= 1;
    *pConsumedBytes += 1;

    let eType = pNalUnitHeader.eNalUnitType;

    if !(IS_SEI_NAL(eType)
        || IS_SPS_NAL(eType)
        || IS_AU_DELIMITER_NAL(eType)
        || pCtx.sSpsPpsCtx.bSpsExistAheadFlag)
    {
        {
            let stat = &mut pCtx.pDecoderStatistics;
            stat.iSpsNoExistNalNum += 1;
        }
        pCtx.iErrorCode |= dsNoParamSets;
        return None;
    }

    if !(IS_SEI_NAL(eType)
        || IS_PARAM_SETS_NALS(eType)
        || IS_AU_DELIMITER_NAL(eType)
        || pCtx.sSpsPpsCtx.bPpsExistAheadFlag)
    {
        {
            let stat = &mut pCtx.pDecoderStatistics;
            stat.iPpsNoExistNalNum += 1;
        }
        pCtx.iErrorCode |= dsNoParamSets;
        return None;
    }

    if (IS_VCL_NAL_AVC_BASE(eType)
        && !(pCtx.sSpsPpsCtx.bSpsExistAheadFlag || pCtx.sSpsPpsCtx.bPpsExistAheadFlag))
        || (IS_NEW_INTRODUCED_SVC_NAL(eType)
            && !(pCtx.sSpsPpsCtx.bSpsExistAheadFlag
                || pCtx.sSpsPpsCtx.bSubspsExistAheadFlag
                || pCtx.sSpsPpsCtx.bPpsExistAheadFlag))
    {
        {
            let stat = &mut pCtx.pDecoderStatistics;
            stat.iSubSpsNoExistNalNum += 1;
        }
        pCtx.iErrorCode |= dsNoParamSets;
        return None;
    }

    match eType {
        EWelsNalUnitType::NAL_UNIT_AU_DELIMITER | EWelsNalUnitType::NAL_UNIT_SEI => {
            mark_au_ready(pCtx);
        }

        EWelsNalUnitType::NAL_UNIT_PREFIX => {
            // The prefix NAL is a field of the context, not a node of the access unit.
            macro_rules! pCurNal {
                () => {
                    pCtx.sSpsPpsCtx.sPrefixNal
                };
            }
            pCurNal!().uiTimeStamp = pCtx.uiTimeStamp;

            if iNalSize < NAL_UNIT_HEADER_EXT_SIZE as i32 {
                mark_au_ready(pCtx);
                pCurNal!().sNalData.sPrefixNal.bPrefixNalCorrectFlag = false;
                pCtx.iErrorCode |= dsBitstreamError;
                return None;
            }

            let Some(hdr_slice) = pCtx
                .sRawData
                .bytes()
                .get(iNal..iNal + NAL_UNIT_HEADER_EXT_SIZE)
            else {
                mark_au_ready(pCtx);
                pCurNal!().sNalData.sPrefixNal.bPrefixNalCorrectFlag = false;
                pCtx.iErrorCode |= dsBitstreamError;
                return None;
            };
            let hdr: [u8; NAL_UNIT_HEADER_EXT_SIZE] = [hdr_slice[0], hdr_slice[1], hdr_slice[2]];
            DecodeNalHeaderExt(&mut pCurNal!(), &hdr);
            if pCurNal!().sNalHeaderExt.uiQualityId != 0
                || pCurNal!().sNalHeaderExt.bUseRefBasePicFlag
            {
                mark_au_ready(pCtx);
                pCurNal!().sNalData.sPrefixNal.bPrefixNalCorrectFlag = false;
                pCtx.iErrorCode |= dsBitstreamError;
                return None;
            }

            iNal += NAL_UNIT_HEADER_EXT_SIZE;
            iNalSize -= NAL_UNIT_HEADER_EXT_SIZE as i32;
            *pConsumedBytes += NAL_UNIT_HEADER_EXT_SIZE as i32;

            pCurNal!().sNalHeaderExt.sNalUnitHeader.uiForbiddenZeroBit =
                pNalUnitHeader.uiForbiddenZeroBit;
            pCurNal!().sNalHeaderExt.sNalUnitHeader.uiNalRefIdc = pNalUnitHeader.uiNalRefIdc;
            pCurNal!().sNalHeaderExt.sNalUnitHeader.eNalUnitType = pNalUnitHeader.eNalUnitType;

            if pNalUnitHeader.uiNalRefIdc != 0 {
                let iBitSize = rbsp_bit_size(pCtx.sRawData.bytes(), iNal, iNalSize);
                let iErr = DecInitBits(&mut pCtx.sBs, &pCtx.sRawData, iNal, iBitSize);
                if iErr != ERR_NONE {
                    pCtx.iErrorCode |= dsBitstreamError;
                    return None;
                }
                // The cursor travels as a value and is written back.
                let (start, mut cursor) = (pCtx.sBs.start, pCtx.sBs.cursor);
                ParsePrefixNalUnit(pCtx, start, &mut cursor);
                pCtx.sBs.cursor = cursor;
            }
            pCurNal!().sNalData.sPrefixNal.bPrefixNalCorrectFlag = true;
        }

        // `case NAL_UNIT_CODED_SLICE_EXT: bExtensionFlag = true;` falls through into
        // the shared slice body, so all three NAL types run the same code and an SVC
        // slice-extension NAL reaches ParseSliceHeaderSyntaxs with the flag set.
        EWelsNalUnitType::NAL_UNIT_CODED_SLICE_EXT
        | EWelsNalUnitType::NAL_UNIT_CODED_SLICE
        | EWelsNalUnitType::NAL_UNIT_CODED_SLICE_IDR => {
            let bExtensionFlag = eType == EWelsNalUnitType::NAL_UNIT_CODED_SLICE_EXT;

            let Some(cur_idx) = cur_au(&mut pCtx.access_unit).and_then(MemGetNextNal) else {
                pCtx.iErrorCode |= dsOutOfMemory;
                return None;
            };
            let uiTimeStamp = pCtx.uiTimeStamp;
            if let Some(nal) = cur_au(&mut pCtx.access_unit).and_then(|au| au.node_mut(cur_idx)) {
                nal.uiTimeStamp = uiTimeStamp;
                nal.sNalHeaderExt.sNalUnitHeader.uiForbiddenZeroBit =
                    pNalUnitHeader.uiForbiddenZeroBit;
                nal.sNalHeaderExt.sNalUnitHeader.uiNalRefIdc = pNalUnitHeader.uiNalRefIdc;
                nal.sNalHeaderExt.sNalUnitHeader.eNalUnitType = pNalUnitHeader.eNalUnitType;
            }

            let uiAvailNalNum = match cur_au(&mut pCtx.access_unit) {
                Some(au) => au.uiAvailUnitsNum,
                None => 0,
            };

            if bExtensionFlag {
                if iNalSize < NAL_UNIT_HEADER_EXT_SIZE as i32 {
                    discard_nal_and_close_au(pCtx, uiAvailNalNum);
                    pCtx.iErrorCode |= dsBitstreamError;
                    return None;
                }

                let Some(hdr_slice) = pCtx
                    .sRawData
                    .bytes()
                    .get(iNal..iNal + NAL_UNIT_HEADER_EXT_SIZE)
                else {
                    discard_nal_and_close_au(pCtx, uiAvailNalNum);
                    pCtx.iErrorCode |= dsBitstreamError;
                    return None;
                };
                let hdr: [u8; NAL_UNIT_HEADER_EXT_SIZE] =
                    [hdr_slice[0], hdr_slice[1], hdr_slice[2]];
                let (qid, base_pic) = {
                    let nal = cur_au(&mut pCtx.access_unit).and_then(|au| au.node_mut(cur_idx))?;
                    DecodeNalHeaderExt(nal, &hdr);
                    (
                        nal.sNalHeaderExt.uiQualityId,
                        nal.sNalHeaderExt.bUseRefBasePicFlag,
                    )
                };
                if qid != 0 || base_pic {
                    // MGS not supported.
                    discard_nal_and_close_au(pCtx, uiAvailNalNum);
                    pCtx.iErrorCode |= dsBitstreamError;
                    return None;
                }
                iNal += NAL_UNIT_HEADER_EXT_SIZE;
                iNalSize -= NAL_UNIT_HEADER_EXT_SIZE as i32;
                *pConsumedBytes += NAL_UNIT_HEADER_EXT_SIZE as i32;

                // `au_parser.cpp:324-357` — the parse-only capture.
                if pCtx.pParam.bParseOnly {
                    let captured = parse_only_capture_vcl(
                        &mut pCtx.sSavedData,
                        kpSrcNal,
                        true,
                        cur_au(&mut pCtx.access_unit)
                            .and_then(|au| au.node(cur_idx))
                            .is_some_and(|nal| nal.sNalHeaderExt.bIdrFlag),
                    );
                    if let Some((iNalPos, iNalLength)) = captured {
                        if let Some(nal) =
                            cur_au(&mut pCtx.access_unit).and_then(|au| au.node_mut(cur_idx))
                        {
                            nal.sNalData.sVclNal.iNalPos = iNalPos;
                            nal.sNalData.sVclNal.iNalLength = iNalLength;
                        }
                    }
                }
            } else {
                // `au_parser.cpp:359-382` — the plain arm's capture, before the
                // prefix-NAL prefetch.
                if pCtx.pParam.bParseOnly {
                    let captured =
                        parse_only_capture_vcl(&mut pCtx.sSavedData, kpSrcNal, false, false);
                    if let Some((iNalPos, iNalLength)) = captured {
                        if let Some(nal) =
                            cur_au(&mut pCtx.access_unit).and_then(|au| au.node_mut(cur_idx))
                        {
                            nal.sNalData.sVclNal.iNalPos = iNalPos;
                            nal.sNalData.sVclNal.iNalLength = iNalLength;
                        }
                    }
                }

                if pCtx
                    .sSpsPpsCtx
                    .sPrefixNal
                    .sNalHeaderExt
                    .sNalUnitHeader
                    .eNalUnitType
                    == EWelsNalUnitType::NAL_UNIT_PREFIX
                {
                    if pCtx
                        .sSpsPpsCtx
                        .sPrefixNal
                        .sNalData
                        .sPrefixNal
                        .bPrefixNalCorrectFlag
                    {
                        let prefix = pCtx.sSpsPpsCtx.sPrefixNal.clone();
                        if let Some(dst) =
                            cur_au(&mut pCtx.access_unit).and_then(|au| au.node_mut(cur_idx))
                        {
                            prefetch_nal_header_ext(dst, &prefix);
                        }
                    }
                }

                // SHOULD update this flag for AVC if no prefix NAL.
                if let Some(nal) = cur_au(&mut pCtx.access_unit).and_then(|au| au.node_mut(cur_idx))
                {
                    nal.sNalHeaderExt.bIdrFlag =
                        eType == EWelsNalUnitType::NAL_UNIT_CODED_SLICE_IDR;
                    nal.sNalHeaderExt.bNoInterLayerPredFlag = true;
                }
            }

            let iBitSize = rbsp_bit_size(pCtx.sRawData.bytes(), iNal, iNalSize);
            // `MemGetNextNal` post-increments, so the node it handed back is the last
            // available one.
            let last = (uiAvailNalNum - 1) as usize;
            debug_assert_eq!(last, cur_idx);
            let iErr = {
                let nal = cur_au(&mut pCtx.access_unit).and_then(|au| au.node_mut(last))?;
                let pBs = &mut nal.sNalData.sVclNal.sSliceBitsRead;
                DecInitBits(pBs, &pCtx.sRawData, iNal, iBitSize)
            };
            if iErr != ERR_NONE {
                discard_nal_and_close_au(pCtx, uiAvailNalNum);
                pCtx.iErrorCode |= dsBitstreamError;
                return None;
            }

            // The cursor is written back **into the NAL's own reader**, where the slice's
            // bit position lives and where the slice-data parse picks it up — not into
            // `pCtx.sBs`, which is the non-VCL parser's.
            let (start, mut cursor) = cur_au(&mut pCtx.access_unit)
                .and_then(|au| au.node(last))
                .map(|nal| {
                    let r = &nal.sNalData.sVclNal.sSliceBitsRead;
                    (r.start, r.cursor)
                })?;
            let iErr = crate::decoder::decoder_core::ParseSliceHeaderSyntaxs(
                pCtx,
                start,
                &mut cursor,
                bExtensionFlag,
            );
            if let Some(nal) = cur_au(&mut pCtx.access_unit).and_then(|au| au.node_mut(last)) {
                nal.sNalData.sVclNal.sSliceBitsRead.cursor = cursor;
            }
            if iErr != ERR_NONE {
                let bIdr = cur_au(&mut pCtx.access_unit)
                    .and_then(|au| au.node(cur_idx))
                    .is_some_and(|nal| nal.sNalHeaderExt.bIdrFlag);
                if uiAvailNalNum == 1 && bIdr {
                    crate::decoder::decoder_core::ResetActiveSPSForEachLayer(pCtx);
                }
                discard_nal_and_close_au(pCtx, uiAvailNalNum);
                pCtx.iErrorCode |= dsBitstreamError;
                return None;
            }

            let last_sps_ref = cur_au(&mut pCtx.access_unit)
                .and_then(|au| au.node(last))
                .and_then(|nal| nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader.sps_ref);
            let p_last_sps = sps_ref_of(&pCtx.sSpsPpsCtx, last_sps_ref);

            let new_seq = |pCtx: &SWelsDecoderContext| -> bool {
                match pCtx.access_unit.as_deref().and_then(|au| au.node(cur_idx)) {
                    Some(cur) => CheckNextAuNewSeq(&pCtx.sSpsPpsCtx, cur, p_last_sps),
                    None => false,
                }
            };
            if uiAvailNalNum == 1 && new_seq(pCtx) {
                crate::decoder::decoder_core::ResetActiveSPSForEachLayer(pCtx);
            }
            if uiAvailNalNum > 1 {
                let prev = (uiAvailNalNum - 2) as usize;
                let boundary = {
                    let au = pCtx.access_unit.as_deref()?;
                    match (au.node(last), au.node(prev)) {
                        (Some(l), Some(pv)) => {
                            CheckAccessUnitBoundary(&pCtx.sSpsPpsCtx, l, pv, p_last_sps)
                        }
                        _ => return None,
                    }
                };
                if boundary {
                    if let Some(au) = cur_au(&mut pCtx.access_unit) {
                        au.uiEndPos = uiAvailNalNum - 2;
                    }
                    pCtx.bAuReadyFlag = true;
                    pCtx.bNextNewSeqBegin = new_seq(pCtx);
                }
            }
        }

        _ => {}
    }

    Some(iNal)
}

/// Evaluates whether two consecutive VCL NAL units belong to different Access Units.
pub fn CheckAccessUnitBoundaryExt(
    kpSps: Option<&SSps>,
    pLastNalHdrExt: &SNalUnitHeaderExt,
    pCurNalHeaderExt: &SNalUnitHeaderExt,
    pLastSliceHeader: &SSliceHeader,
    pCurSliceHeader: &SSliceHeader,
) -> bool {
    // Subclause 7.1.4.1.1 temporal_id
    if pLastNalHdrExt.uiTemporalId != pCurNalHeaderExt.uiTemporalId {
        return true;
    }
    // Subclause 7.4.1.2.5
    if pLastSliceHeader.iRedundantPicCnt > pCurSliceHeader.iRedundantPicCnt {
        return true;
    }
    // Subclause G.7.4.1.2.4
    if pLastNalHdrExt.uiDependencyId > pCurNalHeaderExt.uiDependencyId {
        return true;
    }
    if pLastNalHdrExt.uiQualityId > pCurNalHeaderExt.uiQualityId {
        return true;
    }
    // Subclause 7.4.1.2.4
    if pLastSliceHeader.iFrameNum != pCurSliceHeader.iFrameNum {
        return true;
    }
    if pLastSliceHeader.iPpsId != pCurSliceHeader.iPpsId {
        return true;
    }
    if pLastSliceHeader.sps_ref.is_some() && pCurSliceHeader.sps_ref.is_some() {
        // `sps_ref` carries which buffer it indexes, so an SPS and a subset SPS with
        // the same id compare unequal.
        if pLastSliceHeader.sps_ref != pCurSliceHeader.sps_ref {
            return true;
        }
    }
    if pLastSliceHeader.bFieldPicFlag != pCurSliceHeader.bFieldPicFlag {
        return true;
    }
    if pLastSliceHeader.bBottomFiledFlag != pCurSliceHeader.bBottomFiledFlag {
        return true;
    }
    if (pLastNalHdrExt.sNalUnitHeader.uiNalRefIdc != NRI_PRI_LOWEST)
        != (pCurNalHeaderExt.sNalUnitHeader.uiNalRefIdc != NRI_PRI_LOWEST)
    {
        return true;
    }
    if pLastNalHdrExt.bIdrFlag != pCurNalHeaderExt.bIdrFlag {
        return true;
    }
    if pCurNalHeaderExt.bIdrFlag {
        if pLastSliceHeader.uiIdrPicId != pCurSliceHeader.uiIdrPicId {
            return true;
        }
    }
    if let Some(kpSps) = kpSps {
        if kpSps.uiPocType == 0 {
            if pLastSliceHeader.iPicOrderCntLsb != pCurSliceHeader.iPicOrderCntLsb {
                return true;
            }
            if pLastSliceHeader.iDeltaPicOrderCntBottom != pCurSliceHeader.iDeltaPicOrderCntBottom {
                return true;
            }
        } else if kpSps.uiPocType == 1 {
            if pLastSliceHeader.iDeltaPicOrderCnt[0] != pCurSliceHeader.iDeltaPicOrderCnt[0] {
                return true;
            }
            if pLastSliceHeader.iDeltaPicOrderCnt[1] != pCurSliceHeader.iDeltaPicOrderCnt[1] {
                return true;
            }
        }
    }
    false
}

/// Evaluates whether the current NAL begins a new picture / Access Unit boundary.
pub fn CheckAccessUnitBoundary(
    spsPps: &SWelsDecoderSpsPpsCTX,
    kpCurNal: &SNalUnit,
    kpLastNal: &SNalUnit,
    kpSpsRef: Option<SpsRef>,
) -> bool {
    let kpLastNalHeaderExt = &kpLastNal.sNalHeaderExt;
    let kpCurNalHeaderExt = &kpCurNal.sNalHeaderExt;
    let kpLastSliceHeader = &kpLastNal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader;
    let kpCurSliceHeader = &kpCurNal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader;

    let dep_id = kpCurNalHeaderExt.uiDependencyId as usize;
    if dep_id < MAX_LAYER_NUM {
        let active_sps = spsPps.pActiveLayerSps[dep_id];
        if active_sps.is_some() && active_sps != kpSpsRef {
            return true;
        }
    }

    if kpLastNalHeaderExt.uiTemporalId != kpCurNalHeaderExt.uiTemporalId {
        return true;
    }
    if kpLastSliceHeader.iFrameNum != kpCurSliceHeader.iFrameNum {
        return true;
    }
    if kpLastSliceHeader.iRedundantPicCnt > kpCurSliceHeader.iRedundantPicCnt {
        return true;
    }
    if kpLastNalHeaderExt.uiDependencyId > kpCurNalHeaderExt.uiDependencyId {
        return true;
    }
    if kpLastNalHeaderExt.uiDependencyId == kpCurNalHeaderExt.uiDependencyId
        && kpLastSliceHeader.iPpsId != kpCurSliceHeader.iPpsId
    {
        return true;
    }
    if kpLastSliceHeader.bFieldPicFlag != kpCurSliceHeader.bFieldPicFlag {
        return true;
    }
    if kpLastSliceHeader.bBottomFiledFlag != kpCurSliceHeader.bBottomFiledFlag {
        return true;
    }
    if (kpLastNalHeaderExt.sNalUnitHeader.uiNalRefIdc != NRI_PRI_LOWEST)
        != (kpCurNalHeaderExt.sNalUnitHeader.uiNalRefIdc != NRI_PRI_LOWEST)
    {
        return true;
    }
    if kpLastNalHeaderExt.bIdrFlag != kpCurNalHeaderExt.bIdrFlag {
        return true;
    }
    if kpCurNalHeaderExt.bIdrFlag {
        if kpLastSliceHeader.uiIdrPicId != kpCurSliceHeader.uiIdrPicId {
            return true;
        }
    }
    if let Some(kpSps) = sps_of(spsPps, kpSpsRef) {
        if kpSps.uiPocType == 0 {
            if kpLastSliceHeader.iPicOrderCntLsb != kpCurSliceHeader.iPicOrderCntLsb {
                return true;
            }
            if kpLastSliceHeader.iDeltaPicOrderCntBottom != kpCurSliceHeader.iDeltaPicOrderCntBottom
            {
                return true;
            }
        } else if kpSps.uiPocType == 1 {
            if kpLastSliceHeader.iDeltaPicOrderCnt[0] != kpCurSliceHeader.iDeltaPicOrderCnt[0] {
                return true;
            }
            if kpLastSliceHeader.iDeltaPicOrderCnt[1] != kpCurSliceHeader.iDeltaPicOrderCnt[1] {
                return true;
            }
        }
    }

    false
}

/// Checks whether the current NAL begins a brand-new coded video sequence.
pub fn CheckNextAuNewSeq(
    spsPps: &SWelsDecoderSpsPpsCTX,
    kpCurNal: &SNalUnit,
    kpSpsRef: Option<SpsRef>,
) -> bool {
    let kpCurNalHeaderExt = &kpCurNal.sNalHeaderExt;
    let dep_id = kpCurNalHeaderExt.uiDependencyId as usize;
    if dep_id < MAX_LAYER_NUM {
        let active_sps = spsPps.pActiveLayerSps[dep_id];
        if active_sps.is_some() && active_sps != kpSpsRef {
            return true;
        }
    }
    if kpCurNalHeaderExt.bIdrFlag {
        return true;
    }
    false
}

/// Dispatches non-VCL NAL units (SPS, Subset SPS, PPS, SEI) to syntax parsers.
///
/// `kiRbspStart` is the payload's offset into `sRawData`. `kpSrcNal`'s only readers
/// are the parse-only SPS/PPS bitstream caches (`au_parser.cpp:1168-1200`,
/// `:1480-1492`).
pub fn ParseNonVclNal(
    pCtx: &mut SWelsDecoderContext,
    kiRbspStart: usize,
    kiSrcLen: i32,
    kpSrcNal: &[u8],
) -> i32 {
    if kiSrcLen <= 0 {
        return ERR_NONE;
    }

    let pBs = &mut pCtx.sBs;
    let iBitSize = rbsp_bit_size(pCtx.sRawData.bytes(), kiRbspStart, kiSrcLen);
    let eNalType = pCtx.sCurNalHead.eNalUnitType;
    let mut iPicWidth = 0;
    let mut iPicHeight = 0;
    let mut iErr = ERR_NONE;

    match eNalType {
        EWelsNalUnitType::NAL_UNIT_SPS | EWelsNalUnitType::NAL_UNIT_SUBSET_SPS => {
            if iBitSize <= 1 {
                if pCtx.pParam.eEcActiveIdc == ERROR_CON_IDC::ERROR_CON_DISABLE {
                    pCtx.iErrorCode |= dsNoParamSets;
                } else {
                    pCtx.iErrorCode |= dsBitstreamError;
                }
                return ERR_INVALID_PARAMETERS;
            }
            iErr = DecInitBits(pBs, &pCtx.sRawData, kiRbspStart, iBitSize);
            if iErr != ERR_NONE {
                if pCtx.pParam.eEcActiveIdc == ERROR_CON_IDC::ERROR_CON_DISABLE {
                    pCtx.iErrorCode |= dsNoParamSets;
                } else {
                    pCtx.iErrorCode |= dsBitstreamError;
                }
                return iErr;
            }
            let (start, mut cursor) = (pBs.start, pBs.cursor);
            {
                iErr = ParseSps(
                    pCtx,
                    start,
                    &mut cursor,
                    kpSrcNal,
                    &mut iPicWidth,
                    &mut iPicHeight,
                );
            }
            pCtx.sBs.cursor = cursor;
            if iErr != ERR_NONE {
                if pCtx.pParam.eEcActiveIdc == ERROR_CON_IDC::ERROR_CON_DISABLE {
                    pCtx.iErrorCode |= dsNoParamSets;
                } else {
                    pCtx.iErrorCode |= dsBitstreamError;
                }
                return iErr;
            }
        }

        EWelsNalUnitType::NAL_UNIT_PPS => {
            if iBitSize <= 1 {
                if pCtx.pParam.eEcActiveIdc == ERROR_CON_IDC::ERROR_CON_DISABLE {
                    pCtx.iErrorCode |= dsNoParamSets;
                } else {
                    pCtx.iErrorCode |= dsBitstreamError;
                }
                return ERR_INVALID_PARAMETERS;
            }
            iErr = DecInitBits(pBs, &pCtx.sRawData, kiRbspStart, iBitSize);
            if iErr != ERR_NONE {
                if pCtx.pParam.eEcActiveIdc == ERROR_CON_IDC::ERROR_CON_DISABLE {
                    pCtx.iErrorCode |= dsNoParamSets;
                } else {
                    pCtx.iErrorCode |= dsBitstreamError;
                }
                return iErr;
            }
            let (start, mut cursor) = (pBs.start, pBs.cursor);
            {
                iErr = ParsePps(pCtx, start, &mut cursor, kpSrcNal);
            }
            pCtx.sBs.cursor = cursor;
            if iErr != ERR_NONE {
                if pCtx.pParam.eEcActiveIdc == ERROR_CON_IDC::ERROR_CON_DISABLE {
                    pCtx.iErrorCode |= dsNoParamSets;
                } else {
                    pCtx.iErrorCode |= dsBitstreamError;
                }
                return iErr;
            }
            pCtx.sSpsPpsCtx.bPpsExistAheadFlag = true;
        }

        EWelsNalUnitType::NAL_UNIT_SEI => {
            // Reserved SEI parser hook
        }

        _ => {}
    }

    iErr
}

/// Parses reference base picture marking syntax for SVC temporal/spatial reference layers.
pub fn ParseRefBasePicMarking(
    buf: &[u8],
    pBs: &mut BsCursor,
    pRefBasePicMarking: &mut SRefBasePicMarking,
) -> i32 {
    let mut uiCode: u32 = 0;
    if BsGetOneBit(buf, pBs, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    let kbAdaptiveMarkingModeFlag = uiCode != 0;
    pRefBasePicMarking.bAdaptiveRefBasePicMarkingModeFlag = kbAdaptiveMarkingModeFlag;

    if kbAdaptiveMarkingModeFlag {
        let mmco_base = pRefBasePicMarking.mmco_base_mut();
        let mut iIdx = 0;
        loop {
            if BsGetUe(buf, pBs, &mut uiCode) != ERR_NONE as u32 {
                return ERR_INVALID_PARAMETERS;
            }
            let kuiMmco = uiCode;
            mmco_base[iIdx].uiMmcoType = kuiMmco;

            if kuiMmco == MMCO_END {
                break;
            }
            if kuiMmco == MMCO_SHORT2UNUSED {
                if BsGetUe(buf, pBs, &mut uiCode) != ERR_NONE as u32 {
                    return ERR_INVALID_PARAMETERS;
                }
                mmco_base[iIdx].uiDiffOfPicNums = 1 + uiCode;
                mmco_base[iIdx].iShortFrameNum = 0;
            } else if kuiMmco == MMCO_LONG2UNUSED {
                if BsGetUe(buf, pBs, &mut uiCode) != ERR_NONE as u32 {
                    return ERR_INVALID_PARAMETERS;
                }
                mmco_base[iIdx].uiLongTermPicNum = uiCode;
            }
            iIdx += 1;
            if iIdx >= MAX_MMCO_COUNT {
                break;
            }
        }
    }
    ERR_NONE
}

/// Parses prefix NAL unit syntax elements (NAL type 14).
pub fn ParsePrefixNalUnit(
    pCtx: &mut SWelsDecoderContext,
    kiRbspStart: usize,
    pBs: &mut BsCursor,
) -> i32 {
    let buf = pCtx.sRawData.window_from(kiRbspStart);
    let pCurNal = &mut pCtx.sSpsPpsCtx.sPrefixNal;
    let mut uiCode: u32 = 0;

    if pCurNal.sNalHeaderExt.sNalUnitHeader.uiNalRefIdc != 0 {
        let head_ext = &pCurNal.sNalHeaderExt;
        let sPrefixNal = &mut pCurNal.sNalData.sPrefixNal;

        if BsGetOneBit(buf, pBs, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        sPrefixNal.bStoreRefBasePicFlag = uiCode != 0;

        if (head_ext.bUseRefBasePicFlag || sPrefixNal.bStoreRefBasePicFlag) && !head_ext.bIdrFlag {
            if ParseRefBasePicMarking(buf, pBs, &mut sPrefixNal.sRefPicBaseMarking) != ERR_NONE {
                return ERR_INVALID_PARAMETERS;
            }
        }

        if BsGetOneBit(buf, pBs, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        sPrefixNal.bPrefixNalUnitAdditionalExtFlag = uiCode != 0;

        if sPrefixNal.bPrefixNalUnitAdditionalExtFlag {
            if BsGetOneBit(buf, pBs, &mut uiCode) != ERR_NONE as u32 {
                return ERR_INVALID_PARAMETERS;
            }
            sPrefixNal.bPrefixNalUnitExtFlag = uiCode != 0;
        }
    }
    ERR_NONE
}

/// Decodes the SVC extension syntax block within a Subset SPS (`SSubsetSps`).
pub fn DecodeSpsSvcExt(pSpsExt: &mut SSubsetSps, buf: &[u8], pBs: &mut BsCursor) -> i32 {
    let pExt = &mut pSpsExt.sSpsSvcExt;
    let mut uiCode: u32 = 0;
    let mut iCode: i32 = 0;

    if BsGetOneBit(buf, pBs, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pExt.bInterLayerDeblockingFilterCtrlPresentFlag = uiCode != 0;

    if BsGetBits(buf, pBs, 2, &mut uiCode) != ERR_NONE {
        return ERR_INVALID_PARAMETERS;
    }
    pExt.uiExtendedSpatialScalability = uiCode as u8;
    if pExt.uiExtendedSpatialScalability > 2 {
        return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_INVALID_ESS);
    }

    pExt.uiChromaPhaseXPlus1Flag = 0;
    pExt.uiChromaPhaseYPlus1 = 1;

    if BsGetOneBit(buf, pBs, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pExt.uiChromaPhaseXPlus1Flag = uiCode as u8;

    if BsGetBits(buf, pBs, 2, &mut uiCode) != ERR_NONE {
        return ERR_INVALID_PARAMETERS;
    }
    pExt.uiChromaPhaseYPlus1 = uiCode as u8;

    pExt.uiSeqRefLayerChromaPhaseXPlus1Flag = pExt.uiChromaPhaseXPlus1Flag;
    pExt.uiSeqRefLayerChromaPhaseYPlus1 = pExt.uiChromaPhaseYPlus1;
    pExt.sSeqScaledRefLayer = SPosOffset::default();

    if pExt.uiExtendedSpatialScalability == 1 {
        if BsGetOneBit(buf, pBs, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pExt.uiSeqRefLayerChromaPhaseXPlus1Flag = uiCode as u8;

        if BsGetBits(buf, pBs, 2, &mut uiCode) != ERR_NONE {
            return ERR_INVALID_PARAMETERS;
        }
        pExt.uiSeqRefLayerChromaPhaseYPlus1 = uiCode as u8;

        if BsGetSe(buf, pBs, &mut iCode) != ERR_NONE {
            return ERR_INVALID_PARAMETERS;
        }
        pExt.sSeqScaledRefLayer.iLeftOffset = iCode;

        if BsGetSe(buf, pBs, &mut iCode) != ERR_NONE {
            return ERR_INVALID_PARAMETERS;
        }
        pExt.sSeqScaledRefLayer.iTopOffset = iCode;

        if BsGetSe(buf, pBs, &mut iCode) != ERR_NONE {
            return ERR_INVALID_PARAMETERS;
        }
        pExt.sSeqScaledRefLayer.iRightOffset = iCode;

        if BsGetSe(buf, pBs, &mut iCode) != ERR_NONE {
            return ERR_INVALID_PARAMETERS;
        }
        pExt.sSeqScaledRefLayer.iBottomOffset = iCode;
    }

    if BsGetOneBit(buf, pBs, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pExt.bSeqTCoeffLevelPredFlag = uiCode != 0;
    pExt.bAdaptiveTCoeffLevelPredFlag = false;
    if pExt.bSeqTCoeffLevelPredFlag {
        if BsGetOneBit(buf, pBs, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pExt.bAdaptiveTCoeffLevelPredFlag = uiCode != 0;
    }

    if BsGetOneBit(buf, pBs, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pExt.bSliceHeaderRestrictionFlag = uiCode != 0;

    ERR_NONE
}

/// Maps H.264 level indices to the static global lookup table [`g_ksLevelLimits`].
pub fn GetLevelLimits(iLevelIdx: i32, bConstraint3: bool) -> Option<&'static SLevelLimits> {
    match iLevelIdx {
        9 => Some(&g_ksLevelLimits[1]),
        10 => Some(&g_ksLevelLimits[0]),
        11 => {
            if bConstraint3 {
                Some(&g_ksLevelLimits[1])
            } else {
                Some(&g_ksLevelLimits[2])
            }
        }
        12 => Some(&g_ksLevelLimits[3]),
        13 => Some(&g_ksLevelLimits[4]),
        20 => Some(&g_ksLevelLimits[5]),
        21 => Some(&g_ksLevelLimits[6]),
        22 => Some(&g_ksLevelLimits[7]),
        30 => Some(&g_ksLevelLimits[8]),
        31 => Some(&g_ksLevelLimits[9]),
        32 => Some(&g_ksLevelLimits[10]),
        40 => Some(&g_ksLevelLimits[11]),
        41 => Some(&g_ksLevelLimits[12]),
        42 => Some(&g_ksLevelLimits[13]),
        50 => Some(&g_ksLevelLimits[14]),
        51 => Some(&g_ksLevelLimits[15]),
        52 => Some(&g_ksLevelLimits[16]),
        _ => None,
    }
}

/// Checks whether an SPS is actively in use by any layer context.
pub fn CheckSpsActive(
    pCtx: &mut SWelsDecoderContext,
    r: Option<SpsRef>,
    bUseSubsetFlag: bool,
) -> bool {
    for i in 0..MAX_LAYER_NUM {
        if pCtx.sSpsPpsCtx.pActiveLayerSps[i] == r && r.is_some() {
            return true;
        }
    }
    let Some(pSps) = sps_of(&pCtx.sSpsPpsCtx, r) else {
        return false;
    };
    let (iSpsId, iMbWidth, iMbHeight) = (pSps.iSpsId, pSps.iMbWidth, pSps.iMbHeight);
    let sps_id = iSpsId as usize;
    if sps_id >= MAX_SPS_COUNT {
        return false;
    }

    let avail = if bUseSubsetFlag {
        pCtx.sSpsPpsCtx.bSubspsAvailFlags[sps_id]
    } else {
        pCtx.sSpsPpsCtx.bSpsAvailFlags[sps_id]
    };
    if iMbWidth > 0 && iMbHeight > 0 && avail {
        if pCtx.iTotalNumMbRec > 0 {
            return true;
        }
        if let Some(pCurAu) = cur_au(&mut pCtx.access_unit) {
            let iNum = pCurAu.uiAvailUnitsNum as usize;
            for i in 0..iNum {
                let Some(pNalUnit) = pCurAu.node(i) else {
                    continue;
                };
                if pNalUnit.sNalData.sVclNal.bSliceHeaderExtFlag != bUseSubsetFlag {
                    continue;
                }
                let next = sps_of(
                    &pCtx.sSpsPpsCtx,
                    pNalUnit
                        .sNalData
                        .sVclNal
                        .sSliceHeaderExt
                        .sSliceHeader
                        .sps_ref,
                );
                if next.is_some_and(|n| n.iSpsId == iSpsId) {
                    return true;
                }
            }
        }
    }
    false
}

/// Parses Sequence Parameter Sets (SPS and Subset SPS).
pub fn ParseSps(
    pCtx: &mut SWelsDecoderContext,
    kiRbspStart: usize,
    pBsAux: &mut BsCursor,
    kpSrcNal: &[u8],
    pPicWidth: &mut i32,
    pPicHeight: &mut i32,
) -> i32 {
    let buf = pCtx.sRawData.window_from(kiRbspStart);

    let mut sTempSubsetSps = SSubsetSps::default();
    let pSubsetSps = &mut sTempSubsetSps;

    let kbUseSubsetFlag = IS_SUBSET_SPS_NAL(pCtx.sCurNalHead.eNalUnitType);

    let mut uiCode: u32 = 0;
    let mut iCode: i32 = 0;
    let mut bConstraintSetFlags = [false; 6];

    if BsGetBits(buf, pBsAux, 8, &mut uiCode) != ERR_NONE {
        return ERR_INVALID_PARAMETERS;
    }
    let uiProfileIdc = uiCode as u8;

    if uiProfileIdc != PRO_BASELINE
        && uiProfileIdc != PRO_MAIN
        && uiProfileIdc != PRO_SCALABLE_BASELINE
        && uiProfileIdc != PRO_SCALABLE_HIGH
        && uiProfileIdc != PRO_EXTENDED
        && uiProfileIdc != PRO_HIGH
    {
        // **`ERR_NONE` on purpose** (`au_parser.cpp:947` returns `false` here, which is
        // 0): an unsupported `profile_idc` raises no `dsNoParamSets`/`dsBitstreamError`
        // and leaves the SPS unstored.
        return ERR_NONE;
    }

    for i in 0..6 {
        if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        bConstraintSetFlags[i] = uiCode != 0;
    }

    if BsGetBits(buf, pBsAux, 2, &mut uiCode) != ERR_NONE {
        return ERR_INVALID_PARAMETERS;
    }
    if BsGetBits(buf, pBsAux, 8, &mut uiCode) != ERR_NONE {
        return ERR_INVALID_PARAMETERS;
    }
    let uiLevelIdc = uiCode as u8;

    if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    if uiCode >= MAX_SPS_COUNT as u32 {
        return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_SPS_ID_OVERFLOW);
    }
    let iSpsId = uiCode as i32;

    // An unrecognized level is `ERR_INFO_UNSUPPORTED_NON_BASELINE`; the row the lookup
    // finds is not stored.
    if GetLevelLimits(uiLevelIdc as i32, bConstraintSetFlags[3]).is_none() {
        return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_UNSUPPORTED_NON_BASELINE);
    }

    pSubsetSps.sSps.uiChromaFormatIdc = 1;
    pSubsetSps.sSps.uiChromaArrayType = 1;
    pSubsetSps.sSps.uiProfileIdc = uiProfileIdc;
    pSubsetSps.sSps.bLevel1b = uiLevelIdc == 11 && bConstraintSetFlags[3];
    pSubsetSps.sSps.uiLevelIdc = uiLevelIdc;
    pSubsetSps.sSps.iSpsId = iSpsId;

    if uiProfileIdc == PRO_SCALABLE_BASELINE
        || uiProfileIdc == PRO_SCALABLE_HIGH
        || uiProfileIdc == PRO_HIGH
        || uiProfileIdc == PRO_HIGH10
        || uiProfileIdc == PRO_HIGH422
        || uiProfileIdc == PRO_HIGH444
        || uiProfileIdc == PRO_CAVLC444
        || uiProfileIdc == 44
    {
        if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pSubsetSps.sSps.uiChromaFormatIdc = uiCode as u8;
        if pSubsetSps.sSps.uiChromaFormatIdc > 1 {
            return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_UNSUPPORTED_NON_BASELINE);
        }
        pSubsetSps.sSps.uiChromaArrayType = pSubsetSps.sSps.uiChromaFormatIdc;

        if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        if uiCode != 0 {
            return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_UNSUPPORTED_NON_BASELINE);
        }
        pSubsetSps.sSps.uiBitDepthLuma = 8;

        if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        if uiCode != 0 {
            return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_UNSUPPORTED_NON_BASELINE);
        }
        pSubsetSps.sSps.uiBitDepthChroma = 8;

        if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pSubsetSps.sSps.bQpPrimeYZeroTransfBypassFlag = uiCode != 0;

        if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pSubsetSps.sSps.bSeqScalingMatrixPresentFlag = uiCode != 0;

        if pSubsetSps.sSps.bSeqScalingMatrixPresentFlag {
            let src = ScalingListSource::of(&pSubsetSps.sSps);
            let iRet = ParseScalingList(
                &src,
                buf,
                pBsAux,
                false,
                false,
                &mut pSubsetSps.sSps.bSeqScalingListPresentFlag,
                &mut pSubsetSps.sSps.iScalingList4x4,
                &mut pSubsetSps.sSps.iScalingList8x8,
            );
            if iRet != ERR_NONE {
                return iRet;
            }
        }
    }

    if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    if uiCode > SPS_LOG2_MAX_FRAME_NUM_MINUS4_MAX {
        return GENERATE_ERROR_NO(
            ERR_LEVEL_PARAM_SETS,
            ERR_INFO_INVALID_LOG2_MAX_FRAME_NUM_MINUS4,
        );
    }
    pSubsetSps.sSps.uiLog2MaxFrameNum = LOG2_MAX_FRAME_NUM_OFFSET + uiCode;

    if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pSubsetSps.sSps.uiPocType = uiCode;

    if pSubsetSps.sSps.uiPocType == 0 {
        if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        if uiCode > SPS_LOG2_MAX_PIC_ORDER_CNT_LSB_MINUS4_MAX {
            return GENERATE_ERROR_NO(
                ERR_LEVEL_PARAM_SETS,
                ERR_INFO_INVALID_LOG2_MAX_PIC_ORDER_CNT_LSB_MINUS4,
            );
        }
        pSubsetSps.sSps.iLog2MaxPocLsb = LOG2_MAX_PIC_ORDER_CNT_LSB_OFFSET + uiCode as i32;
    } else if pSubsetSps.sSps.uiPocType == 1 {
        if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pSubsetSps.sSps.bDeltaPicOrderAlwaysZeroFlag = uiCode != 0;

        if BsGetSe(buf, pBsAux, &mut iCode) != ERR_NONE {
            return ERR_INVALID_PARAMETERS;
        }
        pSubsetSps.sSps.iOffsetForNonRefPic = iCode;

        if BsGetSe(buf, pBsAux, &mut iCode) != ERR_NONE {
            return ERR_INVALID_PARAMETERS;
        }
        pSubsetSps.sSps.iOffsetForTopToBottomField = iCode;

        if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        if uiCode > SPS_NUM_REF_FRAMES_IN_PIC_ORDER_CNT_CYCLE_MAX {
            return GENERATE_ERROR_NO(
                ERR_LEVEL_PARAM_SETS,
                ERR_INFO_INVALID_NUM_REF_FRAME_IN_PIC_ORDER_CNT_CYCLE,
            );
        }
        pSubsetSps.sSps.iNumRefFramesInPocCycle = uiCode as i32;

        for i in 0..pSubsetSps.sSps.iNumRefFramesInPocCycle as usize {
            if BsGetSe(buf, pBsAux, &mut iCode) != ERR_NONE {
                return ERR_INVALID_PARAMETERS;
            }
            // Preserve full `i32` `se(v)` range per ITU-T H.264 7.4.2.1.1 instead
            // of upstream `au_parser.cpp`'s `int8_t` cast.
            pSubsetSps.sSps.iOffsetForRefFrame[i] = iCode;
        }
    }

    if pSubsetSps.sSps.uiPocType > 2 {
        return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_INVALID_POC_TYPE);
    }

    if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pSubsetSps.sSps.iNumRefFrames = uiCode as i32;

    if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pSubsetSps.sSps.bGapsInFrameNumValueAllowedFlag = uiCode != 0;

    if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pSubsetSps.sSps.iMbWidth = (PIC_WIDTH_IN_MBS_OFFSET as u32).saturating_add(uiCode);
    if pSubsetSps.sSps.iMbWidth > MAX_MB_SIZE || pSubsetSps.sSps.iMbWidth == 0 {
        return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_INVALID_MAX_MB_SIZE);
    }

    if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pSubsetSps.sSps.iMbHeight = (PIC_HEIGHT_IN_MAP_UNITS_OFFSET as u32).saturating_add(uiCode);
    if pSubsetSps.sSps.iMbHeight > MAX_MB_SIZE || pSubsetSps.sSps.iMbHeight == 0 {
        return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_INVALID_MAX_MB_SIZE);
    }

    let uiTmp64 = pSubsetSps.sSps.iMbWidth as u64 * pSubsetSps.sSps.iMbHeight as u64;
    pSubsetSps.sSps.uiTotalMbCount = uiTmp64 as u32;

    if pSubsetSps.sSps.iNumRefFrames as u32 > SPS_MAX_NUM_REF_FRAMES_MAX_VAL {
        return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_INVALID_MAX_NUM_REF_FRAMES);
    }

    if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pSubsetSps.sSps.bFrameMbsOnlyFlag = uiCode != 0;
    if !pSubsetSps.sSps.bFrameMbsOnlyFlag {
        return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_UNSUPPORTED_MBAFF);
    }

    if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pSubsetSps.sSps.bDirect8x8InferenceFlag = uiCode != 0;

    if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pSubsetSps.sSps.bFrameCroppingFlag = uiCode != 0;

    if pSubsetSps.sSps.bFrameCroppingFlag {
        let max_crop_x = pSubsetSps.sSps.iMbWidth * 16 / 2;
        if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        let crop_left = uiCode;
        if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        let crop_right = uiCode;
        if crop_left.saturating_add(crop_right) > max_crop_x {
            return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_INVALID_CROPPING_DATA);
        }
        pSubsetSps.sSps.sFrameCrop.iLeftOffset = crop_left as i32;
        pSubsetSps.sSps.sFrameCrop.iRightOffset = crop_right as i32;

        let max_crop_y = pSubsetSps.sSps.iMbHeight * 16 / 2;
        if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        let crop_top = uiCode;
        if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        let crop_bottom = uiCode;
        if crop_top.saturating_add(crop_bottom) > max_crop_y {
            return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_INVALID_CROPPING_DATA);
        }
        pSubsetSps.sSps.sFrameCrop.iTopOffset = crop_top as i32;
        pSubsetSps.sSps.sFrameCrop.iBottomOffset = crop_bottom as i32;
    }

    if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pSubsetSps.sSps.bVuiParamPresentFlag = uiCode != 0;
    if pSubsetSps.sSps.bVuiParamPresentFlag {
        // `au_parser.cpp:1156`: a VUI that failed because it carries HRD is tolerated,
        // except on a subset SPS where it is fatal; any other failure propagates.
        let iRetVui = ParseVui(&mut pSubsetSps.sSps, buf, pBsAux);
        if iRetVui == GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_UNSUPPORTED_VUI_HRD) {
            // Currently no support for VUI with HRD enabled in a subset SPS.
            if kbUseSubsetFlag {
                return iRetVui;
            }
        } else if iRetVui != ERR_NONE {
            return iRetVui;
        }
    }

    // ------------------------------------------------------------------
    // `au_parser.cpp:1168-1257` — the parse-only SPS caches, between the VUI and the
    // SVC extension: the rewrite below is a *plain* SPS, so it must be built from the
    // syntax elements parsed so far and not from the extension that follows.
    // ------------------------------------------------------------------
    if pCtx.pParam.bParseOnly {
        if kpSrcNal.len() >= SPS_PPS_BS_SIZE - 4 {
            WelsLog(
                pCtx.sLogCtx,
                WELS_LOG_WARNING,
                &format!(
                    "sps payload size ({}) too large for parse only ({}), not supported!",
                    kpSrcNal.len(),
                    SPS_PPS_BS_SIZE - 4
                ),
            );
            pCtx.iErrorCode |= dsBitstreamError;
            return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_OUT_OF_MEMORY);
        }
        if !kbUseSubsetFlag {
            if let Some(row) = pCtx.sSpsBsInfo.get_mut(iSpsId as usize) {
                parse_only_write_sps(row, iSpsId, kpSrcNal);
            }
        } else {
            let sps = pSubsetSps.sSps;
            let ok = match pCtx.sSubsetSpsBsInfo.get_mut(iSpsId as usize) {
                Some(row) => parse_only_write_subset_sps(row, &sps),
                None => true,
            };
            if !ok {
                WelsLog(
                    pCtx.sLogCtx,
                    WELS_LOG_ERROR,
                    "subset sps rewrite does not fit the parse-only buffer",
                );
                pCtx.iErrorCode |= dsOutOfMemory;
                return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_OUT_OF_MEMORY);
            }
        }
    }

    if kbUseSubsetFlag
        && (uiProfileIdc == PRO_SCALABLE_BASELINE || uiProfileIdc == PRO_SCALABLE_HIGH)
    {
        let iRet = DecodeSpsSvcExt(pSubsetSps, buf, pBsAux);
        if iRet != ERR_NONE {
            return iRet;
        }
        if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pSubsetSps.bSvcVuiParamPresentFlag = uiCode != 0;
    }

    if uiProfileIdc == PRO_SCALABLE_BASELINE || uiProfileIdc == PRO_SCALABLE_HIGH {
        pCtx.sSpsPpsCtx.bAvcBasedFlag = false;
    }

    *pPicWidth = (pSubsetSps.sSps.iMbWidth << 4) as i32;
    *pPicHeight = (pSubsetSps.sSps.iMbHeight << 4) as i32;

    let idx = iSpsId as usize;
    let tmp_ref = Some(SpsRef {
        id: iSpsId,
        subset: kbUseSubsetFlag,
    });
    if kbUseSubsetFlag {
        if CheckSpsActive(pCtx, tmp_ref, true) {
            // Overwriting the active subset SPS: only act when it actually changed.
            if !bytes_equal(&pCtx.sSpsPpsCtx.sSubsetSpsBuffer[idx], &*pSubsetSps) {
                if au_has_nals(pCtx) {
                    bytes_copy(
                        &mut pCtx.sSpsPpsCtx.sSubsetSpsBuffer[MAX_SPS_COUNT],
                        &*pSubsetSps,
                    );
                    mark_au_ready(pCtx);
                    pCtx.sSpsPpsCtx.iOverwriteFlags |= OVERWRITE_SUBSETSPS;
                } else if active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps)
                    .is_some_and(|s| s.iSpsId == pSubsetSps.sSps.iSpsId)
                {
                    bytes_copy(
                        &mut pCtx.sSpsPpsCtx.sSubsetSpsBuffer[MAX_SPS_COUNT],
                        &*pSubsetSps,
                    );
                    pCtx.sSpsPpsCtx.iOverwriteFlags |= OVERWRITE_SUBSETSPS;
                } else {
                    bytes_copy(&mut pCtx.sSpsPpsCtx.sSubsetSpsBuffer[idx], &*pSubsetSps);
                    pCtx.sSpsPpsCtx.bump_generation();
                }
            }
        } else {
            bytes_copy(&mut pCtx.sSpsPpsCtx.sSubsetSpsBuffer[idx], &*pSubsetSps);
            pCtx.sSpsPpsCtx.bSubspsAvailFlags[idx] = true;
            pCtx.sSpsPpsCtx.bSubspsExistAheadFlag = true;
            pCtx.sSpsPpsCtx.bump_generation();
        }
    } else {
        if CheckSpsActive(pCtx, tmp_ref, false) {
            // Overwriting the active SPS: only act when it actually changed.
            if !bytes_equal(&pCtx.sSpsPpsCtx.sSpsBuffer[idx], &pSubsetSps.sSps) {
                if au_has_nals(pCtx) {
                    bytes_copy(
                        &mut pCtx.sSpsPpsCtx.sSpsBuffer[MAX_SPS_COUNT],
                        &pSubsetSps.sSps,
                    );
                    pCtx.sSpsPpsCtx.iOverwriteFlags |= OVERWRITE_SPS;
                    mark_au_ready(pCtx);
                } else if active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps)
                    .is_some_and(|s| s.iSpsId == pSubsetSps.sSps.iSpsId)
                {
                    bytes_copy(
                        &mut pCtx.sSpsPpsCtx.sSpsBuffer[MAX_SPS_COUNT],
                        &pSubsetSps.sSps,
                    );
                    pCtx.sSpsPpsCtx.iOverwriteFlags |= OVERWRITE_SPS;
                } else {
                    bytes_copy(&mut pCtx.sSpsPpsCtx.sSpsBuffer[idx], &pSubsetSps.sSps);
                    pCtx.sSpsPpsCtx.bump_generation();
                }
            }
        } else {
            bytes_copy(&mut pCtx.sSpsPpsCtx.sSpsBuffer[idx], &pSubsetSps.sSps);
            pCtx.sSpsPpsCtx.bSpsAvailFlags[idx] = true;
            pCtx.sSpsPpsCtx.bSpsExistAheadFlag = true;
            pCtx.sSpsPpsCtx.bump_generation();
        }
    }

    ERR_NONE
}

/// Checks whether `iPpsId` is currently active or referenced by any parsed-but-unconstructed
/// slice in the current access unit.
///
/// ITU-T H.264 7.4.1.2.1: protects a pending picture's PPS when the next access unit
/// begins with a replacement PPS under the same id before any PPS has been activated.
/// Departs from upstream `au_parser.cpp:1460-1471`.
pub fn CheckPpsActive(pCtx: &SWelsDecoderContext, iPpsId: i32) -> bool {
    if active_pps(&pCtx.sSpsPpsCtx, pCtx.active_pps).is_some_and(|p| p.iPpsId == iPpsId) {
        return true;
    }
    if iPpsId < 0 || (iPpsId as usize) >= MAX_PPS_COUNT {
        return false;
    }
    if !pCtx.sSpsPpsCtx.bPpsAvailFlags[iPpsId as usize] {
        return false;
    }
    if let Some(pCurAu) = pCtx.access_unit.as_deref() {
        let iNum = pCurAu.uiAvailUnitsNum as usize;
        for i in 0..iNum {
            if let Some(pNalUnit) = pCurAu.node(i) {
                if pNalUnit
                    .sNalData
                    .sVclNal
                    .sSliceHeaderExt
                    .sSliceHeader
                    .pps_id
                    == Some(iPpsId)
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Parses Picture Parameter Sets (PPS).
pub fn ParsePps(
    pCtx: &mut SWelsDecoderContext,
    kiRbspStart: usize,
    pBsAux: &mut BsCursor,
    kpSrcNal: &[u8],
) -> i32 {
    let buf = pCtx.sRawData.window_from(kiRbspStart);

    let mut sTempPpsStore = SPps::default();
    let pPps = &mut sTempPpsStore;

    let mut uiCode: u32 = 0;
    let mut iCode: i32 = 0;

    if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    let uiPpsId = uiCode;
    if uiPpsId >= MAX_PPS_COUNT as u32 {
        return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_PPS_ID_OVERFLOW);
    }
    pPps.iPpsId = uiPpsId as i32;

    if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pPps.iSpsId = uiCode as i32;
    if pPps.iSpsId >= MAX_SPS_COUNT as i32 {
        return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_SPS_ID_OVERFLOW);
    }

    if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pPps.bEntropyCodingModeFlag = uiCode != 0;

    if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pPps.bPicOrderPresentFlag = uiCode != 0;

    if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pPps.uiNumSliceGroups = NUM_SLICE_GROUPS_OFFSET.saturating_add(uiCode);

    if pPps.uiNumSliceGroups > MAX_SLICEGROUP_IDS as u32 {
        return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_INVALID_SLICEGROUP);
    }

    if pPps.uiNumSliceGroups > 1 {
        if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pPps.uiSliceGroupMapType = uiCode;
        if pPps.uiSliceGroupMapType > 1 {
            return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_UNSUPPORTED_FMOTYPE);
        }
        if pPps.uiSliceGroupMapType == 0 {
            for iTmp in 0..pPps.uiNumSliceGroups as usize {
                if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
                    return ERR_INVALID_PARAMETERS;
                }
                if uiCode > MAX_MB_SIZE - 1 {
                    return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_INVALID_SLICEGROUP);
                }
                pPps.uiRunLength[iTmp] = RUN_LENGTH_OFFSET + uiCode;
            }
        }
    }

    if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pPps.uiNumRefIdxL0Active = NUM_REF_IDX_L0_DEFAULT_ACTIVE_OFFSET.saturating_add(uiCode);

    if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pPps.uiNumRefIdxL1Active = NUM_REF_IDX_L1_DEFAULT_ACTIVE_OFFSET.saturating_add(uiCode);

    if pPps.uiNumRefIdxL0Active > MAX_REF_PIC_COUNT as u32
        || pPps.uiNumRefIdxL1Active > MAX_REF_PIC_COUNT as u32
    {
        return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_REF_COUNT_OVERFLOW);
    }

    if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pPps.bWeightedPredFlag = uiCode != 0;

    if BsGetBits(buf, pBsAux, 2, &mut uiCode) != ERR_NONE {
        return ERR_INVALID_PARAMETERS;
    }
    pPps.uiWeightedBipredIdc = uiCode as u8;

    if BsGetSe(buf, pBsAux, &mut iCode) != ERR_NONE {
        return ERR_INVALID_PARAMETERS;
    }
    pPps.iPicInitQp = PIC_INIT_QP_OFFSET.saturating_add(iCode);
    if pPps.iPicInitQp < PPS_PIC_INIT_QP_QS_MIN || pPps.iPicInitQp > PPS_PIC_INIT_QP_QS_MAX {
        return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_INVALID_PIC_INIT_QP);
    }

    if BsGetSe(buf, pBsAux, &mut iCode) != ERR_NONE {
        return ERR_INVALID_PARAMETERS;
    }
    pPps.iPicInitQs = PIC_INIT_QS_OFFSET.saturating_add(iCode);
    if pPps.iPicInitQs < PPS_PIC_INIT_QP_QS_MIN || pPps.iPicInitQs > PPS_PIC_INIT_QP_QS_MAX {
        return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_INVALID_PIC_INIT_QS);
    }

    if BsGetSe(buf, pBsAux, &mut iCode) != ERR_NONE {
        return ERR_INVALID_PARAMETERS;
    }
    pPps.iChromaQpIndexOffset[0] = iCode;
    if pPps.iChromaQpIndexOffset[0] < PPS_CHROMA_QP_INDEX_OFFSET_MIN
        || pPps.iChromaQpIndexOffset[0] > PPS_CHROMA_QP_INDEX_OFFSET_MAX
    {
        return GENERATE_ERROR_NO(
            ERR_LEVEL_PARAM_SETS,
            ERR_INFO_INVALID_CHROMA_QP_INDEX_OFFSET,
        );
    }
    pPps.iChromaQpIndexOffset[1] = pPps.iChromaQpIndexOffset[0];

    if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pPps.bDeblockingFilterControlPresentFlag = uiCode != 0;

    if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pPps.bConstainedIntraPredFlag = uiCode != 0;

    if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pPps.bRedundantPicCntPresentFlag = uiCode != 0;

    if CheckMoreRBSPData(pBsAux) {
        if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pPps.bTransform8x8ModeFlag = uiCode != 0;

        if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pPps.bPicScalingMatrixPresentFlag = uiCode != 0;

        if pPps.bPicScalingMatrixPresentFlag {
            if pCtx.sSpsPpsCtx.bSpsAvailFlags[pPps.iSpsId as usize] {
                let src = ScalingListSource::of(&pCtx.sSpsPpsCtx.sSpsBuffer[pPps.iSpsId as usize]);
                let iRet = ParseScalingList(
                    &src,
                    buf,
                    pBsAux,
                    true,
                    pPps.bTransform8x8ModeFlag,
                    &mut pPps.bPicScalingListPresentFlag,
                    &mut pPps.iScalingList4x4,
                    &mut pPps.iScalingList8x8,
                );
                if iRet != ERR_NONE {
                    return iRet;
                }
            } else {
                return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_INVALID_SPS_ID);
            }
        }

        if BsGetSe(buf, pBsAux, &mut iCode) != ERR_NONE {
            return ERR_INVALID_PARAMETERS;
        }
        pPps.iChromaQpIndexOffset[1] = iCode;
        if pPps.iChromaQpIndexOffset[1] < PPS_CHROMA_QP_INDEX_OFFSET_MIN
            || pPps.iChromaQpIndexOffset[1] > PPS_CHROMA_QP_INDEX_OFFSET_MAX
        {
            return GENERATE_ERROR_NO(
                ERR_LEVEL_PARAM_SETS,
                ERR_INFO_INVALID_CHROMA_QP_INDEX_OFFSET,
            );
        }
    }

    let pps_idx = uiPpsId as usize;
    if CheckPpsActive(pCtx, pPps.iPpsId) {
        // Re-sent PPS for an active or pending id: only flag an overwrite when it changed.
        let unchanged = bytes_equal(&pCtx.sSpsPpsCtx.sPpsBuffer[pps_idx], pPps);
        if !unchanged {
            bytes_copy(&mut pCtx.sSpsPpsCtx.sPpsBuffer[MAX_PPS_COUNT], pPps);
            pCtx.sSpsPpsCtx.iOverwriteFlags |= OVERWRITE_PPS;
            if au_has_nals(pCtx) {
                mark_au_ready(pCtx);
            }
        }
    } else {
        bytes_copy(&mut pCtx.sSpsPpsCtx.sPpsBuffer[pps_idx], pPps);
        pCtx.sSpsPpsCtx.bPpsAvailFlags[pps_idx] = true;
        pCtx.sSpsPpsCtx.bump_generation();
    }

    // `au_parser.cpp:1471-1493` — the parse-only PPS cache, last thing in the function.
    if pCtx.pParam.bParseOnly {
        if kpSrcNal.len() >= SPS_PPS_BS_SIZE - 4 {
            WelsLog(
                pCtx.sLogCtx,
                WELS_LOG_WARNING,
                &format!(
                    "pps payload size ({}) too large for parse only ({}), not supported!",
                    kpSrcNal.len(),
                    SPS_PPS_BS_SIZE - 4
                ),
            );
            pCtx.iErrorCode |= dsBitstreamError;
            return GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_OUT_OF_MEMORY);
        }
        if let Some(row) = pCtx.sPpsBsInfo.get_mut(pps_idx) {
            parse_only_write_pps(row, uiPpsId as i32, kpSrcNal);
        }
    }

    ERR_NONE
}

/// Parses Video Usability Information (VUI) parameters inside an SPS.
pub fn ParseVui(pSps: &mut SSps, buf: &[u8], pBsAux: &mut BsCursor) -> i32 {
    let mut uiCode: u32 = 0;
    let pVui = &mut pSps.sVui;

    if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pVui.bAspectRatioInfoPresentFlag = uiCode != 0;
    if pVui.bAspectRatioInfoPresentFlag {
        if BsGetBits(buf, pBsAux, 8, &mut uiCode) != ERR_NONE {
            return ERR_INVALID_PARAMETERS;
        }
        pVui.uiAspectRatioIdc = uiCode;
        if (pVui.uiAspectRatioIdc as usize) < 17 {
            pVui.uiSarWidth = g_ksVuiSampleAspectRatio[pVui.uiAspectRatioIdc as usize].uiWidth;
            pVui.uiSarHeight = g_ksVuiSampleAspectRatio[pVui.uiAspectRatioIdc as usize].uiHeight;
        } else if pVui.uiAspectRatioIdc as u8 == EXTENDED_SAR {
            if BsGetBits(buf, pBsAux, 16, &mut uiCode) != ERR_NONE {
                return ERR_INVALID_PARAMETERS;
            }
            pVui.uiSarWidth = uiCode;
            if BsGetBits(buf, pBsAux, 16, &mut uiCode) != ERR_NONE {
                return ERR_INVALID_PARAMETERS;
            }
            pVui.uiSarHeight = uiCode;
        }
    }

    if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pVui.bOverscanInfoPresentFlag = uiCode != 0;
    if pVui.bOverscanInfoPresentFlag {
        if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pVui.bOverscanAppropriateFlag = uiCode != 0;
    }

    if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pVui.bVideoSignalTypePresentFlag = uiCode != 0;
    if pVui.bVideoSignalTypePresentFlag {
        if BsGetBits(buf, pBsAux, 3, &mut uiCode) != ERR_NONE {
            return ERR_INVALID_PARAMETERS;
        }
        pVui.uiVideoFormat = uiCode as u8;

        if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pVui.bVideoFullRangeFlag = uiCode != 0;

        if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pVui.bColourDescripPresentFlag = uiCode != 0;
        if pVui.bColourDescripPresentFlag {
            if BsGetBits(buf, pBsAux, 8, &mut uiCode) != ERR_NONE {
                return ERR_INVALID_PARAMETERS;
            }
            pVui.uiColourPrimaries = uiCode as u8;

            if BsGetBits(buf, pBsAux, 8, &mut uiCode) != ERR_NONE {
                return ERR_INVALID_PARAMETERS;
            }
            pVui.uiTransferCharacteristics = uiCode as u8;

            if BsGetBits(buf, pBsAux, 8, &mut uiCode) != ERR_NONE {
                return ERR_INVALID_PARAMETERS;
            }
            pVui.uiMatrixCoeffs = uiCode as u8;
        }
    }

    if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pVui.bChromaLocInfoPresentFlag = uiCode != 0;
    if pVui.bChromaLocInfoPresentFlag {
        if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pVui.uiChromaSampleLocTypeTopField = uiCode;

        if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pVui.uiChromaSampleLocTypeBottomField = uiCode;
    }

    if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pVui.bTimingInfoPresentFlag = uiCode != 0;
    if pVui.bTimingInfoPresentFlag {
        let mut uiTmp: u32;
        if BsGetBits(buf, pBsAux, 16, &mut uiCode) != ERR_NONE {
            return ERR_INVALID_PARAMETERS;
        }
        uiTmp = uiCode << 16;
        if BsGetBits(buf, pBsAux, 16, &mut uiCode) != ERR_NONE {
            return ERR_INVALID_PARAMETERS;
        }
        uiTmp |= uiCode;
        pVui.uiNumUnitsInTick = uiTmp;

        if BsGetBits(buf, pBsAux, 16, &mut uiCode) != ERR_NONE {
            return ERR_INVALID_PARAMETERS;
        }
        uiTmp = uiCode << 16;
        if BsGetBits(buf, pBsAux, 16, &mut uiCode) != ERR_NONE {
            return ERR_INVALID_PARAMETERS;
        }
        uiTmp |= uiCode;
        pVui.uiTimeScale = uiTmp;

        if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pVui.bFixedFrameRateFlag = uiCode != 0;
    }

    if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pVui.bNalHrdParamPresentFlag = uiCode != 0;
    if pVui.bNalHrdParamPresentFlag {
        let mut cpb_cnt_minus1: u32 = 0;
        if BsGetUe(buf, pBsAux, &mut cpb_cnt_minus1) != ERR_NONE as u32 || cpb_cnt_minus1 > 31 {
            return ERR_INVALID_PARAMETERS;
        }
        if BsGetBits(buf, pBsAux, 4, &mut uiCode) != ERR_NONE
            || BsGetBits(buf, pBsAux, 4, &mut uiCode) != ERR_NONE
        {
            return ERR_INVALID_PARAMETERS;
        }
        for _ in 0..=cpb_cnt_minus1 {
            if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32
                || BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32
                || BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32
            {
                return ERR_INVALID_PARAMETERS;
            }
        }
        if BsGetBits(buf, pBsAux, 5, &mut uiCode) != ERR_NONE
            || BsGetBits(buf, pBsAux, 5, &mut uiCode) != ERR_NONE
            || BsGetBits(buf, pBsAux, 5, &mut uiCode) != ERR_NONE
            || BsGetBits(buf, pBsAux, 5, &mut uiCode) != ERR_NONE
        {
            return ERR_INVALID_PARAMETERS;
        }
    }

    if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pVui.bVclHrdParamPresentFlag = uiCode != 0;
    if pVui.bVclHrdParamPresentFlag {
        let mut cpb_cnt_minus1: u32 = 0;
        if BsGetUe(buf, pBsAux, &mut cpb_cnt_minus1) != ERR_NONE as u32 || cpb_cnt_minus1 > 31 {
            return ERR_INVALID_PARAMETERS;
        }
        if BsGetBits(buf, pBsAux, 4, &mut uiCode) != ERR_NONE
            || BsGetBits(buf, pBsAux, 4, &mut uiCode) != ERR_NONE
        {
            return ERR_INVALID_PARAMETERS;
        }
        for _ in 0..=cpb_cnt_minus1 {
            if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32
                || BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32
                || BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32
            {
                return ERR_INVALID_PARAMETERS;
            }
        }
        if BsGetBits(buf, pBsAux, 5, &mut uiCode) != ERR_NONE
            || BsGetBits(buf, pBsAux, 5, &mut uiCode) != ERR_NONE
            || BsGetBits(buf, pBsAux, 5, &mut uiCode) != ERR_NONE
            || BsGetBits(buf, pBsAux, 5, &mut uiCode) != ERR_NONE
        {
            return ERR_INVALID_PARAMETERS;
        }
    }

    if pVui.bNalHrdParamPresentFlag || pVui.bVclHrdParamPresentFlag {
        if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
    }

    if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pVui.bPicStructPresentFlag = uiCode != 0;

    if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
        return ERR_INVALID_PARAMETERS;
    }
    pVui.bBitstreamRestrictionFlag = uiCode != 0;
    if pVui.bBitstreamRestrictionFlag {
        if BsGetOneBit(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pVui.bMotionVectorsOverPicBoundariesFlag = uiCode != 0;

        if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pVui.uiMaxBytesPerPicDenom = uiCode;

        if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pVui.uiMaxBitsPerMbDenom = uiCode;

        if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pVui.uiLog2MaxMvLengthHorizontal = uiCode;

        if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pVui.uiLog2MaxMvLengthVertical = uiCode;

        if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pVui.uiMaxNumReorderFrames = uiCode;

        if BsGetUe(buf, pBsAux, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pVui.uiMaxDecFrameBuffering = uiCode;
    }

    ERR_NONE
}

/// Decodes frequency scaling matrix values from signed delta codes.
pub fn SetScalingListValue(
    pScalingList: &mut [u8],
    iScalingListNum: i32,
    bUseDefaultScalingMatrixFlag: &mut bool,
    buf: &[u8],
    pBsAux: &mut BsCursor,
) -> i32 {
    let mut iLastScale: i32 = 8;
    let mut iNextScale: i32 = 8;
    let mut iCode: i32 = 0;

    for j in 0..iScalingListNum as usize {
        if iNextScale != 0 {
            if BsGetSe(buf, pBsAux, &mut iCode) != ERR_NONE {
                return ERR_INVALID_PARAMETERS;
            }
            if iCode < SCALING_LIST_DELTA_SCALE_MIN || iCode > SCALING_LIST_DELTA_SCALE_MAX {
                return ERR_SCALING_LIST_DELTA_SCALE;
            }
            let iDeltaScale = iCode;
            iNextScale = (iLastScale + iDeltaScale + 256) % 256;
            *bUseDefaultScalingMatrixFlag = j == 0 && iNextScale == 0;
            if *bUseDefaultScalingMatrixFlag {
                break;
            }
        }
        let iIdx = if iScalingListNum == 16 {
            g_kuiZigzagScan[j] as usize
        } else {
            g_kuiZigzagScan8x8[j] as usize
        };
        let val = if iNextScale == 0 {
            iLastScale as u8
        } else {
            iNextScale as u8
        };
        pScalingList[iIdx] = val;
        iLastScale = val as i32;
    }

    ERR_NONE
}

/// What [`ParseScalingList`] reads out of the SPS.
#[derive(Copy, Clone)]
pub struct ScalingListSource {
    pub uiChromaFormatIdc: u8,
    pub bSeqScalingMatrixPresentFlag: bool,
    /// The SPS's 4x4 lists 0 and 3.
    pub prev4x4: [[u8; 16]; 2],
    /// The SPS's 8x8 lists 0 and 1.
    pub prev8x8: [[u8; 64]; 2],
}

impl ScalingListSource {
    pub fn of(pSps: &SSps) -> Self {
        Self {
            uiChromaFormatIdc: pSps.uiChromaFormatIdc,
            bSeqScalingMatrixPresentFlag: pSps.bSeqScalingMatrixPresentFlag,
            prev4x4: [pSps.iScalingList4x4[0], pSps.iScalingList4x4[3]],
            prev8x8: [pSps.iScalingList8x8[0], pSps.iScalingList8x8[1]],
        }
    }
}

/// Parses 4x4 and 8x8 frequency scaling list matrices.
pub fn ParseScalingList(
    pSps: &ScalingListSource,
    buf: &[u8],
    pBs: &mut BsCursor,
    bPPS: bool,
    kbTrans8x8ModeFlag: bool,
    pScalingListPresentFlag: &mut [bool],
    iScalingList4x4: &mut [[u8; 16]],
    iScalingList8x8: &mut [[u8; 64]],
) -> i32 {
    let mut uiCode: u32 = 0;
    let mut bUseDefaultScalingMatrixFlag4x4 = false;
    let mut bUseDefaultScalingMatrixFlag8x8 = false;

    let uiScalingListNum = if !bPPS {
        if pSps.uiChromaFormatIdc != 3 { 8 } else { 12 }
    } else {
        6 + (kbTrans8x8ModeFlag as usize) * if pSps.uiChromaFormatIdc != 3 { 2 } else { 6 }
    };

    let bInit = if bPPS {
        pSps.bSeqScalingMatrixPresentFlag
    } else {
        false
    };

    let defaultScaling4x4_0 = if bInit {
        pSps.prev4x4[0]
    } else {
        g_kuiDequantScaling4x4Default[0]
    };
    let defaultScaling4x4_1 = if bInit {
        pSps.prev4x4[1]
    } else {
        g_kuiDequantScaling4x4Default[1]
    };
    let defaultScaling8x8_0 = if bInit {
        pSps.prev8x8[0]
    } else {
        g_kuiDequantScaling8x8Default[0]
    };
    let defaultScaling8x8_1 = if bInit {
        pSps.prev8x8[1]
    } else {
        g_kuiDequantScaling8x8Default[1]
    };

    for i in 0..uiScalingListNum {
        if BsGetOneBit(buf, pBs, &mut uiCode) != ERR_NONE as u32 {
            return ERR_INVALID_PARAMETERS;
        }
        pScalingListPresentFlag[i] = uiCode != 0;

        if uiCode != 0 {
            if i < 6 {
                let iRet = SetScalingListValue(
                    &mut iScalingList4x4[i],
                    16,
                    &mut bUseDefaultScalingMatrixFlag4x4,
                    buf,
                    pBs,
                );
                if iRet != ERR_NONE {
                    return iRet;
                }
                if bUseDefaultScalingMatrixFlag4x4 {
                    bUseDefaultScalingMatrixFlag4x4 = false;
                    iScalingList4x4[i] = g_kuiDequantScaling4x4Default[i / 3];
                }
            } else {
                let iRet = SetScalingListValue(
                    &mut iScalingList8x8[i - 6],
                    64,
                    &mut bUseDefaultScalingMatrixFlag8x8,
                    buf,
                    pBs,
                );
                if iRet != ERR_NONE {
                    return iRet;
                }
                if bUseDefaultScalingMatrixFlag8x8 {
                    bUseDefaultScalingMatrixFlag8x8 = false;
                    iScalingList8x8[i - 6] = g_kuiDequantScaling8x8Default[(i - 6) & 1];
                }
            }
        } else {
            if i < 6 {
                if i != 0 && i != 3 {
                    iScalingList4x4[i] = iScalingList4x4[i - 1];
                } else {
                    iScalingList4x4[i] = if i / 3 == 0 {
                        defaultScaling4x4_0
                    } else {
                        defaultScaling4x4_1
                    };
                }
            } else {
                if i == 6 || i == 7 {
                    iScalingList8x8[i - 6] = if ((i & 1) + 2) == 2 {
                        defaultScaling8x8_0
                    } else {
                        defaultScaling8x8_1
                    };
                } else {
                    iScalingList8x8[i - 6] = iScalingList8x8[i - 8];
                }
            }
        }
    }

    ERR_NONE
}

/// Resets FMO contexts and returns count of active FMO units.
///
/// Every active entry of `sFmoList` is cleared *before* `iActiveFmoNum` is zeroed
/// (`au_parser.cpp:1794`).
pub fn ResetFmoList(pCtx: &mut SWelsDecoderContext) -> i32 {
    let iCountNum = pCtx.iActiveFmoNum;
    crate::decoder::fmo::UninitFmoList(&mut pCtx.sFmoList[..], iCountNum);
    pCtx.iActiveFmoNum = 0;
    iCountNum
}

// ============================================================================
// Access Unit List Dynamic Memory Management
// ============================================================================

/// Grows the node list, keeping every existing node **at its address**
/// (`memmgr_nal_unit.cpp:120`). Pushing boxed nodes onto a `Vec` leaves the old nodes
/// where they were, so the growth is invisible to anything holding one.
pub fn ExpandNalUnitList(pAu: &mut SAccessUnit, kiOrgSize: i32, kiExpSize: i32) -> i32 {
    if kiExpSize <= kiOrgSize {
        return ERR_INVALID_PARAMETERS;
    }
    let want = kiExpSize as usize;
    if pAu
        .nal_units
        .try_reserve(want - pAu.nal_units.len())
        .is_err()
    {
        return ERR_INFO_OUT_OF_MEMORY;
    }
    while pAu.nal_units.len() < want {
        pAu.nal_units.push(Box::new(SNalUnit::default()));
    }
    ERR_NONE
}

/// Retrieves the next available [`SNalUnit`] node from the AU list, expanding capacity if needed.
pub fn MemGetNextNal(pAu: &mut SAccessUnit) -> Option<usize> {
    if pAu.uiAvailUnitsNum >= pAu.count() {
        let kuiExpandingSize = pAu.count() + (MAX_NAL_UNIT_NUM_IN_AU as u32 >> 1);
        let org = pAu.count() as i32;
        if ExpandNalUnitList(pAu, org, kuiExpandingSize as i32) != ERR_NONE {
            return None;
        }
    }

    let idx = pAu.uiAvailUnitsNum as usize;
    let slot = pAu.node_mut(idx)?;
    *slot = SNalUnit::default();
    pAu.uiAvailUnitsNum += 1;
    Some(idx)
}

/// Clears the most recently added corrupted NAL unit from the AU list.
pub fn ForceClearCurrentNal(pAu: &mut SAccessUnit) {
    if pAu.uiAvailUnitsNum > 0 {
        pAu.uiAvailUnitsNum -= 1;
    }
}

/// Drops the NAL just queued and ends the access unit one NAL earlier.
///
/// `uiAvailNalNum` is the availability count from *before* the failure. The
/// concealment-disabled arm is what makes the truncated access unit decodable.
fn discard_nal_and_close_au(pCtx: &mut SWelsDecoderContext, uiAvailNalNum: u32) {
    if let Some(au) = cur_au(&mut pCtx.access_unit) {
        ForceClearCurrentNal(au);
        if uiAvailNalNum > 1 {
            au.uiEndPos = uiAvailNalNum - 2;
        }
    }
    if uiAvailNalNum > 1 && pCtx.pParam.eEcActiveIdc == ERROR_CON_IDC::ERROR_CON_DISABLE {
        pCtx.bAuReadyFlag = true;
    }
}

/// Prefetches and synchronizes prefix NAL header extension parameters into slice headers.
pub fn prefetch_nal_header_ext(kppDst: &mut SNalUnit, kpSrc: &SNalUnit) -> bool {
    let pNalHdrExtD = &mut kppDst.sNalHeaderExt;
    let pNalHdrExtS = &kpSrc.sNalHeaderExt;

    pNalHdrExtD.uiDependencyId = pNalHdrExtS.uiDependencyId;
    pNalHdrExtD.uiQualityId = pNalHdrExtS.uiQualityId;
    pNalHdrExtD.uiTemporalId = pNalHdrExtS.uiTemporalId;
    pNalHdrExtD.uiPriorityId = pNalHdrExtS.uiPriorityId;
    pNalHdrExtD.bIdrFlag = pNalHdrExtS.bIdrFlag;
    pNalHdrExtD.bNoInterLayerPredFlag = pNalHdrExtS.bNoInterLayerPredFlag;

    true
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod au_list_tests {
    use super::*;

    /// `MemGetNextNal` hands out a zeroed node, whose slice header names no SPS.
    #[test]
    fn a_fresh_nal_node_has_parsed_no_sps() {
        let mut au = SAccessUnit::with_nodes(MAX_NAL_UNIT_NUM_IN_AU);
        // Dirty the slot first, so the assertion is about the reset and not about
        // what `with_nodes` happened to leave there.
        au.nal(0)
            .sNalData
            .sVclNal
            .sSliceHeaderExt
            .sSliceHeader
            .sps_ref = Some(SpsRef {
            id: 3,
            subset: true,
        });
        let idx = MemGetNextNal(&mut au).expect("a node");
        assert_eq!(idx, 0);
        assert!(
            au.nal(idx)
                .sNalData
                .sVclNal
                .sSliceHeaderExt
                .sSliceHeader
                .sps_ref
                .is_none(),
            "MemGetNextNal's memset leaves a null pSps, which is None"
        );
    }

    /// Growing the node list keeps every existing node where it was, and keeps what
    /// was in it.
    #[test]
    fn growing_the_nal_list_moves_no_node() {
        {
            let mut au = SAccessUnit::with_nodes(MAX_NAL_UNIT_NUM_IN_AU);
            assert_eq!(au.count(), MAX_NAL_UNIT_NUM_IN_AU as u32);

            // Fill the list through the path the parser uses, stamping each node so a
            // move would be visible, and remember where every node lives.
            let mut addrs: Vec<usize> = Vec::new();
            for i in 0..MAX_NAL_UNIT_NUM_IN_AU {
                let idx = MemGetNextNal(&mut au).expect("a free slot");
                let nal = au.nal(idx);
                nal.uiTimeStamp = 1000 + i as u64;
                addrs.push(std::ptr::from_ref(&*nal).addr());
            }
            assert_eq!(au.uiAvailUnitsNum, MAX_NAL_UNIT_NUM_IN_AU as u32);

            // One past the end: this is the growth.
            let grown = MemGetNextNal(&mut au).expect("the growth hands back a slot");
            assert_eq!(
                au.count(),
                (MAX_NAL_UNIT_NUM_IN_AU + (MAX_NAL_UNIT_NUM_IN_AU >> 1)) as u32,
                "expansion size is the C++'s: count + (MAX >> 1)"
            );

            for (i, &p) in addrs.iter().enumerate() {
                let nal = au.nal(i);
                assert_eq!(
                    std::ptr::from_ref(&*nal).addr(),
                    p,
                    "node {i} moved across the growth"
                );
                assert_eq!(
                    nal.uiTimeStamp,
                    1000 + i as u64,
                    "node {i} lost its contents"
                );
            }
            // `MemGetNextNal` zeroes the node it hands out.
            assert_eq!(au.nal(grown).uiTimeStamp, 0);
        }
    }

    /// The reordering swaps `ResetCurrentAccessUnit`/`ForceResetCurrentAccessUnit` do.
    #[test]
    fn swapping_two_nodes_exchanges_their_contents_and_nothing_else() {
        {
            let mut au = SAccessUnit::with_nodes(4);
            for i in 0..4usize {
                au.nal(i).uiTimeStamp = i as u64;
            }
            au.nal_units.swap(0, 3);
            let seen: Vec<u64> = (0..4).map(|i| au.nal(i).uiTimeStamp).collect();
            assert_eq!(seen, vec![3, 1, 2, 0]);
        }
    }

    /// `ResetFmoList` clears the FMO list entries, not only the counter.
    #[test]
    fn reset_fmo_list_clears_the_entries_the_cpp_clears() {
        {
            let mut ctx = SWelsDecoderContext::new_boxed();
            let pCtx = &mut *ctx;

            // One active entry with a map, exactly as `FmoParamUpdate` leaves it.
            pCtx.sFmoList[0].bActiveFlag = true;
            pCtx.sFmoList[0].pMbAllocMap = vec![0u8; 16];
            pCtx.sFmoList[0].iCountMbNum = 16;
            pCtx.sFmoList[0].iSliceGroupCount = 1;
            pCtx.sFmoList[0].iSliceGroupType = 0;
            pCtx.iActiveFmoNum = 1;

            assert_eq!(ResetFmoList(pCtx), 1, "returns the count it reset");
            assert!(!pCtx.sFmoList[0].bActiveFlag, "the entry is deactivated");
            assert!(
                pCtx.sFmoList[0].pMbAllocMap.is_empty(),
                "its map is dropped"
            );
            assert_eq!(pCtx.sFmoList[0].iCountMbNum, 0);
            assert_eq!(pCtx.sFmoList[0].iSliceGroupType, -1);
            assert_eq!(pCtx.iActiveFmoNum, 0);

            // A cleared entry can be re-activated, so the counter climbs again.
            let mut sps = SSps::default();
            sps.iMbWidth = 4;
            sps.iMbHeight = 4;
            let mut pps = SPps::default();
            pps.uiNumSliceGroups = 1;
            let ret = crate::decoder::fmo::FmoParamUpdate(
                Some(&mut pCtx.sFmoList[0]),
                Some(&sps),
                Some(&pps),
                &mut pCtx.iActiveFmoNum,
            );
            assert_eq!(ret, ERR_NONE);
            assert_eq!(pCtx.iActiveFmoNum, 1, "re-activation counts again");
        }
    }

    /// `CheckAccessUnitBoundaryExt` returns `false` for two NAL units that agree on
    /// every field it compares.
    #[test]
    fn check_access_unit_boundary_ext_says_no_boundary_when_nothing_differs() {
        let hdr = SNalUnitHeaderExt::default();
        let sh = SSliceHeader::default();
        assert!(
            !CheckAccessUnitBoundaryExt(None, &hdr, &hdr, &sh, &sh),
            "identical headers are the same access unit"
        );

        // And one field at a time is enough to make it a boundary.
        let mut cur_hdr = hdr;
        cur_hdr.uiTemporalId = 1;
        assert!(CheckAccessUnitBoundaryExt(None, &hdr, &cur_hdr, &sh, &sh));

        let mut cur_sh = sh.clone();
        cur_sh.iFrameNum = 1;
        assert!(CheckAccessUnitBoundaryExt(None, &hdr, &hdr, &sh, &cur_sh));
    }

    /// The rewrite reports the **escaped** length. The writer is driven with an `SSps`
    /// crafted so the rewrite emits `.. 00 00 02 ..` (`uiLevelIdc = 0` puts two zero
    /// bytes after `profile_idc`; `iSpsId = 63`'s exp-Golomb prefix makes the next byte
    /// `0x02`), which `rbsp_to_ebsp` must escape.
    #[test]
    fn subset_sps_rewrite_reports_the_escaped_length_when_an_escape_is_needed() {
        use crate::decoder::decoder_context::SSpsBsInfo;
        use crate::decoder::parameter_sets::SSps;

        let craft = |level: u8, sps_id: i32| -> SSps {
            let mut sps = SSps::default();
            sps.iSpsId = sps_id;
            sps.uiLevelIdc = level;
            sps.uiLog2MaxFrameNum = 4; // ue(0)
            sps.uiPocType = 0;
            sps.iLog2MaxPocLsb = 4; // ue(0)
            sps.iNumRefFrames = 0;
            sps.iMbWidth = 1; // ue(0)
            sps.iMbHeight = 1;
            sps.bFrameMbsOnlyFlag = true;
            sps
        };

        let verify = |sps: &SSps, want_escapes: usize| {
            let mut row = SSpsBsInfo::default();
            assert!(
                parse_only_write_subset_sps(&mut row, sps),
                "the rewrite fits"
            );
            let len = row.uiSpsBsLen as usize;
            assert_eq!(&row.pSpsBsBuf[..5], &[0x00, 0x00, 0x00, 0x01, 0x67]);
            // De-escape the payload the length names: every inserted byte is a
            // `03` after `00 00`.
            let payload = &row.pSpsBsBuf[5..len];
            let mut escapes = 0usize;
            let mut i = 0usize;
            while i + 2 < payload.len() {
                if payload[i] == 0 && payload[i + 1] == 0 && payload[i + 2] == 3 {
                    escapes += 1;
                    i += 3;
                } else {
                    i += 1;
                }
            }
            assert_eq!(
                escapes, want_escapes,
                "escape count for level {}",
                sps.uiLevelIdc
            );
            // The length reaches exactly the end of the written NAL: the RBSP
            // trailing stop bit makes the final byte nonzero, so a length cut
            // short by the escape count could not end here.
            assert_ne!(
                payload.last().copied(),
                Some(0),
                "the length ends on the stop-bit byte"
            );
        };

        // The reached arm: `4D 00 00 02` forces one emulation-prevention byte.
        verify(&craft(0, 63), 1);
        // The control: an ordinary level has no zero pair, so nothing is escaped.
        verify(&craft(30, 0), 0);
    }

    #[test]
    fn parse_pps_rejects_oversized_slice_group_run_length() {
        use crate::encoder::vlc_encoder::{BsWriteOneBit, BsWriteUE};

        let mut ctx = SWelsDecoderContext::new_boxed();
        let mut raw = [0u8; 128];
        let mut writer = BsWriter::new();
        let buf = &mut raw[..];

        // PPS syntax:
        // pic_parameter_set_id: ue(0)
        BsWriteUE(buf, &mut writer, 0);
        // seq_parameter_set_id: ue(0)
        BsWriteUE(buf, &mut writer, 0);
        // entropy_coding_mode_flag: 0
        BsWriteOneBit(buf, &mut writer, 0);
        // pic_order_present_flag: 0
        BsWriteOneBit(buf, &mut writer, 0);
        // num_slice_groups_minus1: ue(1) -> 2 slice groups
        BsWriteUE(buf, &mut writer, 1);
        // slice_group_map_type: ue(0)
        BsWriteUE(buf, &mut writer, 0);
        // run_length_minus1[0]: ue(MAX_MB_SIZE) -> exceeds MAX_MB_SIZE - 1
        BsWriteUE(buf, &mut writer, MAX_MB_SIZE);

        writer.flush(buf);
        let total_bits = writer.pos() * 8;

        ctx.sRawData.grow_to(128).unwrap();
        ctx.sRawData.rewind();
        let start = ctx.sRawData.append_raw(&raw);
        let mut cursor =
            BsCursor::init(ctx.sRawData.window_from(start), total_bits as i32).unwrap();
        let ret = ParsePps(&mut ctx, start, &mut cursor, &raw);
        assert_eq!(
            ret,
            GENERATE_ERROR_NO(ERR_LEVEL_PARAM_SETS, ERR_INFO_INVALID_SLICEGROUP)
        );
    }

    #[test]
    fn parse_vui_rejects_oversized_cpb_cnt_minus1() {
        use crate::encoder::vlc_encoder::{BsWriteOneBit, BsWriteUE};

        let mut raw = [0u8; 64];
        let mut writer = BsWriter::new();
        let buf = &mut raw[..];

        // aspect_ratio_info_present_flag: 0
        BsWriteOneBit(buf, &mut writer, 0);
        // overscan_info_present_flag: 0
        BsWriteOneBit(buf, &mut writer, 0);
        // video_signal_type_present_flag: 0
        BsWriteOneBit(buf, &mut writer, 0);
        // chroma_loc_info_present_flag: 0
        BsWriteOneBit(buf, &mut writer, 0);
        // timing_info_present_flag: 0
        BsWriteOneBit(buf, &mut writer, 0);
        // nal_hrd_parameters_present_flag: 1
        BsWriteOneBit(buf, &mut writer, 1);
        // cpb_cnt_minus1: ue(32) -> exceeds 31
        BsWriteUE(buf, &mut writer, 32);

        writer.flush(buf);
        let total_bits = writer.pos() * 8;
        let mut cursor = BsCursor::init(&raw, total_bits as i32).unwrap();
        let mut sps = SSps::default();
        assert_eq!(
            ParseVui(&mut sps, &raw, &mut cursor),
            ERR_INVALID_PARAMETERS
        );
    }

    #[test]
    fn parse_non_vcl_nal_rejects_empty_rbsp_without_reusing_stale_cursor() {
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.sRawData.grow_to(128).unwrap();
        ctx.sRawData.rewind();

        // Seed `ctx.sBs` with a non-empty buffer so a skipped `DecInitBits` would read
        // from this stale cursor.
        let stale = [0x42u8, 0x00, 0x1e, 0x9a, 0x74, 0x80, 0, 0, 0, 0];
        let stale_start = ctx.sRawData.append_raw(&stale);
        assert_eq!(
            DecInitBits(&mut ctx.sBs, &ctx.sRawData, stale_start, 48),
            ERR_NONE
        );

        // Append a 1-byte RBSP consisting only of the stop bit `0x80` (`iBitSize == 0`).
        let empty_rbsp = [0x80u8];
        let rbsp_start = ctx.sRawData.append_raw(&empty_rbsp);
        ctx.sRawData.zero_reserved();

        ctx.sCurNalHead.eNalUnitType = EWelsNalUnitType::NAL_UNIT_SPS;
        let err = ParseNonVclNal(&mut ctx, rbsp_start, 1, &[0, 0, 1, 0x67, 0x80]);
        assert_ne!(err, ERR_NONE);

        ctx.sCurNalHead.eNalUnitType = EWelsNalUnitType::NAL_UNIT_PPS;
        let err = ParseNonVclNal(&mut ctx, rbsp_start, 1, &[0, 0, 1, 0x68, 0x80]);
        assert_ne!(err, ERR_NONE);
    }

    #[test]
    fn parse_scaling_list_propagates_delta_scale_error() {
        use crate::encoder::vlc_encoder::{BsWriteOneBit, BsWriteSE};

        let mut raw = [0u8; 64];
        let mut writer = BsWriter::new();
        let buf = &mut raw[..];

        // seq_scaling_list_present_flag[0] = 1, followed by out-of-range delta_scale = 128 (> 127).
        BsWriteOneBit(buf, &mut writer, 1);
        BsWriteSE(buf, &mut writer, 128);
        writer.flush(buf);
        let total_bits = writer.pos() * 8;

        let mut cursor = BsCursor::init(&raw, total_bits as i32).unwrap();
        let sps = SSps::default();
        let src = ScalingListSource::of(&sps);
        let mut present = [false; 12];
        let mut list4x4 = [[0u8; 16]; 6];
        let mut list8x8 = [[0u8; 64]; 6];
        let ret = ParseScalingList(
            &src,
            &raw,
            &mut cursor,
            false,
            false,
            &mut present,
            &mut list4x4,
            &mut list8x8,
        );
        assert_eq!(ret, ERR_SCALING_LIST_DELTA_SCALE);
    }
}
