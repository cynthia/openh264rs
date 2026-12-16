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

//! # Reconstructed Picture & Reference Frame Management (`picture.h`)
//!
//! `codec/decoder/core/inc/picture.h`.
//!
//! [`SPicture`] is one decoded frame buffer, and serves several roles at once:
//!
//! 1. **Reconstruction target**: uncompressed YUV 4:2:0 planar samples assembled during
//!    macroblock reconstruction and in-loop deblocking.
//! 2. **Reference frame storage (DPB)**: held in the decoded picture buffer (`SPicBuff`)
//!    and read by inter-prediction motion compensation.
//! 3. **Direct mode and temporal MV cache**: macroblock types (`pMbType`), motion vectors
//!    (`pMv`) and reference indices (`pRefIndex`) for B-slice temporal direct mode.
//! 4. **Error-concealment metadata**: per-macroblock integrity flags and propagation
//!    counters (`iMbEcedNum`, `iMbEcedPropNum`).

#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![forbid(unsafe_code)]

// Constants matching OpenH264 common definitions (`wels_const_common.h` and `wels_common_defs.h`)

/// Number of 4x4 sub-blocks in a 16x16 macroblock.
pub const MB_BLOCK4x4_NUM: usize = 16;

/// Motion vector coordinate dimension (X and Y components).
pub const MV_A: usize = 2;

/// Total number of reference picture lists (LIST_0 and LIST_1).
pub const LIST_A: usize = 2;

/// Standard border padding width/height in pixels for SIMD memory alignment and FIR filtering.
pub const PADDING_LENGTH: i32 = 32;

/// Base H.264 slice types matching `EWelsSliceType` in `wels_common_defs.h`.
pub use crate::decoder::slice::EWelsSliceType;

pub use crate::safe::mb_grid::{MbArray, MbDims};
pub use crate::safe::plane::PaddedPlane;

/// A handle to one slot of the decoder's picture pool, declared in `safe/pool.rs`.
pub use crate::safe::pool::Id as PicId;

/// Reconstructed Picture definition.
///
/// Expresses reference pictures stored in the DPB, reconstructed pictures for display output,
/// and temporal motion vector caches for direct-mode B-slice decoding.
///
/// Matches C++ `struct SPicture` from `codec/decoder/core/inc/picture.h`.
#[derive(Debug, Clone)]
pub struct SPicture {
    // =========================================================================
    // Payload Pixel Buffers & Geometries
    // =========================================================================
    /// The three owned sample planes: 0 Y (luma), 1 Cb, 2 Cr.
    ///
    /// Reached through [`plane`](Self::plane) / [`plane_mut`](Self::plane_mut), and
    /// through [`data_ptr`](Self::data_ptr) / [`linesize`](Self::linesize).
    ///
    ///
    /// A picture with **no** sample memory — `AllocPicture`'s `bParseOnly` arm, and
    /// [`Default`] — carries three [`PaddedPlane::empty`] planes: strides, no bytes.
    planes: [PaddedPlane; 3],

    // =========================================================================
    // Error Concealment & Syntax Flags
    // =========================================================================
    /// Flag indicating whether the picture is an IDR (Instantaneous Decoder Refresh) keyframe.
    pub bIdrFlag: bool,

    /// Active picture width in luma pixels (from Sequence Parameter Set).
    pub iWidthInPixel: i32,

    /// Active picture height in luma pixels (from Sequence Parameter Set).
    pub iHeightInPixel: i32,

    /// Picture Order Count (POC) parsed from the slice header.
    pub iFramePoc: i32,

    // =========================================================================
    // Reference Picture Management
    // =========================================================================
    /// `true` if this picture is currently marked as a reference frame in the DPB.
    pub bUsedAsRef: bool,

    /// `true` if this picture is marked as a Long-Term Reference (LTR) frame.
    pub bIsLongRef: bool,

    /// Reference usage counter. Prevents buffer recycling while held by threads or DPB lists.
    pub iRefCount: i8,

    /// Callback invoked to clear reference marking and unreference the picture.
    ///
    /// `void (*pSetUnRef) (PPicture pPic)` — `picture.h:73`. A `&mut SPicture`
    /// parameter has the same `extern "C"` ABI as a `*mut SPicture` one.
    pub pSetUnRef: Option<extern "C" fn(&mut SPicture)>,

    /// `true` if all macroblocks in this picture were completely and cleanly decoded from the bitstream.
    pub bIsComplete: bool,

    /// `true` if this picture is a synthetic "non-existing" short-term reference generated
    /// to fill a `frame_num` gap (ITU-T H.264 8.2.5.2).
    pub bIsNonExisting: bool,

    /// `true` when every macroblock slot in `pRefIndex[LIST_1]` holds `REF_NOT_IN_LIST`
    /// and every slot in `pMv[LIST_1]` holds `[0; MV_A]`, so P-slices can skip clearing it.
    pub bList1Clean: bool,

    /// `true` once a B-slice has begun writing into this picture since it was last leased
    /// from the pool, preventing a later P-slice in the same picture from bulk-clearing L1.
    pub bList1WrittenCurPic: bool,

    // =========================================================================
    // Scalable Video Coding (SVC) & Identification Tags
    // =========================================================================
    /// SVC Temporal Layer Identifier (T_id in [0, 7]).
    pub uiTemporalId: u8,

    /// SVC Spatial Dependency Layer Identifier (D_id in [0, 7]).
    pub uiSpatialId: u8,

    /// SVC Quality Layer Identifier (Q_id in [0, 15]).
    pub uiQualityId: u8,

    /// `frame_num` syntax element parsed from slice header.
    pub iFrameNum: i32,

    /// Normalized frame wrap number used during reference picture list construction.
    pub iFrameWrapNum: i32,

    /// Long-term frame index assigned via MMCO commands (`long_term_frame_idx`).
    pub iLongTermFrameIdx: i32,

    /// Derived long-term picture number (`long_term_pic_num`).
    pub uiLongTermPicNum: u32,

    /// Bound Sequence Parameter Set ID (`seq_parameter_set_id`).
    pub iSpsId: i32,

    /// Bound Picture Parameter Set ID (`pic_parameter_set_id`).
    pub iPpsId: i32,

    /// Presentation timestamp (PTS) in microseconds / clock ticks.
    pub uiTimeStamp: u64,

    /// Index of this picture node inside the parent `SPicBuff` buffer pool.
    pub iPicBuffIdx: i32,

    /// The pool slot this picture occupies, or `None` for a picture that is not in
    /// the pool at all (e.g., standalone test fixtures).
    ///
    /// Not `iPicBuffIdx`: that one is written in `PrefetchPic`, so it reads as slot 0 for
    /// a picture that has never been prefetched and cannot serve as an identity. Maintained
    /// by [`PicPool`](crate::decoder::pic_queue::PicPool) at construction and across
    /// `IncreasePicBuff` / `DecreasePicBuff` resizes.
    slot: Option<PicId>,

    /// Primary slice type of the picture (`I_SLICE`, `P_SLICE`, `B_SLICE`, etc.).
    pub eSliceType: EWelsSliceType,

    /// Flag indicating that this picture begins a new video sequence.
    pub bNewSeqBegin: bool,

    /// Total number of macroblocks in this picture that underwent error concealment.
    pub iMbEcedNum: i32,

    /// Number of macroblocks affected by error-concealment propagation.
    pub iMbEcedPropNum: i32,

    /// Total macroblock count in this picture (iMbWidth * iMbHeight).
    pub iMbNum: i32,

    // =========================================================================
    // Macroblock Level Metadata & Direct Mode Caches
    // =========================================================================
    /// Macroblock coding types (`MB_TYPE_*`), read by direct-mode derivation.
    pub pMbType: MbArray<u32>,

    /// Motion vectors per 4x4 block for `LIST_0` and `LIST_1` (B-slice direct mode).
    pub pMv: [MbArray<[[i16; MV_A]; MB_BLOCK4x4_NUM]>; LIST_A],

    /// Reference indices per 4x4 block for `LIST_0` and `LIST_1` (direct mode).
    pub pRefIndex: [MbArray<[i8; MB_BLOCK4x4_NUM]>; LIST_A],

    /// `pRefPicture[LIST_A]` — `picture.h:109`. The reference *picture* each 8x8 block of
    /// each macroblock predicts from, resolved through the reference lists of the slice that
    /// coded the macroblock.
    ///
    /// 8.7.2.1 derives an edge's boundary strength from which pictures are referenced, and an
    /// index names a picture only together with its own slice's lists. Four entries per
    /// macroblock in 8x8 raster order (0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right);
    /// `None` where that list is unused. Written by
    /// [`WelsRecordRefPicturesSlice`](crate::decoder::deblocking::WelsRecordRefPicturesSlice).
    pub pRefPicture: [MbArray<[Option<PicId>; 4]>; LIST_A],

    /// This picture's own reference lists, as **slot handles** — snapshotted when the
    /// picture is marked as a reference, and read back by `MapColToList0` when a
    /// later B slice uses temporal direct mode.
    pub pRefPic: [[Option<PicId>; 17]; LIST_A],

    /// `true` while newly zero-allocated active plane samples have not yet been fully
    /// overwritten by decoded pixels or lazily materialized to neutral gray (`128`).
    pub(crate) planes_zero_init: bool,

    /// `true` while newly zero-allocated border padding has not yet been overwritten by
    /// [`expand_as_reference`](Self::expand_as_reference) or lazy `128` fill.
    pub(crate) borders_zero_init: bool,

    /// Whether `pRefPicture[list]` may contain `Some(_)` handles from an earlier frame.
    /// Starts `false` on fresh all-`None` allocations and lets `DecodeCurrentAccessUnit`
    /// skip redundant full-picture `fill([None; 4])` clears.
    pub(crate) ref_pic_dirty: [bool; LIST_A],
}

impl Default for SPicture {
    fn default() -> Self {
        Self {
            // Every `SPicture::default()` is a test fixture; the live path is
            // `with_planes`.
            planes: [
                PaddedPlane::empty(0),
                PaddedPlane::empty(0),
                PaddedPlane::empty(0),
            ],
            bIdrFlag: false,
            iWidthInPixel: 0,
            iHeightInPixel: 0,
            iFramePoc: 0,
            bUsedAsRef: false,
            bIsLongRef: false,
            iRefCount: 0,
            pSetUnRef: None,
            bIsComplete: false,
            bIsNonExisting: false,
            bList1Clean: false,
            bList1WrittenCurPic: true,
            uiTemporalId: 0,
            uiSpatialId: 0,
            uiQualityId: 0,
            iFrameNum: 0,
            iFrameWrapNum: 0,
            iLongTermFrameIdx: 0,
            uiLongTermPicNum: 0,
            iSpsId: 0,
            iPpsId: 0,
            uiTimeStamp: 0,
            iPicBuffIdx: 0,
            slot: None,
            eSliceType: EWelsSliceType::UNKNOWN_SLICE,
            bNewSeqBegin: false,
            iMbEcedNum: 0,
            iMbEcedPropNum: 0,
            iMbNum: 0,
            // A picture that has not been through `AllocPicture` covers no macroblocks.
            pMbType: MbArray::empty(),
            pMv: [MbArray::empty(), MbArray::empty()],
            pRefIndex: [MbArray::empty(), MbArray::empty()],
            pRefPicture: [MbArray::empty(), MbArray::empty()],
            pRefPic: [[None; 17]; LIST_A],
            planes_zero_init: false,
            borders_zero_init: false,
            ref_pic_dirty: [false; LIST_A],
        }
    }
}

impl SPicture {
    /// A picture carrying the three planes `AllocPicture` builds and fills.
    ///
    /// `eSliceType` is `P_SLICE`, not [`Default`]'s `UNKNOWN_SLICE`: the allocation zeroes
    /// and `P_SLICE == 0`.
    pub fn with_planes(planes: [PaddedPlane; 3], dims: MbDims) -> Self {
        Self {
            planes,
            eSliceType: EWelsSliceType::P_SLICE,
            // The per-macroblock families are sized from `uiMbWidth * uiMbHeight`.
            pMbType: MbArray::new(dims, 0),
            pMv: [
                MbArray::new(dims, [[0; MV_A]; MB_BLOCK4x4_NUM]),
                MbArray::new(dims, [[0; MV_A]; MB_BLOCK4x4_NUM]),
            ],
            pRefIndex: [
                MbArray::new(dims, [0; MB_BLOCK4x4_NUM]),
                MbArray::new(dims, [0; MB_BLOCK4x4_NUM]),
            ],
            // `pic_queue.cpp:128-131`.
            pRefPicture: [MbArray::new(dims, [None; 4]), MbArray::new(dims, [None; 4])],
            bList1WrittenCurPic: false,
            ..Default::default()
        }
    }

    /// Plane `i` — 0 Y, 1 Cb, 2 Cr.
    ///
    /// # Panics
    /// If `i > 2`.
    #[inline]
    pub fn plane(&self, i: usize) -> &PaddedPlane {
        &self.planes[i]
    }

    /// Mutable form of [`plane`](Self::plane).
    #[inline]
    pub fn plane_mut(&mut self, i: usize) -> &mut PaddedPlane {
        &mut self.planes[i]
    }

    /// All three planes at once, as disjoint mutable borrows.
    ///
    /// [`plane_mut`](Self::plane_mut) takes `&mut self` per call, so two planes cannot be
    /// held together through it; the chroma deblocking kernels take Cb and Cr in one call.
    #[inline]
    pub fn planes_mut(&mut self) -> &mut [PaddedPlane; 3] {
        &mut self.planes
    }

    /// Checks if the picture buffer is free and available for recycling in the DPB pool.
    ///
    /// A picture node in `SPicBuff` is eligible for reuse if and only if:
    /// `!bUsedAsRef && iRefCount <= 0`
    #[inline]
    pub fn is_free(&self) -> bool {
        !self.bUsedAsRef && self.iRefCount <= 0
    }

    /// The pool slot this picture occupies, or `None` if it is not in the pool.
    #[inline]
    pub fn pic_id(&self) -> Option<PicId> {
        self.slot
    }

    /// Records the slot this picture occupies in the pool.
    ///
    /// Called by [`PicPool`](crate::decoder::pic_queue::PicPool) at construction
    /// (`CreatePicBuff` / `PicPool::over`), on newly appended slots in `IncreasePicBuff`,
    /// and on surviving slots after reorder/shrink in `DecreasePicBuff`.
    #[inline]
    pub(crate) fn set_pic_id(&mut self, id: PicId) {
        self.slot = Some(id);
    }

    /// Marks active planes and border padding as lazily OS-zeroed (needing `128` fill
    /// only if read or finalized before being fully decoded and expanded).
    #[inline]
    pub(crate) fn mark_planes_zero_init(&mut self) {
        self.planes_zero_init = true;
        self.borders_zero_init = true;
    }

    /// Marks active planes and border padding as fully materialized (no lazy `128` fill needed).
    #[inline]
    pub(crate) fn mark_planes_initialized(&mut self) {
        self.planes_zero_init = false;
        self.borders_zero_init = false;
    }

    /// Cold fallback: fills all sample plane allocations with neutral gray (`128`),
    /// matching `alloc_picture`'s eager initialization.
    #[cold]
    #[inline(never)]
    pub(crate) fn fill_planes_128(&mut self) {
        for i in 0..3 {
            let plane = self.plane_mut(i);
            if !plane.is_empty() {
                plane.as_mut_slice().fill(128);
            }
        }
        self.planes_zero_init = false;
        self.borders_zero_init = false;
    }

    /// Cold fallback: fills only the padded border region (and any trailing alignment rows)
    /// with neutral gray (`128`), preserving decoded active pixels.
    #[cold]
    #[inline(never)]
    pub(crate) fn fill_borders_128(&mut self) {
        if !self.borders_zero_init {
            return;
        }
        let specs = [
            (
                0usize,
                self.iWidthInPixel.max(0) as usize,
                self.iHeightInPixel.max(0) as usize,
                PADDING_LENGTH as usize,
            ),
            (
                1,
                (self.iWidthInPixel.max(0) >> 1) as usize,
                (self.iHeightInPixel.max(0) >> 1) as usize,
                (PADDING_LENGTH >> 1) as usize,
            ),
            (
                2,
                (self.iWidthInPixel.max(0) >> 1) as usize,
                (self.iHeightInPixel.max(0) >> 1) as usize,
                (PADDING_LENGTH >> 1) as usize,
            ),
        ];
        for (i, w, h, pad) in specs {
            let plane = self.plane_mut(i);
            if plane.is_empty() {
                continue;
            }
            let stride = plane.stride();
            let lead = plane.lead();
            let origin = plane.origin();
            let buf = plane.as_mut_slice();
            let top_end = lead.saturating_add(pad * stride).min(buf.len());
            buf[..top_end].fill(128);
            for r in 0..h {
                let row_start = origin + r * stride;
                if row_start < pad || row_start + w > buf.len() {
                    break;
                }
                buf[row_start - pad..row_start].fill(128);
                let right_end = (row_start - pad + stride).min(buf.len());
                buf[row_start + w..right_end].fill(128);
            }
            let bot_start = lead
                .saturating_add((pad + h).saturating_mul(stride))
                .min(buf.len());
            buf[bot_start..].fill(128);
        }
        self.borders_zero_init = false;
    }

    /// Cold fallback: for a fresh OS-zeroed picture that did not decode every macroblock
    /// cleanly (or is referenced mid-frame), fills every undecoded macroblock and any
    /// unexpanded border with neutral gray (`128`).
    #[cold]
    #[inline(never)]
    pub(crate) fn fill_unwritten_128(
        &mut self,
        decoded: &[bool],
        mb_width: usize,
        mb_height: usize,
    ) {
        if !self.planes_zero_init && !self.borders_zero_init {
            return;
        }
        let mb_total = mb_width.saturating_mul(mb_height);
        if decoded.is_empty() || mb_total == 0 {
            self.fill_planes_128();
            return;
        }
        if self.planes_zero_init {
            for mb_y in 0..mb_height {
                for mb_x in 0..mb_width {
                    let xy = mb_y * mb_width + mb_x;
                    if decoded.get(xy).copied().unwrap_or(false) {
                        continue;
                    }
                    let y0 = mb_y * 16;
                    let x0 = mb_x * 16;
                    let py = self.plane_mut(0);
                    if !py.is_empty() {
                        let stride = py.stride();
                        let origin = py.origin();
                        let buf = py.as_mut_slice();
                        for r in 0..16 {
                            let s = origin + (y0 + r) * stride + x0;
                            if s + 16 <= buf.len() {
                                buf[s..s + 16].fill(128);
                            }
                        }
                    }
                    let cy0 = mb_y * 8;
                    let cx0 = mb_x * 8;
                    for ci in 1..=2 {
                        let pc = self.plane_mut(ci);
                        if !pc.is_empty() {
                            let stride = pc.stride();
                            let origin = pc.origin();
                            let buf = pc.as_mut_slice();
                            for r in 0..8 {
                                let s = origin + (cy0 + r) * stride + cx0;
                                if s + 8 <= buf.len() {
                                    buf[s..s + 8].fill(128);
                                }
                            }
                        }
                    }
                }
            }
            self.planes_zero_init = false;
        }
        self.fill_borders_128();
    }
}

impl SPicture {
    // =========================================================================
    // Plane accessors — the one way in
    //
    // Not a stored mirror: nothing caches a `pData` beside the plane that owns it.
    // =========================================================================

    /// Bytes per row of plane `i` — the C++ `iLinesize[i]`, derived from the plane that
    /// owns those bytes rather than stored beside it.
    ///
    /// # Panics
    /// If `i > 2`. There are three planes.
    #[inline]
    pub fn linesize(&self, i: usize) -> i32 {
        self.planes[i].stride() as i32
    }

    /// Logical `(0, 0)` of plane `i` as a raw pointer, for the kernels that take a pointer
    /// and a stride.
    ///
    /// `pBuffer[i] + origin`, computed on demand rather than stored, so it cannot go stale.
    /// Null when the picture has no sample memory — `AllocPicture`'s `bParseOnly` arm carries
    /// strides and no bytes, and every caller tests for that with `.is_null()`. An empty
    /// `Vec`'s `as_mut_ptr()` is dangling-but-non-null, so emptiness is checked instead.
    ///
    /// The public output path hands these pointers to the API
    /// consumer, where they outlive the call by contract.
    ///
    /// # Provenance
    ///
    /// The returned pointer must be able to reach the padding *behind* it: `expand_picture`
    /// recovers the allocation with `sub(pad * stride + pad)`, and motion compensation reads
    /// at negative coordinates after clamping. So it derives from the whole buffer and then
    /// moves the address with `wrapping_add`, which does not narrow provenance and needs no
    /// `unsafe`. `plane.as_mut_slice()[origin..].as_mut_ptr()` gives the same address but
    /// hands out provenance over `[origin..]` only, which is UB at the first border read.
    ///
    /// # Aliasing
    ///
    /// `root_ptr` reads the address out of the `Vec`'s own header with no reference formed,
    /// so repeated calls are sibling `SharedReadWrite` derivations that coexist — which is
    /// what every raw cursor here assumes. `as_mut_slice().as_mut_ptr()` would be a `Unique`
    /// retag over the whole allocation, popping the cursor the previous call returned.
    #[inline]
    pub fn data_ptr(&mut self, i: usize) -> *mut u8 {
        let plane = &mut self.planes[i];
        if plane.is_empty() {
            return std::ptr::null_mut();
        }
        let origin = plane.origin();
        plane.root_ptr().wrapping_add(origin)
    }

    /// `ExpandReferencingPicture` for a picture the caller holds as a borrow.
    ///
    /// A picture owns its planes, so `plane_mut(i).as_mut_slice()` already *is* the padded
    /// allocation `expand_picture` wants and `origin()` is its `pad * stride + pad`; the raw
    /// plane pointers `common::expand_pic` takes are for the encoder, whose pictures are not
    /// `SPicture`. An empty plane is skipped, where the raw form checked for null.
    pub fn expand_as_reference(&mut self) {
        let (kiWidthY, kiHeightY) = (self.iWidthInPixel, self.iHeightInPixel);
        let planes = [
            (0usize, kiWidthY, kiHeightY, PADDING_LENGTH as usize),
            (
                1,
                kiWidthY >> 1,
                kiHeightY >> 1,
                (PADDING_LENGTH >> 1) as usize,
            ),
            (
                2,
                kiWidthY >> 1,
                kiHeightY >> 1,
                (PADDING_LENGTH >> 1) as usize,
            ),
        ];
        for (i, pic_w, pic_h, pad) in planes {
            let stride = self.linesize(i) as usize;
            let plane = self.plane_mut(i);
            if plane.is_empty() {
                continue;
            }
            crate::common::expand_pic::expand_picture(
                plane.padded_slice_mut(),
                stride,
                pic_w as usize,
                pic_h as usize,
                pad,
            );
        }
        self.borders_zero_init = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_picture_initialization() {
        let mut pic = SPicture::default();
        assert!(pic.is_free());
        assert!(!pic.bUsedAsRef);
        assert_eq!(pic.iRefCount, 0);
        assert_eq!(pic.eSliceType, EWelsSliceType::UNKNOWN_SLICE);
        // The all-null, all-zero plane state.
        assert!(pic.plane(0).is_empty());
        assert_eq!(pic.linesize(0), 0);
        assert_eq!(pic.data_ptr(0), std::ptr::null_mut());
    }

    /// `with_planes` and [`Default`] disagree on `eSliceType`: the allocation zeroes, so
    /// the live value is `P_SLICE`.
    #[test]
    fn with_planes_reproduces_the_zeroed_allocation_not_default() {
        let pic = SPicture::with_planes(
            [
                PaddedPlane::empty(0),
                PaddedPlane::empty(0),
                PaddedPlane::empty(0),
            ],
            MbDims::none(),
        );
        assert_eq!(pic.eSliceType, EWelsSliceType::P_SLICE);
        assert_eq!(
            SPicture::default().eSliceType,
            EWelsSliceType::UNKNOWN_SLICE
        );
        assert_eq!(
            EWelsSliceType::P_SLICE as i32,
            0,
            "the zero is what makes it the live value"
        );
    }

    /// `data_ptr` is `pBuffer[i] + origin` computed on demand, and the plane reaches
    /// backwards into the padding: one sample diagonally behind the origin (motion
    /// compensation past the picture edge) and the full top-left padding corner.
    #[test]
    fn data_ptr_reaches_the_padding_behind_the_logical_origin() {
        let (w, h, pad, stride) = (176usize, 144usize, 32usize, 240usize);
        let mut pic = SPicture::with_planes(
            [
                PaddedPlane::new(w, h, pad, stride),
                PaddedPlane::new(w / 2, h / 2, pad / 2, stride / 2),
                PaddedPlane::new(w / 2, h / 2, pad / 2, stride / 2),
            ],
            MbDims::none(),
        );
        pic.plane_mut(0).set(0, 0, 0x5A);
        pic.plane_mut(0).set(-1, -1, 0xC3);
        pic.plane_mut(0).set(-(pad as isize), -(pad as isize), 0x7E);

        let origin = pic.plane(0).origin();
        let len = pic.plane(0).as_slice().len();
        assert_eq!(
            origin,
            (1 + stride) * pad,
            "the C's (1 + iLinesize[0]) * PADDING_LENGTH"
        );

        let expected_origin_ptr = pic.plane(0).as_slice()[origin..].as_ptr() as *mut u8;
        let p = pic.data_ptr(0);
        assert_eq!(p, expected_origin_ptr);
        assert_eq!(pic.plane(0).at(0, 0), 0x5A);
        assert_eq!(
            pic.plane(0).as_slice()[origin - (stride + 1)],
            0xC3,
            "one sample diagonally behind the origin — an MV past the picture edge"
        );
        assert_eq!(
            pic.plane(0).as_slice()[0],
            0x7E,
            "the top-left corner of the padding"
        );
        assert_eq!(
            len,
            (h + 2 * pad) * stride,
            "the padded picture is the whole allocation here"
        );

        assert_eq!(pic.linesize(0), stride as i32);
        assert_eq!(pic.linesize(1), (stride / 2) as i32);
    }

    /// `data_ptr` resolves the same plane to the same origin address across repeated calls.
    #[test]
    fn data_ptr_twice_leaves_the_first_cursor_usable() {
        let (w, h, pad, stride) = (176usize, 144usize, 32usize, 240usize);
        let mut pic = SPicture::with_planes(
            [
                PaddedPlane::new(w, h, pad, stride),
                PaddedPlane::new(w / 2, h / 2, pad / 2, stride / 2),
                PaddedPlane::new(w / 2, h / 2, pad / 2, stride / 2),
            ],
            MbDims::none(),
        );

        let first = pic.data_ptr(0);
        let second = pic.data_ptr(0);
        assert_eq!(first, second, "the same plane resolves to the same address");

        pic.plane_mut(0).set(0, 0, 0x5A);
        assert_eq!(pic.plane(0).at(0, 0), 0x5A);

        pic.plane_mut(0).set(0, 0, 0xC3);
        assert_eq!(pic.plane(0).at(0, 0), 0xC3);

        let chroma = pic.data_ptr(1);
        let luma_again = pic.data_ptr(0);
        assert_eq!(luma_again, first);
        assert_ne!(chroma, luma_again);
        pic.plane_mut(1).set(0, 0, 0x7E);
        assert_eq!(pic.plane(1).at(0, 0), 0x7E);
        assert_eq!(
            pic.plane(0).at(0, 0),
            0xC3,
            "re-deriving plane 0 did not disturb it"
        );
    }

    /// The recycling predicate `PrefetchPic` scans on.
    #[test]
    fn test_picture_is_free_predicate() {
        let mut pic = SPicture::default();
        assert!(pic.is_free());

        pic.bUsedAsRef = true;
        assert!(!pic.is_free());

        pic.bUsedAsRef = false;
        pic.iRefCount = 1;
        assert!(
            !pic.is_free(),
            "a held picture is not recyclable even when unmarked"
        );

        pic.iRefCount = 0;
        assert!(pic.is_free());
    }
}
