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

#![deny(unsafe_code)]

//! # Decoded Picture Buffer Pool & Recycled Picture Queue
//!
//! C++: `codec/decoder/core/inc/pic_queue.h`, `codec/decoder/core/src/pic_queue.cpp`.
//!
//! The pre-allocated recycled picture buffer pool ([`SPicBuff`]) and the reconstructed
//! picture ([`SPicture`]) memory management for the H.264 / AVC decoder.

#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![forbid(unsafe_code)]

use crate::decoder::error_code::{ERR_INFO_INVALID_PARAM, ERR_INFO_OUT_OF_MEMORY, ERR_NONE};

// ============================================================================
// Constants & Geometry Macro Definitions
// ============================================================================

/// Pixel boundary alignment applied to frame buffer width and height dimensions.
pub const PICTURE_RESOLUTION_ALIGNMENT: i32 = 32;

/// Perimeter reference extension padding in pixels around all 4 edges.
pub const PADDING_LENGTH: i32 = 32;

/// Motion vector list count.
pub const LIST_A: usize = 2;

// ============================================================================
// Data Structures & Enums
// ============================================================================

pub use crate::decoder::picture::SPicture;
use crate::safe::mb_grid::MbDims;
pub use crate::safe::plane::PaddedPlane;
pub use crate::safe::pool::{Pool, PoolRest};

/// A handle to one slot of the decoder's [`PicPool`].
///
/// Identity is slot equality: two pictures are "the same reference" when they occupy
/// the same pool slot, never when they merely share a POC.
pub type PicId = Id;

/// Allocation parameters saved on a lazily materialized [`PicPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LazyPicSpec {
    parse_only: bool,
    width: i32,
    height: i32,
    eager_fill_128: bool,
}

/// The decoder's recycled picture pool — C++ `SPicBuff` (`pic_queue.h:45-49`).
#[derive(Debug)]
pub struct PicPool {
    /// One slot per picture capacity, sized in [`CreatePicBuff`] (or reserved as
    /// `None` in [`CreatePicBuffLazy`]) and recycled thereafter.
    ///
    /// `None` is an empty slot, which lazy pools, partial-failure, and teardown
    /// paths produce and every scan tests for.
    slots: Pool<PicSlot>,
    /// The C's `iCurrentIdx` — the circular cursor both prefetch scans advance.
    cursor: i32,
    /// When `Some`, `prefetch_free` materializes `None` slots on demand using this
    /// geometry only after checking already-materialized recyclable slots.
    lazy: Option<LazyPicSpec>,
}

/// What one pool slot holds: the picture, owned, or nothing.
pub type PicSlot = Option<Box<SPicture>>;

/// The C's name for [`PicPool`].
pub type SPicBuff = PicPool;

/// A decode bracket's view of the pool: `PicId` → picture, with the pool reached once
/// at the bracket top and nowhere below it.
#[derive(Clone, Copy, Debug)]
pub struct PicRefs<'a> {
    view: PicView<'a>,
}

/// The three states a bracket's view can be in.
///
/// [`Split`](PicView::Split) is the one the decode brackets take; the other two exist
/// because a bracket can open with no pool (`None` before `CreatePicBuff` and after
/// `DestroyPicBuff`) or with no current picture.
#[derive(Clone, Copy, Debug)]
enum PicView<'a> {
    /// No pool.
    None,
    /// A pool with no slot held mutably.
    Whole(&'a PicPool),
    /// [`PicPool::cur_and_rest_mut`]'s half: one slot held mutably by the caller,
    /// every other readable — [`Pool::mut_and_rest`]'s halves. The current slot's index
    /// is encoded by `rest`'s `lo.len()`.
    Split(PoolRest<'a, PicSlot>),
}

impl<'a> PicRefs<'a> {
    /// The bracket top's derivation, for a scope that holds no picture mutably.
    #[inline]
    pub fn over(pool: Option<&'a PicPool>) -> Self {
        Self {
            view: match pool {
                Some(pool) => PicView::Whole(pool),
                None => PicView::None,
            },
        }
    }

    /// [`PicPool::cur_and_rest_mut`]'s half — the split view.
    #[inline(always)]
    fn split(rest: PoolRest<'a, PicSlot>) -> Self {
        Self {
            view: PicView::Split(rest),
        }
    }

    /// The reader's form of [`classify`](Self::classify): the picture a stored handle
    /// names, resolved against the picture the bracket is holding. Reads of a
    /// reference — POCs, `bIsComplete`, `bIsLongRef`, the colocated macroblock's
    /// motion — take the current picture as just another source.
    ///
    /// The current slot is never resolved through [`PoolRest::get`], which panics on
    /// it; that is what `cur` is for. Motion compensation writes while it reads and
    /// asks [`classify`](Self::classify) directly instead.
    ///
    /// `cur` is an `Option` because a bracket can open on an empty slot: the view still
    /// knows the slot's identity.
    #[inline(always)]
    pub fn resolve<'s>(
        &self,
        slot: Option<PicId>,
        cur: Option<&'s SPicture>,
    ) -> Option<&'s SPicture>
    where
        'a: 's,
    {
        match self.classify(slot) {
            RefSlot::Empty => None,
            RefSlot::Current => cur,
            RefSlot::Other(pic) => Some(pic),
        }
    }

    /// What a stored handle names, telling the picture this bracket is writing apart
    /// from the rest.
    ///
    /// Error concealment's copy paths spell this test `same_picture(pSrcPic, pDstPic)`
    /// and skip a reference that is also their destination. Motion compensation takes
    /// the `Current` arm to `mc_luma_same` (`common/mc.rs`), where source and
    /// destination are one allocation and there is no second cursor to build.
    #[inline(always)]
    pub fn classify(&self, slot: Option<PicId>) -> RefSlot<'a> {
        let Some(id) = slot else {
            return RefSlot::Empty;
        };
        match &self.view {
            PicView::Split(rest) => match rest.get_other(id) {
                Some(Some(pic)) => RefSlot::Other(pic),
                Some(None) => RefSlot::Empty,
                None => RefSlot::Current,
            },
            PicView::Whole(pool) => match pool.slot(id) {
                Some(pic) => RefSlot::Other(pic),
                None => RefSlot::Empty,
            },
            PicView::None => RefSlot::Empty,
        }
    }
}

/// [`PicRefs::classify`]'s answer.
#[derive(Debug)]
pub enum RefSlot<'a> {
    /// No pool, no handle, or an empty slot.
    Empty,
    /// The handle names the picture the bracket holds mutably.
    Current,
    /// A reference picture, disjoint from the bracket's mutable half.
    Other(&'a SPicture),
}

impl RefSlot<'_> {
    /// The resolved picture's `iFramePoc`, or `None` for the arms that carry no
    /// picture — `Current` among them.
    #[inline]
    pub fn poc(&self) -> Option<i32> {
        match self {
            RefSlot::Other(pic) => Some(pic.iFramePoc),
            _ => None,
        }
    }
}

impl PicPool {
    /// Slot count — the C's `iCapacity`.
    #[inline]
    pub fn capacity(&self) -> i32 {
        self.slots.len() as i32
    }

    /// The circular cursor — the C's `iCurrentIdx`.
    #[cfg(test)]
    #[inline]
    pub fn cursor(&self) -> i32 {
        self.cursor
    }

    /// A handle to slot `index`.
    ///
    /// # Panics
    /// If `index` is outside the pool.
    #[inline]
    pub fn id(&self, index: usize) -> PicId {
        self.slots.id(index)
    }

    /// Returns a reference to the picture in slot `id`, or `None` if the slot is empty.
    #[inline(always)]
    pub fn slot(&self, id: PicId) -> Option<&SPicture> {
        self.slots.get(id).as_deref()
    }

    /// [`slot`](Self::slot)'s mutable form, for the paths that write through what they
    /// resolve: the DPB's marks and counts, the AU loop's per-picture stamps, error
    /// concealment's destination.
    #[inline]
    pub fn slot_mut(&mut self, id: PicId) -> Option<&mut SPicture> {
        self.slots.get_mut(id).as_deref_mut()
    }

    /// The picture in slot `index`, or `None` if `index` is outside the pool.
    #[inline]
    pub fn slot_at_mut(&mut self, index: i32) -> Option<&mut SPicture> {
        if index >= 0 && index < self.capacity() {
            let id = self.id(index as usize);
            self.slot_mut(id)
        } else {
            None
        }
    }

    /// The bracket top: the picture being decoded as `&mut`, and a read view of every
    /// other slot — [`Pool::mut_and_rest`] in the decoder's terms. The three slice
    /// brackets, the DPB regions and error concealment's copy operations open with
    /// this, and below one of them the pool is not reached at all, so the whole scope
    /// runs on a single borrow.
    ///
    /// The view carries no address for the current slot: it is answered by identity
    /// (`RefSlot::Current`) and the caller supplies the picture it already holds.
    #[inline]
    pub fn cur_and_rest_mut(&mut self, cur: PicId) -> (Option<&mut SPicture>, PicRefs<'_>) {
        let (slot, rest) = self.slots.mut_and_rest(cur);
        (slot.as_deref_mut(), PicRefs::split(rest))
    }

    /// A whole-pool read view, for a bracket that holds no picture mutably.
    #[inline]
    pub fn refs(&self) -> PicRefs<'_> {
        PicRefs::over(Some(self))
    }

    /// A slot is recyclable when it holds a picture and that picture is
    /// [`SPicture::is_free`] — `!bUsedAsRef && iRefCount <= 0`.
    #[inline]
    fn is_recyclable(&self, index: usize) -> bool {
        match self.slots.get(self.id(index)) {
            Some(pic) => pic.is_free(),
            None => false,
        }
    }

    /// `PrefetchPic`'s two-pass circular scan for a recyclable slot.
    ///
    /// For eager pools (`lazy == None`), pass 1 walks `cursor + 1 .. capacity` and
    /// pass 2 wraps over `0 ..= cursor`. The cursor lands on the winning index, or,
    /// when pass 2 finds nothing, where the scan stopped (bounded by `capacity`).
    ///
    /// For lazy pools (`lazy == Some`), delegates to [`Self::prefetch_free_lazy`],
    /// reusing already-materialized recyclable slots (skipping `cursor` first) before
    /// allocating a `None` slot on demand.
    pub fn prefetch_free(&mut self) -> Option<PicId> {
        self.prefetch_free_excluding(None)
    }

    /// Like [`Self::prefetch_free`], preferring not to recycle `exclude` on lazy pools
    /// unless every other slot is materialized and currently in use.
    pub(crate) fn prefetch_free_excluding(&mut self, exclude: Option<PicId>) -> Option<PicId> {
        let capacity = self.capacity();
        if capacity == 0 {
            return None;
        }
        if let Some(spec) = self.lazy {
            return self.prefetch_free_lazy(spec, exclude);
        }

        // Pass 1: forward from cursor + 1.
        let mut index = self.cursor + 1;
        while index < capacity {
            if self.is_recyclable(index as usize) {
                self.cursor = index;
                self.stamp_buff_idx(index);
                return Some(self.id(index as usize));
            }
            index += 1;
        }

        // Pass 2: wrap to 0 and walk up to and including the cursor.
        index = 0;
        let mut found = None;
        while index <= self.cursor && index < capacity {
            if self.is_recyclable(index as usize) {
                found = Some(index);
                break;
            }
            index += 1;
        }

        self.cursor = index;
        let found = found?;
        // `index == found` here: the loop above breaks without advancing, and the
        // `found?` above is the only way past a scan that did not.
        self.stamp_buff_idx(found);
        Some(self.id(found as usize))
    }

    /// Returns `true` when this pool allocates `None` slots lazily on demand.
    #[inline]
    pub(crate) fn is_lazy(&self) -> bool {
        self.lazy.is_some()
    }

    /// Lazy variant of [`Self::prefetch_free`]: avoids faulting and 128-filling unused
    /// DPB slots on startup and keeps the active working set bounded to peak occupancy
    /// (plus one spare so `cursor` is skipped first).
    fn prefetch_free_lazy(&mut self, spec: LazyPicSpec, exclude: Option<PicId>) -> Option<PicId> {
        let capacity = self.capacity();
        let cursor = self.cursor.clamp(0, capacity);
        let mut excluded_idx: Option<i32> = None;

        // Pass 1: reuse an already-materialized recyclable slot other than `cursor`
        // (and `exclude`, e.g. `prev_pic_id` during multi-frame `WelsFillFrameNumGaps`),
        // preserving circular order from `cursor + 1`. Keeping `cursor` behind Pass 2
        // prevents an in-frame EC or gap-fill prefetch from overwriting a freshly
        // prefetched non-reference `pDec` whose ref flags are still clear.
        for index in (cursor + 1..capacity).chain(0..cursor) {
            if self.is_recyclable(index as usize) {
                let id = self.id(index as usize);
                if exclude == Some(id) {
                    excluded_idx = Some(index);
                    continue;
                }
                self.cursor = index;
                self.stamp_buff_idx(index);
                return Some(id);
            }
        }

        // Pass 2: materialize the first `None` slot in circular order
        // (`cursor + 1 .. capacity`, then `0 ..= cursor`).
        let wrap_end = (cursor + 1).min(capacity);
        for index in (cursor + 1..capacity).chain(0..wrap_end) {
            let id = self.id(index as usize);
            if self.slots.get(id).is_none() {
                let Some(mut pic) = alloc_picture_colored(
                    spec.parse_only,
                    spec.width,
                    spec.height,
                    Some(index as usize),
                    spec.eager_fill_128,
                ) else {
                    self.cursor = (cursor + 1).min(capacity);
                    return None;
                };
                pic.set_pic_id(id);
                *self.slots.get_mut(id) = Some(pic);
                self.cursor = index;
                self.stamp_buff_idx(index);
                return Some(id);
            }
        }

        // Pass 3: every slot is materialized and all other slots are busy; check
        // `cursor` itself, then `exclude` as a last resort before reporting exhaustion.
        if cursor < capacity && self.is_recyclable(cursor as usize) {
            let id = self.id(cursor as usize);
            if exclude == Some(id) {
                excluded_idx = Some(cursor);
            } else {
                self.cursor = cursor;
                self.stamp_buff_idx(cursor);
                return Some(id);
            }
        }
        if let Some(index) = excluded_idx {
            self.cursor = index;
            self.stamp_buff_idx(index);
            return Some(self.id(index as usize));
        }

        self.cursor = (cursor + 1).min(capacity);
        None
    }

    /// A pool over pictures that already exist — [`CreatePicBuff`]'s tail, and the way
    /// a fixture puts its own pictures into a pool.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn over(slots: Vec<PicSlot>) -> Box<Self> {
        let mut pool = Box::new(PicPool {
            slots: Pool::new(slots),
            cursor: 0,
            lazy: None,
        });
        pool.stamp_slots();
        pool
    }

    /// Tells every picture which slot it is in.
    ///
    /// Called from [`CreatePicBuff`] / [`PicPool::over`] and again after [`DecreasePicBuff`]
    /// reorders or shrinks the pool (`IncreasePicBuff` stamps newly appended slots as it
    /// initializes them). Keeping every picture's [`PicId`] in sync with its current slot
    /// is what makes slot equality a reliable identity where `iPicBuffIdx`, written at
    /// prefetch, is not.
    fn stamp_slots(&mut self) {
        let ids: Vec<PicId> = self.slots.ids().collect();
        for id in ids {
            if let Some(pic) = self.slots.get_mut(id) {
                pic.set_pic_id(id);
            }
        }
    }

    /// Writes `iPicBuffIdx` into the picture at `index`, and answers whether there
    /// was one — the two scans' shared stamp.
    #[inline]
    fn stamp_buff_idx(&mut self, index: i32) -> bool {
        if index < 0 || index >= self.capacity() {
            return false;
        }
        let id = self.id(index as usize);
        match self.slots.get_mut(id) {
            Some(pic) => {
                pic.iPicBuffIdx = index;
                pic.bIsNonExisting = false;
                pic.bList1WrittenCurPic = false;
                true
            }
            None => false,
        }
    }
}

pub use crate::decoder::decoder_context::SWelsDecoderContext;

// ============================================================================
// Helper Macros / Inline Functions
// ============================================================================

pub use crate::common::macros::WELS_ALIGN;

use crate::safe::pool::Id;

// ============================================================================
// Picture Memory Lifecycle Functions
// ============================================================================

const MAX_ZEROED_PLANE_BYTES: usize = 1usize << 30;

/// `len` bytes of `fill`, or `None` if the allocation fails.
///
/// `try_reserve_exact` reports an allocation failure, which every caller tests for,
/// rather than aborting the process as `vec![fill; len]` would.
#[cfg_attr(not(test), allow(dead_code))]
fn try_filled(len: usize, fill: u8) -> Option<Vec<u8>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).ok()?;
    buf.resize(len, fill);
    Some(buf)
}

fn try_zeroed(len: usize) -> Option<Vec<u8>> {
    if len > MAX_ZEROED_PLANE_BYTES {
        return None;
    }
    Some(vec![0u8; len])
}

/// Extra headroom per plane used to align logical `(0, 0)` to a distinct 64-byte
/// cache-line offset mod 4 KiB and avoid 4K aliasing / L1d set conflicts across planes.
const PLANE_COLOR_SLACK: usize = 4096;

#[inline]
fn plane_color_lead(buf: &[u8], base_origin: usize, slot_idx: usize, plane_idx: usize) -> usize {
    // 17 is coprime to 64 and spreads the 3 planes of each picture and consecutive slots
    // by >= 4 cache lines (256 B) across the first 5 pictures (63 unique colors mod 4 KiB).
    let want = ((slot_idx.wrapping_mul(3).wrapping_add(plane_idx)).wrapping_mul(17) & 63) << 6;
    let cur = buf.as_ptr().addr().wrapping_add(base_origin) & (PLANE_COLOR_SLACK - 1);
    want.wrapping_sub(cur) & (PLANE_COLOR_SLACK - 1)
}

/// Allocates and initializes an [`SPicture`] container with its three owned sample
/// planes and its macroblock tracking metadata arrays.
///
/// `None` on allocation failure.
#[cfg_attr(not(test), allow(dead_code))]
pub fn alloc_picture(bParseOnly: bool, kiPicWidth: i32, kiPicHeight: i32) -> Option<Box<SPicture>> {
    alloc_picture_colored(bParseOnly, kiPicWidth, kiPicHeight, None, true)
}

#[cfg(test)]
pub(crate) fn alloc_picture_zeroed(
    bParseOnly: bool,
    kiPicWidth: i32,
    kiPicHeight: i32,
) -> Option<Box<SPicture>> {
    alloc_picture_colored(bParseOnly, kiPicWidth, kiPicHeight, None, false)
}

fn alloc_picture_colored(
    bParseOnly: bool,
    kiPicWidth: i32,
    kiPicHeight: i32,
    color_slot: Option<usize>,
    eager_fill_128: bool,
) -> Option<Box<SPicture>> {
    if kiPicWidth < 0
        || kiPicHeight < 0
        || kiPicWidth > i32::MAX - 256
        || kiPicHeight > i32::MAX - 256
    {
        return None;
    }
    let iPicWidth = WELS_ALIGN(
        kiPicWidth + (PADDING_LENGTH << 1),
        PICTURE_RESOLUTION_ALIGNMENT,
    );
    let iPicHeight = WELS_ALIGN(
        kiPicHeight + (PADDING_LENGTH << 1),
        PICTURE_RESOLUTION_ALIGNMENT,
    );
    let iPicChromaWidth = iPicWidth >> 1;
    let iPicChromaHeight = iPicHeight >> 1;

    let iLumaSize = iPicWidth.checked_mul(iPicHeight).unwrap_or(-1);
    let iChromaSize = iPicChromaWidth.checked_mul(iPicChromaHeight).unwrap_or(-1);

    let planes: [PaddedPlane; 3] = if bParseOnly {
        // A parse-only decode reconstructs nothing: strides from the geometry, no
        // sample bytes.
        [
            PaddedPlane::empty(iPicWidth as usize),
            PaddedPlane::empty(iPicChromaWidth as usize),
            PaddedPlane::empty(iPicChromaWidth as usize),
        ]
    } else {
        // One allocation per plane, each filled with 128. Nothing walks from one
        // plane into the next, so the planes need not be contiguous.
        if iLumaSize < 0 || iChromaSize < 0 {
            return None;
        }
        let slack = if color_slot.is_some() {
            PLANE_COLOR_SLACK
        } else {
            0
        };
        let luma_len = (iLumaSize as usize).checked_add(slack)?;
        let chroma_len = (iChromaSize as usize).checked_add(slack)?;
        let alloc = |n: usize| {
            if eager_fill_128 {
                try_filled(n, 128)
            } else {
                try_zeroed(n)
            }
        };
        let (Some(y), Some(u), Some(v)) = (alloc(luma_len), alloc(chroma_len), alloc(chroma_len))
        else {
            return None;
        };
        // Both base origins are `pad*stride + pad` — luma at pad 32, chroma at pad 16.
        let pad_y = PADDING_LENGTH as usize;
        let pad_c = (PADDING_LENGTH >> 1) as usize;
        let stride_y = iPicWidth as usize;
        let stride_c = iPicChromaWidth as usize;
        let origin_y = (1 + stride_y) * pad_y;
        let origin_c = (1 + stride_c) * pad_c;
        if let Some(slot_idx) = color_slot {
            let lead_y = plane_color_lead(&y, origin_y, slot_idx, 0);
            let lead_u = plane_color_lead(&u, origin_c, slot_idx, 1);
            let lead_v = plane_color_lead(&v, origin_c, slot_idx, 2);
            [
                PaddedPlane::from_parts_colored(
                    y,
                    stride_y,
                    pad_y,
                    lead_y,
                    kiPicWidth as usize,
                    kiPicHeight as usize,
                ),
                PaddedPlane::from_parts_colored(
                    u,
                    stride_c,
                    pad_c,
                    lead_u,
                    (kiPicWidth >> 1) as usize,
                    (kiPicHeight >> 1) as usize,
                ),
                PaddedPlane::from_parts_colored(
                    v,
                    stride_c,
                    pad_c,
                    lead_v,
                    (kiPicWidth >> 1) as usize,
                    (kiPicHeight >> 1) as usize,
                ),
            ]
        } else {
            [
                PaddedPlane::from_parts(
                    y,
                    stride_y,
                    origin_y,
                    kiPicWidth as usize,
                    kiPicHeight as usize,
                ),
                PaddedPlane::from_parts(
                    u,
                    stride_c,
                    origin_c,
                    (kiPicWidth >> 1) as usize,
                    (kiPicHeight >> 1) as usize,
                ),
                PaddedPlane::from_parts(
                    v,
                    stride_c,
                    origin_c,
                    (kiPicWidth >> 1) as usize,
                    (kiPicHeight >> 1) as usize,
                ),
            ]
        }
    };
    let _ = iPicChromaHeight;

    // The macroblock count, stated once and handed to the metadata containers.
    let dims = MbDims::new(
        ((kiPicWidth + 15) >> 4) as usize,
        ((kiPicHeight + 15) >> 4) as usize,
    );

    let mut pic = Box::new(SPicture::with_planes(planes, dims));

    pic.iWidthInPixel = kiPicWidth;
    pic.iHeightInPixel = kiPicHeight;
    pic.iFrameNum = -1;
    pic.iRefCount = 0;
    pic.pSetUnRef = None;
    if !bParseOnly && !eager_fill_128 {
        pic.mark_planes_zero_init();
    }

    Some(pic)
}

// ============================================================================
// Buffer Pool Lifecycle Helpers (CreatePicBuff / DestroyPicBuff)
// ============================================================================

/// Returns `true` if `kiPicWidth x kiPicHeight` matches valid non-overflowing
/// aligned dimensions for [`alloc_picture`].
fn valid_lazy_dims(kiPicWidth: i32, kiPicHeight: i32) -> bool {
    if kiPicWidth <= 0 || kiPicHeight <= 0 {
        return false;
    }
    let pad = PADDING_LENGTH << 1;
    let align = PICTURE_RESOLUTION_ALIGNMENT - 1;
    let Some(w) = kiPicWidth.checked_add(pad).and_then(|v| v.checked_add(align)) else {
        return false;
    };
    let Some(h) = kiPicHeight.checked_add(pad).and_then(|v| v.checked_add(align)) else {
        return false;
    };
    let aw = w & !align;
    let ah = h & !align;
    aw.checked_mul(ah).is_some_and(|n| n > 0)
}

/// Allocates a [`PicPool`] with `kiSize` empty (`None`) slots that are materialized
/// on demand in [`PicPool::prefetch_free`] via [`alloc_picture`].
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn CreatePicBuffLazy(
    bParseOnly: bool,
    kiSize: i32,
    kiPicWidth: i32,
    kiPicHeight: i32,
) -> Option<Box<PicPool>> {
    create_pic_buff_lazy_with_fill(bParseOnly, kiSize, kiPicWidth, kiPicHeight, true)
}

/// Like [`CreatePicBuffLazy`], but materializes slots with OS-zeroed (`calloc`) sample
/// planes instead of an eager `128` fill (matching `expl1b`).
pub(crate) fn CreatePicBuffLazyZeroed(
    bParseOnly: bool,
    kiSize: i32,
    kiPicWidth: i32,
    kiPicHeight: i32,
) -> Option<Box<PicPool>> {
    create_pic_buff_lazy_with_fill(bParseOnly, kiSize, kiPicWidth, kiPicHeight, false)
}

fn create_pic_buff_lazy_with_fill(
    bParseOnly: bool,
    kiSize: i32,
    kiPicWidth: i32,
    kiPicHeight: i32,
    eager_fill_128: bool,
) -> Option<Box<PicPool>> {
    if !valid_lazy_dims(kiPicWidth, kiPicHeight) {
        return None;
    }
    let cap = kiSize.max(0) as usize;
    let mut slots: Vec<PicSlot> = Vec::new();
    if slots.try_reserve_exact(cap).is_err() {
        return None;
    }
    slots.resize_with(cap, || None);
    Some(Box::new(PicPool {
        slots: Pool::new(slots),
        cursor: 0,
        lazy: Some(LazyPicSpec {
            parse_only: bParseOnly,
            width: kiPicWidth,
            height: kiPicHeight,
            eager_fill_128,
        }),
    }))
}

/// Appends unmaterialized (`None`) slots to a lazy [`PicPool`] without touching
/// existing slot handles or reference counts.
pub(crate) fn IncreasePicBuffLazy(
    pool: &mut PicPool,
    bParseOnly: bool,
    kiOldSize: i32,
    kiPicWidth: i32,
    kiPicHeight: i32,
    kiNewSize: i32,
) -> i32 {
    if kiOldSize <= 0 || kiNewSize <= 0 || kiPicWidth <= 0 || kiPicHeight <= 0 {
        return ERR_INFO_INVALID_PARAM;
    }
    if !valid_lazy_dims(kiPicWidth, kiPicHeight) {
        return ERR_INFO_OUT_OF_MEMORY;
    }
    let add = (kiNewSize - kiOldSize).max(0) as usize;
    let mut extra: Vec<PicSlot> = Vec::new();
    if extra.try_reserve_exact(add).is_err() {
        return ERR_INFO_OUT_OF_MEMORY;
    }
    extra.resize_with(add, || None);
    pool.slots.grow(extra);
    let eager_fill_128 = pool.lazy.map_or(true, |s| s.eager_fill_128);
    pool.lazy = Some(LazyPicSpec {
        parse_only: bParseOnly,
        width: kiPicWidth,
        height: kiPicHeight,
        eager_fill_128,
    });
    ERR_NONE
}

/// Allocates a [`PicPool`] and pre-allocates `kiSize` [`SPicture`] nodes into it.
///
/// On partial failure everything already built is freed and the result is `None`.
#[cfg_attr(not(test), allow(dead_code))]
pub fn CreatePicBuff(
    bParseOnly: bool,
    kiSize: i32,
    kiPicWidth: i32,
    kiPicHeight: i32,
) -> Option<Box<PicPool>> {
    let mut slots: Vec<PicSlot> = Vec::new();
    if slots.try_reserve_exact(kiSize.max(0) as usize).is_err() {
        return None;
    }

    {
        for slot_idx in 0..kiSize {
            let pic = alloc_picture_colored(
                bParseOnly,
                kiPicWidth,
                kiPicHeight,
                Some(slot_idx as usize),
                false,
            )?;
            slots.push(Some(pic));
        }

        Some(PicPool::over(slots))
    }
}

/// `IncreasePicBuff` — `decoder.cpp:107`.
///
/// A stream that raises its reference-frame count without changing resolution resizes
/// the pool in place and keeps decoding (`WelsRequestMem`, `decoder.cpp:493-509`).
///
/// Handles survive this: [`Pool::grow`] appends and leaves every existing index and
/// generation alone, and the cursor is carried over because it names a slot that has
/// not moved.
pub fn IncreasePicBuff(
    pool: &mut PicPool,
    bParseOnly: bool,
    kiOldSize: i32,
    kiPicWidth: i32,
    kiPicHeight: i32,
    kiNewSize: i32,
) -> i32 {
    if kiOldSize <= 0 || kiNewSize <= 0 || kiPicWidth <= 0 || kiPicHeight <= 0 {
        return ERR_INFO_INVALID_PARAM;
    }

    let mut extra: Vec<PicSlot> = Vec::new();
    for slot_idx in kiOldSize..kiNewSize {
        let Some(pic) = alloc_picture_colored(
            bParseOnly,
            kiPicWidth,
            kiPicHeight,
            Some(slot_idx as usize),
            false,
        ) else {
            return ERR_INFO_OUT_OF_MEMORY;
        };
        extra.push(Some(pic));
    }
    pool.slots.grow(extra);

    // only initialize new slots; old slots must preserve iRefCount pinned by output buffering
    for i in (kiOldSize as usize)..pool.slots.len() {
        let id = pool.slots.id(i);
        if let Some(pic) = pool.slots.get_mut(id).as_deref_mut() {
            pic.set_pic_id(id);
            pic.bUsedAsRef = false;
            pic.bIsLongRef = false;
            pic.iRefCount = 0;
            pic.pSetUnRef = None;
            pic.bIsComplete = false;
            pic.bIsNonExisting = false;
        }
    }
    ERR_NONE
}

/// `DecreasePicBuff` — `decoder.cpp:170`. The shrinking half of the same arm.
///
/// Not a truncation: when the DPB's previously-decoded picture sits beyond the new
/// size it moves to slot 0 and the first `newSize - 1` slots shift up by one, so
/// `order` below is a permutation and [`Pool::reorder_and_shrink`] takes it as one.
/// The pictures no index names are dropped.
///
/// `pPreviousDecodedPictureInDpb` is re-derived here when its picture moves, because
/// identity is the slot. Everything else that could name a slot across this call is
/// cleared rather than remapped:
///
/// * the three reference lists — `WelsResetRefPic`, which `AllocPicBuffOnNewSeqBegin`
///   runs before `SyncPictureResolutionExt` (`decoder.cpp:489`);
/// * every picture's own `pRefPic` graph — cleared below;
/// * the reordering buffers — [`ResetReorderingPictureBuffers`], called below;
/// * `pDec` — the caller nulls it (`decoder.cpp:537`);
/// * `last_output_pic` — cleared below so `Decoder::slice_yuv_planes` cannot dereference
///   a dropped or shifted slot after a mid-call shrink;
/// * `pECRefPic` — rebuilt from `pRefList` at each use (clearing all sixteen before
///   filling them), and `pRefList` is one of the three above.
///
/// A slot that keeps its own value keeps its handles, so a shrink with no reorder
/// invalidates nothing.
///
/// [`ResetReorderingPictureBuffers`]: crate::decoder::decoder_core::ResetReorderingPictureBuffers
pub fn DecreasePicBuff(
    pCtx: &mut SWelsDecoderContext,
    kiOldSize: i32,
    kiPicWidth: i32,
    kiPicHeight: i32,
    kiNewSize: i32,
) -> i32 {
    if kiOldSize <= 0 || kiNewSize <= 0 || kiPicWidth <= 0 || kiPicHeight <= 0 {
        return ERR_INFO_INVALID_PARAM;
    }

    {
        let SWelsDecoderContext {
            pPictReoderingStatus,
            pPictInfoList,
            ..
        } = &mut *pCtx;
        crate::decoder::decoder_core::ResetReorderingPictureBuffers(
            pPictReoderingStatus,
            pPictInfoList,
            false,
        );
    }
    pCtx.last_output_pic = None;

    let old_size = kiOldSize as usize;
    let new_size = kiNewSize as usize;
    // The id is the index; `None` — no previous picture — is encoded as `old_size`,
    // which the tests below read as "not found".
    let prev = pCtx.pLastDecPicInfo.pPreviousDecodedPictureInDpb;
    let iPrevPicIdx = prev.map_or(old_size, |id| id.index());

    let (order, cursor, prev_moved_to_front): (Vec<usize>, i32, bool) =
        if iPrevPicIdx < old_size && iPrevPicIdx >= new_size {
            // found, and beyond the new size: it becomes slot 0 and the rest shift up
            let mut order = Vec::with_capacity(new_size);
            order.push(iPrevPicIdx);
            order.extend(0..new_size - 1);
            (order, 0, true)
        } else {
            // either not found, or already inside the new size and staying put
            let cursor = if iPrevPicIdx < new_size {
                iPrevPicIdx as i32
            } else {
                0
            };
            ((0..new_size).collect(), cursor, false)
        };

    let Some(pool) = pCtx.pPicBuff.as_deref_mut() else {
        return ERR_INFO_INVALID_PARAM;
    };
    // The pictures no new index names are dropped here.
    drop(pool.slots.reorder_and_shrink(&order));
    pool.cursor = cursor;
    // Re-stamp slot identities after reorder/shrink so every surviving picture's
    // `pic_id()` (and `iPicBuffIdx` when moved) matches its post-reorder slot.
    pool.stamp_slots();

    // Every picture's reference graph is reset by initializing all slots to None.
    for id in pool.slots.ids().collect::<Vec<_>>() {
        if let Some(pic) = pool.slots.get_mut(id).as_deref_mut() {
            pic.pRefPic = [[None; 17]; LIST_A];
            if prev_moved_to_front {
                pic.iPicBuffIdx = id.index() as i32;
            }
        }
    }
    ResetPoolPictureFlags(pool);

    if prev_moved_to_front {
        // Re-derived, not carried: the picture moved, so its old id names another slot
        // now and would fault the generation check in a debug build.
        let front = pool.id(0);
        pCtx.pLastDecPicInfo.pPreviousDecodedPictureInDpb = Some(front);
    }
    ERR_NONE
}

/// The five per-picture fields `DecreasePicBuff` resets over the whole pool
/// (`decoder.cpp:240-246`). `IncreasePicBuff` only initializes newly appended slots.
fn ResetPoolPictureFlags(pool: &mut PicPool) {
    for id in pool.slots.ids().collect::<Vec<_>>() {
        if let Some(pic) = pool.slots.get_mut(id).as_deref_mut() {
            pic.bUsedAsRef = false;
            pic.bIsLongRef = false;
            pic.iRefCount = 0;
            pic.pSetUnRef = None;
            pic.bIsComplete = false;
            pic.bIsNonExisting = false;
        }
    }
}

/// Releases every picture the pool addresses, then the pool.
///
/// The reordering buffers are reset first, ahead of any early return: they outlive the
/// pool, so otherwise `sPictInfoList` keeps POCs and `iPicBuffIdx` values naming slots
/// of a pool that has been freed and rebuilt, and `EmitBufferedPicture` indexes the new
/// pool with the old picture's index. A pool rebuild inside one session
/// (`WelsFreeDynamicMemory`) comes through here too.
pub fn DestroyPicBuff(pCtx: &mut SWelsDecoderContext, pool: Option<Box<PicPool>>) {
    // The pair is destructured for disjointness alone.
    let SWelsDecoderContext {
        pPictReoderingStatus,
        pPictInfoList,
        ..
    } = &mut *pCtx;
    crate::decoder::decoder_core::ResetReorderingPictureBuffers(
        pPictReoderingStatus,
        pPictInfoList,
        false,
    );
    pCtx.last_output_pic = None;

    drop(pool);
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::decoder_context::{SDecodingParam, parse_only};

    #[test]
    fn test_picture_alignment_geometry() {
        let width = 320;
        let height = 240;
        let aligned_w = WELS_ALIGN(width + (PADDING_LENGTH << 1), PICTURE_RESOLUTION_ALIGNMENT);
        let aligned_h = WELS_ALIGN(height + (PADDING_LENGTH << 1), PICTURE_RESOLUTION_ALIGNMENT);

        assert_eq!(aligned_w, 384);
        assert_eq!(aligned_h, 320);
        assert_eq!(aligned_w % 32, 0);
        assert_eq!(aligned_h % 32, 0);
    }

    #[test]
    fn test_alloc_and_free_picture() {
        let param = SDecodingParam::default();
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pParam = param;

        {
            let mut pic = alloc_picture(false, 160, 120).expect("the picture allocates");
            let p_pic: &mut SPicture = &mut pic;
            assert_eq!(p_pic.iWidthInPixel, 160);
            assert_eq!(p_pic.iHeightInPixel, 120);
            assert!(!p_pic.data_ptr(0).is_null());

            // stride = WELS_ALIGN(160 + 64, 32) = 224, rows = WELS_ALIGN(120 + 64, 32)
            // = 192, so the luma allocation is 224*192 and the padded picture needs
            // 224*(120+64) — the alignment leaves eight spare rows, and `from_parts`
            // accepts that.
            assert_eq!(p_pic.linesize(0), 224);
            assert_eq!(p_pic.linesize(1), 112);
            assert_eq!(p_pic.plane(0).pad(), 32);
            assert_eq!(p_pic.plane(1).pad(), 16);
            assert_eq!(p_pic.plane(0).origin(), (1 + 224) * 32);
            assert_eq!(p_pic.plane(1).origin(), ((1 + 112) * 32) >> 1);
            assert_eq!(p_pic.plane(0).as_slice().len(), 224 * 192);
            assert_eq!(p_pic.plane(1).as_slice().len(), 112 * 96);
            // The 128 fill covers the whole allocation, corners included.
            assert!(p_pic.plane(0).as_slice().iter().all(|&b| b == 128));
            assert_eq!(p_pic.plane(0).at(-32, -32), 128);

            drop(pic);
        }
    }

    /// The `bParseOnly` arm: strides from the geometry, no sample memory, and a null
    /// `data_ptr`, which callers test with `.is_null()`.
    #[test]
    fn test_alloc_picture_parse_only_carries_strides_and_no_bytes() {
        let param = SDecodingParam {
            bParseOnly: true,
            ..Default::default()
        };
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pParam = param;

        {
            let pCtx = &mut *ctx;
            assert!(
                parse_only(&pCtx.pParam),
                "the accessor reads the field the callee used to reach for itself"
            );
            let mut pic =
                alloc_picture(parse_only(&pCtx.pParam), 160, 120).expect("the picture allocates");
            let p_pic: &mut SPicture = &mut pic;
            assert_eq!(p_pic.linesize(0), 224);
            assert_eq!(p_pic.linesize(1), 112);
            assert_eq!(p_pic.linesize(2), 112);
            assert!(p_pic.plane(0).is_empty());
            assert!(p_pic.data_ptr(0).is_null());
            assert!(p_pic.data_ptr(1).is_null());
            assert!(p_pic.data_ptr(2).is_null());
            drop(pic);
        }
    }

    #[test]
    fn test_prefetch_pic_circular_scan() {
        let param = SDecodingParam::default();
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pParam = param;

        {
            let pCtx = &mut *ctx;
            let mut pool = CreatePicBuff(false, 4, 64, 64).expect("pool");

            // First prefetch gets index 1 (Pass 1 scan from iCurrentIdx + 1)
            let slot1 = pool.prefetch_free().expect("slot 1 is free");
            assert_eq!(slot1.index(), 1);
            assert_eq!(pool.cursor(), 1);

            // Mark pic1 as used as reference
            pool.slot_mut(slot1).unwrap().bUsedAsRef = true;

            // Second prefetch skips index 1, finds index 2
            let slot2 = pool.prefetch_free().expect("slot 2 is free");
            assert_eq!(slot2.index(), 2);
            assert_eq!(pool.cursor(), 2);

            DestroyPicBuff(pCtx, Some(pool));
        }
    }

    /// A reference list entry can name the picture being decoded — `pRefList[i]` is
    /// filled from a `ref_idx` the bitstream chooses — so it has to resolve to
    /// `RefSlot::Current`. `PoolRest::get` panics on the slot its split lends out, so
    /// answering out of the rest would turn a decodable stream into an abort.
    #[test]
    fn f42_a_reference_list_entry_naming_the_current_picture_resolves_not_panics() {
        let param = SDecodingParam::default();
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pParam = param;

        let mut pool = CreatePicBuff(false, 3, 64, 64).expect("pool");
        let (cur, other) = (pool.id(1), pool.id(2));

        {
            let (pCur, refs) = pool.cur_and_rest_mut(cur);
            let pCur = pCur.expect("the current slot holds a picture");

            // A reference resolution naming the current slot resolves: it neither
            // panics through `rest` nor answers `Empty`.
            assert!(
                matches!(refs.classify(Some(cur)), RefSlot::Current),
                "a list entry naming the slot the bracket holds is `Current`"
            );

            // Interleaved write-through-current and read-through-reference, as motion
            // compensation off a self-referencing list does. Each read resolves afresh.
            pCur.iFramePoc = 77;
            assert_eq!(
                refs.resolve(Some(cur), Some(pCur)).map(|p| p.iFramePoc),
                Some(77)
            );
            pCur.iFramePoc = 78;
            assert_eq!(
                refs.resolve(Some(cur), Some(pCur)).map(|p| p.iFramePoc),
                Some(78),
                "the reference answer is the caller's own borrow, so it cannot go stale"
            );

            // The ordinary case still goes through the rest, and is a different
            // picture.
            let pOther = refs
                .resolve(Some(other), Some(pCur))
                .expect("slot 2 holds a picture");
            assert_eq!(pOther.pic_id(), Some(other));
            assert_ne!(pOther.pic_id(), pCur.pic_id());
        }

        {
            DestroyPicBuff(&mut ctx, Some(pool));
        }
    }

    /// Destroying the pool resets the reordering buffers, because they outlive it: a
    /// pool rebuild inside one session (`WelsFreeDynamicMemory`) would otherwise index
    /// the new pool with the old one's `iPicBuffIdx`.
    #[test]
    fn destroying_the_pool_resets_the_reordering_buffers() {
        use crate::decoder::decoder_context::IMinInt32;

        let param = SDecodingParam::default();
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pParam = param;

        // A decode's leavings: two buffered pictures naming pool slots 2 and 3.
        ctx.pPictReoderingStatus.iLargestBufferedPicIndex = 1;
        ctx.pPictReoderingStatus.iNumOfPicts = 2;
        ctx.pPictReoderingStatus.iOutputSeqNum = 3;
        ctx.pPictReoderingStatus.iPrevCoreSeqNum = 3;
        ctx.pPictInfoList[0].iPOC = 4;
        ctx.pPictInfoList[0].iPicBuffIdx = 2;
        ctx.pPictInfoList[1].iPOC = 8;
        ctx.pPictInfoList[1].iPicBuffIdx = 3;

        {
            let pool = CreatePicBuff(false, 4, 64, 64);
            assert!(pool.is_some());
            DestroyPicBuff(&mut ctx, pool);
        }

        // `fullReset = false`, so the loop covers `iLargestBufferedPicIndex + 1` entries
        // — the two that were written — and leaves the untouched tail alone.
        assert_eq!(ctx.pPictReoderingStatus.iNumOfPicts, 0);
        assert_eq!(ctx.pPictReoderingStatus.iLargestBufferedPicIndex, 0);
        assert_eq!(ctx.pPictReoderingStatus.iOutputSeqNum, 0);
        assert_eq!(ctx.pPictReoderingStatus.iPrevCoreSeqNum, IMinInt32);
        assert_eq!(ctx.pPictReoderingStatus.iMinPOC, IMinInt32);
        for i in 0..2 {
            assert_eq!(
                ctx.pPictInfoList[i].iPicBuffIdx, -1,
                "slot {i} still names the freed pool"
            );
            assert_eq!(ctx.pPictInfoList[i].iPOC, IMinInt32, "slot {i}");
        }
    }

    /// `same_picture`'s slot arm — two **pooled** pictures carrying one POC are still
    /// two references.
    #[test]
    fn pooled_pictures_are_identified_by_slot_not_by_poc() {
        let param = SDecodingParam::default();
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pParam = param;

        {
            let mut pool = CreatePicBuff(false, 2, 64, 64).expect("pool");
            let (id_a, id_b) = (pool.id(0), pool.id(1));

            assert_eq!(
                pool.slot(id_a).unwrap().pic_id(),
                Some(id_a),
                "a picture knows its slot"
            );
            assert_eq!(pool.slot(id_b).unwrap().pic_id(), Some(id_b));

            pool.slot_mut(id_a).unwrap().iFramePoc = 4;
            pool.slot_mut(id_b).unwrap().iFramePoc = 4; // duplicate POC, distinct slots
            assert_ne!(id_a, id_b, "two slots are two distinct handles");
            assert_ne!(
                pool.slot(id_a).unwrap().pic_id(),
                pool.slot(id_b).unwrap().pic_id()
            );

            // A picture outside the pool has no slot.
            let loose = SPicture::default();
            assert_eq!(loose.pic_id(), None);

            DestroyPicBuff(&mut ctx, Some(pool));
        }
    }

    /// Pass 2 and the cursor's exhausted state. With every slot held as a reference the
    /// scan finds nothing, and each failed call leaves the cursor one higher until it
    /// reaches `capacity` and stays there; a slot released behind the cursor is then
    /// only reachable by the wrap.
    #[test]
    fn prefetch_wraps_and_survives_an_exhausted_pool() {
        let param = SDecodingParam::default();
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pParam = param;

        {
            let mut pool = CreatePicBuff(false, 3, 64, 64).expect("pool");
            assert_eq!(pool.capacity(), 3);

            // Every slot in use: the two passes both come up empty, and the cursor
            // climbs one per call and then stops at the capacity rather than past it.
            for i in 0..3 {
                let id = pool.id(i);
                pool.slot_mut(id).unwrap().bUsedAsRef = true;
            }
            assert!(pool.prefetch_free().is_none());
            assert_eq!(pool.cursor(), 1);
            assert!(pool.prefetch_free().is_none());
            assert_eq!(pool.cursor(), 2);
            assert!(pool.prefetch_free().is_none());
            assert_eq!(pool.cursor(), 3);
            assert!(pool.prefetch_free().is_none());
            assert_eq!(pool.cursor(), 3, "an exhausted cursor stays at the bound");

            // Free slot 0 — behind the cursor, so only the wrap can reach it.
            let zero = pool.id(0);
            pool.slot_mut(zero).unwrap().bUsedAsRef = false;
            let got = pool.prefetch_free().expect("the wrap reaches slot 0");
            assert_eq!(got, pool.id(0));
            assert_eq!(pool.cursor(), 0);
            assert_eq!(
                pool.slot(got).unwrap().iPicBuffIdx,
                0,
                "the winner learns its slot"
            );

            DestroyPicBuff(&mut ctx, Some(pool));
        }
    }

    #[test]
    fn test_increase_pic_buff_preserves_old_slot_ref_count_and_flags() {
        let mut pool = CreatePicBuff(false, 3, 64, 64).expect("pool");
        assert_eq!(pool.capacity(), 3);

        // Pin slot 0 with iRefCount and bUsedAsRef
        let id0 = pool.id(0);
        let pic0 = pool.slot_mut(id0).unwrap();
        pic0.iRefCount = 2;
        pic0.bUsedAsRef = true;
        pic0.bIsLongRef = true;
        pic0.bIsComplete = true;

        // Increase pool from 3 to 5 slots
        let ret = IncreasePicBuff(&mut pool, false, 3, 64, 64, 5);
        assert_eq!(ret, ERR_NONE);
        assert_eq!(pool.capacity(), 5);

        // Slot 0 must preserve its reference count, flags, and PicId
        let pic0_after = pool.slot(id0).unwrap();
        assert_eq!(pic0_after.pic_id(), Some(id0));
        assert_eq!(pic0_after.iRefCount, 2);
        assert!(pic0_after.bUsedAsRef);
        assert!(pic0_after.bIsLongRef);
        assert!(pic0_after.bIsComplete);

        // Newly added slots (3 and 4) must be initialized with their PicId, zero ref count, and false flags
        let id3 = pool.id(3);
        let pic3 = pool.slot(id3).unwrap();
        assert_eq!(pic3.pic_id(), Some(id3));
        assert_eq!(pic3.iRefCount, 0);
        assert!(!pic3.bUsedAsRef);
        assert!(!pic3.bIsLongRef);
        assert!(!pic3.bIsComplete);

        let id4 = pool.id(4);
        let pic4 = pool.slot(id4).unwrap();
        assert_eq!(pic4.pic_id(), Some(id4));
        assert_eq!(pic4.iRefCount, 0);
        assert!(!pic4.bUsedAsRef);
        assert!(!pic4.bIsLongRef);
        assert!(!pic4.bIsComplete);
    }

    #[test]
    fn test_decrease_pic_buff_restamps_pic_ids_and_buff_idx_on_reorder() {
        let mut ctx = SWelsDecoderContext::new_boxed();
        let mut pool = CreatePicBuff(false, 5, 64, 64).expect("pool");
        let id4 = pool.id(4);
        {
            let pic4 = pool.slot_mut(id4).unwrap();
            pic4.iFramePoc = 42;
            pic4.iPicBuffIdx = 4;
        }
        ctx.pPicBuff = Some(pool);
        ctx.pLastDecPicInfo.pPreviousDecodedPictureInDpb = Some(id4);
        ctx.last_output_pic = Some(crate::decoder::decoder_context::OutputPicRef {
            id: id4,
            dst: [0; 3],
            offsets: [0; 3],
        });

        // Shrink 5 -> 3: previous picture at slot 4 moves to slot 0, slots 0..2 shift to 1..3.
        let ret = DecreasePicBuff(&mut ctx, 5, 64, 64, 3);
        assert_eq!(ret, ERR_NONE);
        assert!(
            ctx.last_output_pic.is_none(),
            "DecreasePicBuff must invalidate cached last_output_pic handles"
        );

        let pool = ctx.pPicBuff.as_ref().unwrap();
        assert_eq!(pool.capacity(), 3);
        let front = pool.id(0);
        assert_eq!(
            ctx.pLastDecPicInfo.pPreviousDecodedPictureInDpb,
            Some(front)
        );
        for i in 0..3 {
            let id = pool.id(i);
            let pic = pool.slot(id).unwrap();
            assert_eq!(
                pic.pic_id(),
                Some(id),
                "slot {i} PicId must match its new slot"
            );
            assert_eq!(pic.iPicBuffIdx, i as i32, "slot {i} iPicBuffIdx must match");
        }
        assert_eq!(pool.slot(front).unwrap().iFramePoc, 42);
    }

    #[test]
    fn test_lazy_pic_pool_materializes_on_demand_and_reuses_warm_slots() {
        let mut pool = CreatePicBuffLazy(false, 6, 64, 64).expect("lazy pool");
        assert_eq!(pool.capacity(), 6);
        assert!((0..6).all(|i| pool.slot(pool.id(i)).is_none()));

        // First prefetch materializes slot 1 (starting at cursor + 1) with 128-filled planes.
        let s1 = pool.prefetch_free().expect("slot 1");
        assert_eq!(s1.index(), 1);
        assert_eq!(pool.slot(s1).unwrap().pic_id(), Some(s1));
        assert_eq!(pool.slot(s1).unwrap().iPicBuffIdx, 1);
        assert!(pool.slot(s1).unwrap().plane(0).as_slice().iter().all(|&b| b == 128));

        // Even while slot 1 is still free (e.g. in-flight non-ref pDec), a second
        // prefetch skips `cursor` and materializes slot 2 rather than clobbering slot 1.
        let s2 = pool.prefetch_free().expect("slot 2");
        assert_eq!(s2.index(), 2);

        // Pin slot 2 as a reference; the next prefetch recycles slot 1 instead of
        // allocating slot 3.
        pool.slot_mut(s2).unwrap().bUsedAsRef = true;
        let s3 = pool.prefetch_free().expect("reuses slot 1");
        assert_eq!(s3, s1);
        assert!([0, 3, 4, 5].iter().all(|&i| pool.slot(pool.id(i)).is_none()));

        // Grow lazily from 6 -> 8 without allocating existing or new empty slots.
        assert_eq!(IncreasePicBuffLazy(&mut pool, false, 6, 64, 64, 8), ERR_NONE);
        assert_eq!(pool.capacity(), 8);
        assert!(pool.slot(s2).unwrap().bUsedAsRef);
        assert!([0, 3, 4, 5, 6, 7].iter().all(|&i| pool.slot(pool.id(i)).is_none()));

        // Shrink 8 -> 4 via DecreasePicBuff and verify exhaustion/cursor semantics.
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(pool);
        assert_eq!(DecreasePicBuff(&mut ctx, 8, 64, 64, 4), ERR_NONE);
        let pool = ctx.pPicBuff.as_deref_mut().unwrap();
        assert_eq!(pool.capacity(), 4);
        assert!(pool.slot(pool.id(0)).is_none());
        assert!(pool.slot(pool.id(3)).is_none());

        // Pin all 4 slots by prefetching and marking each as a reference.
        for _ in 0..4 {
            let id = pool.prefetch_free().expect("slot available");
            pool.slot_mut(id).unwrap().bUsedAsRef = true;
        }
        // Release the slot at `cursor` itself while all others are busy; Pass 3 must recover it.
        let cur = pool.cursor();
        assert!((0..4).contains(&cur));
        let cur_id = pool.id(cur as usize);
        pool.slot_mut(cur_id).unwrap().bUsedAsRef = false;
        assert_eq!(pool.prefetch_free(), Some(cur_id));
        pool.slot_mut(cur_id).unwrap().bUsedAsRef = true;
        assert!(pool.prefetch_free().is_none());

        let pool = ctx.pPicBuff.take();
        DestroyPicBuff(&mut ctx, pool);
    }

    #[test]
    fn alloc_picture_zeroed_lazy_fills_unwritten_mbs_and_borders() {
        for slot in [None, Some(2)] {
            let mut pic = alloc_picture_colored(false, 32, 16, slot, false).expect("zeroed pic");
            assert!(pic.planes_zero_init);
            assert!(pic.borders_zero_init);
            assert_eq!(pic.ref_pic_dirty, [false, false]);
            assert!(pic.plane(0).as_slice().iter().all(|&b| b == 0));

            for r in 0..16 {
                pic.plane_mut(0).row_mut(r as isize, 0, 16).fill(77);
            }
            for r in 0..8 {
                pic.plane_mut(1).row_mut(r as isize, 0, 8).fill(55);
                pic.plane_mut(2).row_mut(r as isize, 0, 8).fill(33);
            }
            pic.fill_unwritten_128(&[true, false], 2, 1);
            assert!(!pic.planes_zero_init);
            assert!(!pic.borders_zero_init);
            assert_eq!(pic.plane(0).at(0, 0), 77);
            assert_eq!(pic.plane(0).at(15, 15), 77);
            assert_eq!(pic.plane(0).at(16, 0), 128);
            assert_eq!(pic.plane(0).at(-32, -32), 128);
            assert_eq!(pic.plane(1).at(0, 0), 55);
            assert_eq!(pic.plane(1).at(8, 0), 128);
            assert_eq!(pic.plane(2).at(0, 0), 33);
            assert_eq!(pic.plane(2).at(8, 0), 128);
            assert_eq!(pic.plane(1).at(-16, -16), 128);
        }
        assert!(alloc_picture_zeroed(false, i32::MAX, 16).is_none());
    }
}
