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

//! CABAC decoder engine — `cabac_decoder.h`, `cabac_decoder.cpp`.
//!
//! # Read extents
//!
//! Only two functions load bytes; nothing else in this file touches the buffer. Every
//! `Decode*` entry point reaches it through [`Read32BitsCabac`] alone.
//!
//! [`InitCabacDecEngineFromBS`] — the 5-byte prime, max index `len + 2`.
//! `curr = pos - remaining_bytes` with `remaining_bytes = ((-left_bits) >> 3) + 2 ∈
//! [0, 4]` (`left_bits ∈ [-16, 15]` on every path that reaches here), guarded by
//! `curr <= len - 2`, then loads `curr[0..=4]`. **Needs `avail >= len + 3`**, so this is
//! the one site that takes the wider [`RawDataBuffer::window_from`] window rather than
//! the RBSP one, and it reads through `get`: a violated contract is an error return, not
//! a panic and not a read past the allocation.
//!
//! [`Read32BitsCabac`] — the 4/3/2/1 end ladder, max index `len - 1`, because its
//! selector is measured against `pBuffEnd`:
//!
//! | `iLeftBytes` | loads | largest index |
//! |---|---|---|
//! | `<= 0` | none — error return | — |
//! | `1` / `2` / `3` | `curr[0..n)` | `curr + n - 1 = len - 1` |
//! | `>= 4` | `curr[0..4)` | `curr + 3 <= len - 1` |
//!
//! It needs `avail >= len` and nothing more, so it takes a slice of exactly `len` bytes
//! ([`RawDataBuffer::rbsp_window`]) and `buf.len()` *is* `pBuffEnd - pBuffStart`.
//! `iLeftBytes` is genuinely negative in practice: init leaves the position at
//! `curr + 5 <= len + 3`, so a stream truncated into its first CABAC bytes enters the
//! ladder at `-3`, takes the `<= 0` arm and returns `ERR_CABAC_NO_BS_TO_READ` having
//! loaded nothing. The predicate is therefore the **comparison** `pos >= len` and not a
//! subtraction: `len - pos` in `usize` would wrap to a huge positive and select the
//! 4-byte arm.
//!
//! [`RestoreCabacDecEngineToBS`] loads nothing — position only.
//!
//! `len` = `cursor.len()` = `pBuffEnd - pBuffStart`, the logical RBSP end. The readable
//! extent past it is derived from the owning [`RawDataBuffer`] at call time
//! (`window_from`); `window.len() >= len + 4` structurally, since `WelsDecodeBs` sizes
//! every payload with four bytes to spare, which covers the prime's `len + 2`.
#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![forbid(unsafe_code)]

pub const WELS_CABAC_HALF: u64 = 0x01FE;
pub const WELS_CABAC_QUARTER: u64 = 0x0100;
pub use crate::common::cabac_tables::{
    WELS_CONTEXT_COUNT, g_kiCabacGlobalContextIdx, g_kuiCabacRangeLps, g_kuiStateTransTable,
};
pub const WELS_QP_MAX: i32 = 51;

use crate::decoder::error_code::{
    ERR_CABAC_NO_BS_TO_READ, ERR_CABAC_UNEXPECTED_VALUE, ERR_INFO_INVALID_ACCESS,
    ERR_LEVEL_MB_DATA, ERR_NONE, GENERATE_ERROR_NO,
};

pub const I_SLICE: u8 = 2;

pub use crate::common::macros::WELS_CLIP3_I32 as WELS_CLIP3;

pub const g_kRenormTable256: [u8; 256] = [
    6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
];

/// Packed CABAC context model: `(state << 1) | mps`, with `state ∈ 0..=63` and `mps ∈ 0..=1`.
///
/// Packing both fields into a single byte halves `pCabacCtx` (920 B -> 460 B) and
/// `G_WELS_CABAC_CONTEXTS` and folds the `uiState == 0` MPS-flip branch into
/// [`CabacTables::trans_u16`].
#[repr(transparent)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct SWelsCabacCtx(u8);

impl SWelsCabacCtx {
    #[inline(always)]
    pub const fn new(state: u8, mps: u8) -> Self {
        Self(((state & 0x3f) << 1) | (mps & 1))
    }

    #[inline(always)]
    const fn raw(self) -> usize {
        self.0 as usize
    }
}

/// Single cache-aligned lookup table bundle so hot bin decoders only pin one base
/// pointer register and reach all four tables via constant offsets (1 KB touched total).
#[repr(C, align(64))]
struct CabacTables {
    /// `g_kuiCabacRangeLps` transposed to `(range_idx << 6) | state`, padded to 320
    /// entries so `(range & 0xC0) + (packed >> 1)` (max `192 + 127 = 319`) needs no
    /// bounds check and avoids variable `cl` shift serialization.
    range_lps: [u8; 320],
    /// LPS renorm shift count (`1..=6`), indexed identically to `range_lps` (`scale=1`).
    lps_shift: [u8; 320],
    /// Renormalized LPS range shifted right by 1 (`(lps << shift) >> 1 ∈ [64, 255]`,
    /// lossless since `shift >= 1`), indexed identically to `range_lps` (`scale=1`).
    lps_range_shr1: [u8; 320],
    /// Packed next-state pair `mps_next | (lps_next << 8)` per context `0..256`
    /// (only `0..128` = 256 B touched; folds the `state == 0` MPS flip into `lps_next`).
    trans_u16: [u16; 256],
}

const fn build_cabac_tables() -> CabacTables {
    let mut range_lps = [0u8; 320];
    let mut lps_shift = [0u8; 320];
    let mut lps_range_shr1 = [0u8; 320];
    let mut trans_u16 = [0u16; 256];

    let mut s = 0usize;
    while s < 256 {
        let state = (s >> 1) & 0x3f;
        let val_mps = (s & 1) as u8;
        let next_mps_on_lps = if state == 0 { val_mps ^ 1 } else { val_mps };
        let lps_next = (g_kuiStateTransTable[state][0] << 1) | next_mps_on_lps;
        let mps_next = (g_kuiStateTransTable[state][1] << 1) | val_mps;
        trans_u16[s] = (mps_next as u16) | ((lps_next as u16) << 8);
        s += 1;
    }

    let mut r = 0usize;
    while r < 4 {
        let mut st = 0usize;
        while st < 64 {
            let idx = (r << 6) | st;
            let lps = g_kuiCabacRangeLps[st][r];
            let renorm = g_kRenormTable256[lps as usize];
            let renormed = (lps as u16) << renorm;
            assert!(renorm >= 1 && (renormed & 1) == 0 && (renormed >> 1) <= 255);
            range_lps[idx] = lps;
            lps_shift[idx] = renorm;
            lps_range_shr1[idx] = (renormed >> 1) as u8;
            st += 1;
        }
        r += 1;
    }

    CabacTables {
        range_lps,
        lps_shift,
        lps_range_shr1,
        trans_u16,
    }
}

static G_CABAC_TABLES: CabacTables = build_cabac_tables();

/// Fixed left-alignment of `SWelsCabacDecEngine::uiOffset`: the engine stores
/// `(raw_offset << (48 - bits_left)) | (1 << (47 - bits_left))` for `bits_left ∈ 0..=47`.
///
/// The 9-bit coding offset sits at bits `48..56` (leaving 7 guard bits above for
/// `decode_bypass`'s pre-compare `offset << 1` and for corrupt inputs), `bits_left`
/// buffered fractional bits occupy `47..=(48 - bits_left)`, and a single trailing `1`
/// sentinel sits at bit `47 - bits_left` with zeros below. Whenever `(offset as u32) == 0`,
/// the sentinel has reached bit `>= 32` (`bits_left <= 15`), so a 32-bit refill fits in
/// bits `tz..=(tz - 31)` with the new sentinel at `tz - 32` without keeping a live
/// `bits_left` counter or GPR in the hot decode loops.
const CABAC_OFFSET_SHIFT: u32 = 48;

/// The decoder context's four CABAC model tables — `sWelsCabacContexts`'s own type.
pub type CabacModelTables = [[[SWelsCabacCtx; WELS_CONTEXT_COUNT]; WELS_QP_MAX as usize + 1]; 4];

/// The arithmetic-decoding engine state — a **detached position**.
///
/// `uiRange`, `uiOffset` and `iBitsLeft` are the arithmetic state; `pos` replaces the
/// C++ pointer triple `pBuffStart`/`pBuffCurr`/`pBuffEnd`. The buffer is the caller's
/// and is passed per call, and its RBSP end is `buf.len()` of the window
/// ([`RawDataBuffer::rbsp_window`]). Field order matters: `uiRange` and `uiOffset` stay
/// adjacent so they load as a pair.
///
/// `SWelsCabacDecEngine::default()` zeroes this at allocation, and a zeroed
/// engine is inert rather than null-pointered: `pos = 0` with an empty window takes the
/// ladder's error arm.
#[repr(C)]
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct SWelsCabacDecEngine {
    pub uiRange: u64,
    pub uiOffset: u64,
    pub iBitsLeft: i32,
    /// Byte offset into the slice's RBSP — the C++ `pBuffCurr - pBuffStart`.
    pub pos: usize,
}

pub use crate::decoder::bit_stream::{BsReader, RawDataBuffer};

const fn build_cabac_model_tables() -> CabacModelTables {
    let mut contexts = [[[SWelsCabacCtx::new(0, 0); WELS_CONTEXT_COUNT]; WELS_QP_MAX as usize + 1]; 4];
    let mut iModel = 0;
    while iModel < 4 {
        let mut iQp = 0i32;
        while iQp <= WELS_QP_MAX {
            let mut iIdx = 0;
            while iIdx < WELS_CONTEXT_COUNT {
                let m = g_kiCabacGlobalContextIdx[iIdx][iModel][0] as i32;
                let n = g_kiCabacGlobalContextIdx[iIdx][iModel][1] as i32;
                let iPreCtxState = WELS_CLIP3(((m * iQp) >> 4) + n, 1, 126);
                let (uiStateIdx, uiValMps) = if iPreCtxState <= 63 {
                    ((63 - iPreCtxState) as u8, 0)
                } else {
                    ((iPreCtxState - 64) as u8, 1)
                };
                contexts[iModel][iQp as usize][iIdx] = SWelsCabacCtx::new(uiStateIdx, uiValMps);
                iIdx += 1;
            }
            iQp += 1;
        }
        iModel += 1;
    }
    contexts
}

pub static G_WELS_CABAC_CONTEXTS: CabacModelTables = build_cabac_model_tables();

#[inline]
pub fn WelsCabacContextInit(
    active: &mut [SWelsCabacCtx; WELS_CONTEXT_COUNT],
    eSliceType: u8,
    iCabacInitIdc: i32,
    iQp: i32,
) {
    let iIdx = if eSliceType as i32 == I_SLICE as i32 {
        0
    } else {
        (iCabacInitIdc + 1) as usize
    };
    let qp_idx = iQp as usize;
    let model_idx = iIdx;
    *active = G_WELS_CABAC_CONTEXTS[model_idx][qp_idx];
}

// 2. Decoding engine initialization
/// Primes the engine from the CAVLC cursor's position — the only place in this module
/// that reads past the RBSP (`len + 2`, needing `avail >= len + 3`).
///
/// # The rewind cannot underflow
///
/// `curr = pos - remaining_bytes` with `remaining_bytes ∈ [0, 4]` (from
/// `left_bits ∈ [-16, 15]`). Every path into this function has primed the cursor since
/// the last write to `pos` — `DecInitBits` → `BsCursor::init` sets `pos = 4` for the
/// slice-header path, and `InitReadBits` → `init_read_bits` does `pos += 4` for the
/// I_PCM re-entry — and both leave **`pos >= 4`**. The bound is tight: a cursor primed
/// and not yet advanced gives `pos = 4, remaining_bytes = 4`, landing exactly on
/// `curr = 0`.
#[inline]
pub fn InitCabacDecEngineFromBS(
    pDecEngine: &mut SWelsCabacDecEngine,
    pBsAux: &mut BsReader,
    raw: &RawDataBuffer,
) -> i32 {
    {
        let pos = pBsAux.cursor.pos() as isize;
        let len = pBsAux.cursor.len() as isize;
        let iRemainingBits = -pBsAux.cursor.left_bits();
        let iRemainingBytes = ((iRemainingBits >> 3) + 2) as isize;
        debug_assert!(
            (0..=4).contains(&iRemainingBytes),
            "left_bits {} out of [-16, 15]",
            pBsAux.cursor.left_bits()
        );
        debug_assert!(
            pos >= iRemainingBytes,
            "CABAC init rewind underflows: pos {} - {} (a primed cursor has pos >= 4)",
            pos,
            iRemainingBytes
        );
        let iCurr = pos - iRemainingBytes;
        // `pCurr >= pEndBuf - 1`, in offsets. Signed on both sides so a zero-length
        // window compares rather than wraps.
        if iCurr >= len - 1 {
            return ERR_INFO_INVALID_ACCESS;
        }
        let curr = iCurr as usize;

        // The wider window, derived from the owning buffer at call time. The guard above
        // bounds `curr <= len - 2`, so `curr + 5 <= len + 3 <= window.len()`; the `get`
        // is therefore unreachable-None, and routes a violated contract to the error
        // path instead of past the end of the allocation.
        let buf = raw.window_from(pBsAux.start);
        let b = match buf.get(curr..curr + 5) {
            Some(b) => b,
            None => return ERR_INFO_INVALID_ACCESS,
        };

        let mut uiOffset = ((b[0] as u64) << 16) | ((b[1] as u64) << 8) | (b[2] as u64);
        uiOffset <<= 16;
        uiOffset |= ((b[3] as u64) << 8) | (b[4] as u64);

        pDecEngine.uiOffset =
            (uiOffset << (CABAC_OFFSET_SHIFT - 31)) | (1u64 << (CABAC_OFFSET_SHIFT - 32));
        pDecEngine.iBitsLeft = 31;
        pDecEngine.pos = curr + 5;
        pDecEngine.uiRange = WELS_CABAC_HALF;
        pBsAux.cursor.hand_off_to_cabac();

        ERR_NONE
    }
}

/// Hands the position back to the CAVLC cursor. Loads nothing; only the position moves.
///
/// # The rewind cannot underflow either
///
/// `pos - (bits_left >> 3)` with `bits_left <= 63` (init sets 31; `Read32BitsCabac`
/// adds at most 32 before any consumer subtracts), so the rewind is at most 7 bytes.
/// The quantity is invariant under a refill — `pos += k` and `bits_left += 8k` cancel —
/// and only *increases* under renormalisation, starting from `curr + 5 - 3 = curr + 2`.
/// On the error path `bits_left` goes negative, the arithmetic shift goes negative and
/// the position moves *forward*, which is why this is done in `isize` and cast once.
#[inline]
pub fn RestoreCabacDecEngineToBS(pDecEngine: &mut SWelsCabacDecEngine, pBsAux: &mut BsReader) {
    {
        let bits_left = CabacState::bits_left_of(pDecEngine.uiOffset);
        let back = (bits_left >> 3) as isize;
        let pos = pDecEngine.pos as isize - back;
        debug_assert!(pos >= 0, "CABAC restore rewind underflows: pos {}", pos);
        pDecEngine.pos = pos as usize;
        pDecEngine.iBitsLeft = 0;
        pBsAux.cursor.restore_from_cabac(pDecEngine.pos);
    }
}

// 3. Actual decoding
/// The refill — the 4/3/2/1 end ladder, bounded by `len - 1`.
///
/// `win` is the RBSP window ([`RawDataBuffer::rbsp_window`]): `win.len()` **is** the C++
/// `pBuffEnd - pBuffStart`, so the selector is the slice's own length and the engine
/// computes no extent of its own.
///
/// The `pos >= win.len()` test is `iLeftBytes <= 0` written as a comparison rather than a
/// subtraction: `pos` legitimately exceeds `win.len()` after init on a truncated stream,
/// and `win.len() - pos` in `usize` would wrap to a huge positive and select the 4-byte
/// arm.
///
/// The arms use `first_chunk::<N>()` so the width is a *type* and the bounds checks fold.
/// `>= 4` is tested first to put the common case at the top; the four widths are a
/// disjoint partition, so the order is free. The final `else` is `tail.len() == 1` — `0`
/// was rejected by the guard above — and its `tail[0]` folds on that fact.
///
/// Refills are deliberately outlined behind the `#[cold] #[inline(never)]` helpers
/// (`refill_cabac_bin` / `refill_cabac_bypass`) so the hot bin decoders stay small;
/// `#[inline(always)]` inlines `Read32BitsCabac` into those cold helpers without an extra
/// call frame.
#[inline(always)]
fn read_up_to_32_cabac(win: &[u8], pos: &mut usize) -> Option<(u32, i32)> {
    let cur = *pos;
    if cur >= win.len() {
        return None;
    }
    let tail = &win[cur..];
    let (v, n, width) = if let Some(b) = tail.first_chunk::<4>() {
        (u32::from_be_bytes(*b), 32, 4)
    } else if let Some(b) = tail.first_chunk::<3>() {
        (
            ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | (b[2] as u32),
            24,
            3,
        )
    } else if let Some(b) = tail.first_chunk::<2>() {
        (((b[0] as u32) << 8) | (b[1] as u32), 16, 2)
    } else {
        (tail[0] as u32, 8, 1)
    };
    *pos = cur + width;
    Some((v, n))
}

#[cfg(any(test, feature = "bench-internals"))]
#[inline(always)]
pub fn Read32BitsCabac(
    win: &[u8],
    pDecEngine: &mut SWelsCabacDecEngine,
    uiValue: &mut u32,
    iNumBitsRead: &mut i32,
) -> i32 {
    *iNumBitsRead = 0;
    *uiValue = 0;
    match read_up_to_32_cabac(win, &mut pDecEngine.pos) {
        Some((v, n)) => {
            *uiValue = v;
            *iNumBitsRead = n;
            ERR_NONE
        }
        None => GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_CABAC_NO_BS_TO_READ),
    }
}

#[cold]
#[inline(never)]
fn refill_cabac_bin_state(
    win: &[u8],
    pos: &mut usize,
    offset: u64,
) -> Option<std::num::NonZeroU64> {
    let tz = offset.trailing_zeros();
    if tz >= CABAC_OFFSET_SHIFT {
        return None;
    }
    let next = match read_up_to_32_cabac(win, pos) {
        Some((v, n)) => {
            let shift = tz - n as u32;
            (offset ^ (1u64 << tz)) | ((((v as u64) << 1) | 1) << shift)
        }
        None => offset,
    };
    std::num::NonZeroU64::new(next)
}

#[cold]
#[inline(never)]
fn refill_cabac_bypass_state(
    win: &[u8],
    pos: &mut usize,
    offset: u64,
) -> Option<std::num::NonZeroU64> {
    let tz = offset.trailing_zeros();
    if tz >= CABAC_OFFSET_SHIFT {
        return None;
    }
    match read_up_to_32_cabac(win, pos) {
        Some((v, n)) => {
            let shift = tz - n as u32;
            std::num::NonZeroU64::new((offset ^ (1u64 << tz)) | ((((v as u64) << 1) | 1) << shift))
        }
        None => {
            if tz >= CABAC_OFFSET_SHIFT - 1 {
                None
            } else {
                std::num::NonZeroU64::new(offset)
            }
        }
    }
}

/// Register-resident snapshot of [`SWelsCabacDecEngine`]'s hot arithmetic fields.
///
/// Hot multi-bin parsers (`ParseResidualBlockCabac`, `ParseResidualBlockCabac8x8`,
/// `ParseCbpInfoCabac`, `ParseMvdInfoCabac`, etc.) load this two-register pair via
/// [`CabacState::load`] and commit it with [`CabacState::store`] so LLVM keeps `range`
/// and the sentinel-tagged `offset` in registers without touching `iBitsLeft` or
/// `SliceCtx::sCabacDecEngine` on every bin.
#[derive(Copy, Clone)]
pub(crate) struct CabacState {
    range: u32,
    offset: u64,
}

impl CabacState {
    #[inline(always)]
    const fn bits_left_of(offset: u64) -> i32 {
        (CABAC_OFFSET_SHIFT - 1) as i32
            - (offset | (1u64 << CABAC_OFFSET_SHIFT)).trailing_zeros() as i32
    }

    #[inline(always)]
    pub(crate) fn load(engine: &SWelsCabacDecEngine) -> Self {
        Self {
            range: engine.uiRange as u32,
            offset: engine.uiOffset,
        }
    }

    #[inline(always)]
    pub(crate) fn store(self, engine: &mut SWelsCabacDecEngine) {
        engine.uiRange = self.range as u64;
        engine.uiOffset = self.offset;
    }

    #[cfg(any(test, feature = "bench-internals"))]
    #[inline(always)]
    fn store_with_bits(self, engine: &mut SWelsCabacDecEngine) {
        engine.uiRange = self.range as u64;
        engine.uiOffset = self.offset;
        engine.iBitsLeft = Self::bits_left_of(self.offset);
    }

    #[inline(always)]
    pub(crate) fn decode_bin(
        &mut self,
        win: &[u8],
        pos: &mut usize,
        ctx: &mut SWelsCabacCtx,
    ) -> Result<u32, i32> {
        use std::hint::select_unpredictable;

        let packed = ctx.raw();
        let range = self.range;
        let offset = self.offset;

        let idx = ((range as usize) & 0xC0) + (packed >> 1);
        let tables = &G_CABAC_TABLES;
        let r_lps = tables.range_lps[idx] as u32;
        let lps_renorm = tables.lps_shift[idx] as u32;
        let r_lps_norm = (tables.lps_range_shr1[idx] as u32) << 1;
        let t_pair = tables.trans_u16[packed] as u32;

        let r_mps = range.wrapping_sub(r_lps);
        let off_hi = (offset >> CABAC_OFFSET_SHIFT) as u32;
        let mps_lt = r_mps < WELS_CABAC_QUARTER as u32;
        let r_mps_norm = select_unpredictable(mps_lt, r_mps << 1, r_mps);
        let mps_renorm = mps_lt as u32;

        // Keep all four `is_lps` selects strictly after `mps_lt` so LLVM emits a single
        // `cmp r_mps, off_hi` feeding four back-to-back `cmov`s and loads `trans_u16` early.
        let is_lps = off_hi >= r_mps;
        self.range = select_unpredictable(is_lps, r_lps_norm, r_mps_norm);
        let renorm = select_unpredictable(is_lps, lps_renorm, mps_renorm);
        ctx.0 = select_unpredictable(is_lps, t_pair >> 8, t_pair) as u8;
        let offset_sub = offset.wrapping_sub((r_mps as u64) << CABAC_OFFSET_SHIFT);
        let new_offset = select_unpredictable(is_lps, offset_sub, offset).wrapping_shl(renorm);
        let bin = ((packed & 1) as u32) ^ (is_lps as u32);

        self.offset = new_offset;

        if (new_offset as u32) == 0 {
            let Some(nz) = refill_cabac_bin_state(win, pos, new_offset) else {
                return Err(GENERATE_ERROR_NO(
                    ERR_LEVEL_MB_DATA,
                    ERR_CABAC_NO_BS_TO_READ,
                ));
            };
            self.offset = nz.get();
        }
        Ok(bin)
    }

    /// Branchy MPS-fast-path bin decoder for call sites that immediately branch on the
    /// decoded bin (`sig`, `last`, `cbf`, `gt1`). Because `MPS` already accounts for the
    /// dominant path and `packed & 1` (the MPS value) changes rarely, branching on
    /// `off_hi < r_mps` avoids adding a second unpredictable branch while cutting the
    /// MPS `range` recurrence to a single `range_lps` load, skipping `lps_renorm` and
    /// `trans_u16` loads (computing `mps_next` arithmetically), and freeing GPRs inside
    /// the residual loops.
    #[inline(always)]
    pub(crate) fn decode_bin_branchy(
        &mut self,
        win: &[u8],
        pos: &mut usize,
        ctx: &mut SWelsCabacCtx,
    ) -> Result<u32, i32> {
        self.decode_bin_branchy_with::<false>(win, pos, ctx)
    }

    #[inline(always)]
    pub(crate) fn decode_bin_branchy_with<const NEED_BYPASS_BIT: bool>(
        &mut self,
        win: &[u8],
        pos: &mut usize,
        ctx: &mut SWelsCabacCtx,
    ) -> Result<u32, i32> {
        const _: () = {
            let mut s = 0usize;
            while s < 64 {
                let expected = if s < 62 { (s + 1) as u8 } else { s as u8 };
                assert!(g_kuiStateTransTable[s][1] == expected);
                if s < 63 {
                    assert!(g_kuiStateTransTable[s][0] <= 62);
                    let mut r = 0usize;
                    while r < 4 {
                        let lps = g_kuiCabacRangeLps[s][r] as u32;
                        let norm = lps << g_kRenormTable256[lps as usize];
                        assert!(norm >= 256 && norm < 512);
                        assert!(256 + (r as u32) * 64 - lps >= 128);
                        r += 1;
                    }
                }
                s += 1;
            }
        };

        let packed = ctx.raw();
        let range = self.range;
        let offset = self.offset;

        // Slice by `state` first so `base + state` stays off the `range` recurrence
        // (leaving a zero-disp, scale-1 load on `r_hi`), and rewrite both `r_mps`
        // comparisons against `r_lps` using `range - 256` and `range - off_hi` so they
        // issue in parallel with `range - r_lps` once `r_lps` arrives. Context states
        // are initialized in `0..=62` and never reach 63, so `256 <= range <= 510`.
        let state = packed >> 1;
        let r_hi = (range as usize) & 0xC0;
        let r_lps = G_CABAC_TABLES.range_lps[state..state + 193][r_hi] as u32;
        let r_mps = range.wrapping_sub(r_lps);
        let r_minus_q = range.wrapping_sub(WELS_CABAC_QUARTER as u32);
        let off_hi = (offset >> CABAC_OFFSET_SHIFT) as u32;

        if (range as i32).wrapping_sub(off_hi as i32) > (r_lps as i32) {
            ctx.0 = (packed + (((packed < 124) as usize) << 1)) as u8;
            let mps_lt = r_minus_q < r_lps;
            self.range = std::hint::select_unpredictable(mps_lt, r_mps << 1, r_mps);
            let new_offset = std::hint::select_unpredictable(mps_lt, offset.wrapping_shl(1), offset);
            self.offset = new_offset;
            if (new_offset as u32) == 0 {
                // Coerce to a `fn` pointer before calling: LLVM constant-folds it to a direct
                // call (keeping `#[cold]` callees clustered out-of-line) without per-call `cold`
                // metadata that disables `G_CABAC_TABLES` hoisting and emits redundant `xorps`.
                let refill = if NEED_BYPASS_BIT {
                    refill_cabac_bypass_state
                } else {
                    refill_cabac_bin_state
                };
                let Some(nz) = refill(win, pos, new_offset) else {
                    return Err(GENERATE_ERROR_NO(
                        ERR_LEVEL_MB_DATA,
                        ERR_CABAC_NO_BS_TO_READ,
                    ));
                };
                self.offset = nz.get();
            }
            Ok((packed & 1) as u32)
        } else {
            let lps_renorm = G_CABAC_TABLES.lps_shift[state..state + 193][r_hi] as u32;
            let r_lps_norm = (G_CABAC_TABLES.lps_range_shr1[state..state + 193][r_hi] as u32) << 1;
            ctx.0 = (G_CABAC_TABLES.trans_u16[packed] >> 8) as u8;
            self.range = r_lps_norm;
            let new_offset = offset
                .wrapping_sub((r_mps as u64) << CABAC_OFFSET_SHIFT)
                .wrapping_shl(lps_renorm);
            self.offset = new_offset;
            if (new_offset as u32) == 0 {
                // See MPS refill branch above for why the callee is bound before calling.
                let refill = if NEED_BYPASS_BIT {
                    refill_cabac_bypass_state
                } else {
                    refill_cabac_bin_state
                };
                let Some(nz) = refill(win, pos, new_offset) else {
                    return Err(GENERATE_ERROR_NO(
                        ERR_LEVEL_MB_DATA,
                        ERR_CABAC_NO_BS_TO_READ,
                    ));
                };
                self.offset = nz.get();
            }
            Ok(((packed & 1) ^ 1) as u32)
        }
    }

    #[inline(always)]
    pub(crate) fn decode_bypass(&mut self, win: &[u8], pos: &mut usize) -> Result<u32, i32> {
        let mut offset = self.offset;
        if (offset as u32) == 0 {
            let Some(nz) = refill_cabac_bypass_state(win, pos, offset) else {
                return Err(GENERATE_ERROR_NO(
                    ERR_LEVEL_MB_DATA,
                    ERR_CABAC_NO_BS_TO_READ,
                ));
            };
            offset = nz.get();
        }

        self.offset = offset;
        Ok(self.decode_bypass_prefilled())
    }

    /// Equiprobable bypass bin decoder when the caller just ran
    /// `decode_bin_branchy_with::<true>`, `decode_ueg_level`, or `decode_ueg_mv`, which
    /// already enforce `bits_left >= 1` (`tz <= 46`) via `refill_cabac_bypass_state`.
    #[inline(always)]
    pub(crate) fn decode_bypass_prefilled(&mut self) -> u32 {
        debug_assert!(Self::bits_left_of(self.offset) >= 1);
        let shifted = self.offset.wrapping_shl(1);
        let range_hi = (self.range as u64) << CABAC_OFFSET_SHIFT;
        let sub = shifted.wrapping_sub(range_hi);
        // Valid streams keep `offset < 512 << 48` (`shifted < 2^58`, `range_hi < 2^57`),
        // so `sub` stays strictly inside `[-2^57, 2^57)` and its sign bit matches
        // `shifted < range_hi`, letting LLVM emit 3-cycle `add; sub; cmovs` instead of
        // folding `select(x < y, x, x - y)` into 4-cycle `add; cmp; cmovae; sub`.
        let neg = (sub as i64) < 0;
        self.offset = std::hint::select_unpredictable(neg, shifted, sub);
        (!neg) as u32
    }

    /// Decodes a prefilled bypass sign bin and applies it to `mag`, computing `-mag`
    /// before `shifted - range_hi` so LLVM emits `sub; cmovs; cmovs` (3 cycles) without
    /// clobbering `SF` via an intervening `neg` and extra `test`.
    #[inline(always)]
    pub(crate) fn decode_bypass_prefilled_signed(&mut self, mag: i32) -> i32 {
        debug_assert!(Self::bits_left_of(self.offset) >= 1);
        let neg_mag = mag.wrapping_neg();
        let shifted = self.offset.wrapping_shl(1);
        let range_hi = (self.range as u64) << CABAC_OFFSET_SHIFT;
        let sub = shifted.wrapping_sub(range_hi);
        let neg = (sub as i64) < 0;
        self.offset = std::hint::select_unpredictable(neg, shifted, sub);
        std::hint::select_unpredictable(neg, mag, neg_mag)
    }

    #[inline(always)]
    pub(crate) fn decode_terminate(&mut self, win: &[u8], pos: &mut usize) -> Result<u32, i32> {
        let r = self.range.wrapping_sub(2);
        if (self.offset >> CABAC_OFFSET_SHIFT) as u32 >= r {
            return Ok(1);
        }
        if r < WELS_CABAC_QUARTER as u32 {
            let renorm = g_kRenormTable256[r as u8 as usize] as u32;
            self.range = r << renorm;
            let new_offset = self.offset.wrapping_shl(renorm);
            self.offset = new_offset;
            if (new_offset as u32) == 0 {
                let Some(nz) = refill_cabac_bin_state(win, pos, new_offset) else {
                    return Err(GENERATE_ERROR_NO(
                        ERR_LEVEL_MB_DATA,
                        ERR_CABAC_NO_BS_TO_READ,
                    ));
                };
                self.offset = nz.get();
            }
        } else {
            self.range = r;
        }
        Ok(0)
    }

    #[cold]
    #[inline(never)]
    fn decode_exp_bypass_cold(
        win: &[u8],
        pos: &mut usize,
        state: &mut Self,
        mut iCount: i32,
    ) -> Result<u32, i32> {
        let mut st = *state;
        let mut iSymTmp: i32 = 0;
        let mut iSymTmp2: i32 = 0;
        loop {
            let uiCode = match st.decode_bypass(win, pos) {
                Ok(b) => b,
                Err(err) => {
                    *state = st;
                    return Err(err);
                }
            };
            if uiCode == 1 {
                iSymTmp += 1 << iCount;
                iCount += 1;
            }
            if uiCode == 0 || iCount == 16 {
                break;
            }
        }
        if iCount == 16 {
            *state = st;
            return Err(GENERATE_ERROR_NO(
                ERR_LEVEL_MB_DATA,
                ERR_CABAC_UNEXPECTED_VALUE,
            ));
        }
        while iCount > 0 {
            iCount -= 1;
            let uiCode = match st.decode_bypass(win, pos) {
                Ok(b) => b,
                Err(err) => {
                    *state = st;
                    return Err(err);
                }
            };
            if uiCode == 1 {
                iSymTmp2 |= 1 << iCount;
            }
        }
        if (st.offset as u32) == 0 {
            let Some(nz) = refill_cabac_bypass_state(win, pos, st.offset) else {
                *state = st;
                return Err(GENERATE_ERROR_NO(
                    ERR_LEVEL_MB_DATA,
                    ERR_CABAC_NO_BS_TO_READ,
                ));
            };
            st.offset = nz.get();
        }
        *state = st;
        Ok((iSymTmp + iSymTmp2) as u32)
    }

    #[inline(always)]
    pub(crate) fn decode_ueg_level(
        &mut self,
        win: &[u8],
        pos: &mut usize,
        ctx: &mut SWelsCabacCtx,
    ) -> Result<u32, i32> {
        let mut c = *ctx;
        let first = match self.decode_bin_branchy_with::<true>(win, pos, &mut c) {
            Ok(b) => b,
            Err(err) => {
                *ctx = c;
                return Err(err);
            }
        };
        if first == 0 {
            *ctx = c;
            return Ok(0);
        }
        let mut uiCount: u32 = 1;
        let mut uiCode: u32 = 0;
        let uiTmp = loop {
            let b = match self.decode_bin_branchy_with::<true>(win, pos, &mut c) {
                Ok(b) => b,
                Err(err) => {
                    *ctx = c;
                    return Err(err);
                }
            };
            uiCode += 1;
            uiCount += 1;
            if b == 0 || uiCount == 13 {
                break b;
            }
        };
        *ctx = c;
        if uiTmp != 0 {
            // Bounce through a local copy inside the cold branch so `self`'s address is
            // never taken and LLVM keeps `range`/`offset`/`bits_left` in registers.
            let mut tmp = *self;
            let suffix = Self::decode_exp_bypass_cold(win, pos, &mut tmp, 0);
            *self = tmp;
            uiCode += suffix? + 1;
        }
        Ok(uiCode)
    }

    #[inline(never)]
    fn decode_ueg_mv_tail_outline(
        win: &[u8],
        pos: &mut usize,
        state: &mut Self,
        tail_ctxs: &mut [SWelsCabacCtx; 3],
    ) -> Result<u32, i32> {
        let mut st = *state;
        let b1 = match st.decode_bin_branchy_with::<true>(win, pos, &mut tail_ctxs[0]) {
            Ok(b) => b,
            Err(err) => {
                *state = st;
                return Err(err);
            }
        };
        if b1 == 0 {
            *state = st;
            return Ok(1);
        }
        let b2 = match st.decode_bin_branchy_with::<true>(win, pos, &mut tail_ctxs[1]) {
            Ok(b) => b,
            Err(err) => {
                *state = st;
                return Err(err);
            }
        };
        if b2 == 0 {
            *state = st;
            return Ok(2);
        }
        let mut c_last = tail_ctxs[2];
        let mut code: u32 = 2;
        for _ in 3..8usize {
            let b = match st.decode_bin_branchy_with::<true>(win, pos, &mut c_last) {
                Ok(b) => b,
                Err(err) => {
                    tail_ctxs[2] = c_last;
                    *state = st;
                    return Err(err);
                }
            };
            code += 1;
            if b == 0 {
                tail_ctxs[2] = c_last;
                *state = st;
                return Ok(code);
            }
        }
        tail_ctxs[2] = c_last;
        let mut tmp = st;
        let suffix = Self::decode_exp_bypass_cold(win, pos, &mut tmp, 3);
        *state = tmp;
        match suffix {
            Ok(v) => Ok(code + v + 1),
            Err(err) => Err(err),
        }
    }

    #[inline(never)]
    fn decode_unary_bin_tail(
        win: &[u8],
        pos: &mut usize,
        state: &mut Self,
        ctx_tail_ref: &mut SWelsCabacCtx,
        mut sym_val: u32,
    ) -> Result<u32, i32> {
        let mut st = *state;
        let mut ctx_tail = *ctx_tail_ref;
        let res = loop {
            match st.decode_bin_branchy(win, pos, &mut ctx_tail) {
                Ok(b) => {
                    sym_val += 1;
                    if b == 0 {
                        break Ok(sym_val);
                    }
                }
                Err(err) => break Err(err),
            }
        };
        *ctx_tail_ref = ctx_tail;
        *state = st;
        res
    }

    #[inline(always)]
    pub(crate) fn decode_unary_bin(
        &mut self,
        win: &[u8],
        pos: &mut usize,
        pBinCtx: &mut [SWelsCabacCtx],
        iCtxOffset: usize,
    ) -> Result<u32, i32> {
        if self.decode_bin_branchy(win, pos, &mut pBinCtx[0])? == 0 {
            return Ok(0);
        }
        let tail_ref = &mut pBinCtx[iCtxOffset];
        if self.decode_bin_branchy(win, pos, tail_ref)? == 0 {
            return Ok(1);
        }
        let mut tmp = *self;
        let res = Self::decode_unary_bin_tail(win, pos, &mut tmp, tail_ref, 1);
        *self = tmp;
        res
    }

    /// Decodes the UEG3 suffix for a nonzero MVD component after bin 0 (`!= 0`) has already
    /// been decoded. Inlines the common `|mvd| == 1` (`code == 0`) bin and outlines `|mvd| >= 2`.
    #[inline(always)]
    pub(crate) fn decode_ueg_mv(
        &mut self,
        win: &[u8],
        pos: &mut usize,
        ctxs: &mut [SWelsCabacCtx; 4],
    ) -> Result<u32, i32> {
        if self.decode_bin_branchy_with::<true>(win, pos, &mut ctxs[0])? == 0 {
            return Ok(0);
        }
        let tail: &mut [SWelsCabacCtx; 3] = (&mut ctxs[1..4]).try_into().unwrap();
        let mut tmp = *self;
        let res = Self::decode_ueg_mv_tail_outline(win, pos, &mut tmp, tail);
        *self = tmp;
        res
    }
}

#[cfg(any(test, feature = "bench-internals"))]
#[inline(always)]
pub fn DecodeBinCabac(
    win: &[u8],
    pDecEngine: &mut SWelsCabacDecEngine,
    pBinCtx: &mut SWelsCabacCtx,
    uiBit: &mut u32,
) -> i32 {
    let mut st = CabacState::load(pDecEngine);
    let res = st.decode_bin(win, &mut pDecEngine.pos, pBinCtx);
    st.store_with_bits(pDecEngine);
    match res {
        Ok(b) => {
            *uiBit = b;
            ERR_NONE
        }
        Err(err) => err,
    }
}

#[cfg(feature = "bench-internals")]
#[inline(always)]
pub fn DecodeTerminateCabac(
    win: &[u8],
    pDecEngine: &mut SWelsCabacDecEngine,
    uiBinVal: &mut u32,
) -> i32 {
    let mut st = CabacState::load(pDecEngine);
    let res = st.decode_terminate(win, &mut pDecEngine.pos);
    st.store_with_bits(pDecEngine);
    match res {
        Ok(b) => {
            *uiBinVal = b;
            ERR_NONE
        }
        Err(err) => err,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::decoder_context::SWelsDecoderContext;

    #[test]
    fn test_renorm_table_bounds() {
        assert_eq!(g_kRenormTable256.len(), 256);
        assert_eq!(g_kRenormTable256[0], 6);
        assert_eq!(g_kRenormTable256[7], 6);
        assert_eq!(g_kRenormTable256[8], 5);
        assert_eq!(g_kRenormTable256[128], 1);
        assert_eq!(g_kRenormTable256[255], 1);
    }

    #[test]
    fn test_cabac_global_init() {
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.eSliceType = crate::decoder::slice::EWelsSliceType::I_SLICE;
        WelsCabacContextInit(
            &mut ctx.pCabacCtx,
            crate::decoder::slice::EWelsSliceType::I_SLICE as u8,
            0,
            26,
        );
        // The active contexts *are* the model row the two indices select.
        assert_eq!(ctx.pCabacCtx, G_WELS_CABAC_CONTEXTS[0][26]);
    }

    // -----------------------------------------------------------------------
    // The CAVLC↔CABAC handoff: both readers live in one position space, and the
    // handoff is a `usize` in each direction.
    // -----------------------------------------------------------------------

    use crate::decoder::bit_stream::{DecInitBits, READER_SLOP};

    /// An RBSP buffer with standard decoder parsing slack headroom.
    fn rbsp_with_slack(payload: &[u8]) -> Vec<u8> {
        let mut v = payload.to_vec();
        v.extend_from_slice(&[0u8; READER_SLOP + 1]);
        v
    }

    #[test]
    fn cavlc_to_cabac_and_back_restores_the_cursor_at_a_known_offset() {
        // 16 bytes of RBSP; the CAVLC side consumes 20 bits, so the handoff
        // happens mid-byte with a partially-spent accumulator — the case where
        // `iRemainingBytes`'s rewind actually does something.
        let payload: [u8; 16] = [
            0xA5, 0x3C, 0x91, 0x08, 0xFF, 0x00, 0x7E, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE,
            0xF0, 0x11,
        ];
        let raw = RawDataBuffer::from_vec(rbsp_with_slack(&payload));
        let mut bs = BsReader::default();
        let mut engine = SWelsCabacDecEngine::default();

        {
            let err = DecInitBits(&mut bs, &raw, 0, (payload.len() * 8) as i32);
            assert_eq!(err, ERR_NONE);

            let (b, cursor) = bs.split(&raw);
            for n in [8, 8, 4] {
                cursor.get_bits(b, n).expect("20 bits of a 16-byte RBSP");
            }
            let bits_consumed = 20;
            // Where the CAVLC side stands: `pos` is the refill point, and the
            // accumulator holds the bits between the two.
            let pos_before = bs.cursor.pos();
            let left_before = bs.cursor.left_bits();

            assert_eq!(
                InitCabacDecEngineFromBS(&mut engine, &mut bs, &raw),
                ERR_NONE
            );

            // The engine started where the *bits* had got to, not where the
            // refill pointer had: `curr = pos - ((-left_bits >> 3) + 2)`, and it
            // primed five bytes from there.
            let remaining_bytes = (((-left_before) >> 3) + 2) as usize;
            assert_eq!(engine.pos, pos_before - remaining_bytes + 5);
            assert_eq!(engine.iBitsLeft, 31);
            assert_eq!(engine.uiRange, WELS_CABAC_HALF);
            // The handoff spent the cursor's accumulator, and the position is
            // untouched until the engine gives it back.
            assert_eq!(bs.cursor.left_bits(), 0);
            assert_eq!(bs.cursor.pos(), pos_before);

            // Consume some bins so the engine's position is genuinely its own,
            // then hand back.
            let win = raw.rbsp_window(&bs);
            assert_eq!(
                win.len(),
                payload.len(),
                "the window is the RBSP, not the allocation"
            );
            let mut ctx = SWelsCabacCtx::new(20, 1);
            let mut bit: u32 = 0;
            for _ in 0..64 {
                assert_eq!(
                    DecodeBinCabac(win, &mut engine, &mut ctx, &mut bit),
                    ERR_NONE
                );
            }
            let engine_pos = engine.pos;
            let engine_bits = engine.iBitsLeft;

            RestoreCabacDecEngineToBS(&mut engine, &mut bs);

            // One `usize`, both directions, and the full cursor state after it.
            assert_eq!(engine.pos, engine_pos - ((engine_bits >> 3) as usize));
            assert_eq!(bs.cursor.pos(), engine.pos);
            assert_eq!(bs.cursor.cur_bits(), 0);
            assert_eq!(bs.cursor.left_bits(), 0);
            assert_eq!(bs.cursor.cavlc_bit_pos_state(), 0);
            assert_eq!(engine.iBitsLeft, 0);
            // `len`/`bits` describe the RBSP and must survive the whole trip.
            assert_eq!(bs.cursor.len(), payload.len());
            assert_eq!(bs.cursor.bits(), (payload.len() * 8) as i32);

            // And the cursor is usable again: re-prime and read.
            let (b, cursor) = bs.split(&raw);
            assert_eq!(
                crate::decoder::bit_stream::InitReadBits(b, cursor, 1),
                ERR_NONE
            );
            assert!(cursor.get_bits(b, 8).is_ok());
            let _ = bits_consumed;
        }
    }

    #[test]
    fn the_end_ladder_stops_at_the_rbsp_and_never_reads_the_slack() {
        // The ladder is bounded by `len`, not by `avail`. Drive the engine off
        // the end of a short RBSP and assert it errors with the position at
        // `len` rather than walking into the slack bytes the allocation has.
        let payload: [u8; 8] = [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF];
        let buf = rbsp_with_slack(&payload);
        let mut engine = SWelsCabacDecEngine::default();
        let win = &buf[..payload.len()];

        {
            let mut value: u32 = 0;
            let mut bits: i32 = 0;
            // Walk the ladder from the last four bytes down: 4, then 3/2/1.
            engine.pos = 4;
            assert_eq!(
                Read32BitsCabac(win, &mut engine, &mut value, &mut bits),
                ERR_NONE
            );
            assert_eq!((bits, engine.pos), (32, 8));
            // At the end: no bytes left, error, nothing loaded, position frozen.
            assert_eq!(
                Read32BitsCabac(win, &mut engine, &mut value, &mut bits),
                GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_CABAC_NO_BS_TO_READ)
            );
            assert_eq!((value, bits, engine.pos), (0, 0, 8));

            for (start, want_bits, want_pos) in [(5usize, 24, 8), (6, 16, 8), (7, 8, 8)] {
                engine.pos = start;
                assert_eq!(
                    Read32BitsCabac(win, &mut engine, &mut value, &mut bits),
                    ERR_NONE
                );
                assert_eq!((bits, engine.pos), (want_bits, want_pos));
            }

            // `pos` past the end — reachable after init on a truncated stream,
            // where `iLeftBytes` is negative. The comparison form must take the
            // error arm; a `usize` subtraction would wrap and select the 4-byte
            // load.
            for start in [9usize, 12, 64] {
                engine.pos = start;
                assert_eq!(
                    Read32BitsCabac(win, &mut engine, &mut value, &mut bits),
                    GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_CABAC_NO_BS_TO_READ)
                );
                assert_eq!(engine.pos, start);
            }
        }
    }

    #[test]
    fn init_rejects_a_position_at_the_end_guard_rather_than_reading_there() {
        // The guard is `pCurr >= pEndBuf - 1`, and the rewind is what puts
        // `pCurr` behind `pos`. A cursor parked at the very end of a short RBSP
        // must be refused, not primed.
        let payload: [u8; 5] = [0x80, 0x00, 0x00, 0x00, 0x00];
        let raw = RawDataBuffer::from_vec(rbsp_with_slack(&payload));
        let mut bs = BsReader::default();
        let mut engine = SWelsCabacDecEngine::default();
        {
            assert_eq!(
                DecInitBits(&mut bs, &raw, 0, (payload.len() * 8) as i32),
                ERR_NONE
            );
            // Park the cursor one past the end so the rewind lands on the guard:
            // at pos == len with left_bits == 0, remaining_bytes == 2 and
            // curr == len - 2 is still inside.
            bs.cursor.set_pos(payload.len() + 1);
            bs.cursor.restore_from_cabac(payload.len() + 1); // left_bits = 0
            assert_eq!(
                InitCabacDecEngineFromBS(&mut engine, &mut bs, &raw),
                ERR_INFO_INVALID_ACCESS
            );
            // Nothing was written into the engine.
            assert_eq!(engine, SWelsCabacDecEngine::default());
        }
    }

    #[test]
    fn decode_bin_branchy_parallel_predicates_match_rmps() {
        for packed in 0usize..256 {
            let state = packed >> 1;
            for r_hi in [0usize, 0x40, 0x80, 0xC0] {
                assert_eq!(
                    G_CABAC_TABLES.range_lps[state..state + 193][r_hi],
                    G_CABAC_TABLES.range_lps[r_hi + state]
                );
            }
        }
        for range in 256u32..=511 {
            let r_minus_q = range.wrapping_sub(WELS_CABAC_QUARTER as u32);
            for r_lps in 0u32..=255 {
                let r_mps = range.wrapping_sub(r_lps);
                assert_eq!(r_minus_q < r_lps, r_mps < WELS_CABAC_QUARTER as u32);
                for off_hi in [0u32, 1, r_mps - 1, r_mps, r_mps + 1, range - 1, range, 65535] {
                    assert_eq!(
                        (range as i32).wrapping_sub(off_hi as i32) > (r_lps as i32),
                        off_hi < r_mps
                    );
                }
            }
        }
    }

    #[test]
    fn lps_u8_tables_and_bypass_prefill_match() {
        for r in 0usize..4 {
            let r_hi = r << 6;
            for st in 0usize..64 {
                let idx = r_hi | st;
                let lps = g_kuiCabacRangeLps[st][r];
                let shift = g_kRenormTable256[lps as usize];
                assert!((1..=6).contains(&shift));
                assert_eq!(G_CABAC_TABLES.lps_shift[st..st + 193][r_hi], shift);
                assert_eq!(G_CABAC_TABLES.lps_shift[idx], shift);
                let shr1 = G_CABAC_TABLES.lps_range_shr1[st..st + 193][r_hi];
                assert_eq!(G_CABAC_TABLES.lps_range_shr1[idx], shr1);
                assert_eq!((shr1 as u16) << 1, (lps as u16) << shift);
            }
        }

        for &tz in &[0u32, 15, 31, 32, 46] {
            for &range in &[256u32, 384, 510] {
                for &off_hi in &[0u64, 128, 255, 256, 509] {
                    for next_bit in 0u64..=1 {
                        let offset = (off_hi << CABAC_OFFSET_SHIFT) | (next_bit << 47) | (1u64 << tz);
                        let mut a = CabacState { range, offset };
                        let mut b = a;
                        let mut pos = 0usize;
                        let ref_bit = a.decode_bypass(&[], &mut pos).unwrap();
                        let fast_bit = b.decode_bypass_prefilled();
                        assert_eq!(fast_bit, ref_bit);
                        assert_eq!(b.range, a.range);
                        assert_eq!(b.offset, a.offset);
                    }
                }
            }
        }

        let eof_err = GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_CABAC_NO_BS_TO_READ);
        // `tz == 47` (`bits_left == 0`), `renorm == 0` MPS: bin succeeds, bypass-guarded returns EOF.
        let mut ctx_a = SWelsCabacCtx::new(62, 0);
        let mut ctx_b = ctx_a;
        let mut st_a = CabacState { range: 510, offset: 1u64 << 47 };
        let mut st_b = st_a;
        let mut pos_a = 0usize;
        let mut pos_b = 0usize;
        assert_eq!(st_a.decode_bin_branchy_with::<false>(&[], &mut pos_a, &mut ctx_a), Ok(0));
        assert_eq!(st_b.decode_bin_branchy_with::<true>(&[], &mut pos_b, &mut ctx_b), Err(eof_err));

        // `tz == 46` (`bits_left == 1`) at EOF and `tz == 47` with 1 trailing byte both succeed.
        let mut ctx_c = SWelsCabacCtx::new(62, 0);
        let mut st_c = CabacState { range: 510, offset: 1u64 << 46 };
        let mut pos_c = 0usize;
        assert_eq!(st_c.decode_bin_branchy_with::<true>(&[], &mut pos_c, &mut ctx_c), Ok(0));
        assert!(CabacState::bits_left_of(st_c.offset) >= 1);

        let mut ctx_d = SWelsCabacCtx::new(62, 0);
        let mut st_d = CabacState { range: 510, offset: 1u64 << 47 };
        let mut pos_d = 0usize;
        assert_eq!(st_d.decode_bin_branchy_with::<true>(&[0xA5], &mut pos_d, &mut ctx_d), Ok(0));
        assert_eq!(CabacState::bits_left_of(st_d.offset), 8);

        // `decode_exp_bypass_cold` enforces at least 1 remaining bit for the trailing sign.
        let mut st_e = CabacState { range: 510, offset: 1u64 << 46 };
        let mut pos_e = 0usize;
        assert_eq!(CabacState::decode_exp_bypass_cold(&[], &mut pos_e, &mut st_e, 0), Err(eof_err));
        let mut st_f = CabacState { range: 510, offset: 1u64 << 45 };
        let mut pos_f = 0usize;
        assert_eq!(CabacState::decode_exp_bypass_cold(&[], &mut pos_f, &mut st_f, 0), Ok(0));
        assert_eq!(CabacState::bits_left_of(st_f.offset), 1);
    }

    #[test]
    fn bypass_prefilled_signed_matches_unsigned_ref() {
        for &range in &[256u32, 257, 383, 384, 510] {
            let half_r = (range as u64) << (CABAC_OFFSET_SHIFT - 1);
            let range_hi = (range as u64) << CABAC_OFFSET_SHIFT;
            let probes = [
                1u64 << 46,
                half_r - 2 + 1,
                half_r - (1u64 << 32),
                half_r | (1u64 << 40),
                half_r | 1,
                ((range as u64 - 1) << CABAC_OFFSET_SHIFT) | (1u64 << 47) | 1,
            ];
            for &offset in &probes {
                if CabacState::bits_left_of(offset) < 1 {
                    continue;
                }
                let shifted = offset.wrapping_shl(1);
                let (ref_sub, borrow) = shifted.overflowing_sub(range_hi);
                let ref_bit = (!borrow) as u32;
                let ref_off = if borrow { shifted } else { ref_sub };

                let mut st_u = CabacState { range, offset };
                assert_eq!(st_u.decode_bypass_prefilled(), ref_bit);
                assert_eq!(st_u.offset, ref_off);

                for &mag in &[0i32, 1, 2, 15, 32767, 32768, 65550] {
                    let mut st_s = CabacState { range, offset };
                    let got = st_s.decode_bypass_prefilled_signed(mag);
                    let want = if ref_bit != 0 { mag.wrapping_neg() } else { mag };
                    assert_eq!(got, want, "range={range} offset={offset:#x} mag={mag}");
                    assert_eq!(st_s.offset, ref_off);
                }
            }
        }
    }
}
