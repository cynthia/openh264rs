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
/// [`G_CABAC_TRANS_LPS`].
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
/// pointer register and reach all three tables via constant offsets (1 KB touched total).
#[repr(C, align(64))]
struct CabacTables {
    /// `g_kuiCabacRangeLps` transposed to `(range_idx << 6) | state`, padded to 320
    /// entries so `(range & 0xC0) + (packed >> 1)` (max `192 + 127 = 319`) needs no
    /// bounds check and lets the `base + (packed >> 1)` address calculation run off the
    /// `range` critical path before a 4-cycle `[row + (range & 0xC0)]` load.
    range_lps: [u8; 320],
    /// Packed LPS renorm entry per `idx`: `renormed_lps | (renorm_shift << 10)`
    /// (`renormed_lps ∈ [128, 510]`, `renorm_shift ∈ [1, 6]`), indexed identically to
    /// `range_lps`.
    lps_renorm: [u16; 320],
    /// Packed next-state pair `mps_next | (lps_next << 8)` per context `0..256`
    /// (only `0..128` is ever reached; folds the `state == 0` MPS flip into `lps_next`).
    trans_u16: [u16; 256],
}

const fn build_cabac_tables() -> CabacTables {
    let mut range_lps = [0u8; 320];
    let mut lps_renorm = [0u16; 320];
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
            range_lps[idx] = lps;
            lps_renorm[idx] = renormed | ((renorm as u16) << 10);
            st += 1;
        }
        r += 1;
    }

    CabacTables {
        range_lps,
        lps_renorm,
        trans_u16,
    }
}

static G_CABAC_TABLES: CabacTables = build_cabac_tables();

/// Fixed left-alignment of `SWelsCabacDecEngine::uiOffset`: the engine stores
/// `raw_offset << (CABAC_OFFSET_SHIFT - iBitsLeft)` so the 9-bit coding offset always sits
/// at bits `48..56` (leaving 7 bits of headroom above for `DecodeBypassCabac`'s pre-compare
/// `offset << 1` and for corrupt inputs, and `>= 16` trailing zero bits below since
/// `iBitsLeft <= 32`).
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

        pDecEngine.uiOffset = uiOffset << (CABAC_OFFSET_SHIFT - 31);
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
        let back = (pDecEngine.iBitsLeft >> 3) as isize;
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
    bits_left: i32,
) -> Result<(u64, i32), i32> {
    match read_up_to_32_cabac(win, pos) {
        Some((v, n)) => {
            let new_bits = bits_left + n;
            let shift = (CABAC_OFFSET_SHIFT as i32 - new_bits) as u32;
            Ok((offset | ((v as u64).wrapping_shl(shift)), new_bits))
        }
        None => {
            if bits_left < 0 {
                Err(GENERATE_ERROR_NO(
                    ERR_LEVEL_MB_DATA,
                    ERR_CABAC_NO_BS_TO_READ,
                ))
            } else {
                Ok((offset, bits_left))
            }
        }
    }
}

#[cold]
#[inline(never)]
fn refill_cabac_bypass_state(
    win: &[u8],
    pos: &mut usize,
    offset: u64,
    bits_left: i32,
) -> Result<(u64, i32), i32> {
    match read_up_to_32_cabac(win, pos) {
        Some((v, n)) => {
            let new_bits = bits_left + n;
            let shift = (CABAC_OFFSET_SHIFT as i32 - new_bits) as u32;
            Ok((offset | ((v as u64).wrapping_shl(shift)), new_bits))
        }
        None => Err(GENERATE_ERROR_NO(
            ERR_LEVEL_MB_DATA,
            ERR_CABAC_NO_BS_TO_READ,
        )),
    }
}

/// Register-resident snapshot of [`SWelsCabacDecEngine`]'s hot arithmetic fields.
///
/// Hot multi-bin parsers (`ParseResidualBlockCabac`, `ParseResidualBlockCabac8x8`,
/// `ParseCbpInfoCabac`, `DecodeUEGLevelCabac`, etc.) operate on this local copy via
/// [`CabacState::with_engine`] so LLVM keeps `range`, `offset`, and `bits_left` in CPU
/// registers instead of reloading/storing through `SliceCtx::sCabacDecEngine` on every bin.
#[derive(Copy, Clone)]
pub(crate) struct CabacState {
    range: u32,
    offset: u64,
    bits_left: i32,
}

impl CabacState {
    #[inline(always)]
    pub(crate) fn load(engine: &SWelsCabacDecEngine) -> Self {
        Self {
            range: engine.uiRange as u32,
            offset: engine.uiOffset,
            bits_left: engine.iBitsLeft,
        }
    }

    #[inline(always)]
    pub(crate) fn store(self, engine: &mut SWelsCabacDecEngine) {
        engine.uiRange = self.range as u64;
        engine.uiOffset = self.offset;
        engine.iBitsLeft = self.bits_left;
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
        let lps_word = tables.lps_renorm[idx] as u32;
        let t_pair = tables.trans_u16[packed] as u32;

        let r_mps = range.wrapping_sub(r_lps);
        let is_lps = ((offset >> CABAC_OFFSET_SHIFT) as u32) >= r_mps;

        let mps_lt = r_mps < WELS_CABAC_QUARTER as u32;
        let r_mps_norm = select_unpredictable(mps_lt, r_mps << 1, r_mps);
        let mps_renorm = mps_lt as u32;

        let r_lps_norm = lps_word & 0x03ff;
        let lps_renorm = lps_word >> 10;

        self.range = select_unpredictable(is_lps, r_lps_norm, r_mps_norm);
        let renorm = select_unpredictable(is_lps, lps_renorm, mps_renorm);

        let offset_sub = offset.wrapping_sub((r_mps as u64) << CABAC_OFFSET_SHIFT);
        let new_offset = select_unpredictable(is_lps, offset_sub, offset).wrapping_shl(renorm);
        self.offset = new_offset;

        ctx.0 = select_unpredictable(is_lps, t_pair >> 8, t_pair) as u8;
        let bin = ((packed & 1) as u32) ^ (is_lps as u32);

        let bits_left = self.bits_left - renorm as i32;
        self.bits_left = bits_left;
        if bits_left <= 0 {
            let (refilled_off, refilled_bits) =
                refill_cabac_bin_state(win, pos, new_offset, bits_left)?;
            self.offset = refilled_off;
            self.bits_left = refilled_bits;
        }
        Ok(bin)
    }

    #[inline(always)]
    pub(crate) fn decode_bypass(&mut self, win: &[u8], pos: &mut usize) -> Result<u32, i32> {
        let mut bits_left = self.bits_left;
        let mut offset = self.offset;
        if bits_left <= 0 {
            // Match original `DecodeBypassCabac`: `iBitsLeft` is replaced by `n` (which equals
            // `bits_left + n` whenever `bits_left == 0`, the only reachable state here).
            let (new_off, new_bits) = refill_cabac_bypass_state(win, pos, offset, 0)?;
            offset = new_off;
            bits_left = new_bits;
        }

        self.bits_left = bits_left - 1;
        let shifted = offset.wrapping_shl(1);
        let range = self.range;
        let is_one = (shifted >> CABAC_OFFSET_SHIFT) as u32 >= range;
        let sub = shifted.wrapping_sub((range as u64) << CABAC_OFFSET_SHIFT);
        self.offset = std::hint::select_unpredictable(is_one, sub, shifted);
        Ok(is_one as u32)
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
            self.offset = self.offset.wrapping_shl(renorm);
            let bits_left = self.bits_left - renorm as i32;
            self.bits_left = bits_left;
            if bits_left < 0 {
                let (new_off, new_bits) =
                    refill_cabac_bin_state(win, pos, self.offset, bits_left)?;
                self.offset = new_off;
                self.bits_left = new_bits;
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
        let first = match self.decode_bin(win, pos, &mut c) {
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
            let b = match self.decode_bin(win, pos, &mut c) {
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
    fn decode_ueg_mv_outline(
        win: &[u8],
        pos: &mut usize,
        state: &mut Self,
        ctxs: &mut [SWelsCabacCtx; 4],
    ) -> Result<u32, i32> {
        let mut st = *state;
        let first = match st.decode_bin(win, pos, &mut ctxs[0]) {
            Ok(b) => b,
            Err(err) => {
                *state = st;
                return Err(err);
            }
        };
        if first == 0 {
            *state = st;
            return Ok(0);
        }
        let mut uiCount: usize = 1;
        let mut code: u32 = 0;
        let uiTmp = loop {
            let ctx_offset = uiCount.min(3);
            uiCount += 1;
            let b = match st.decode_bin(win, pos, &mut ctxs[ctx_offset]) {
                Ok(b) => b,
                Err(err) => {
                    *state = st;
                    return Err(err);
                }
            };
            code += 1;
            if b == 0 || uiCount == 8 {
                break b;
            }
        };
        if uiTmp != 0 {
            let mut tmp = st;
            let suffix = Self::decode_exp_bypass_cold(win, pos, &mut tmp, 3);
            st = tmp;
            match suffix {
                Ok(v) => code += v + 1,
                Err(err) => {
                    *state = st;
                    return Err(err);
                }
            }
        }
        *state = st;
        Ok(code)
    }

    #[inline(always)]
    pub(crate) fn decode_ueg_mv(
        &mut self,
        win: &[u8],
        pos: &mut usize,
        ctxs: &mut [SWelsCabacCtx; 4],
    ) -> Result<u32, i32> {
        let mut tmp = *self;
        let res = Self::decode_ueg_mv_outline(win, pos, &mut tmp, ctxs);
        *self = tmp;
        res
    }
}

#[inline(always)]
pub fn DecodeBinCabac(
    win: &[u8],
    pDecEngine: &mut SWelsCabacDecEngine,
    pBinCtx: &mut SWelsCabacCtx,
    uiBit: &mut u32,
) -> i32 {
    let mut st = CabacState::load(pDecEngine);
    let res = st.decode_bin(win, &mut pDecEngine.pos, pBinCtx);
    st.store(pDecEngine);
    match res {
        Ok(b) => {
            *uiBit = b;
            ERR_NONE
        }
        Err(err) => err,
    }
}

#[inline(always)]
pub fn DecodeTerminateCabac(
    win: &[u8],
    pDecEngine: &mut SWelsCabacDecEngine,
    uiBinVal: &mut u32,
) -> i32 {
    let mut st = CabacState::load(pDecEngine);
    let res = st.decode_terminate(win, &mut pDecEngine.pos);
    st.store(pDecEngine);
    match res {
        Ok(b) => {
            *uiBinVal = b;
            ERR_NONE
        }
        Err(err) => err,
    }
}

// 4. Unary parsing
/// `pBinCtx` is indexed: `pBinCtx[0]` for the first bin and `pBinCtx[iCtxOffset]` for
/// every bin after it, so the caller hands over exactly `iCtxOffset + 1` contexts.
#[inline]
pub fn DecodeUnaryBinCabac(
    win: &[u8],
    pDecEngine: &mut SWelsCabacDecEngine,
    pBinCtx: &mut [SWelsCabacCtx],
    iCtxOffset: i32,
    uiSymVal: &mut u32,
) -> i32 {
    *uiSymVal = 0;
    let mut st = CabacState::load(pDecEngine);
    let pos = &mut pDecEngine.pos;
    match st.decode_bin(win, pos, &mut pBinCtx[0]) {
        Ok(0) => {
            st.store(pDecEngine);
            return ERR_NONE;
        }
        Ok(_) => {}
        Err(err) => {
            st.store(pDecEngine);
            return err;
        }
    }
    let ctx_tail_ref = &mut pBinCtx[iCtxOffset as usize];
    let mut ctx_tail = *ctx_tail_ref;
    let mut sym_val: u32 = 0;
    let err = loop {
        match st.decode_bin(win, pos, &mut ctx_tail) {
            Ok(b) => {
                sym_val += 1;
                if b == 0 {
                    break ERR_NONE;
                }
            }
            Err(err) => break err,
        }
    };
    *ctx_tail_ref = ctx_tail;
    st.store(pDecEngine);
    if err != ERR_NONE {
        return err;
    }
    *uiSymVal = sym_val;
    ERR_NONE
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
}
