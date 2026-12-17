// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

//! Pure Rust port of Cisco's OpenH264 video codec library.
#![deny(unsafe_code)]
// Identifiers keep the C++ names.
#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![deny(
    dead_code,
    unused_variables,
    unused_imports,
    unused_qualifications,
    unused_assignments,
    unused_mut,
    unreachable_patterns,
    unused_parens,
    unsafe_op_in_unsafe_fn,
    unused_unsafe
)]

pub mod api;
#[cfg(not(feature = "bench-internals"))]
pub(crate) mod common;
#[cfg(not(feature = "bench-internals"))]
pub(crate) mod decoder;
#[cfg(not(feature = "bench-internals"))]
pub(crate) mod encoder;
#[cfg(not(feature = "bench-internals"))]
pub(crate) mod processing;
#[cfg(not(feature = "bench-internals"))]
pub(crate) mod safe;
#[cfg(not(feature = "bench-internals"))]
pub(crate) mod simd;

#[cfg(feature = "bench-internals")]
#[doc(hidden)]
pub mod common;
#[cfg(feature = "bench-internals")]
#[doc(hidden)]
pub mod decoder;
#[cfg(feature = "bench-internals")]
#[doc(hidden)]
pub mod encoder;
#[cfg(feature = "bench-internals")]
#[doc(hidden)]
pub mod processing;
#[cfg(feature = "bench-internals")]
#[doc(hidden)]
pub mod safe;
#[cfg(feature = "bench-internals")]
#[doc(hidden)]
pub mod simd;

pub use crate::api::codec_api::*;

#[derive(Clone, Debug)]
pub struct AnnexBUnits<'a> {
    bitstream: &'a [u8],
    curr: Option<(usize, usize)>,
}

impl<'a> AnnexBUnits<'a> {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.curr.is_none()
    }
}

#[inline(always)]
pub(crate) fn match_start_code_at(
    bitstream: &[u8],
    i: usize,
    hit: usize,
) -> Option<(usize, usize)> {
    if bitstream[hit - 1] == 0 && bitstream[hit - 2] == 0 {
        let start = if hit >= i + 3 && bitstream[hit - 3] == 0 {
            hit - 3
        } else {
            hit - 2
        };
        return Some((start, hit + 1));
    }
    None
}

#[inline(never)]
pub(crate) fn find_start_code_swar(
    bitstream: &[u8],
    i: usize,
    start_p: usize,
) -> Option<(usize, usize)> {
    const ONES: u64 = 0x0101_0101_0101_0101;
    const LOWS: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    let tail = bitstream.get(start_p..)?;
    let (chunks, rem) = tail.as_chunks::<8>();
    for (idx, chunk) in chunks.iter().enumerate() {
        let x = u64::from_le_bytes(*chunk) ^ ONES;
        // Carry-free zero-byte detection: `(b & 0x7f) + 0x7f <= 0xfe`, so no byte
        // ever propagates a carry/borrow into its neighbor (even when `0x01` is
        // immediately followed by `0x00`, unlike Mycroft's `(x - ONES) & !x & HIGHS`).
        let mut m = !(((x & LOWS) + LOWS) | x | LOWS);
        while m != 0 {
            let hit = start_p + (idx << 3) + (m.trailing_zeros() >> 3) as usize;
            if let Some(found) = match_start_code_at(bitstream, i, hit) {
                return Some(found);
            }
            m &= m - 1;
        }
    }
    let base = bitstream.len() - rem.len();
    for (off, &b) in rem.iter().enumerate() {
        if b == 1 {
            if let Some(found) = match_start_code_at(bitstream, i, base + off) {
                return Some(found);
            }
        }
    }
    None
}

#[inline(never)]
fn find_start_code(bitstream: &[u8], i: usize) -> Option<(usize, usize)> {
    let p0 = i.checked_add(2)?;
    if p0 >= bitstream.len() {
        return None;
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "scalar")))]
    if bitstream.len() - p0 >= 32 {
        if let Some(tok) = simd::tokens::Avx2Token::try_fast_enabled() {
            return simd::find_start_code_avx2(bitstream, i, tok);
        }
    }
    find_start_code_swar(bitstream, i, p0)
}

impl<'a> Iterator for AnnexBUnits<'a> {
    type Item = &'a [u8];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let (start, scan_from) = self.curr?;
        let next = find_start_code(self.bitstream, scan_from);
        self.curr = next;
        let end = match next {
            Some((next_start, _)) => next_start,
            None => self.bitstream.len(),
        };
        Some(&self.bitstream[start..end])
    }
}

pub fn split_annexb_units(bitstream: &[u8]) -> AnnexBUnits<'_> {
    AnnexBUnits {
        bitstream,
        curr: find_start_code(bitstream, 0),
    }
}

#[cfg(test)]
mod start_code_tests {
    use super::{find_start_code, find_start_code_swar};

    fn naive(bs: &[u8], mut i: usize) -> Option<(usize, usize)> {
        while i + 2 < bs.len() {
            if bs[i] == 0 && bs[i + 1] == 0 {
                if bs[i + 2] == 1 {
                    return Some((i, i + 3));
                } else if i + 3 < bs.len() && bs[i + 2] == 0 && bs[i + 3] == 1 {
                    return Some((i, i + 4));
                }
            }
            i += 1;
        }
        None
    }

    #[test]
    fn find_start_code_matches_naive() {
        let fixed: &[&[u8]] = &[
            &[],
            &[0],
            &[0, 0],
            &[0, 0, 0],
            &[0, 0, 1],
            &[0, 0, 0, 1],
            &[0, 0, 0, 0, 1],
            &[9, 0, 0, 1],
            &[0, 1, 0, 0, 1],
            &[1, 1, 1, 0, 0, 1],
        ];
        for &bs in fixed {
            for i in 0..=bs.len() + 1 {
                let want = naive(bs, i);
                assert_eq!(find_start_code(bs, i), want, "bs={bs:?} i={i}");
                if i + 2 < bs.len() {
                    assert_eq!(find_start_code_swar(bs, i, i + 2), want, "swar bs={bs:?} i={i}");
                }
            }
        }
        // Exhaustively sweep 3-byte, 4-byte, and 5-byte (extra leading 0) start codes across
        // 8-byte SWAR and 32-byte AVX2 chunk boundaries with false-positive 0x01 / 0x00 bytes.
        for pat in [&[0u8, 0, 1][..], &[0, 0, 0, 1], &[0, 0, 0, 0, 1]] {
            for pos in 0..=72 {
                for fill in [0x55u8, 0x01, 0x00] {
                    let mut buf = vec![fill; pos + pat.len() + 35];
                    if pos > 0 && fill == 0x00 {
                        buf[..pos].fill(0x02);
                    }
                    buf[pos..pos + pat.len()].copy_from_slice(pat);
                    if pos > 4 {
                        buf[pos - 3] = 1;
                        buf[pos - 1] = 1;
                    }
                    for i in [0usize, 1, 2, 7, 8, 31, 32, pos.saturating_sub(1), pos] {
                        let want = naive(&buf, i);
                        assert_eq!(find_start_code(&buf, i), want, "pat={pat:?} pos={pos} fill={fill} i={i}");
                        if i + 2 < buf.len() {
                            assert_eq!(
                                find_start_code_swar(&buf, i, i + 2),
                                want,
                                "swar pat={pat:?} pos={pos} fill={fill} i={i}"
                            );
                        }
                    }
                }
            }
        }
    }
}
