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

//! Inverse Discrete Cosine Transform (IDCT) and Macroblock Reconstruction Auxiliary Functions.
//!
//! C++: `codec/decoder/core/src/decode_mb_aux.cpp`,
//! `codec/decoder/core/inc/decode_mb_aux.h`.
#![deny(unsafe_code)]
#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![forbid(unsafe_code)]

pub use crate::common::macros::WelsClip1;

// Every kernel here writes a fixed-size block and reaches forward only from the
// block's own (0, 0) — no `-1` column, no `-stride` row — so the reachable span
// follows from the stride and the block size alone.

use crate::safe::plane::PlaneCursorMut;

/// The kernel set the dispatch sites below call: `simd::x86_64` or `simd::aarch64` by
/// default, `simd::scalar` under `--features scalar` or on a target with neither.
use crate::simd::kernels;

/// 4x4 inverse integer DCT of `rs`, added to the prediction block at `pred` and
/// saturated to `[0, 255]` in place, dispatched via [`kernels::dct::idct_res_add_pred`].
///
/// `rs` is read, never written. The horizontal pass truncates its output to `i16`;
/// sums can exceed that range, so the truncation is observable.
pub fn idct_res_add_pred(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 16]) {
    kernels::dct::idct_res_add_pred(pred, rs)
}

/// Scalar reference body of 4x4 inverse integer DCT (`IdctResAddPred_c`,
/// `codec/decoder/core/src/decode_mb_aux.cpp`). Installed as the `cpu_flag == 0`
/// fallback and used under `--features scalar`, portable targets, SIMD parity tests,
/// and `kernel_bench`.
pub fn idct_res_add_pred_c(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 16]) {
    let mut src = [0i16; 16];

    for i in 0..4 {
        let y = i << 2;
        let r0 = rs[y] as i32;
        let r1 = rs[y + 1] as i32;
        let r2 = rs[y + 2] as i32;
        let r3 = rs[y + 3] as i32;

        let t0 = r0 + r2;
        let t1 = r0 - r2;
        let t2 = (r1 >> 1) - r3;
        let t3 = r1 + (r3 >> 1);

        src[y] = (t0 + t3) as i16;
        src[y + 1] = (t1 + t2) as i16;
        src[y + 2] = (t1 - t2) as i16;
        src[y + 3] = (t0 - t3) as i16;
    }

    let mut res = [[0i32; 4]; 4];
    for i in 0..4 {
        let s0 = src[i] as i32;
        let s4 = src[i + 4] as i32;
        let s8 = src[i + 8] as i32;
        let s12 = src[i + 12] as i32;

        let t1 = s0 + s8;
        let t2 = s4 + (s12 >> 1);
        res[0][i] = (32 + t1 + t2) >> 6;
        res[3][i] = (32 + t1 - t2) >> 6;

        let t1 = s0 - s8;
        let t2 = (s4 >> 1) - s12;
        res[1][i] = (32 + t1 + t2) >> 6;
        res[2][i] = (32 + t1 - t2) >> 6;
    }

    for (dy, r) in res.iter().enumerate() {
        let row = pred.row_mut(dy as isize, 0, 4);
        for (p, &v) in row.iter_mut().zip(r.iter()) {
            *p = WelsClip1(v + *p as i32);
        }
    }
}

/// 8x8 inverse integer DCT (High Profile / FRExt) of `rs`, added to the prediction
/// block at `pred` and saturated to `[0, 255]` in place, dispatched via
/// [`kernels::dct::idct_res_add_pred8x8`].
pub fn idct_res_add_pred8x8(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 64]) {
    kernels::dct::idct_res_add_pred8x8(pred, rs)
}

/// Two horizontally adjacent 8x8 inverse integer DCTs (`rs[..64]` at `pred`, `rs[64..]` at
/// `pred + 8`), dispatched via [`kernels::dct::idct_two_res_add_pred8x8`].
pub(crate) fn idct_two_res_add_pred8x8(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 128]) {
    kernels::dct::idct_two_res_add_pred8x8(pred, rs)
}

/// Scalar 8x8 inverse integer DCT (High Profile / FRExt) of `rs`, added to `pred`
/// and saturated to `[0, 255]` in place.
///
/// C++: `IdctResAddPred8x8_c`, `codec/decoder/core/src/decode_mb_aux.cpp`.
#[allow(dead_code)]
pub fn idct_res_add_pred8x8_c(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 64]) {
    let mut p = [0i32; 8];
    let mut b = [0i32; 8];
    let mut a = [0i32; 4];

    let mut tmp = [0i16; 64];
    let mut res = [0i16; 64];

    // Horizontal 1D IDCT pass.
    for i in 0..8 {
        for j in 0..8 {
            p[j] = rs[j + (i << 3)] as i32;
        }

        a[0] = (p[0] + p[4]) as i16 as i32;
        a[1] = (p[0] - p[4]) as i16 as i32;
        a[2] = (p[6] - (p[2] >> 1)) as i16 as i32;
        a[3] = (p[2] + (p[6] >> 1)) as i16 as i32;

        b[0] = (a[0] + a[3]) as i16 as i32;
        b[2] = (a[1] - a[2]) as i16 as i32;
        b[4] = (a[1] + a[2]) as i16 as i32;
        b[6] = (a[0] - a[3]) as i16 as i32;

        a[0] = (-p[3] + p[5] - p[7] - (p[7] >> 1)) as i16 as i32;
        a[1] = (p[1] + p[7] - p[3] - (p[3] >> 1)) as i16 as i32;
        a[2] = (-p[1] + p[7] + p[5] + (p[5] >> 1)) as i16 as i32;
        a[3] = (p[3] + p[5] + p[1] + (p[1] >> 1)) as i16 as i32;

        b[1] = (a[0] + (a[3] >> 2)) as i16 as i32;
        b[3] = (a[1] + (a[2] >> 2)) as i16 as i32;
        b[5] = (a[2] - (a[1] >> 2)) as i16 as i32;
        b[7] = (a[3] - (a[0] >> 2)) as i16 as i32;

        tmp[i << 3] = (b[0] + b[7]) as i16;
        tmp[1 + (i << 3)] = (b[2] - b[5]) as i16;
        tmp[2 + (i << 3)] = (b[4] + b[3]) as i16;
        tmp[3 + (i << 3)] = (b[6] + b[1]) as i16;
        tmp[4 + (i << 3)] = (b[6] - b[1]) as i16;
        tmp[5 + (i << 3)] = (b[4] - b[3]) as i16;
        tmp[6 + (i << 3)] = (b[2] + b[5]) as i16;
        tmp[7 + (i << 3)] = (b[0] - b[7]) as i16;
    }

    // Vertical 1D IDCT pass.
    for i in 0..8 {
        for j in 0..8 {
            p[j] = tmp[i + (j << 3)] as i32;
        }

        a[0] = (p[0] + p[4]) as i16 as i32;
        a[1] = (p[0] - p[4]) as i16 as i32;
        a[2] = (p[6] - (p[2] >> 1)) as i16 as i32;
        a[3] = (p[2] + (p[6] >> 1)) as i16 as i32;

        b[0] = (a[0] + a[3]) as i16 as i32;
        b[2] = (a[1] - a[2]) as i16 as i32;
        b[4] = (a[1] + a[2]) as i16 as i32;
        b[6] = (a[0] - a[3]) as i16 as i32;

        a[0] = (-p[3] + p[5] - p[7] - (p[7] >> 1)) as i16 as i32;
        a[1] = (p[1] + p[7] - p[3] - (p[3] >> 1)) as i16 as i32;
        a[2] = (-p[1] + p[7] + p[5] + (p[5] >> 1)) as i16 as i32;
        a[3] = (p[3] + p[5] + p[1] + (p[1] >> 1)) as i16 as i32;

        b[1] = (a[0] + (a[3] >> 2)) as i16 as i32;
        b[7] = (a[3] - (a[0] >> 2)) as i16 as i32;
        b[3] = (a[1] + (a[2] >> 2)) as i16 as i32;
        b[5] = (a[2] - (a[1] >> 2)) as i16 as i32;

        res[i] = (b[0] + b[7]) as i16;
        res[(1 << 3) + i] = (b[2] - b[5]) as i16;
        res[(2 << 3) + i] = (b[4] + b[3]) as i16;
        res[(3 << 3) + i] = (b[6] + b[1]) as i16;
        res[(4 << 3) + i] = (b[6] - b[1]) as i16;
        res[(5 << 3) + i] = (b[4] - b[3]) as i16;
        res[(6 << 3) + i] = (b[2] + b[5]) as i16;
        res[(7 << 3) + i] = (b[0] - b[7]) as i16;
    }

    for i in 0..8 {
        let row = pred.row_mut(i as isize, 0, 8);
        for (j, dst) in row.iter_mut().enumerate() {
            *dst = WelsClip1(((32 + res[(i << 3) + j] as i32) >> 6) + *dst as i32);
        }
    }
}

/// The four 4x4 sub-blocks of one 8x8 quadrant, each IDCT-added if it has any
/// coefficient worth transforming.
///
/// C++: `IdctFourResAddPred_c`, `codec/decoder/core/src/decode_mb_aux.cpp`.
///
/// `nzc` is a window onto the macroblock's 8-wide non-zero-count raster, anchored at
/// this quadrant's top-left 4x4 block: the four sub-blocks sit at `nzc[0]`, `nzc[1]`,
/// `nzc[4]` and `nzc[5]`. A block also needs the transform when only its DC
/// coefficient is non-zero (the I16x16 luma DC case).
#[inline]
pub fn idct_four_res_add_pred(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 64], nzc: &[i8; 6]) {
    kernels::dct::idct_four_res_add_pred(pred, rs, nzc)
}

/// Scalar/fallback body of [`idct_four_res_add_pred`] (`IdctFourResAddPred_c`).
pub fn idct_four_res_add_pred_c(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 64], nzc: &[i8; 6]) {
    const SUBS: [(isize, isize, usize); 4] = [(0, 0, 0), (4, 0, 1), (0, 4, 4), (4, 4, 5)];

    for (k, &(dx, dy, n)) in SUBS.iter().enumerate() {
        if nzc[n] != 0 || rs[k << 4] != 0 {
            let start = k << 4;
            if let Some(block) = rs.get(start..start + 16).and_then(|s| s.try_into().ok()) {
                idct_res_add_pred(&mut pred.reborrow(dx, dy), block);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wels_clip1() {
        assert_eq!(WelsClip1(-10), 0);
        assert_eq!(WelsClip1(0), 0);
        assert_eq!(WelsClip1(128), 128);
        assert_eq!(WelsClip1(255), 255);
        assert_eq!(WelsClip1(300), 255);
    }

    #[test]
    fn test_idct_res_add_pred_c_zero_residual() {
        let mut pred = [128u8; 64];
        let rs = [0i16; 16];
        idct_res_add_pred(&mut PlaneCursorMut::new(&mut pred, 0, 8), &rs);
        for row in 0..4 {
            for col in 0..4 {
                assert_eq!(pred[row * 8 + col], 128);
            }
        }
    }

    #[test]
    fn test_idct_res_add_pred_c_dc_residual() {
        let mut pred = [128u8; 64];
        let mut rs = [0i16; 16];
        rs[0] = 64; // DC coeff = 64 -> (32 + 64) >> 6 = 1
        idct_res_add_pred(&mut PlaneCursorMut::new(&mut pred, 0, 8), &rs);
        for row in 0..4 {
            for col in 0..4 {
                assert_eq!(pred[row * 8 + col], 129);
            }
        }
    }

    #[test]
    fn blk4_xy_is_the_deleted_offset_table_with_the_stride_factored_out() {
        use crate::decoder::decode_slice::blk4_xy;
        assert_eq!(blk4_xy(0), (0, 0));
        assert_eq!(blk4_xy(1), (4, 0));
        assert_eq!(blk4_xy(2), (0, 4));
        assert_eq!(blk4_xy(3), (4, 4));
        // The whole 4x4 grid of 4x4 blocks is covered exactly once.
        let mut seen: Vec<(isize, isize)> = (0..16).map(blk4_xy).collect();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), 16);
        assert!(
            seen.iter()
                .all(|&(x, y)| (0..16).contains(&x) && (0..16).contains(&y))
        );
    }

    #[test]
    fn test_idct_res_add_pred8x8_does_not_overflow_on_large_or_min_coefficients() {
        // Spec-valid intermediate sum where p[1] + p[7] > 32767 before subtracting p[3]:
        // e_{03} = 20000 + 20000 - 20000 - 10000 = 10000 (within [-32768, 32767]).
        let mut pred = [128u8; 64];
        let mut rs = [0i16; 64];
        rs[1] = 20000;
        rs[3] = 20000;
        rs[7] = 20000;
        idct_res_add_pred8x8(&mut PlaneCursorMut::new(&mut pred, 0, 8), &rs);

        // Extreme malformed input with i16::MIN (-32768) and i16::MAX (32767).
        let mut pred_min = [128u8; 64];
        let rs_min = [i16::MIN; 64];
        idct_res_add_pred8x8(&mut PlaneCursorMut::new(&mut pred_min, 0, 8), &rs_min);

        let mut pred_max = [128u8; 64];
        let rs_max = [i16::MAX; 64];
        idct_res_add_pred8x8(&mut PlaneCursorMut::new(&mut pred_max, 0, 8), &rs_max);
    }

    #[test]
    fn test_idct_res_add_pred8x8_parity_full_range() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        for v in i16::MIN..=i16::MAX {
            let sat_r = (v.saturating_add(32) >> 6) as i32;
            let exact_r = (32 + v as i32) >> 6;
            for p in [0u8, 1, 128, 254, 255] {
                assert_eq!(WelsClip1(sat_r + p as i32), WelsClip1(exact_r + p as i32));
            }
        }

        let mut cases: Vec<([i16; 64], usize)> = vec![
            ([0; 64], 8),
            ([i16::MIN; 64], 8),
            ([i16::MAX; 64], 8),
            ([32736; 64], 16),
            ([-1; 64], 1),
            ([1; 64], 4),
            ([20000; 64], 7),
        ];
        for i in 0..2000 {
            let mut rs = [0i16; 64];
            for c in &mut rs {
                *c = (next() >> 32) as u16 as i16;
            }
            let stride = match i % 5 {
                0 => 8,
                1 => 16,
                2 => 1,
                3 => 7,
                _ => 64,
            };
            cases.push((rs, stride));
        }

        for (rs, stride) in cases {
            let mut want = vec![0u8; 64 * 16];
            for b in &mut want {
                *b = (next() >> 40) as u8;
            }
            let mut got = want.clone();
            let center = 3 * stride + 5;
            idct_res_add_pred8x8_c(&mut PlaneCursorMut::new(&mut want, center, stride), &rs);
            idct_res_add_pred8x8(&mut PlaneCursorMut::new(&mut got, center, stride), &rs);
            assert_eq!(want, got, "idct8x8 mismatch at stride={stride}");
        }
    }

    #[test]
    fn test_idct_four_res_add_pred_parity() {
        let mut seed = 0xfeed_face_cafe_babeu64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        let ref_scalar = |pred: &mut PlaneCursorMut<'_>, rs: &[i16; 64], nzc: &[i8; 6]| {
            const SUBS: [(isize, isize, usize); 4] = [(0, 0, 0), (4, 0, 1), (0, 4, 4), (4, 4, 5)];
            for (k, &(dx, dy, n)) in SUBS.iter().enumerate() {
                if nzc[n] != 0 || rs[k << 4] != 0 {
                    let blk: &[i16; 16] = rs[k << 4..(k + 1) << 4].try_into().unwrap();
                    idct_res_add_pred_c(&mut pred.reborrow(dx, dy), blk);
                }
            }
        };

        for stride in [1usize, 4, 7, 8, 9, 16, 64] {
            for mask in 0u8..16 {
                for mode in 0u8..6 {
                    let mut nzc = [127i8; 6];
                    nzc[0] = if (mask & 1) != 0 { 1 } else { 0 };
                    nzc[1] = if (mask & 2) != 0 { -1 } else { 0 };
                    nzc[4] = if (mask & 4) != 0 { 16 } else { 0 };
                    nzc[5] = if (mask & 8) != 0 { 2 } else { 0 };
                    let mut rs = [0i16; 64];
                    match mode {
                        0 => {
                            // Full-range random (including stale AC when nzc == 0).
                            for c in &mut rs {
                                *c = (next() >> 32) as u16 as i16;
                            }
                        }
                        1 => {
                            // DC-only with random extreme/small DC values.
                            for k in 0..4 {
                                rs[k << 4] = match (next() >> 60) % 6 {
                                    0 => 0,
                                    1 => i16::MIN,
                                    2 => i16::MAX,
                                    3 => -33,
                                    4 => 31,
                                    _ => (next() >> 48) as u16 as i16,
                                };
                            }
                        }
                        2 => {
                            // Mixed DC-only and full-range AC across sub-blocks.
                            for k in 0..4 {
                                if (next() >> 63) == 0 {
                                    rs[k << 4] = (next() >> 48) as u16 as i16;
                                } else {
                                    for c in &mut rs[k << 4..(k + 1) << 4] {
                                        *c = (next() >> 32) as u16 as i16;
                                    }
                                }
                            }
                        }
                        3 => {
                            // Extreme saturation inputs.
                            let v = if (mask & 1) == 0 { i16::MIN } else { i16::MAX };
                            rs.fill(v);
                        }
                        4 => {
                            // Inactive blocks carry stale AC with DC == 0; active blocks carry single AC.
                            for k in 0..4 {
                                rs[(k << 4) + ((next() as usize) % 15) + 1] =
                                    (next() >> 48) as u16 as i16;
                            }
                        }
                        _ => {
                            // DC-only with nzc forced to 0 (exercises DC-only fast path & stale AC fallback).
                            nzc = [0; 6];
                            for k in 0..4 {
                                if (mask & (1 << k)) != 0 {
                                    rs[k << 4] = (next() >> 48) as u16 as i16;
                                } else {
                                    // Stale AC in inactive block must not leak or force mismatch.
                                    rs[(k << 4) + 7] = 12345;
                                }
                            }
                            if stride == 9 {
                                // Also exercise stale AC inside an active nzc==0 block.
                                rs[3] = 20000;
                                rs[0] = 64;
                            }
                        }
                    }

                    let mut want = vec![0u8; 64 * 16];
                    for b in &mut want {
                        *b = (next() >> 40) as u8;
                    }
                    let mut got = want.clone();
                    let center = 2 * stride + 3;
                    ref_scalar(&mut PlaneCursorMut::new(&mut want, center, stride), &rs, &nzc);
                    idct_four_res_add_pred(
                        &mut PlaneCursorMut::new(&mut got, center, stride),
                        &rs,
                        &nzc,
                    );
                    assert_eq!(
                        want, got,
                        "idct_four mismatch stride={stride} mask={mask:#x} mode={mode}"
                    );
                }
            }
        }
    }
}
