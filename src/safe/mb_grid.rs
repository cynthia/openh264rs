// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

#![forbid(unsafe_code)]

//! Macroblock addressing.
//!
//! Neighbour availability is not here: `left()` answers only "is there a macroblock to
//! the left of this one in the grid". The decoder's real predicate also compares
//! `pSliceIdc` values — slice logic layered on top of geometry.
//!
//! The grid carries the allocation's dimensions, not the current slice's: it is sized
//! once, at `InitialDqLayersContext`, from the negotiated maximum, so a stream decoding
//! below that maximum leaves `iMbWidth`/`iMbHeight` smaller than [`MbGrid::dims`].

/// The macroblock grid's dimensions, and all index arithmetic over it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MbDims {
    mb_width: usize,
    mb_height: usize,
}

impl MbDims {
    /// # Panics
    /// If either dimension is zero: there is no such picture.
    pub fn new(mb_width: usize, mb_height: usize) -> Self {
        assert!(mb_width > 0 && mb_height > 0, "empty macroblock grid");
        Self {
            mb_width,
            mb_height,
        }
    }

    /// The dimensions of a grid covering no macroblocks. Not reachable through
    /// [`new`](Self::new), which panics on a zero dimension.
    pub const fn none() -> Self {
        Self {
            mb_width: 0,
            mb_height: 0,
        }
    }

    /// The grid covering a picture of `width` × `height` pixels, rounding partial
    /// macroblocks up — `(kiPicWidth + 15) >> 4`, as `alloc_picture` does.
    #[cfg(test)]
    pub fn from_pixels(width: usize, height: usize) -> Self {
        Self::new((width + 15) >> 4, (height + 15) >> 4)
    }

    /// Macroblocks per row.
    #[inline]
    pub fn mb_width(&self) -> usize {
        self.mb_width
    }

    /// Macroblock rows.
    #[inline]
    pub fn mb_height(&self) -> usize {
        self.mb_height
    }

    /// Macroblocks in the picture — the C++ `uiMbCount`.
    #[inline]
    pub fn count(&self) -> usize {
        self.mb_width * self.mb_height
    }
}

/// One per-macroblock array, owned by the grid it belongs to.
///
/// `MbArray` has exactly one owner, so reading `[xy - 1]` while writing `[xy]`
/// is an ordinary borrow of one value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MbArray<T> {
    data: Vec<T>,
    dims: MbDims,
}

impl<T: Clone> MbArray<T> {
    /// An array of `dims.count()` copies of `value`.
    pub fn new(dims: MbDims, value: T) -> Self {
        Self {
            data: vec![value; dims.count()],
            dims,
        }
    }

    /// Grows the backing buffer to cover `dims` if currently shorter, leaving existing
    /// entries untouched.
    pub(crate) fn ensure_len(&mut self, dims: MbDims, value: T) {
        let want = dims.count();
        if self.data.len() < want {
            self.data.resize(want, value);
            self.dims = dims;
        }
    }
}

#[cold]
#[inline(never)]
#[track_caller]
fn check_failed(mb_xy: usize, len: usize, dims: MbDims) -> ! {
    panic!(
        "mb_xy {} >= {} (grid {}x{})",
        mb_xy,
        len,
        dims.mb_width(),
        dims.mb_height()
    );
}

impl<T> MbArray<T> {
    /// The array of a picture that covers no macroblocks — see [`MbDims::none`].
    pub const fn empty() -> Self {
        Self {
            data: Vec::new(),
            dims: MbDims::none(),
        }
    }

    /// The grid this array is addressed by.
    #[inline]
    pub fn dims(&self) -> MbDims {
        self.dims
    }

    /// The whole array in raster order.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Mutable form of [`as_slice`](Self::as_slice).
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// The entry at raster address `mb_xy`.
    #[inline(always)]
    #[track_caller]
    pub fn get(&self, mb_xy: usize) -> &T {
        match self.data.get(mb_xy) {
            Some(v) => v,
            None => check_failed(mb_xy, self.data.len(), self.dims),
        }
    }

    /// Mutable form of [`get`](Self::get).
    #[inline(always)]
    #[track_caller]
    pub fn get_mut(&mut self, mb_xy: usize) -> &mut T {
        let len = self.data.len();
        let dims = self.dims;
        match self.data.get_mut(mb_xy) {
            Some(v) => v,
            None => check_failed(mb_xy, len, dims),
        }
    }
}

/// A borrowed window of per-macroblock records — sibling to [`MbArray`] the way
/// a slice is sibling to a `Vec`.
///
/// It is generic so this module keeps depending on nothing; the encoder
/// instantiates it at its `SMB`.
///
/// Under the multi-threaded fork a window is minted over exactly the records one worker
/// owns — its slice's range under fixed slicing, its partition's under dynamic slicing —
/// so disjointness is enforced mechanically: an access that would leave the window, a
/// cross-slice record read, panics with coordinates instead of racing. Single-threaded
/// callers mint the whole grid, and the same accessors then cross slice boundaries freely
/// (the frame deblocking walk under filter idc 0).
///
/// Every accessor is `#[track_caller]` and its message names the question, the current
/// index, the window and the stride, so a wrong availability flag or window range says
/// which neighbour question failed and where.
pub struct MbWindow<'a, T> {
    /// Records `[base .. base + mbs.len())` of one grid, in raster order.
    mbs: &'a mut [T],
    /// Raster address of `mbs[0]`.
    base: usize,
    /// Macroblocks per row — the grid's `iMbWidth`, shared by every window of it.
    stride: usize,
    /// Raster address of the current macroblock.
    cur: usize,
}

impl<'a, T> MbWindow<'a, T> {
    /// A window over `mbs`, which are records `base..` of a grid `stride` wide,
    /// with the current macroblock at raster address `cur`.
    ///
    /// # Panics
    /// If `stride` is zero, or `cur` is outside the window.
    #[track_caller]
    pub fn new(mbs: &'a mut [T], base: usize, stride: usize, cur: usize) -> Self {
        assert!(stride > 0, "macroblock window over a zero-width grid");
        assert!(
            cur >= base && cur - base < mbs.len(),
            "current mb {cur} outside window [{base}..{}) (stride {stride})",
            base + mbs.len()
        );
        Self {
            mbs,
            base,
            stride,
            cur,
        }
    }

    /// The whole of `arr` as one window, current macroblock at `cur` — the
    /// single-threaded mint, where one owner holds the grid and every neighbour
    /// on it is legal.
    #[track_caller]
    pub fn whole(arr: &'a mut MbArray<T>, cur: usize) -> Self {
        let stride = arr.dims().mb_width();
        Self::new(arr.as_mut_slice(), 0, stride, cur)
    }

    /// Macroblocks per row.
    #[inline(always)]
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Move the current macroblock to raster address `cur`.
    ///
    /// # Panics
    /// If `cur` is outside the window.
    #[inline(always)]
    #[track_caller]
    pub fn set_cur(&mut self, cur: usize) {
        assert!(
            cur >= self.base && cur - self.base < self.mbs.len(),
            "current mb {cur} outside window [{}..{}) (stride {})",
            self.base,
            self.base + self.mbs.len(),
            self.stride
        );
        self.cur = cur;
    }

    /// `xy` relative to the window.
    #[inline(always)]
    #[track_caller]
    fn rel(&self, xy: usize, what: &'static str) -> usize {
        assert!(
            xy >= self.base && xy - self.base < self.mbs.len(),
            "{what} of mb {} is mb {xy}, outside window [{}..{}) (stride {})",
            self.cur,
            self.base,
            self.base + self.mbs.len(),
            self.stride
        );
        xy - self.base
    }

    /// The current macroblock's record.
    #[inline(always)]
    pub fn cur(&self) -> &T {
        &self.mbs[self.cur - self.base]
    }

    /// Mutable form of [`cur`](Self::cur).
    #[inline(always)]
    pub fn cur_mut(&mut self) -> &mut T {
        &mut self.mbs[self.cur - self.base]
    }

    /// The record at raster address `xy`, for the list walkers.
    #[inline(always)]
    #[track_caller]
    pub fn at(&self, xy: usize) -> &T {
        let i = self.rel(xy, "record");
        &self.mbs[i]
    }

    /// Mutable form of [`at`](Self::at).
    #[inline(always)]
    #[track_caller]
    pub fn at_mut(&mut self, xy: usize) -> &mut T {
        let i = self.rel(xy, "record");
        &mut self.mbs[i]
    }

    /// The left neighbour's record. The caller has already checked its availability
    /// flag, so a panic here means the flag and the geometry disagree.
    ///
    /// # Panics
    /// At the left grid edge, or if `cur - 1` is outside the window.
    #[inline(always)]
    #[track_caller]
    pub fn left(&self) -> &T {
        assert!(
            self.cur % self.stride != 0,
            "left of mb {} at the left grid edge (stride {})",
            self.cur,
            self.stride
        );
        let i = self.rel(self.cur - 1, "left");
        &self.mbs[i]
    }

    /// The record above. See [`left`](Self::left) for the contract.
    ///
    /// # Panics
    /// In the top grid row, or if `cur - stride` is outside the window.
    #[inline(always)]
    #[track_caller]
    pub fn top(&self) -> &T {
        assert!(
            self.cur >= self.stride,
            "top of mb {} in the top grid row (stride {})",
            self.cur,
            self.stride
        );
        let i = self.rel(self.cur - self.stride, "top");
        &self.mbs[i]
    }

    /// The record before the current one in coding order — the CABAC delta-QP question
    /// ("the previously coded macroblock"), which is raster order within a slice and not
    /// a geometric neighbour: at a row start it names the previous row's last record,
    /// where [`left`](Self::left) panics.
    ///
    /// # Panics
    /// If `cur - 1` is outside the window (the caller has already checked
    /// "not the first macroblock of the slice").
    #[inline(always)]
    #[track_caller]
    pub fn prev(&self) -> &T {
        let i = self.rel(self.cur.wrapping_sub(1), "prev-in-coding-order");
        &self.mbs[i]
    }

    /// The window split at its cursor: exclusive access to the current record,
    /// shared access to the four raster predecessors a per-macroblock body may
    /// read.
    ///
    /// All four lie strictly earlier in raster order (`cur - 1`, `cur - stride`,
    /// `cur - stride - 1`, `cur - stride + 1`), which is what lets one split hand
    /// out the current record mutably beside them.
    ///
    /// A neighbour is absent (`None` behind the accessor) at a grid edge or where its
    /// record lies outside this window; calling the accessor anyway panics.
    ///
    /// The column is taken once here: all four guards ask where the cursor sits in its
    /// row, and `cur % stride` divides by a value only known at run time.
    #[inline(always)]
    pub fn split_cur(&mut self) -> MbSplit<'_, T> {
        let local = self.cur - self.base;
        let (stride, cur) = (self.stride, self.cur);
        // Two questions per neighbour: whether the grid has that record at all (`cur`,
        // against the whole picture) and whether this window holds it (`local`, against
        // the split's `done` half).
        let col = cur % stride;
        let has_row_above = cur >= stride;
        let (done, rest) = self.mbs.split_at_mut(local);
        MbSplit {
            cur: &mut rest[0],
            left: (col != 0 && local >= 1).then(|| &done[local - 1]),
            top: (has_row_above && local >= stride).then(|| &done[local - stride]),
            top_left: (has_row_above && col != 0 && local >= stride + 1)
                .then(|| &done[local - stride - 1]),
            top_right: (has_row_above && col + 1 != stride && local + 1 >= stride)
                .then(|| &done[local + 1 - stride]),
            stride,
        }
    }
}

/// One record held exclusively beside shared references to its raster
/// predecessors — what [`MbWindow::split_cur`] answers.
///
/// The fields are private so the split can only be built by a window that contains the
/// records; the accessors mirror [`MbWindow`]'s.
pub struct MbSplit<'a, T> {
    cur: &'a mut T,
    left: Option<&'a T>,
    top: Option<&'a T>,
    top_left: Option<&'a T>,
    top_right: Option<&'a T>,
    stride: usize,
}

impl<'a, T> MbSplit<'a, T> {
    /// The current macroblock's record.
    #[inline(always)]
    pub fn cur(&self) -> &T {
        self.cur
    }

    /// Mutable form of [`cur`](Self::cur) — the one record deblocking writes.
    #[inline(always)]
    pub fn cur_mut(&mut self) -> &mut T {
        self.cur
    }

    /// The left neighbour's record. The caller has already checked its availability
    /// flag, so a panic here means the flag and the window's geometry disagree.
    #[inline(always)]
    #[track_caller]
    pub fn left(&self) -> &T {
        self.left
            .expect("left neighbour read with no record in the window — the availability flag and the geometry disagree")
    }

    /// The record above. See [`left`](Self::left) for the contract.
    #[inline(always)]
    #[track_caller]
    pub fn top(&self) -> &T {
        self.top
            .expect("top neighbour read with no record in the window — the availability flag and the geometry disagree")
    }

    /// The record above-left. See [`left`](Self::left) for the contract.
    #[inline(always)]
    #[track_caller]
    pub fn top_left(&self) -> &T {
        self.top_left
            .expect("top-left neighbour read with no record in the window — the availability flag and the geometry disagree")
    }

    /// The record above-right. See [`left`](Self::left) for the contract.
    #[inline(always)]
    #[track_caller]
    pub fn top_right(&self) -> &T {
        self.top_right
            .expect("top-right neighbour read with no record in the window — the availability flag and the geometry disagree")
    }

    /// Records per grid row — the window's own stride, which the neighbour-cache
    /// bodies read as `iMbWidth`.
    #[inline(always)]
    pub fn stride(&self) -> usize {
        self.stride
    }
}

/// A read-only contiguous band of a per-macroblock side array, indexed by global raster
/// address `mb_xy`.
///
/// Built from a worker's carved `&[T]` slice covering `[base .. base + data.len())`, so
/// reading outside the worker's own band panics immediately.
#[derive(Clone, Copy, Debug)]
pub struct MbSlice<'a, T> {
    data: &'a [T],
    base: usize,
}

impl<'a, T: Copy> MbSlice<'a, T> {
    /// Wraps `data`, whose element 0 corresponds to global raster address `base`.
    #[inline(always)]
    pub const fn new(data: &'a [T], base: usize) -> Self {
        Self { data, base }
    }

    /// Entry at global raster address `mb_xy`.
    #[inline(always)]
    pub fn get(&self, mb_xy: usize) -> T {
        self.data[mb_xy - self.base]
    }
}

/// Reference lists per macroblock — the decoder's `LIST_A`.
///
/// Declared here rather than imported so this module keeps depending on nothing;
/// `decoder_core.rs`'s `mb_grid_list_count_matches_list_a` checks it against
/// `decoder_context::LIST_A`.
pub const LIST_COUNT: usize = 2;

/// Every per-macroblock array the decoder's DQ layer owns, over one grid.
///
/// One owner, one set of dimensions, and indexing that panics instead of running off the
/// end. Fields are in `InitialDqLayersContext`'s allocation order, not `DqLayerState`'s
/// declaration order.
#[derive(Clone, Debug)]
pub struct MbGrid {
    dims: MbDims,
    /// `pDirect`.
    pub direct: MbArray<[i8; 16]>,
    /// `pNoSubMbPartSizeLessThan8x8Flag`.
    pub no_sub_mb_part_size_less_than8x8_flag: MbArray<bool>,
    /// `pTransformSize8x8Flag`.
    pub transform_size8x8_flag: MbArray<bool>,
    /// `pLumaQp`.
    pub luma_qp: MbArray<i8>,
    /// `pChromaQp` — Cb then Cr.
    pub chroma_qp: MbArray<[i8; 2]>,
    /// `pMvd[LIST_A]`.
    pub mvd: [MbArray<[[i16; 2]; 16]>; LIST_COUNT],
    /// `pCbfDc`.
    pub cbf_dc: MbArray<u16>,
    /// `pNzc` — 16 luma 4x4 blocks then 8 chroma.
    pub nzc: MbArray<[i8; 24]>,
    /// `pScaledTCoeff` — `MB_COEFF_LIST_SIZE` = 384 = 256 luma + 2 x 64 chroma.
    pub scaled_tcoeff: MbArray<[i16; 384]>,
    /// `pIntraPredMode`. `dec_frame.h:85`: `0~3 top4x4; 4~6 left 4x4; 7 intra16x16`.
    pub intra_pred_mode: MbArray<[i8; 8]>,
    /// `pIntra4x4FinalMode`, indexed in scan order.
    pub intra4x4_final_mode: MbArray<[i8; 16]>,
    /// `pIntraNxNAvailFlag`.
    pub intra_nxn_avail_flag: MbArray<u8>,
    /// `pChromaPredMode`.
    pub chroma_pred_mode: MbArray<i8>,
    /// `pCbp`.
    pub cbp: MbArray<i8>,
    /// `pSubMbType` — one entry per `MB_PARTITION_SIZE` partition.
    pub sub_mb_type: MbArray<[u32; 4]>,
    /// `pSliceIdc` — the slice a macroblock belongs to; initialized to sentinel `-1` at slice start,
    /// which is why it is `i32` and not an index.
    pub slice_idc: MbArray<i32>,
    /// `pMbCorrectlyDecodedFlag`.
    pub mb_correctly_decoded_flag: MbArray<bool>,
    /// `pMbRefConcealedFlag`.
    pub mb_ref_concealed_flag: MbArray<bool>,
}

impl MbGrid {
    fn with_tcoeff_dims(dims: MbDims, tcoeff_dims: MbDims) -> Self {
        Self {
            dims,
            direct: MbArray::new(dims, [0; 16]),
            no_sub_mb_part_size_less_than8x8_flag: MbArray::new(dims, false),
            transform_size8x8_flag: MbArray::new(dims, false),
            luma_qp: MbArray::new(dims, 0),
            chroma_qp: MbArray::new(dims, [0; 2]),
            mvd: [
                MbArray::new(dims, [[0; 2]; 16]),
                MbArray::new(dims, [[0; 2]; 16]),
            ],
            cbf_dc: MbArray::new(dims, 0),
            nzc: MbArray::new(dims, [0; 24]),
            scaled_tcoeff: MbArray::new(tcoeff_dims, [0; 384]),
            intra_pred_mode: MbArray::new(dims, [0; 8]),
            intra4x4_final_mode: MbArray::new(dims, [0; 16]),
            intra_nxn_avail_flag: MbArray::new(dims, 0),
            chroma_pred_mode: MbArray::new(dims, 0),
            cbp: MbArray::new(dims, 0),
            sub_mb_type: MbArray::new(dims, [0; 4]),
            slice_idc: MbArray::new(dims, 0),
            mb_correctly_decoded_flag: MbArray::new(dims, false),
            mb_ref_concealed_flag: MbArray::new(dims, false),
        }
    }

    /// A grid over `dims` with every array zero-filled.
    #[cfg(test)]
    pub fn new(dims: MbDims) -> Self {
        Self::with_tcoeff_dims(dims, dims)
    }

    /// A grid over `dims` whose `scaled_tcoeff` starts with only one macroblock row for
    /// row-pipelined decoding, avoiding multi-megabyte startup initialization until a
    /// non-row-reuse fallback calls [`ensure_full_tcoeff`](Self::ensure_full_tcoeff).
    pub(crate) fn new_row_tcoeff(dims: MbDims) -> Self {
        let tcoeff_dims = if dims.count() > 0 {
            MbDims::new(dims.mb_width(), 1)
        } else {
            MbDims::none()
        };
        Self::with_tcoeff_dims(dims, tcoeff_dims)
    }

    /// Materializes the full-picture `scaled_tcoeff` array when a caller enters a path
    /// that does not use row-level reuse (`tcoeff_row_reuse == false`).
    #[cold]
    #[inline(never)]
    pub(crate) fn ensure_full_tcoeff(&mut self) {
        self.scaled_tcoeff.ensure_len(self.dims, [0; 384]);
    }

    /// The dimensions every array in this grid is addressed by — the allocation's, fixed
    /// at construction.
    #[inline]
    pub fn dims(&self) -> MbDims {
        self.dims
    }
}

/// Panic messages name the index, the length and both grid dimensions.
#[cfg(test)]
mod f77_instrument_tests {
    use super::*;

    #[test]
    fn row_tcoeff_starts_at_one_row_and_grows_to_full_grid() {
        let dims = MbDims::new(4, 3);
        let mut g = MbGrid::new_row_tcoeff(dims);
        assert_eq!(g.dims(), dims);
        assert_eq!(g.scaled_tcoeff.as_slice().len(), 4);
        assert_eq!(g.nzc.as_slice().len(), 12);
        g.scaled_tcoeff.get_mut(2)[17] = -42;
        g.ensure_full_tcoeff();
        assert_eq!(g.scaled_tcoeff.as_slice().len(), 12);
        assert_eq!(g.scaled_tcoeff.dims(), dims);
        assert_eq!(g.scaled_tcoeff.get(2)[17], -42);
        assert!(g.scaled_tcoeff.get(11).iter().all(|&v| v == 0));

        let mut empty = MbGrid::new_row_tcoeff(MbDims::none());
        assert_eq!(empty.scaled_tcoeff.as_slice().len(), 0);
        empty.ensure_full_tcoeff();
        assert_eq!(empty.scaled_tcoeff.as_slice().len(), 0);
    }

    #[test]
    #[should_panic(expected = "grid ")]
    fn an_out_of_range_read_names_the_grid() {
        let grid: MbArray<u8> = MbArray::new(MbDims::new(22, 18), 0u8);
        let _ = grid.get(22 * 18);
    }

    #[test]
    #[cfg(panic = "unwind")]
    fn the_message_carries_the_index_the_length_and_both_dimensions() {
        let grid: MbArray<u8> = MbArray::new(MbDims::new(22, 18), 0u8);
        let msg = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = grid.get(400);
        }))
        .unwrap_err();
        let text = msg
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_else(|| String::from("<not a String>"));
        assert_eq!(text, "mb_xy 400 >= 396 (grid 22x18)");
    }
}

#[cfg(test)]
mod mb_window_tests {
    use super::*;

    /// A 4x3 grid whose records are their own raster addresses.
    fn grid() -> MbArray<usize> {
        let dims = MbDims::new(4, 3);
        let mut a = MbArray::new(dims, 0);
        for (i, slot) in a.as_mut_slice().iter_mut().enumerate() {
            *slot = i;
        }
        a
    }

    #[test]
    fn a_whole_window_answers_every_neighbour_the_grid_has() {
        let mut a = grid();
        let mut w = MbWindow::whole(&mut a, 6); // row 1, col 2
        assert_eq!((*w.cur(), *w.left(), *w.top()), (6, 5, 2));
        w.set_cur(9);
        assert_eq!(*w.cur(), 9);
        *w.cur_mut() = 99;
        assert_eq!(*w.at(9), 99);
        *w.at_mut(9) = 9;
        assert_eq!(*w.cur(), 9);
    }

    /// The split hands out the current record exclusively and its raster predecessors
    /// shared, from one borrow — deblocking's footprint.
    #[test]
    fn split_cur_pairs_the_exclusive_record_with_its_shared_predecessors() {
        let mut a = grid();
        let mut w = MbWindow::whole(&mut a, 6); // row 1, col 2
        {
            let mut s = w.split_cur();
            assert_eq!((*s.cur(), *s.left(), *s.top()), (6, 5, 2));
            *s.cur_mut() = 66; // the one write deblocking makes
        }
        assert_eq!(*w.at(6), 66, "the split's write landed in the window");

        w.set_cur(0); // top-left corner: no neighbour exists
        let s = w.split_cur();
        assert_eq!(*s.cur(), 0);

        w.set_cur(4); // row start: left is off the grid row, top present
        let s = w.split_cur();
        assert_eq!(*s.top(), 0);
    }

    /// A sub-window's split refuses a neighbour whose record it cannot name —
    /// from the accessor rather than an index error.
    #[test]
    #[should_panic(expected = "availability flag and the geometry disagree")]
    fn a_split_neighbour_outside_the_window_panics_with_f77s_message() {
        let mut a = grid();
        // Records [5..9) of the 4-wide grid; cur = 6 — its top (2) is outside.
        let mut w = MbWindow::new(&mut a.as_mut_slice()[5..9], 5, 4, 6);
        let s = w.split_cur();
        assert_eq!(*s.left(), 5, "the in-window neighbour still answers");
        let _ = s.top();
    }

    /// The encoder's sub-range mint: a slice's records only, base > 0.
    #[test]
    fn a_sub_window_is_addressed_by_raster_indices_not_window_offsets() {
        let mut a = grid();
        let base = 5;
        let w = MbWindow::new(&mut a.as_mut_slice()[base..9], base, 4, 6);
        assert_eq!((*w.cur(), *w.left()), (6, 5));
        assert_eq!(*w.at(8), 8);
    }

    /// Delta-QP's "previously coded" record at a row start is the previous
    /// row's *last* record — `prev` answers it and `left` refuses it.
    #[test]
    fn prev_is_coding_order_not_geometry() {
        let mut a = grid();
        let w = MbWindow::whole(&mut a, 4); // row 1, col 0
        assert_eq!(*w.prev(), 3);
    }

    #[test]
    #[should_panic(expected = "left of mb 4 at the left grid edge (stride 4)")]
    fn left_at_the_grid_edge_names_the_question() {
        let mut a = grid();
        let _ = MbWindow::whole(&mut a, 4).left();
    }

    #[test]
    #[should_panic(expected = "top of mb 2 in the top grid row (stride 4)")]
    fn top_in_the_top_row_names_the_question() {
        let mut a = grid();
        let _ = MbWindow::whole(&mut a, 2).top();
    }

    /// A walker that steps outside its own window panics with the window's coordinates
    /// instead of reading another worker's record.
    #[test]
    #[should_panic(expected = "top of mb 6 is mb 2, outside window [5..9) (stride 4)")]
    fn an_out_of_window_neighbour_read_names_window_and_question() {
        let mut a = grid();
        let w = MbWindow::new(&mut a.as_mut_slice()[5..9], 5, 4, 6);
        let _ = w.top();
    }

    #[test]
    #[should_panic(expected = "current mb 9 outside window [5..9) (stride 4)")]
    fn set_cur_refuses_an_index_outside_the_window() {
        let mut a = grid();
        MbWindow::new(&mut a.as_mut_slice()[5..9], 5, 4, 6).set_cur(9);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_pixels_rounds_partial_macroblocks_up() {
        assert_eq!(MbDims::from_pixels(176, 144), MbDims::new(11, 9));
        assert_eq!(MbDims::from_pixels(1920, 1080), MbDims::new(120, 68));
        assert_eq!(MbDims::from_pixels(1, 1), MbDims::new(1, 1));
        assert_eq!(MbDims::from_pixels(1920, 1080).count(), 8160);
    }

    #[test]
    #[should_panic(expected = "empty macroblock grid")]
    fn a_zero_dimension_grid_is_rejected() {
        MbDims::new(0, 3);
    }

    // -----------------------------------------------------------------------
    // MbGrid
    // -----------------------------------------------------------------------

    /// Every array is sized by the grid's dimensions, and every array agrees.
    #[test]
    fn every_array_is_sized_by_the_grids_dimensions() {
        let dims = MbDims::new(11, 9);
        let g = MbGrid::new(dims);
        assert_eq!(g.dims(), dims);
        let n = dims.count();
        assert_eq!(g.slice_idc.as_slice().len(), n);
        assert_eq!(g.direct.as_slice().len(), n);
        assert_eq!(g.no_sub_mb_part_size_less_than8x8_flag.as_slice().len(), n);
        assert_eq!(g.transform_size8x8_flag.as_slice().len(), n);
        assert_eq!(g.luma_qp.as_slice().len(), n);
        assert_eq!(g.chroma_qp.as_slice().len(), n);
        assert_eq!(g.cbf_dc.as_slice().len(), n);
        assert_eq!(g.nzc.as_slice().len(), n);
        assert_eq!(g.scaled_tcoeff.as_slice().len(), n);
        assert_eq!(g.intra_pred_mode.as_slice().len(), n);
        assert_eq!(g.intra4x4_final_mode.as_slice().len(), n);
        assert_eq!(g.intra_nxn_avail_flag.as_slice().len(), n);
        assert_eq!(g.chroma_pred_mode.as_slice().len(), n);
        assert_eq!(g.cbp.as_slice().len(), n);
        assert_eq!(g.sub_mb_type.as_slice().len(), n);
        assert_eq!(g.mb_correctly_decoded_flag.as_slice().len(), n);
        assert_eq!(g.mb_ref_concealed_flag.as_slice().len(), n);
        for l in 0..LIST_COUNT {
            assert_eq!(g.mvd[l].as_slice().len(), n);
            assert_eq!(g.mvd[l].dims(), dims);
        }
    }

    /// A fresh grid is zero everywhere — checked on the widest element and the
    /// narrowest.
    #[test]
    fn a_fresh_grid_is_zero_everywhere() {
        let g = MbGrid::new(MbDims::new(3, 2));
        assert!(
            g.scaled_tcoeff
                .as_slice()
                .iter()
                .all(|mb| mb.iter().all(|&c| c == 0))
        );
        assert!(
            g.mvd[0]
                .as_slice()
                .iter()
                .all(|mb| mb.iter().all(|v| v == &[0, 0]))
        );
        assert!(g.mb_correctly_decoded_flag.as_slice().iter().all(|&f| !f));
        assert!(g.luma_qp.as_slice().iter().all(|&q| q == 0));
        assert_eq!(g.intra_pred_mode.get(5), &[0i8; 8]);
    }

    /// `[i8; 8]` and `[i8; 16]` are the sizes `dec_frame.h:85-86` states, and the
    /// grid's storage is `count() * 8` and `count() * 16` bytes rather than
    /// `count()`.
    #[test]
    fn the_two_arrays_f32_corrected_carry_their_element_counts() {
        let dims = MbDims::new(4, 4);
        let mut g = MbGrid::new(dims);
        assert_eq!(size_of_val(g.intra_pred_mode.as_slice()), dims.count() * 8);
        assert_eq!(
            size_of_val(g.intra4x4_final_mode.as_slice()),
            dims.count() * 16
        );
        // slot 7 is the I16x16 mode, slots 0..4 the next macroblock's left cache
        g.intra_pred_mode.get_mut(dims.count() - 1)[7] = 3;
        assert_eq!(g.intra_pred_mode.get(dims.count() - 1)[7], 3);
    }

    /// Two arrays of one grid are two values, so writing one while reading another
    /// is an ordinary pair of borrows.
    #[test]
    fn two_arrays_of_one_grid_borrow_independently() {
        let dims = MbDims::new(4, 3);
        let mut g = MbGrid::new(dims);
        for xy in 0..dims.count() {
            g.cbp.as_mut_slice()[xy] = (xy % 7) as i8;
        }
        for xy in 0..dims.count() {
            let cbp = *g.cbp.get(xy);
            let left = if xy % dims.mb_width() != 0 {
                *g.luma_qp.get(xy - 1)
            } else {
                26
            };
            *g.luma_qp.get_mut(xy) = left + cbp;
        }
        assert_eq!(*g.luma_qp.get(0), 26);
        assert_eq!(*g.luma_qp.get(1), 26 + 1);
    }
}
