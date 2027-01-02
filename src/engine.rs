// SPDX-License-Identifier: MIT

//! High-performance comment stripping engine with zero dynamic allocations in the processing loop.

pub use crate::block::BlockDelimiter;
use crate::block::BlockStripper;
use crate::scan::{
    CleanKeepFilter, Keep, LineCommentStep, MatchStatus, Mode, Remove, ScanState, SimdBlock,
    Squeeze, advance_line_comment_in_block, contains_newline, define_simd_block_dispatch,
    finish_comment_in_tail, flush_range, handle_general_newline, handle_tail_eof,
    handle_tail_newline, match_two_byte_prefix, process_keep_clean_chunk,
    try_process_clean_keep_chunk, try_skip_clean_block, update_open_line_non_ws, verify_multi,
    verify_two_second_byte,
};
pub use crate::scan::{DelimiterSearcher, EmptyLineMode, is_blank};
use crate::simd::{memchr_simd, memrchr_simd};
use core::hint::{cold_path, unlikely};

enum StripperMode<'a> {
    NoComments,
    LineOnly(DelimiterSearcher<'a>),
    Block(BlockStripper<'a>),
}

pub struct CommentStripper<'a> {
    mode: StripperMode<'a>,
    empty_mode: EmptyLineMode,
    consecutive_empty: bool,
}

impl<'a> CommentStripper<'a> {
    /// Create a new streaming line-comment stripper.
    ///
    /// # Panics
    /// Panics if `delimiter` is empty or contains `\n` or `\r`.
    #[must_use]
    pub const fn new(delimiter: &'a [u8], empty_mode: EmptyLineMode) -> Self {
        assert!(
            !contains_newline(delimiter),
            "comment delimiter cannot contain newline characters"
        );
        Self {
            mode: StripperMode::LineOnly(DelimiterSearcher::new(delimiter)),
            empty_mode,
            consecutive_empty: false,
        }
    }

    /// Create a new streaming stripper that keeps all comments and only processes blank lines.
    #[must_use]
    pub const fn keep_comments(empty_mode: EmptyLineMode) -> Self {
        Self {
            mode: StripperMode::NoComments,
            empty_mode,
            consecutive_empty: false,
        }
    }

    /// Create a new streaming comment stripper with multi-line block comment support
    /// and an optional line-comment delimiter.
    ///
    /// # Panics
    /// Panics if any delimiter is empty or contains `\n`/`\r`, if `block.nested` is `true`
    /// with `block.open == block.close`, or if `line_delimiter == Some(block.open)`.
    #[must_use]
    pub fn with_block(
        line_delimiter: Option<&'a [u8]>,
        block: BlockDelimiter<'a>,
        empty_mode: EmptyLineMode,
    ) -> Self {
        Self {
            mode: StripperMode::Block(BlockStripper::new(line_delimiter, block)),
            empty_mode,
            consecutive_empty: false,
        }
    }

    /// Returns `true` if the stripper is currently inside an unclosed multi-line block comment.
    #[must_use]
    pub const fn in_block_comment(&self) -> bool {
        match &self.mode {
            StripperMode::NoComments | StripperMode::LineOnly(_) => false,
            StripperMode::Block(blk) => blk.in_block_comment(),
        }
    }

    /// Returns the first byte of the block opening delimiter, or `None` in line-only mode.
    #[must_use]
    pub const fn block_open_first_byte(&self) -> Option<u8> {
        match &self.mode {
            StripperMode::NoComments | StripperMode::LineOnly(_) => None,
            StripperMode::Block(blk) => Some(blk.open_first_byte()),
        }
    }

    /// Returns the first byte of the line-comment delimiter, or `None` if none is configured.
    #[must_use]
    pub const fn line_delimiter_first_byte(&self) -> Option<u8> {
        match &self.mode {
            StripperMode::NoComments => None,
            StripperMode::LineOnly(searcher) => Some(searcher.first_byte()),
            StripperMode::Block(blk) => blk.line_delimiter_first_byte(),
        }
    }

    /// Returns `true` if `buf` ends with a non-empty strict prefix of the block opening delimiter.
    #[must_use]
    pub fn ends_with_block_open_prefix(&self, buf: &[u8]) -> bool {
        match &self.mode {
            StripperMode::NoComments | StripperMode::LineOnly(_) => false,
            StripperMode::Block(blk) => blk.ends_with_open_prefix(buf),
        }
    }

    /// Process a chunk of bytes.
    ///
    /// Writes stripped lines to `out`.
    /// Returns the number of bytes from `chunk` that were fully consumed.
    /// Any unconsumed bytes (a partial line at the end of the chunk when `!is_eof`)
    /// must be preserved for the next call.
    ///
    /// When `is_eof` is `true`, internal streaming state is reset so the stripper
    /// can be reused for a subsequent stream.
    #[inline]
    pub fn process_chunk(&mut self, chunk: &[u8], is_eof: bool, out: &mut Vec<u8>) -> usize {
        let searcher = match &mut self.mode {
            StripperMode::NoComments => None,
            StripperMode::LineOnly(searcher) => Some(*searcher),
            StripperMode::Block(blk) => {
                return blk.process_chunk(
                    chunk,
                    is_eof,
                    out,
                    self.empty_mode,
                    &mut self.consecutive_empty,
                );
            }
        };

        if unlikely(chunk.is_empty()) {
            if is_eof {
                self.consecutive_empty = false;
            }
            return 0;
        }

        // Every consumed input byte generates at most 1 output byte (plus 1 `\n` at EOF).
        // Reserve 64 extra slack bytes so fixed-width wild copies (16/32 B) and
        // SIMD compaction stores never write past the vector's allocation.
        out.reserve(chunk.len() + 64);
        let out_base = out.as_mut_ptr();
        // SAFETY: out has capacity for at least out.len() + chunk.len() + 64 bytes.
        let mut out_ptr = unsafe { out_base.add(out.len()) };

        // Fused single-pass fast path for Keep mode when the chunk has no CR and no
        // line-comment delimiter. On the first non-newline event the scanner bails out
        // without writing so the general path handles the chunk unchanged.
        if self.empty_mode == EmptyLineMode::Keep {
            let clean_consumed = match searcher {
                Some(searcher) => {
                    let filter = CleanKeepFilter::line_only(searcher);
                    // SAFETY: out_ptr has reserved capacity for chunk.len() + 64 bytes.
                    unsafe { try_process_clean_keep_chunk(filter, chunk, is_eof, &mut out_ptr) }
                }
                None if memchr_simd(b'\r', chunk).is_none() => {
                    let last_nl = if is_eof {
                        None
                    } else {
                        memrchr_simd(b'\n', chunk)
                    };
                    // SAFETY: out_ptr has reserved capacity for chunk.len() + 64 bytes and chunk is non-empty.
                    Some(unsafe { process_keep_clean_chunk(chunk, is_eof, last_nl, &mut out_ptr) })
                }
                None => None,
            };
            if let Some(consumed) = clean_consumed {
                // SAFETY: All bytes up to out_ptr are initialized.
                unsafe {
                    out.set_len(out_ptr.offset_from_unsigned(out_base));
                }
                return consumed;
            }
        }

        // SAFETY: out_ptr has reserved capacity for at least chunk.len() + 64 bytes.
        let consumed = unsafe {
            match searcher {
                Some(searcher) => dispatch_by_mode(
                    searcher,
                    self.empty_mode,
                    &mut self.consecutive_empty,
                    chunk,
                    is_eof,
                    &mut out_ptr,
                ),
                None => dispatch_empty_mode(
                    NoDelim,
                    self.empty_mode,
                    &mut self.consecutive_empty,
                    chunk,
                    is_eof,
                    &mut out_ptr,
                ),
            }
        };

        if unlikely(is_eof) {
            self.consecutive_empty = false;
        }

        // SAFETY: All bytes from original len to out_ptr were written with initialized u8 data.
        // The number of written bytes does not exceed chunk.len() + 1, which was reserved.
        unsafe {
            out.set_len(out_ptr.offset_from_unsigned(out_base));
        }

        consumed
    }
}

/// # Safety
/// `*out_ptr` must have reserved capacity for at least `chunk.len() + 64` bytes.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn dispatch_empty_mode<D: DelimMatcher>(
    delim: D,
    empty_mode: EmptyLineMode,
    ce: &mut bool,
    chunk: &[u8],
    is_eof: bool,
    out_ptr: &mut *mut u8,
) -> usize {
    // SAFETY: caller guarantees `*out_ptr` capacity.
    unsafe {
        match empty_mode {
            EmptyLineMode::Remove => {
                dispatch_process::<Remove, D>(delim, ce, chunk, is_eof, out_ptr)
            }
            EmptyLineMode::Keep => dispatch_process::<Keep, D>(delim, ce, chunk, is_eof, out_ptr),
            EmptyLineMode::Squeeze => {
                dispatch_process::<Squeeze, D>(delim, ce, chunk, is_eof, out_ptr)
            }
        }
    }
}

/// # Safety
/// `*out_ptr` must have reserved capacity for at least `chunk.len() + 64` bytes.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn dispatch_by_mode(
    searcher: DelimiterSearcher<'_>,
    empty_mode: EmptyLineMode,
    ce: &mut bool,
    chunk: &[u8],
    is_eof: bool,
    out_ptr: &mut *mut u8,
) -> usize {
    // SAFETY: caller guarantees `*out_ptr` capacity.
    unsafe {
        match searcher {
            DelimiterSearcher::Single(b) => {
                dispatch_empty_mode(SingleDelim(b), empty_mode, ce, chunk, is_eof, out_ptr)
            }
            DelimiterSearcher::Two(b0, b1) => {
                dispatch_empty_mode(TwoDelim(b0, b1), empty_mode, ce, chunk, is_eof, out_ptr)
            }
            DelimiterSearcher::Multi(needle) => {
                dispatch_empty_mode(MultiDelim(needle), empty_mode, ce, chunk, is_eof, out_ptr)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Line-delimiter matchers
// ---------------------------------------------------------------------------

trait DelimMatcher: Copy {
    type Prepared<V: SimdBlock>: Copy;
    const EXACT: bool;
    const IS_NONE: bool = false;

    fn prepare<V: SimdBlock>(self) -> Self::Prepared<V>;
    fn first_byte(self) -> u8;
    fn len(self) -> usize;

    /// # Safety
    /// `block_start + V::LANES <= chunk.len()`.
    unsafe fn match_block<V: SimdBlock>(
        self,
        prepared: Self::Prepared<V>,
        v: V,
        chunk: &[u8],
        block_start: usize,
    ) -> u64;

    /// Verify a candidate match at `pos` where `chunk[pos] == self.first_byte()`.
    fn verify(self, chunk: &[u8], pos: usize, is_eof: bool) -> MatchStatus;
}

#[derive(Clone, Copy)]
struct NoDelim;

impl DelimMatcher for NoDelim {
    type Prepared<V: SimdBlock> = ();
    const EXACT: bool = true;
    const IS_NONE: bool = true;

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn prepare<V: SimdBlock>(self) {}

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn first_byte(self) -> u8 {
        0
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn len(self) -> usize {
        0
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn match_block<V: SimdBlock>(
        self,
        _prepared: (),
        _v: V,
        _chunk: &[u8],
        _block_start: usize,
    ) -> u64 {
        0
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn verify(self, _chunk: &[u8], _pos: usize, _is_eof: bool) -> MatchStatus {
        MatchStatus::NoMatch
    }
}

#[derive(Clone, Copy)]
struct SingleDelim(u8);

impl DelimMatcher for SingleDelim {
    type Prepared<V: SimdBlock> = V;
    const EXACT: bool = true;

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn prepare<V: SimdBlock>(self) -> V {
        V::splat(self.0)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn first_byte(self) -> u8 {
        self.0
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn len(self) -> usize {
        1
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn match_block<V: SimdBlock>(
        self,
        prepared: V,
        v: V,
        _chunk: &[u8],
        _block_start: usize,
    ) -> u64 {
        v.eq_mask_sparse(prepared)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn verify(self, _chunk: &[u8], _pos: usize, _is_eof: bool) -> MatchStatus {
        MatchStatus::Match
    }
}

#[derive(Clone, Copy)]
struct TwoDelim(u8, u8);

impl DelimMatcher for TwoDelim {
    type Prepared<V: SimdBlock> = (V, V);
    const EXACT: bool = true;

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn prepare<V: SimdBlock>(self) -> (V, V) {
        (V::splat(self.0), V::splat(self.1))
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn first_byte(self) -> u8 {
        self.0
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn len(self) -> usize {
        2
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn match_block<V: SimdBlock>(
        self,
        prepared: (V, V),
        v: V,
        chunk: &[u8],
        block_start: usize,
    ) -> u64 {
        // SAFETY: caller guarantees `block_start + V::LANES <= chunk.len()`.
        unsafe { match_two_byte_prefix(self.0, self.1, prepared, v, chunk, block_start) }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn verify(self, chunk: &[u8], pos: usize, is_eof: bool) -> MatchStatus {
        verify_two_second_byte(self.1, chunk, pos, is_eof)
    }
}

#[derive(Clone, Copy)]
struct MultiDelim<'a>(&'a [u8]);

impl DelimMatcher for MultiDelim<'_> {
    type Prepared<V: SimdBlock> = (V, V);
    const EXACT: bool = false;

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn prepare<V: SimdBlock>(self) -> (V, V) {
        (V::splat(self.0[0]), V::splat(self.0[1]))
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn first_byte(self) -> u8 {
        self.0[0]
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn len(self) -> usize {
        self.0.len()
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn match_block<V: SimdBlock>(
        self,
        prepared: (V, V),
        v: V,
        chunk: &[u8],
        block_start: usize,
    ) -> u64 {
        // SAFETY: caller guarantees `block_start + V::LANES <= chunk.len()`.
        unsafe { match_two_byte_prefix(self.0[0], self.0[1], prepared, v, chunk, block_start) }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn verify(self, chunk: &[u8], pos: usize, is_eof: bool) -> MatchStatus {
        verify_multi(self.0, chunk, pos, is_eof)
    }
}

// ---------------------------------------------------------------------------
// Runtime SIMD dispatch + core line-stripping engine
// ---------------------------------------------------------------------------

define_simd_block_dispatch!(
    dispatch: dispatch_process,
    avx512_vbmi2: process_avx512_vbmi2,
    avx512: process_avx512,
    avx2: process_avx2,
    kernel: process_simd,
    matcher_bound: DelimMatcher,
    params: (
        delim: D,
        consecutive_empty: &mut bool,
        chunk: &[u8],
        is_eof: bool,
        out_ptr: &mut *mut u8,
    )
);

enum BlockStep {
    /// Continue scanning at the given `block_start` offset.
    ContinueAt(usize),
    /// Return early from `process_simd` with the given consumed byte count.
    Return(usize),
}

/// Core vectorized block engine with SWAR clean-block fast path, pure-empty compaction,
/// and run-based coalesced copying.
///
/// # Safety
/// `*out_ptr` must have reserved capacity for at least `chunk.len() + 64` bytes.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn process_simd<V: SimdBlock, M: Mode, D: DelimMatcher>(
    delim: D,
    consecutive_empty: &mut bool,
    chunk: &[u8],
    is_eof: bool,
    out_ptr: &mut *mut u8,
) -> usize {
    let mut state = ScanState::new(0, *consecutive_empty, *out_ptr);
    // SAFETY: caller guarantees `*out_ptr` capacity and `V`'s target features.
    let consumed = unsafe { process_simd_state::<V, M, D>(delim, chunk, is_eof, &mut state) };
    state.write_back(consecutive_empty, out_ptr);
    consumed
}

/// # Safety
/// `state.out_ptr` must have reserved capacity for at least `chunk.len() + 64` bytes.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn process_simd_state<V: SimdBlock, M: Mode, D: DelimMatcher>(
    delim: D,
    chunk: &[u8],
    is_eof: bool,
    state: &mut ScanState,
) -> usize {
    let len = chunk.len();
    let ptr = chunk.as_ptr();
    let v_nl = V::splat(b'\n');
    let v_cr = V::splat(b'\r');
    let v_space = V::splat(b' ');
    let prepared = delim.prepare::<V>();
    let mut block_start = 0usize;

    while block_start + V::LANES <= len {
        // SAFETY: `block_start + V::LANES <= len`.
        let v = unsafe { V::load_unaligned(ptr.add(block_start)) };
        let nl_mask = v.eq_mask(v_nl);
        // SAFETY: `block_start + V::LANES <= len`.
        let delim_mask = unsafe { delim.match_block(prepared, v, chunk, block_start) };

        if delim_mask == 0
            // SAFETY: `block_start + V::LANES <= len` and output capacity guaranteed.
            && unsafe {
                try_skip_clean_block::<V, M>(
                    v,
                    (v_cr, v_space),
                    chunk,
                    block_start,
                    nl_mask,
                    state,
                )
            }
        {
            block_start += V::LANES;
            continue;
        }

        // General block path: block contains at least one delimiter candidate or CRLF.
        // SAFETY: `block_start + V::LANES <= len` and output capacity guaranteed.
        match unsafe {
            process_general_block::<V, M, D>(
                delim,
                prepared,
                (v_nl, v_space),
                (v, nl_mask, delim_mask),
                (chunk, block_start, is_eof),
                state,
            )
        } {
            BlockStep::ContinueAt(next) => block_start = next,
            BlockStep::Return(consumed) => return consumed,
        }
    }

    // SAFETY: `state.copy_start <= state.line_start <= block_start <= len`, capacity guaranteed.
    unsafe { process_tail::<V, M, D>(delim, chunk, is_eof, block_start, state) }
}

/// Processes a block containing at least one delimiter candidate or CRLF.
///
/// # Safety
/// `block_start + V::LANES <= chunk.len()` and `state.out_ptr` has sufficient reserved capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn process_general_block<V: SimdBlock, M: Mode, D: DelimMatcher>(
    delim: D,
    prepared: D::Prepared<V>,
    (v_nl, v_space): (V, V),
    (mut v, mut nl_mask, delim_mask): (V, u64, u64),
    (chunk, mut block_start, is_eof): (&[u8], usize, bool),
    state: &mut ScanState,
) -> BlockStep {
    let mut non_ws_mask = if M::IS_KEEP { 0 } else { v.gt_mask(v_space) };
    let mut combined = nl_mask | delim_mask;

    while combined != 0 {
        let bit = combined.trailing_zeros() as usize;
        let event_pos = block_start + bit;

        if D::IS_NONE || ((nl_mask >> bit) & 1 != 0) {
            // SAFETY: `block_start + bit < len` and output capacity guaranteed.
            combined = unsafe {
                handle_general_newline::<V, M>(
                    chunk,
                    block_start,
                    bit,
                    nl_mask,
                    non_ws_mask,
                    combined,
                    state,
                )
            };
            continue;
        }

        if !D::EXACT {
            match delim.verify(chunk, event_pos, is_eof) {
                MatchStatus::Match => {}
                MatchStatus::NoMatch => {
                    combined &= combined - 1;
                    continue;
                }
                MatchStatus::Incomplete => {
                    cold_path();
                    // SAFETY: `state.copy_start <= state.line_start <= len`.
                    unsafe {
                        flush_range(
                            chunk,
                            state.copy_start,
                            state.line_start,
                            &mut state.out_ptr,
                        );
                    }
                    return BlockStep::Return(state.line_start);
                }
            }
        }

        // SAFETY: `block_start + V::LANES <= chunk.len()` and output capacity guaranteed.
        match unsafe {
            advance_line_comment_in_block::<V, M>(
                (v_nl, v_space),
                (chunk, is_eof, bit, delim.len()),
                (&mut block_start, &mut v, &mut nl_mask, &mut non_ws_mask),
                combined,
                state,
                |new_v, new_bs| delim.match_block(prepared, new_v, chunk, new_bs),
            )
        } {
            LineCommentStep::InBlock(next_combined) => combined = next_combined,
            LineCommentStep::ContinueAt(next) => return BlockStep::ContinueAt(next),
            LineCommentStep::Return(consumed) => return BlockStep::Return(consumed),
        }
    }

    let block_end = block_start + V::LANES;
    update_open_line_non_ws::<M>(block_start, block_end, non_ws_mask, state);
    BlockStep::ContinueAt(block_end)
}

/// Processes the `< V::LANES` tail bytes (and small chunks) with the same coalescing invariants.
///
/// # Safety
/// `state.copy_start <= state.line_start <= scan <= chunk.len()`, `state.out_ptr` has
/// sufficient reserved capacity, and caller must be executing under the target features
/// required by `V`.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn process_tail<V: SimdBlock, M: Mode, D: DelimMatcher>(
    delim: D,
    chunk: &[u8],
    is_eof: bool,
    mut scan: usize,
    state: &mut ScanState,
) -> usize {
    let len = chunk.len();

    if D::IS_NONE {
        while scan < len {
            // SAFETY: `scan < len`.
            let sub = unsafe { chunk.get_unchecked(scan..) };
            // SAFETY: caller guarantees `V`'s target features are active.
            let Some(idx) = (unsafe { V::find_byte(b'\n', sub) }) else {
                break;
            };
            let pos = scan + idx;
            // SAFETY: `pos < len` and output capacity guaranteed.
            unsafe {
                handle_tail_newline::<M>(chunk, pos, state);
            }
            scan = state.line_start;
        }
    } else {
        let b0 = delim.first_byte();
        while scan < len {
            // SAFETY: `scan < len`.
            let sub = unsafe { chunk.get_unchecked(scan..) };
            // SAFETY: caller guarantees `V`'s target features are active.
            let Some((idx, matched)) = (unsafe { V::find_byte2(b'\n', b0, sub) }) else {
                break;
            };
            let pos = scan + idx;
            if matched == b'\n' {
                // SAFETY: `pos < len` and output capacity guaranteed.
                unsafe {
                    handle_tail_newline::<M>(chunk, pos, state);
                }
                scan = state.line_start;
            } else {
                match delim.verify(chunk, pos, is_eof) {
                    MatchStatus::Match => {
                        // SAFETY: `pos + delim.len() <= len` when `Match`.
                        let Some(next_line) = (unsafe {
                            finish_comment_in_tail::<V, M>(
                                chunk,
                                pos + delim.len(),
                                pos,
                                is_eof,
                                state,
                            )
                        }) else {
                            return if is_eof { len } else { state.line_start };
                        };
                        scan = next_line;
                    }
                    MatchStatus::NoMatch => {
                        scan = pos + 1;
                    }
                    MatchStatus::Incomplete => {
                        // SAFETY: `state.copy_start <= state.line_start <= len`.
                        unsafe {
                            flush_range(
                                chunk,
                                state.copy_start,
                                state.line_start,
                                &mut state.out_ptr,
                            );
                        }
                        return state.line_start;
                    }
                }
            }
        }
    }

    if unlikely(is_eof && state.line_start < len) {
        // SAFETY: `state.line_start < len` and output capacity guaranteed.
        unsafe {
            handle_tail_eof::<M>(chunk, state);
        }
        return len;
    }

    // SAFETY: `state.copy_start <= state.line_start <= len`.
    unsafe {
        flush_range(
            chunk,
            state.copy_start,
            state.line_start,
            &mut state.out_ptr,
        );
    }
    state.line_start
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scan::{
        run_chunked_chunks, trim_trailing_ascii_whitespace, try_process_clean_keep_simd,
    };
    use std::simd::prelude::u8x16;

    /// Simple reference implementation used to cross-check the SIMD engine.
    fn reference_strip(input: &[u8], delim: &[u8], mode: EmptyLineMode) -> Vec<u8> {
        let mut out = Vec::new();
        let mut consecutive_empty = false;
        let mut pos = 0;

        while pos < input.len() {
            let nl = input[pos..]
                .iter()
                .position(|&b| b == b'\n')
                .map_or(input.len(), |i| pos + i);
            let mut line = &input[pos..nl];
            pos = if nl < input.len() {
                nl + 1
            } else {
                input.len()
            };

            if let Some(d_idx) = line.windows(delim.len()).position(|w| w == delim) {
                line = trim_trailing_ascii_whitespace(&line[..d_idx]);
            } else if let Some(stripped) = line.strip_suffix(b"\r") {
                line = stripped;
            }

            match mode {
                EmptyLineMode::Keep => {
                    out.extend_from_slice(line);
                    out.push(b'\n');
                }
                EmptyLineMode::Remove => {
                    if !is_blank(line) {
                        out.extend_from_slice(line);
                        out.push(b'\n');
                    }
                }
                EmptyLineMode::Squeeze => {
                    if !is_blank(line) {
                        consecutive_empty = false;
                        out.extend_from_slice(line);
                        out.push(b'\n');
                    } else if !consecutive_empty {
                        consecutive_empty = true;
                        out.push(b'\n');
                    }
                }
            }
        }

        out
    }

    #[test]
    fn test_single_byte_default_remove() {
        let mut stripper = CommentStripper::new(b"#", EmptyLineMode::Remove);
        let input = b"# comment\ncode = 1 # inline\n   \n   # indented\ncode = 2\n";
        let mut out = Vec::new();
        let consumed = stripper.process_chunk(input, true, &mut out);
        assert_eq!(consumed, input.len());
        assert_eq!(std::str::from_utf8(&out).unwrap(), "code = 1\ncode = 2\n");
    }

    #[test]
    fn test_two_byte_default_remove() {
        let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Remove);
        let input = b"// full comment\nint x = 10; // inline comment\n\n\nint y = 20;\n";
        let mut out = Vec::new();
        let consumed = stripper.process_chunk(input, true, &mut out);
        assert_eq!(consumed, input.len());
        assert_eq!(
            std::str::from_utf8(&out).unwrap(),
            "int x = 10;\nint y = 20;\n"
        );
    }

    #[test]
    fn test_multi_byte_delimiter() {
        let mut stripper = CommentStripper::new(b"###", EmptyLineMode::Remove);
        let input = b"### full comment\nval = 1 ### inline\nval = 2\n";
        let mut out = Vec::new();
        stripper.process_chunk(input, true, &mut out);
        assert_eq!(std::str::from_utf8(&out).unwrap(), "val = 1\nval = 2\n");
    }

    #[test]
    fn test_keep_empty_lines() {
        let mut stripper = CommentStripper::new(b"#", EmptyLineMode::Keep);
        let input = b"# comment\ncode = 1\n\ncode = 2\n";
        let mut out = Vec::new();
        stripper.process_chunk(input, true, &mut out);
        assert_eq!(
            std::str::from_utf8(&out).unwrap(),
            "\ncode = 1\n\ncode = 2\n"
        );
    }

    #[test]
    fn test_squeeze_empty_lines() {
        let mut stripper = CommentStripper::new(b"#", EmptyLineMode::Squeeze);
        let input = b"# comment\n\n\ncode = 1\n\n\n\ncode = 2\n";
        let mut out = Vec::new();
        stripper.process_chunk(input, true, &mut out);
        assert_eq!(
            std::str::from_utf8(&out).unwrap(),
            "\ncode = 1\n\ncode = 2\n"
        );
    }

    #[test]
    fn test_chunk_boundary_preservation() {
        let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Remove);
        let chunk1 = b"let a = 1;\nlet b = ";
        let mut out = Vec::new();
        let consumed1 = stripper.process_chunk(chunk1, false, &mut out);
        assert_eq!(consumed1, 11);
        assert_eq!(std::str::from_utf8(&out).unwrap(), "let a = 1;\n");

        let remaining = &chunk1[consumed1..];
        let mut chunk2 = Vec::new();
        chunk2.extend_from_slice(remaining);
        chunk2.extend_from_slice(b"2; // comment\n");

        let consumed2 = stripper.process_chunk(&chunk2, true, &mut out);
        assert_eq!(consumed2, chunk2.len());
        assert_eq!(
            std::str::from_utf8(&out).unwrap(),
            "let a = 1;\nlet b = 2;\n"
        );
    }

    #[test]
    fn test_crlf_endings() {
        let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Remove);
        let input = b"line 1\r\nline 2 // comment\r\n";
        let mut out = Vec::new();
        stripper.process_chunk(input, true, &mut out);
        assert_eq!(std::str::from_utf8(&out).unwrap(), "line 1\nline 2\n");
    }

    #[test]
    fn test_fast_path_keep_mode() {
        let mut stripper = CommentStripper::new(b"#", EmptyLineMode::Keep);
        let input = b"line 1\nline 2\nline 3\n";
        let mut out = Vec::new();
        let consumed = stripper.process_chunk(input, true, &mut out);
        assert_eq!(consumed, input.len());
        assert_eq!(out, input);
    }

    fn run_chunked_line(
        input: &[u8],
        delim: &[u8],
        mode: EmptyLineMode,
        chunk_size: usize,
    ) -> Vec<u8> {
        let mut stripper = CommentStripper::new(delim, mode);
        run_chunked_chunks(input, chunk_size, |chunk, is_eof, out| {
            stripper.process_chunk(chunk, is_eof, out)
        })
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_fused_clean_keep_line_only_boundaries_and_events() {
        // Clean two-byte-delimiter input (single '/' bytes only) with no trailing newline.
        let mut two_clean = Vec::new();
        for _ in 0..9 {
            two_clean.extend_from_slice(b"let value = a / b + 1;\n");
        }
        two_clean.extend_from_slice(b"tail = 42");
        let expected = reference_strip(&two_clean, b"//", EmptyLineMode::Keep);
        for cs in [7, 17, 63, 64, 65, two_clean.len()] {
            assert_eq!(
                run_chunked_line(&two_clean, b"//", EmptyLineMode::Keep, cs),
                expected,
                "two-byte clean cs={cs}"
            );
        }

        // Single-byte delimiter across multiple 4-block SIMD groups: clean non-EOF
        // consumption, EOF newline append, and CR event fallback.
        let mut single_clean = Vec::new();
        for _ in 0..40 {
            single_clean.extend_from_slice(b"let single_value = 10;\n");
        }
        single_clean.extend_from_slice(b"tail = 1");
        let expected_single = reference_strip(&single_clean, b"#", EmptyLineMode::Keep);
        for cs in [7, 17, 63, 64, 65, 127, 128, single_clean.len()] {
            assert_eq!(
                run_chunked_line(&single_clean, b"#", EmptyLineMode::Keep, cs),
                expected_single,
                "single-byte multi-group cs={cs}"
            );
        }
        let mut stripper = CommentStripper::new(b"#", EmptyLineMode::Keep);
        let mut out = Vec::new();
        let last_nl = single_clean.iter().rposition(|&b| b == b'\n').unwrap();
        assert_eq!(
            stripper.process_chunk(&single_clean, false, &mut out),
            last_nl + 1
        );
        assert_eq!(out, &single_clean[..=last_nl]);

        let mut single_cr = Vec::new();
        for _ in 0..12 {
            single_cr.extend_from_slice(b"clean line without comment\n");
        }
        single_cr.extend_from_slice(b"cr\rhere\n");
        let expected_cr_single = reference_strip(&single_cr, b"#", EmptyLineMode::Keep);
        for cs in [63, 64, 65, single_cr.len()] {
            assert_eq!(
                run_chunked_line(&single_cr, b"#", EmptyLineMode::Keep, cs),
                expected_cr_single,
                "single-byte cr cs={cs}"
            );
        }

        // Non-EOF clean chunk consumes through its last newline, leaving the partial tail.
        let mut stripper = CommentStripper::new(b"<!--", EmptyLineMode::Keep);
        let mut out = Vec::new();
        let last_nl = two_clean.iter().rposition(|&b| b == b'\n').unwrap();
        assert_eq!(
            stripper.process_chunk(&two_clean, false, &mut out),
            last_nl + 1
        );
        assert_eq!(out, &two_clean[..=last_nl]);

        // Clean no-newline chunk returns 0 when !is_eof and appends newline at EOF.
        let no_nl = vec![b'a'; 130];
        let mut stripper = CommentStripper::new(b"<!--", EmptyLineMode::Keep);
        let mut out = Vec::new();
        assert_eq!(stripper.process_chunk(&no_nl, false, &mut out), 0);
        assert_eq!(out.len(), 0);
        assert_eq!(stripper.process_chunk(&no_nl, true, &mut out), no_nl.len());
        assert_eq!(out.len(), no_nl.len() + 1);
        assert_eq!(out.last(), Some(&b'\n'));

        // Near-miss prefixes spanning a 64-byte SIMD block boundary are not delimiter events.
        let mut multi_clean = vec![b'a'; 63];
        multi_clean.extend_from_slice(b"<!-not-a-delimiter\n");
        multi_clean.extend_from_slice(b"code <! < - !-- <!-\n");
        multi_clean.extend_from_slice(&[b'b'; 70]);
        multi_clean.extend_from_slice(b"<!-");
        let expected = reference_strip(&multi_clean, b"<!--", EmptyLineMode::Keep);
        for cs in [7, 17, 31, 63, 64, 65, multi_clean.len()] {
            assert_eq!(
                run_chunked_line(&multi_clean, b"<!--", EmptyLineMode::Keep, cs),
                expected,
                "multi-byte clean cs={cs}"
            );
        }

        // Actual multi-byte delimiter starting at lane 63 spans a SIMD block boundary and is
        // stripped through the general path, including when split across chunk boundaries.
        let mut multi_hit = vec![b'k'; 63];
        multi_hit.extend_from_slice(b"<!-- hidden comment\n");
        multi_hit.extend_from_slice(b"keep = 1;\n");
        let expected = reference_strip(&multi_hit, b"<!--", EmptyLineMode::Keep);
        for cs in [7, 17, 63, 64, 65, multi_hit.len()] {
            assert_eq!(
                run_chunked_line(&multi_hit, b"<!--", EmptyLineMode::Keep, cs),
                expected,
                "multi-byte hit cs={cs}"
            );
        }

        // CR anywhere must bail out of the clean fast path (including at a block boundary).
        let mut cr_input = vec![b'x'; 63];
        cr_input.extend_from_slice(b"\r\nbeta\rgamma\nline3\n");
        let expected = reference_strip(&cr_input, b"#", EmptyLineMode::Keep);
        for cs in [7, 17, 63, 64, 65, cr_input.len()] {
            assert_eq!(
                run_chunked_line(&cr_input, b"#", EmptyLineMode::Keep, cs),
                expected,
                "cr input cs={cs}"
            );
        }
    }

    #[test]
    fn test_fused_clean_keep_portable_backend_direct() {
        // Exercise the 16-lane portable backend directly so non-runtime-selected backends
        // are covered for block-boundary delimiter matching and clean output.
        let mut clean = vec![b'a'; 63];
        clean.extend_from_slice(b"<!-near-miss\n");
        clean.extend_from_slice(&[b'b'; 70]);
        clean.extend_from_slice(b"end");
        let filter = CleanKeepFilter::line_only(DelimiterSearcher::new(b"<!--"));

        let mut out = vec![0u8; clean.len() + 64];
        let mut out_ptr = out.as_mut_ptr();
        let consumed =
            unsafe { try_process_clean_keep_simd::<u8x16>(filter, &clean, true, &mut out_ptr) };
        assert_eq!(consumed, Some(clean.len()));
        let written = unsafe { out_ptr.offset_from_unsigned(out.as_ptr()) };
        out.truncate(written);
        assert_eq!(out, reference_strip(&clean, b"<!--", EmptyLineMode::Keep));

        // Single-delimiter clean chunk exercises the vector-OR four-block test, and CR
        // anywhere in a group bails without writing.
        let single_clean = vec![b'a'; 300];
        let single_filter = CleanKeepFilter::line_only(DelimiterSearcher::new(b"#"));
        let mut single_out = vec![0u8; single_clean.len() + 64];
        let mut single_ptr = single_out.as_mut_ptr();
        let consumed = unsafe {
            try_process_clean_keep_simd::<u8x16>(
                single_filter,
                &single_clean,
                true,
                &mut single_ptr,
            )
        };
        assert_eq!(consumed, Some(single_clean.len()));
        let written = unsafe { single_ptr.offset_from_unsigned(single_out.as_ptr()) };
        single_out.truncate(written);
        assert_eq!(
            single_out,
            reference_strip(&single_clean, b"#", EmptyLineMode::Keep)
        );

        // Event inside the first unrolled four-block group must bail without writing.
        let mut single_cr = vec![b'a'; 130];
        single_cr.push(b'\r');
        single_cr.extend_from_slice(&[b'b'; 140]);
        let mut cr_out = vec![0u8; single_cr.len() + 64];
        let mut cr_ptr = cr_out.as_mut_ptr();
        let base = cr_ptr;
        let consumed = unsafe {
            try_process_clean_keep_simd::<u8x16>(single_filter, &single_cr, true, &mut cr_ptr)
        };
        assert_eq!(consumed, None);
        assert_eq!(cr_ptr, base);

        let mut single_delim = vec![b'a'; 130];
        single_delim.push(b'#');
        single_delim.extend_from_slice(&[b'b'; 140]);
        let mut dil_out = vec![0u8; single_delim.len() + 64];
        let mut dil_ptr = dil_out.as_mut_ptr();
        let base = dil_ptr;
        let consumed = unsafe {
            try_process_clean_keep_simd::<u8x16>(single_filter, &single_delim, true, &mut dil_ptr)
        };
        assert_eq!(consumed, None);
        assert_eq!(dil_ptr, base);

        // Actual delimiter crossing the 16-lane block boundary bails without writing.
        let mut hit = vec![b'k'; 63];
        hit.extend_from_slice(b"<!-- comment\n");
        let filter_hit = CleanKeepFilter::line_only(DelimiterSearcher::new(b"<!--"));
        let mut out_hit = vec![0u8; hit.len() + 64];
        let mut out_ptr = out_hit.as_mut_ptr();
        let base = out_ptr;
        let consumed =
            unsafe { try_process_clean_keep_simd::<u8x16>(filter_hit, &hit, true, &mut out_ptr) };
        assert_eq!(consumed, None);
        assert_eq!(out_ptr, base);
    }

    #[test]
    fn test_multi_eof_partial_delimiter_followed_by_line() {
        let mut stripper = CommentStripper::new(b"<!--", EmptyLineMode::Remove);
        let input = b"a <\nb";
        let mut out = Vec::new();
        let consumed = stripper.process_chunk(input, true, &mut out);
        assert_eq!(consumed, input.len());
        assert_eq!(std::str::from_utf8(&out).unwrap(), "a <\nb\n");
    }

    #[test]
    fn test_simd_block_boundaries_delimiters_and_crlf() {
        for pad in [14, 15, 16, 30, 31, 32, 62, 63, 64, 65, 127, 128] {
            for delim in [&b"#"[..], &b"//"[..], &b"/*"[..], &b"<!--"[..]] {
                for mode in [
                    EmptyLineMode::Remove,
                    EmptyLineMode::Keep,
                    EmptyLineMode::Squeeze,
                ] {
                    let mut input = vec![b'a'; pad];
                    input.extend_from_slice(b" ");
                    input.extend_from_slice(delim);
                    input.extend_from_slice(b" cmt\r\n");
                    input.extend_from_slice(&vec![b'b'; pad]);
                    input.extend_from_slice(b"\r\n\n\n   \n");
                    input.extend_from_slice(b"end");

                    let expected = reference_strip(&input, delim, mode);
                    let mut stripper = CommentStripper::new(delim, mode);
                    let mut out = Vec::new();
                    let consumed = stripper.process_chunk(&input, true, &mut out);
                    assert_eq!(consumed, input.len());
                    assert_eq!(out, expected, "pad={pad} delim={delim:?} mode={mode:?}");
                }
            }
        }
    }

    #[test]
    fn test_control_chars_not_blank() {
        let mut input = vec![b' '; 70];
        input[35] = 0x0b;
        input.push(b'\n');
        input.extend_from_slice(b"   \x00  \n");

        let mut stripper = CommentStripper::new(b"#", EmptyLineMode::Remove);
        let mut out = Vec::new();
        stripper.process_chunk(&input, true, &mut out);
        assert_eq!(out, input);
    }

    #[test]
    fn test_exhaustive_pseudorandom_against_reference() {
        let alphabet: &[u8] = b"a /#<!-\t\r\n\n\n   \x0b\x0c";
        let mut state: u64 = 0xdead_beef_cafe_babe;
        let mut next_usize = |bound: usize| -> usize {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            usize::try_from(state % (bound as u64)).unwrap()
        };

        for case in 0..120 {
            let len = next_usize(400);
            let mut input = Vec::with_capacity(len);
            for _ in 0..len {
                input.push(alphabet[next_usize(alphabet.len())]);
            }

            for delim in [&b"#"[..], &b"//"[..], &b"/*"[..], &b"<!--"[..]] {
                for mode in [
                    EmptyLineMode::Remove,
                    EmptyLineMode::Keep,
                    EmptyLineMode::Squeeze,
                ] {
                    let expected = reference_strip(&input, delim, mode);

                    let mut stripper = CommentStripper::new(delim, mode);
                    let mut out = Vec::new();
                    let consumed = stripper.process_chunk(&input, true, &mut out);
                    assert_eq!(consumed, input.len());
                    assert_eq!(out, expected, "case={case} delim={delim:?} mode={mode:?}");

                    let chunk_size = [7, 17, 64, 71][case % 4];
                    let mut stripper_c = CommentStripper::new(delim, mode);
                    let mut out_c = Vec::new();
                    let mut buf = Vec::new();
                    let mut off = 0;
                    while off < input.len() {
                        let end = (off + chunk_size).min(input.len());
                        buf.extend_from_slice(&input[off..end]);
                        off = end;
                        let is_eof = off == input.len();
                        let c = stripper_c.process_chunk(&buf, is_eof, &mut out_c);
                        let rem = buf.len() - c;
                        buf.copy_within(c.., 0);
                        buf.truncate(rem);
                    }
                    assert_eq!(
                        out_c, expected,
                        "chunked case={case} size={chunk_size} delim={delim:?} mode={mode:?}"
                    );
                }
            }
        }
    }

    fn assert_backend_output(
        name: &str,
        input: &[u8],
        expected: &[u8],
        run: impl FnOnce(&mut *mut u8) -> usize,
    ) {
        let mut out = Vec::with_capacity(input.len() + 64);
        let mut out_ptr = out.as_mut_ptr();
        let consumed = run(&mut out_ptr);
        unsafe {
            out.set_len(out_ptr.offset_from_unsigned(out.as_ptr()));
        }
        assert_eq!(consumed, input.len(), "{name}: consumed mismatch");
        assert_eq!(out, expected, "{name}: output mismatch");
    }

    fn squeeze_boundary_test_cases() -> Vec<Vec<u8>> {
        let mut cases = Vec::new();
        let mut dense = Vec::new();
        for _ in 0..40 {
            dense.extend_from_slice(b"let val = 42;\n\n\n\n\n");
        }
        cases.push(dense);

        let mut single_blanks = Vec::new();
        for _ in 0..30 {
            single_blanks.extend_from_slice(b"fn item() { do_work(); }\n\n");
        }
        cases.push(single_blanks);

        for lead in [0usize, 1, 2, 15, 16, 31, 32, 62, 63, 64] {
            let mut v = vec![b'x'; lead];
            v.extend_from_slice(b"\n\n\n\n");
            v.extend_from_slice(&[b'y'; 63]);
            v.extend_from_slice(b"\n\n");
            v.extend_from_slice(b"   \n\n\n");
            v.extend_from_slice(b"tail");
            cases.push(v);
        }

        cases.push(vec![b'\n'; 135]);
        cases
    }

    fn assert_backend_case(
        name: &str,
        mode: EmptyLineMode,
        input: &[u8],
        expected: &[u8],
        run_remove: impl FnOnce(&mut bool, &mut *mut u8) -> usize,
        run_squeeze: impl FnOnce(&mut bool, &mut *mut u8) -> usize,
    ) {
        let mut ce = false;
        assert_backend_output(name, input, expected, |p| match mode {
            EmptyLineMode::Remove => run_remove(&mut ce, p),
            EmptyLineMode::Squeeze => run_squeeze(&mut ce, p),
            EmptyLineMode::Keep => unreachable!(),
        });
    }

    #[test]
    fn test_squeeze_and_remove_all_backends_and_boundaries() {
        for (i, input) in squeeze_boundary_test_cases().iter().enumerate() {
            for mode in [EmptyLineMode::Remove, EmptyLineMode::Squeeze] {
                let expected = reference_strip(input, b"#", mode);

                let mut stripper = CommentStripper::new(b"#", mode);
                let mut out = Vec::new();
                assert_eq!(stripper.process_chunk(input, true, &mut out), input.len());
                assert_eq!(out, expected, "dispatch case={i} mode={mode:?}");

                assert_backend_case(
                    &format!("u8x16 case={i} mode={mode:?}"),
                    mode,
                    input,
                    &expected,
                    |ce, p| unsafe {
                        process_simd::<u8x16, Remove, _>(SingleDelim(b'#'), ce, input, true, p)
                    },
                    |ce, p| unsafe {
                        process_simd::<u8x16, Squeeze, _>(SingleDelim(b'#'), ce, input, true, p)
                    },
                );

                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                {
                    if std::arch::is_x86_feature_detected!("avx2") {
                        assert_backend_case(
                            &format!("avx2 case={i} mode={mode:?}"),
                            mode,
                            input,
                            &expected,
                            |ce, p| unsafe {
                                process_avx2::<Remove, _>(SingleDelim(b'#'), ce, input, true, p)
                            },
                            |ce, p| unsafe {
                                process_avx2::<Squeeze, _>(SingleDelim(b'#'), ce, input, true, p)
                            },
                        );
                    }
                    if std::arch::is_x86_feature_detected!("avx512bw") {
                        assert_backend_case(
                            &format!("avx512bw case={i} mode={mode:?}"),
                            mode,
                            input,
                            &expected,
                            |ce, p| unsafe {
                                process_avx512::<Remove, _>(SingleDelim(b'#'), ce, input, true, p)
                            },
                            |ce, p| unsafe {
                                process_avx512::<Squeeze, _>(SingleDelim(b'#'), ce, input, true, p)
                            },
                        );
                        if std::arch::is_x86_feature_detected!("avx512vbmi2") {
                            assert_backend_case(
                                &format!("avx512vbmi2 case={i} mode={mode:?}"),
                                mode,
                                input,
                                &expected,
                                |ce, p| unsafe {
                                    process_avx512_vbmi2::<Remove, _>(
                                        SingleDelim(b'#'),
                                        ce,
                                        input,
                                        true,
                                        p,
                                    )
                                },
                                |ce, p| unsafe {
                                    process_avx512_vbmi2::<Squeeze, _>(
                                        SingleDelim(b'#'),
                                        ce,
                                        input,
                                        true,
                                        p,
                                    )
                                },
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "newline")]
    fn test_new_rejects_lf_delimiter() {
        let _ = CommentStripper::new(b"\n", EmptyLineMode::Remove);
    }

    #[test]
    #[should_panic(expected = "newline")]
    fn test_new_rejects_embedded_cr_delimiter() {
        let _ = CommentStripper::new(b"a\rb", EmptyLineMode::Remove);
    }

    #[test]
    fn test_squeeze_resets_state_after_eof() {
        let mut stripper = CommentStripper::new(b"#", EmptyLineMode::Squeeze);
        let mut out1 = Vec::new();
        stripper.process_chunk(b"code\n\n\n", true, &mut out1);
        assert_eq!(out1, b"code\n\n");

        // Reusing the same stripper for a new stream must preserve its leading blank line.
        let mut out2 = Vec::new();
        stripper.process_chunk(b"\n\ncode2\n", true, &mut out2);
        assert_eq!(out2, b"\ncode2\n");

        // Empty EOF chunk also resets squeeze state from a prior non-EOF chunk.
        let mut out3 = Vec::new();
        stripper.process_chunk(b"a\n\n", false, &mut out3);
        stripper.process_chunk(b"", true, &mut out3);
        let mut out4 = Vec::new();
        stripper.process_chunk(b"\nb\n", true, &mut out4);
        assert_eq!(out4, b"\nb\n");
    }

    #[test]
    fn test_utf8_and_high_bytes_preserved() {
        let mut input = Vec::new();
        input.extend_from_slice("café = 1 # коммент\n".as_bytes());
        input.extend_from_slice(&[0x80, 0xFE, 0xFF, b'\n']);
        input.extend_from_slice("   日本語   \n\n\n🚀\n".as_bytes());

        for mode in [
            EmptyLineMode::Remove,
            EmptyLineMode::Keep,
            EmptyLineMode::Squeeze,
        ] {
            let expected = reference_strip(&input, b"#", mode);
            let mut stripper = CommentStripper::new(b"#", mode);
            let mut out = Vec::new();
            let consumed = stripper.process_chunk(&input, true, &mut out);
            assert_eq!(consumed, input.len());
            assert_eq!(out, expected, "mode={mode:?}");
        }
    }

    #[test]
    fn test_very_long_delimiter_spans_multiple_blocks() {
        let delim = vec![b'!'; 80];
        let mut input = Vec::new();
        input.extend_from_slice(b"keep_1 ");
        input.extend_from_slice(&delim);
        input.extend_from_slice(b" comment_tail\n");
        input.extend_from_slice(&delim);
        input.extend_from_slice(b"\nkeep_2\n");
        input.extend_from_slice(b"near_match ");
        input.extend_from_slice(&delim[..79]);
        input.extend_from_slice(b"\n");

        for mode in [
            EmptyLineMode::Remove,
            EmptyLineMode::Keep,
            EmptyLineMode::Squeeze,
        ] {
            let expected = reference_strip(&input, &delim, mode);
            let mut stripper = CommentStripper::new(&delim, mode);
            let mut out = Vec::new();
            let consumed = stripper.process_chunk(&input, true, &mut out);
            assert_eq!(consumed, input.len());
            assert_eq!(out, expected, "mode={mode:?}");
        }
    }

    #[test]
    fn test_long_newline_free_blocks_and_mixed_crlf_empty_runs() {
        let mut input = Vec::new();
        // >192-byte all-spaces blank line (exercises `nl_mask == 0` with `line_non_ws == false`)
        input.extend(std::iter::repeat_n(b' ', 210));
        input.push(b'\n');
        // >192-byte code line (exercises `nl_mask == 0` with `line_non_ws == true`)
        input.extend(std::iter::repeat_n(b'x', 210));
        input.extend_from_slice(b"\r\n\n\n\r\n\n");
        // CRLF split exactly across 64-byte boundary (`\r` at 63, `\n` at 64)
        let pad = 63 - (input.len() % 64);
        input.extend(std::iter::repeat_n(b'y', pad));
        input.extend_from_slice(b"\r\n\n\r\n");
        // Short 1..31 byte tail without wild-copy source slack (exercises `copy_lt32_cold`)
        input.extend_from_slice(b"end_tail");

        for mode in [
            EmptyLineMode::Remove,
            EmptyLineMode::Keep,
            EmptyLineMode::Squeeze,
        ] {
            let expected = reference_strip(&input, b"#", mode);
            let mut stripper = CommentStripper::new(b"#", mode);
            let mut out = Vec::new();
            let consumed = stripper.process_chunk(&input, true, &mut out);
            assert_eq!(consumed, input.len());
            assert_eq!(out, expected, "mode={mode:?}");
        }
    }

    fn reference_keep_comments(input: &[u8], mode: EmptyLineMode) -> Vec<u8> {
        let mut out = Vec::new();
        let mut consecutive_empty = false;
        let mut pos = 0;

        while pos < input.len() {
            let nl = input[pos..]
                .iter()
                .position(|&b| b == b'\n')
                .map_or(input.len(), |i| pos + i);
            let mut line = &input[pos..nl];
            pos = if nl < input.len() {
                nl + 1
            } else {
                input.len()
            };

            if let Some(stripped) = line.strip_suffix(b"\r") {
                line = stripped;
            }

            match mode {
                EmptyLineMode::Keep => {
                    out.extend_from_slice(line);
                    out.push(b'\n');
                }
                EmptyLineMode::Remove => {
                    if !is_blank(line) {
                        out.extend_from_slice(line);
                        out.push(b'\n');
                    }
                }
                EmptyLineMode::Squeeze => {
                    if !is_blank(line) {
                        consecutive_empty = false;
                        out.extend_from_slice(line);
                        out.push(b'\n');
                    } else if !consecutive_empty {
                        consecutive_empty = true;
                        out.push(b'\n');
                    }
                }
            }
        }

        out
    }

    #[test]
    fn test_keep_comments_oracle_and_streaming() {
        let mut multi_block = Vec::new();
        multi_block.extend_from_slice(b"# Heading 1\n\n\n   \t\x0c\n");
        multi_block.extend_from_slice(b"// keep slash comment\r\n\r\n\r\n");
        multi_block.extend_from_slice(b"/* keep block */ -- keep sql\n");
        multi_block.extend_from_slice(b"\x01\n\0\na\0b\n");
        // >256 bytes of mixed blank runs and long lines to exercise SIMD compaction & clean-block paths
        multi_block.extend(std::iter::repeat_n(b'a', 140));
        multi_block.extend_from_slice(b"\n\n\n\n\n\n\n\n\n\n");
        multi_block.extend(std::iter::repeat_n(b' ', 100));
        multi_block.extend_from_slice(b"\n");
        multi_block.extend_from_slice(b"tail without newline\r");

        let cases: &[&[u8]] = &[
            b"",
            b"\n",
            b"\n\n\n",
            b"   \t\x0c\n\n",
            b"\x01\n\0\na\0b\n",
            b"# keep\n// keep\n/* keep */\n-- keep\n",
            b"line 1\r\n\r\n\r\nline 2\r\n",
            b"lone cr at eof\r",
            b"no newline at eof",
            &multi_block,
        ];

        for &input in cases {
            for mode in [
                EmptyLineMode::Remove,
                EmptyLineMode::Keep,
                EmptyLineMode::Squeeze,
            ] {
                let expected = reference_keep_comments(input, mode);

                // Single-chunk EOF
                let mut stripper = CommentStripper::keep_comments(mode);
                let mut out = Vec::new();
                let consumed = stripper.process_chunk(input, true, &mut out);
                assert_eq!(consumed, input.len());
                assert_eq!(out, expected, "mode={mode:?}, len={}", input.len());

                // Reuse after EOF
                let mut out2 = Vec::new();
                let consumed2 = stripper.process_chunk(input, true, &mut out2);
                assert_eq!(consumed2, input.len());
                assert_eq!(out2, expected, "reuse mode={mode:?}, len={}", input.len());
            }
        }

        // Streaming across arbitrary chunk sizes
        for mode in [
            EmptyLineMode::Remove,
            EmptyLineMode::Keep,
            EmptyLineMode::Squeeze,
        ] {
            let expected = reference_keep_comments(&multi_block, mode);
            for cs in [1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128] {
                let mut stripper = CommentStripper::keep_comments(mode);
                let out = run_chunked_chunks(&multi_block, cs, |buf, eof, out| {
                    stripper.process_chunk(buf, eof, out)
                });
                assert_eq!(out, expected, "stream mode={mode:?}, cs={cs}");
            }
        }
    }
}
