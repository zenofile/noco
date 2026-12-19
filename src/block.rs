// SPDX-License-Identifier: MIT

//! Multi-line block comment stripping engine (`-b`/`--block` and `--nested`).
//!
//! Uses the same 64/32/16-byte `SimdBlock` outer loop as the line-only engine when
//! outside a block comment, and switches to pure SIMD substring search (`close.find_in`
//! for non-nested, or SIMD `open | close` scanning for `--nested`) while inside a block
//! comment with zero newline scanning in all empty-line modes.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::engine::{Avx2Block, Avx512Vbmi2};
use crate::engine::{
    BaselineBlock, CleanKeepFilter, DelimiterSearcher, EmptyLineMode, Keep, MatchStatus, Mode,
    Remove, ScanState, SimdBlock, Squeeze, finish_comment_in_block, finish_comment_in_tail,
    flush_range, handle_general_newline, handle_tail_eof, handle_tail_newline,
    match_searcher_prepared, match_shared_first_byte_pair, match_two_byte_prefix,
    match_two_second_bytes, scan_comment_next_blocks, trim_trailing_ascii_whitespace,
    try_process_clean_keep_chunk, try_skip_clean_block, update_open_line_non_ws, verify_searcher,
};
use core::hint::unlikely;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use std::simd::prelude::u8x64;

/// Configuration for multi-line block comment delimiters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockDelimiter<'a> {
    /// Opening delimiter bytes (e.g. `b"/*"`).
    pub open: &'a [u8],
    /// Closing delimiter bytes (e.g. `b"*/"`).
    pub close: &'a [u8],
    /// Whether nested block comments are tracked (`--nested`).
    pub nested: bool,
}

/// Streaming state for block-comment (and combined line + block) stripping.
pub(crate) struct BlockStripper<'a> {
    line_delim: Option<DelimiterSearcher<'a>>,
    open: DelimiterSearcher<'a>,
    close: DelimiterSearcher<'a>,
    nested: bool,
    block_depth: usize,
    line_had_block: bool,
    pending_line: Vec<u8>,
}

impl<'a> BlockStripper<'a> {
    /// Creates a new `BlockStripper`.
    ///
    /// # Panics
    /// Panics if any delimiter is empty or contains `\n`/`\r`, if `block.nested` is `true`
    /// with `block.open == block.close`, or if `line_delimiter == Some(block.open)`.
    #[must_use]
    pub(crate) fn new(line_delimiter: Option<&'a [u8]>, block: BlockDelimiter<'a>) -> Self {
        assert!(
            !block.open.is_empty() && !block.close.is_empty(),
            "block comment delimiter cannot be empty"
        );
        assert!(
            !block.open.contains(&b'\n')
                && !block.open.contains(&b'\r')
                && !block.close.contains(&b'\n')
                && !block.close.contains(&b'\r'),
            "block comment delimiter cannot contain newline characters"
        );
        assert!(
            !(block.nested && block.open == block.close),
            "nested block comments require distinct opening and closing delimiters"
        );
        let line_delim = line_delimiter.map(|delim| {
            assert!(!delim.is_empty(), "comment delimiter cannot be empty");
            assert!(
                !delim.contains(&b'\n') && !delim.contains(&b'\r'),
                "comment delimiter cannot contain newline characters"
            );
            assert!(
                delim != block.open,
                "line comment delimiter and block opening delimiter cannot be identical"
            );
            DelimiterSearcher::new(delim)
        });
        Self {
            line_delim,
            open: DelimiterSearcher::new(block.open),
            close: DelimiterSearcher::new(block.close),
            nested: block.nested,
            block_depth: 0,
            line_had_block: false,
            pending_line: Vec::new(),
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub(crate) const fn in_block_comment(&self) -> bool {
        self.block_depth > 0
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub(crate) const fn open_first_byte(&self) -> u8 {
        self.open.first_byte()
    }

    #[must_use]
    pub(crate) const fn line_delimiter_first_byte(&self) -> Option<u8> {
        match self.line_delim {
            Some(searcher) => Some(searcher.first_byte()),
            None => None,
        }
    }

    #[must_use]
    pub(crate) fn ends_with_open_prefix(&self, buf: &[u8]) -> bool {
        let open_len = self.open.delimiter_len();
        if open_len <= 1 || buf.is_empty() {
            return false;
        }
        let max_k = (open_len - 1).min(buf.len());
        match self.open {
            DelimiterSearcher::Single(_) => false,
            DelimiterSearcher::Two(b0, _) => buf[buf.len() - 1] == b0,
            DelimiterSearcher::Multi(needle) => {
                (1..=max_k).any(|k| buf[buf.len() - k..] == needle[..k])
            }
        }
    }

    /// Processes a chunk of input bytes into `out`, returning the number of bytes consumed.
    #[inline]
    pub(crate) fn process_chunk(
        &mut self,
        chunk: &[u8],
        is_eof: bool,
        out: &mut Vec<u8>,
        empty_mode: EmptyLineMode,
        consecutive_empty: &mut bool,
    ) -> usize {
        if unlikely(chunk.is_empty()) {
            if is_eof {
                if self.block_depth > 0 || self.line_had_block {
                    let trimmed = trim_trailing_ascii_whitespace(&self.pending_line);
                    if !trimmed.is_empty() {
                        out.reserve(trimmed.len() + 1);
                        out.extend_from_slice(trimmed);
                        out.push(b'\n');
                    }
                }
                self.block_depth = 0;
                self.line_had_block = false;
                self.pending_line.clear();
                *consecutive_empty = false;
            }
            return 0;
        }

        // Reserve space for any stashed opening-line prefix + chunk + 64 bytes slack
        // so wild copies and SIMD compaction stores stay strictly in bounds.
        out.reserve(self.pending_line.len() + chunk.len() + 64);
        let out_base = out.as_mut_ptr();
        // SAFETY: `out` has capacity for at least `out.len() + pending_line.len() + chunk.len() + 64`.
        let mut out_ptr = unsafe { out_base.add(out.len()) };

        // Fused single-pass fast path for Keep mode when outside any block comment and no
        // block opener, line delimiter, or CR appears in the chunk. On the first event the
        // scanner bails without writing so the general path handles the chunk unchanged.
        if empty_mode == EmptyLineMode::Keep
            && self.block_depth == 0
            && !self.line_had_block
            && self.pending_line.is_empty()
        {
            let filter = CleanKeepFilter::block(self.line_delim, self.open);
            // SAFETY: `out_ptr` has reserved capacity for `pending_line.len() + chunk.len() + 64`
            // bytes and `pending_line` is empty.
            if let Some(consumed) =
                unsafe { try_process_clean_keep_chunk(filter, chunk, is_eof, &mut out_ptr) }
            {
                // SAFETY: All bytes up to `out_ptr` are initialized.
                unsafe {
                    out.set_len(out_ptr.offset_from_unsigned(out_base));
                }
                return consumed;
            }
        }

        // SAFETY: `out_ptr` has reserved capacity for `pending_line.len() + chunk.len() + 64` bytes.
        let consumed = unsafe {
            self.dispatch_by_mode(chunk, is_eof, empty_mode, consecutive_empty, &mut out_ptr)
        };

        if unlikely(is_eof) {
            self.block_depth = 0;
            self.line_had_block = false;
            self.pending_line.clear();
            *consecutive_empty = false;
        }

        // SAFETY: All bytes from original len to `out_ptr` were written with initialized `u8` data.
        unsafe {
            out.set_len(out_ptr.offset_from_unsigned(out_base));
        }

        consumed
    }

    /// # Safety
    /// `*out_ptr` must have reserved capacity for at least `self.pending_line.len() + chunk.len() + 64` bytes.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn dispatch_by_mode(
        &mut self,
        chunk: &[u8],
        is_eof: bool,
        empty_mode: EmptyLineMode,
        ce: &mut bool,
        out_ptr: &mut *mut u8,
    ) -> usize {
        let open = self.open;
        let line_delim = self.line_delim;
        // SAFETY: caller guarantees `*out_ptr` capacity.
        unsafe {
            match (line_delim, open) {
                (None, DelimiterSearcher::Two(o0, o1)) => dispatch_empty_mode(
                    BlockOnlyTwo(o0, o1),
                    self,
                    empty_mode,
                    ce,
                    (chunk, is_eof, out_ptr),
                ),
                (None, _) => dispatch_empty_mode(
                    BlockOnlyMatcher(open),
                    self,
                    empty_mode,
                    ce,
                    (chunk, is_eof, out_ptr),
                ),
                (Some(DelimiterSearcher::Two(l0, l1)), DelimiterSearcher::Two(o0, o1)) => {
                    dispatch_empty_mode(
                        LineTwoBlockTwo {
                            line: (l0, l1),
                            open: (o0, o1),
                        },
                        self,
                        empty_mode,
                        ce,
                        (chunk, is_eof, out_ptr),
                    )
                }
                (Some(line), _) => dispatch_empty_mode(
                    LineAndBlockMatcher { line, open },
                    self,
                    empty_mode,
                    ce,
                    (chunk, is_eof, out_ptr),
                ),
            }
        }
    }
}

/// # Safety
/// `*out_ptr` must have reserved capacity for at least `stripper.pending_line.len() + chunk.len() + 64` bytes.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn dispatch_empty_mode<B: BlockEventMatcher>(
    matcher: B,
    stripper: &mut BlockStripper<'_>,
    empty_mode: EmptyLineMode,
    ce: &mut bool,
    (chunk, is_eof, out_ptr): (&[u8], bool, &mut *mut u8),
) -> usize {
    // SAFETY: caller guarantees `*out_ptr` capacity.
    unsafe {
        match empty_mode {
            EmptyLineMode::Remove => {
                dispatch_block_process::<Remove, B>(matcher, stripper, ce, chunk, is_eof, out_ptr)
            }
            EmptyLineMode::Keep => {
                dispatch_block_process::<Keep, B>(matcher, stripper, ce, chunk, is_eof, out_ptr)
            }
            EmptyLineMode::Squeeze => {
                dispatch_block_process::<Squeeze, B>(matcher, stripper, ce, chunk, is_eof, out_ptr)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Delimiter verification & event matching
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct PreparedSearcher<V: SimdBlock> {
    v0: V,
    v1: V,
}

impl<V: SimdBlock> PreparedSearcher<V> {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn new(searcher: DelimiterSearcher<'_>) -> Self {
        let b0 = searcher.first_byte();
        let b1 = searcher.second_byte().unwrap_or(b0);
        Self {
            v0: V::splat(b0),
            v1: V::splat(b1),
        }
    }
}

/// Returns a bitmask of candidate start positions for `searcher` in `v`, using 2-byte
/// prefix filtering whenever `searcher.delimiter_len() >= 2`.
///
/// # Safety
/// `block_start + V::LANES <= chunk.len()`.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn match_searcher_block<V: SimdBlock>(
    searcher: DelimiterSearcher<'_>,
    prep: PreparedSearcher<V>,
    v: V,
    chunk: &[u8],
    block_start: usize,
) -> u64 {
    // SAFETY: caller guarantees `block_start + V::LANES <= chunk.len()`.
    unsafe { match_searcher_prepared(searcher, (prep.v0, prep.v1), v, chunk, block_start) }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PairMatch {
    First(usize),
    Second(usize),
    Incomplete,
    None,
}

/// Classifies two competing delimiters at `pos` with longest-match tie-breaking.
/// If the longer delimiter is `Incomplete` at chunk end, waits for more bytes instead of
/// prematurely accepting the shorter match.
#[inline(always)]
#[allow(clippy::inline_always)]
fn classify_pair(
    first: DelimiterSearcher<'_>,
    second: DelimiterSearcher<'_>,
    chunk: &[u8],
    pos: usize,
    is_eof: bool,
) -> PairMatch {
    let s1 = verify_searcher(first, chunk, pos, is_eof);
    let s2 = verify_searcher(second, chunk, pos, is_eof);
    let l1 = first.delimiter_len();
    let l2 = second.delimiter_len();

    match (s1, s2) {
        (MatchStatus::Match, MatchStatus::Match) => {
            if l1 >= l2 {
                PairMatch::First(l1)
            } else {
                PairMatch::Second(l2)
            }
        }
        (MatchStatus::Match, MatchStatus::Incomplete) => {
            if l2 > l1 {
                PairMatch::Incomplete
            } else {
                PairMatch::First(l1)
            }
        }
        (MatchStatus::Incomplete, MatchStatus::Match) => {
            if l1 > l2 {
                PairMatch::Incomplete
            } else {
                PairMatch::Second(l2)
            }
        }
        (MatchStatus::Incomplete, _) | (_, MatchStatus::Incomplete) => PairMatch::Incomplete,
        (MatchStatus::Match, MatchStatus::NoMatch) => PairMatch::First(l1),
        (MatchStatus::NoMatch, MatchStatus::Match) => PairMatch::Second(l2),
        (MatchStatus::NoMatch, MatchStatus::NoMatch) => PairMatch::None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockEvent {
    NoMatch,
    Incomplete,
    LineComment(usize),
    BlockOpen(usize),
}

trait BlockEventMatcher: Copy {
    type Prepared<V: SimdBlock>: Copy;
    /// `true` when `match_block` produces exact `(line_mask, open_mask)` bitmasks that need
    /// no per-candidate `classify` verification inside the SIMD block loops.
    const EXACT: bool;

    fn prepare<V: SimdBlock>(self) -> Self::Prepared<V>;

    /// Maximum suffix length (`max_delim_len - 1`) that could form an incomplete match at chunk end.
    fn max_tail_len(self) -> usize;

    fn open_len(self) -> usize;
    fn line_len(self) -> usize;

    /// Returns `(line_mask, open_mask)` candidate start bitmasks in `v`.
    ///
    /// # Safety
    /// `block_start + V::LANES <= chunk.len()`.
    unsafe fn match_block<V: SimdBlock>(
        self,
        prepared: Self::Prepared<V>,
        v: V,
        chunk: &[u8],
        block_start: usize,
    ) -> (u64, u64);

    /// Classifies the candidate at `pos` with longest-match tie-breaking.
    fn classify(self, chunk: &[u8], pos: usize, is_eof: bool) -> BlockEvent;

    /// Finds the next `\n` or candidate delimiter start byte in `chunk[scan..]` using `V`.
    ///
    /// # Safety
    /// Caller must be executing under the target features required by `V`.
    unsafe fn find_next_nl_or_event<V: SimdBlock>(
        self,
        chunk: &[u8],
        scan: usize,
    ) -> Option<(usize, bool)>;
}

/// Specialized exact matcher for 2-byte block-only delimiters (e.g. `/*`).
#[derive(Clone, Copy)]
struct BlockOnlyTwo(u8, u8);

impl BlockEventMatcher for BlockOnlyTwo {
    type Prepared<V: SimdBlock> = (V, V);
    const EXACT: bool = true;

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn prepare<V: SimdBlock>(self) -> (V, V) {
        (V::splat(self.0), V::splat(self.1))
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn max_tail_len(self) -> usize {
        1
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn open_len(self) -> usize {
        2
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn line_len(self) -> usize {
        0
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn match_block<V: SimdBlock>(
        self,
        prepared: (V, V),
        v: V,
        chunk: &[u8],
        block_start: usize,
    ) -> (u64, u64) {
        // SAFETY: caller guarantees `block_start + V::LANES <= chunk.len()`.
        (0, unsafe {
            match_two_byte_prefix(self.0, self.1, prepared, v, chunk, block_start)
        })
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn classify(self, chunk: &[u8], pos: usize, is_eof: bool) -> BlockEvent {
        match verify_searcher(DelimiterSearcher::Two(self.0, self.1), chunk, pos, is_eof) {
            MatchStatus::Match => BlockEvent::BlockOpen(2),
            MatchStatus::NoMatch => BlockEvent::NoMatch,
            MatchStatus::Incomplete => BlockEvent::Incomplete,
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn find_next_nl_or_event<V: SimdBlock>(
        self,
        chunk: &[u8],
        scan: usize,
    ) -> Option<(usize, bool)> {
        // SAFETY: `scan <= chunk.len()` and caller guarantees `V`'s target features.
        let sub = unsafe { chunk.get_unchecked(scan..) };
        let (rel, byte) = unsafe { V::find_byte2(b'\n', self.0, sub) }?;
        Some((scan + rel, byte == b'\n'))
    }
}

/// Specialized exact matcher for 2-byte line + 2-byte block delimiters (e.g. `//` + `/*`).
#[derive(Clone, Copy)]
struct LineTwoBlockTwo {
    line: (u8, u8),
    open: (u8, u8),
}

impl BlockEventMatcher for LineTwoBlockTwo {
    type Prepared<V: SimdBlock> = ((V, V), (V, V));
    const EXACT: bool = true;

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn prepare<V: SimdBlock>(self) -> ((V, V), (V, V)) {
        (
            (V::splat(self.line.0), V::splat(self.line.1)),
            (V::splat(self.open.0), V::splat(self.open.1)),
        )
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn max_tail_len(self) -> usize {
        1
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn open_len(self) -> usize {
        2
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn line_len(self) -> usize {
        2
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn match_block<V: SimdBlock>(
        self,
        prepared: ((V, V), (V, V)),
        v: V,
        chunk: &[u8],
        block_start: usize,
    ) -> (u64, u64) {
        let ((vl0, vl1), (vo0, vo1)) = prepared;
        if self.line.0 == self.open.0 {
            let b0_mask = v.eq_mask_sparse(vl0);
            if b0_mask == 0 {
                return (0, 0);
            }
            // SAFETY: caller guarantees `block_start + V::LANES <= chunk.len()`.
            return unsafe {
                match_two_second_bytes(
                    self.line.0,
                    (self.line.1, self.open.1),
                    (vl1, vo1),
                    b0_mask,
                    v,
                    chunk,
                    block_start,
                )
            };
        }
        // SAFETY: caller guarantees `block_start + V::LANES <= chunk.len()`.
        unsafe {
            (
                match_two_byte_prefix(self.line.0, self.line.1, (vl0, vl1), v, chunk, block_start),
                match_two_byte_prefix(self.open.0, self.open.1, (vo0, vo1), v, chunk, block_start),
            )
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn classify(self, chunk: &[u8], pos: usize, is_eof: bool) -> BlockEvent {
        match classify_pair(
            DelimiterSearcher::Two(self.open.0, self.open.1),
            DelimiterSearcher::Two(self.line.0, self.line.1),
            chunk,
            pos,
            is_eof,
        ) {
            PairMatch::First(n) => BlockEvent::BlockOpen(n),
            PairMatch::Second(n) => BlockEvent::LineComment(n),
            PairMatch::Incomplete => BlockEvent::Incomplete,
            PairMatch::None => BlockEvent::NoMatch,
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn find_next_nl_or_event<V: SimdBlock>(
        self,
        chunk: &[u8],
        scan: usize,
    ) -> Option<(usize, bool)> {
        // SAFETY: `scan <= chunk.len()` and caller guarantees `V`'s target features.
        unsafe { find_next_nl_or_two::<V>(chunk, scan, self.line.0, self.open.0) }
    }
}

/// Finds the earliest `\n`, `b_line`, or `b_open` in `chunk[scan..]`.
///
/// # Safety
/// `scan <= chunk.len()` and caller must be executing under `V`'s target features.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn find_next_nl_or_two<V: SimdBlock>(
    chunk: &[u8],
    scan: usize,
    b_line: u8,
    b_open: u8,
) -> Option<(usize, bool)> {
    // SAFETY: `scan <= chunk.len()` and caller guarantees `V`'s target features.
    let sub = unsafe { chunk.get_unchecked(scan..) };
    if b_line == b_open {
        let (rel, byte) = unsafe { V::find_byte2(b'\n', b_open, sub) }?;
        return Some((scan + rel, byte == b'\n'));
    }
    match unsafe { V::find_byte2(b'\n', b_open, sub) } {
        Some((rel, byte)) => {
            // SAFETY: `rel <= sub.len()`.
            unsafe { V::find_byte(b_line, sub.get_unchecked(..rel)) }.map_or_else(
                || Some((scan + rel, byte == b'\n')),
                |rel_line| Some((scan + rel_line, false)),
            )
        }
        None => unsafe { V::find_byte(b_line, sub) }.map(|rel_line| (scan + rel_line, false)),
    }
}

#[derive(Clone, Copy)]
struct BlockOnlyMatcher<'a>(DelimiterSearcher<'a>);

impl BlockEventMatcher for BlockOnlyMatcher<'_> {
    type Prepared<V: SimdBlock> = PreparedSearcher<V>;
    const EXACT: bool = false;

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn prepare<V: SimdBlock>(self) -> PreparedSearcher<V> {
        PreparedSearcher::new(self.0)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn max_tail_len(self) -> usize {
        self.0.delimiter_len() - 1
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn open_len(self) -> usize {
        self.0.delimiter_len()
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn line_len(self) -> usize {
        0
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn match_block<V: SimdBlock>(
        self,
        prepared: PreparedSearcher<V>,
        v: V,
        chunk: &[u8],
        block_start: usize,
    ) -> (u64, u64) {
        // SAFETY: caller guarantees `block_start + V::LANES <= chunk.len()`.
        (0, unsafe {
            match_searcher_block(self.0, prepared, v, chunk, block_start)
        })
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn classify(self, chunk: &[u8], pos: usize, is_eof: bool) -> BlockEvent {
        match verify_searcher(self.0, chunk, pos, is_eof) {
            MatchStatus::Match => BlockEvent::BlockOpen(self.0.delimiter_len()),
            MatchStatus::NoMatch => BlockEvent::NoMatch,
            MatchStatus::Incomplete => BlockEvent::Incomplete,
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn find_next_nl_or_event<V: SimdBlock>(
        self,
        chunk: &[u8],
        scan: usize,
    ) -> Option<(usize, bool)> {
        // SAFETY: `scan <= chunk.len()` and caller guarantees `V`'s target features.
        let sub = unsafe { chunk.get_unchecked(scan..) };
        let (rel, byte) = unsafe { V::find_byte2(b'\n', self.0.first_byte(), sub) }?;
        Some((scan + rel, byte == b'\n'))
    }
}

#[derive(Clone, Copy)]
struct LineAndBlockMatcher<'a> {
    line: DelimiterSearcher<'a>,
    open: DelimiterSearcher<'a>,
}

impl BlockEventMatcher for LineAndBlockMatcher<'_> {
    type Prepared<V: SimdBlock> = (PreparedSearcher<V>, PreparedSearcher<V>);
    const EXACT: bool = false;

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn prepare<V: SimdBlock>(self) -> (PreparedSearcher<V>, PreparedSearcher<V>) {
        (
            PreparedSearcher::new(self.line),
            PreparedSearcher::new(self.open),
        )
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn max_tail_len(self) -> usize {
        self.line.delimiter_len().max(self.open.delimiter_len()) - 1
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn open_len(self) -> usize {
        self.open.delimiter_len()
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn line_len(self) -> usize {
        self.line.delimiter_len()
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn match_block<V: SimdBlock>(
        self,
        prepared: (PreparedSearcher<V>, PreparedSearcher<V>),
        v: V,
        chunk: &[u8],
        block_start: usize,
    ) -> (u64, u64) {
        let (p_line, p_open) = prepared;
        if self.line.first_byte() == self.open.first_byte() {
            let b0_mask = v.eq_mask_sparse(p_line.v0);
            if b0_mask == 0 {
                return (0, 0);
            }
            // SAFETY: caller guarantees `block_start + V::LANES <= chunk.len()`.
            return unsafe {
                match_shared_first_byte_pair(
                    self.line.first_byte(),
                    (self.line.second_byte(), self.open.second_byte()),
                    (p_line.v1, p_open.v1),
                    b0_mask,
                    v,
                    chunk,
                    block_start,
                )
            };
        }
        // SAFETY: caller guarantees `block_start + V::LANES <= chunk.len()`.
        unsafe {
            (
                match_searcher_block(self.line, p_line, v, chunk, block_start),
                match_searcher_block(self.open, p_open, v, chunk, block_start),
            )
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn classify(self, chunk: &[u8], pos: usize, is_eof: bool) -> BlockEvent {
        match classify_pair(self.open, self.line, chunk, pos, is_eof) {
            PairMatch::First(n) => BlockEvent::BlockOpen(n),
            PairMatch::Second(n) => BlockEvent::LineComment(n),
            PairMatch::Incomplete => BlockEvent::Incomplete,
            PairMatch::None => BlockEvent::NoMatch,
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn find_next_nl_or_event<V: SimdBlock>(
        self,
        chunk: &[u8],
        scan: usize,
    ) -> Option<(usize, bool)> {
        // SAFETY: `scan <= chunk.len()` and caller guarantees `V`'s target features.
        unsafe {
            find_next_nl_or_two::<V>(chunk, scan, self.line.first_byte(), self.open.first_byte())
        }
    }
}

// ---------------------------------------------------------------------------
// Runtime SIMD dispatch
// ---------------------------------------------------------------------------

/// # Safety
/// `*out_ptr` must have reserved capacity for at least `stripper.pending_line.len() + chunk.len() + 64` bytes.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn dispatch_block_process<M: Mode, B: BlockEventMatcher>(
    matcher: B,
    stripper: &mut BlockStripper<'_>,
    consecutive_empty: &mut bool,
    chunk: &[u8],
    is_eof: bool,
    out_ptr: &mut *mut u8,
) -> usize {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx512bw") {
            // Keep mode never compacts, so the VBMI2 backend generates code identical to
            // the AVX-512BW backend; only pay for the extra instantiation in non-Keep modes.
            if !M::IS_KEEP && std::arch::is_x86_feature_detected!("avx512vbmi2") {
                // SAFETY: AVX-512BW + AVX-512VBMI2 verified; caller guarantees out_ptr capacity.
                return unsafe {
                    process_block_avx512_vbmi2::<M, B>(
                        matcher,
                        stripper,
                        consecutive_empty,
                        chunk,
                        is_eof,
                        out_ptr,
                    )
                };
            }
            // SAFETY: AVX-512BW verified; caller guarantees out_ptr capacity.
            return unsafe {
                process_block_avx512::<M, B>(
                    matcher,
                    stripper,
                    consecutive_empty,
                    chunk,
                    is_eof,
                    out_ptr,
                )
            };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified; caller guarantees out_ptr capacity.
            return unsafe {
                process_block_avx2::<M, B>(
                    matcher,
                    stripper,
                    consecutive_empty,
                    chunk,
                    is_eof,
                    out_ptr,
                )
            };
        }
    }
    // SAFETY: caller guarantees out_ptr capacity.
    unsafe {
        process_block_simd::<BaselineBlock, M, B>(
            matcher,
            stripper,
            consecutive_empty,
            chunk,
            is_eof,
            out_ptr,
        )
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512bw,avx512vbmi2")]
unsafe fn process_block_avx512_vbmi2<M: Mode, B: BlockEventMatcher>(
    matcher: B,
    stripper: &mut BlockStripper<'_>,
    consecutive_empty: &mut bool,
    chunk: &[u8],
    is_eof: bool,
    out_ptr: &mut *mut u8,
) -> usize {
    // SAFETY: caller guarantees out_ptr capacity.
    unsafe {
        process_block_simd::<Avx512Vbmi2, M, B>(
            matcher,
            stripper,
            consecutive_empty,
            chunk,
            is_eof,
            out_ptr,
        )
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512bw")]
unsafe fn process_block_avx512<M: Mode, B: BlockEventMatcher>(
    matcher: B,
    stripper: &mut BlockStripper<'_>,
    consecutive_empty: &mut bool,
    chunk: &[u8],
    is_eof: bool,
    out_ptr: &mut *mut u8,
) -> usize {
    // SAFETY: caller guarantees out_ptr capacity.
    unsafe {
        process_block_simd::<u8x64, M, B>(
            matcher,
            stripper,
            consecutive_empty,
            chunk,
            is_eof,
            out_ptr,
        )
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn process_block_avx2<M: Mode, B: BlockEventMatcher>(
    matcher: B,
    stripper: &mut BlockStripper<'_>,
    consecutive_empty: &mut bool,
    chunk: &[u8],
    is_eof: bool,
    out_ptr: &mut *mut u8,
) -> usize {
    // SAFETY: caller guarantees out_ptr capacity.
    unsafe {
        process_block_simd::<Avx2Block, M, B>(
            matcher,
            stripper,
            consecutive_empty,
            chunk,
            is_eof,
            out_ptr,
        )
    }
}

// ---------------------------------------------------------------------------
// Inside-block fast scanner (zero newline work in all modes)
// ---------------------------------------------------------------------------

enum InsideResult {
    /// Block comment closed (depth reached 0); resume outside scanning at `next_pos`.
    ClosedAt(usize),
    /// Still inside block comment at chunk end (`!is_eof`); consume `consumed` bytes.
    StillOpen(usize),
    /// Reached EOF while still inside block comment.
    UnclosedEof,
}

/// Scans `chunk[scan..]` while `stripper.block_depth > 0`.
///
/// Never scans or counts newlines: everything inside a block comment is completely erased
/// in all empty-line modes.
///
/// # Safety
/// Caller must be executing under the target features required by `V`.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn scan_inside_block<V: SimdBlock>(
    stripper: &mut BlockStripper<'_>,
    prep_close: PreparedSearcher<V>,
    chunk: &[u8],
    scan: usize,
    is_eof: bool,
) -> InsideResult {
    // SAFETY: caller guarantees `V`'s target features are active.
    unsafe {
        if stripper.nested {
            scan_inside_nested::<V>(stripper, chunk, scan, is_eof)
        } else {
            scan_inside_non_nested::<V>(stripper, prep_close, chunk, scan, is_eof)
        }
    }
}

/// # Safety
/// Caller must be executing under the target features required by `V`.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn scan_inside_non_nested<V: SimdBlock>(
    stripper: &mut BlockStripper<'_>,
    prep_close: PreparedSearcher<V>,
    chunk: &[u8],
    mut scan: usize,
    is_eof: bool,
) -> InsideResult {
    let len = chunk.len();
    let close = stripper.close;
    let close_len = close.delimiter_len();

    // Short-comment fast path: probe the first `V::LANES` bytes with a single vector load
    // before calling the 4x-unrolled multi-KiB AVX2/NEON scanner (accelerates `/* note */`).
    if scan + V::LANES <= len {
        // SAFETY: `scan + V::LANES <= len`.
        let v = unsafe { V::load_unaligned(chunk.as_ptr().add(scan)) };
        // SAFETY: `scan + V::LANES <= len`.
        let mut mask = unsafe { match_searcher_block(close, prep_close, v, chunk, scan) };
        while mask != 0 {
            let pos = scan + mask.trailing_zeros() as usize;
            if close_len <= 2
                || matches!(
                    verify_searcher(close, chunk, pos, is_eof),
                    MatchStatus::Match
                )
            {
                stripper.block_depth = 0;
                return InsideResult::ClosedAt(pos + close_len);
            }
            mask &= mask - 1;
        }
        let advance = if close_len <= 2 && (is_eof || scan + V::LANES < len) {
            V::LANES
        } else {
            V::LANES.saturating_sub(close_len - 1)
        };
        scan += advance;
    }

    // Long-comment fast path: calls VEX AVX2 / NEON scanner directly without CPUID re-dispatch
    // or EVEX k-mask contention.
    // SAFETY: `scan <= len` and caller guarantees `V`'s target features.
    let sub = unsafe { chunk.get_unchecked(scan..) };
    if let Some(rel) = unsafe { close.find_in_block::<V>(sub) } {
        stripper.block_depth = 0;
        return InsideResult::ClosedAt(scan + rel + close_len);
    }
    if is_eof {
        return InsideResult::UnclosedEof;
    }
    let tail = close_len - 1;
    InsideResult::StillOpen(len.saturating_sub(tail).max(scan))
}

/// Fast path for nested symmetric delimiters (`/*`/`*/`, `{-`/`-}`, `(*`/`*)`) where
/// `open[0] == close[1]`: every `open` starts at `pivot` and every `close` has `pivot` at +1,
/// so scanning purely for `pivot` via `V::find_byte` skips all non-pivot bytes at full memchr speed.
///
/// # Safety
/// Caller must be executing under the target features required by `V`.
#[inline(never)]
unsafe fn scan_inside_nested_pivot<V: SimdBlock>(
    stripper: &mut BlockStripper<'_>,
    chunk: &[u8],
    mut scan: usize,
    tail: usize,
    is_eof: bool,
) -> InsideResult {
    let len = chunk.len();
    let open = stripper.open;
    let close = stripper.close;
    let pivot = open.first_byte();

    while scan < len {
        // SAFETY: `scan < len` and caller guarantees `V`'s target features.
        let sub = unsafe { chunk.get_unchecked(scan..) };
        let Some(rel) = (unsafe { V::find_byte(pivot, sub) }) else {
            break;
        };
        let p = scan + rel;
        // Check `p - 1` first (left-to-right greedy: `close` starts 1 byte before `pivot`).
        if p > scan {
            match classify_pair(open, close, chunk, p - 1, is_eof) {
                PairMatch::First(n) => {
                    stripper.block_depth += 1;
                    scan = p - 1 + n;
                    continue;
                }
                PairMatch::Second(n) => {
                    stripper.block_depth -= 1;
                    scan = p - 1 + n;
                    if stripper.block_depth == 0 {
                        return InsideResult::ClosedAt(scan);
                    }
                    continue;
                }
                PairMatch::Incomplete => return InsideResult::StillOpen(p - 1),
                PairMatch::None => {}
            }
        }
        match classify_pair(open, close, chunk, p, is_eof) {
            PairMatch::First(n) => {
                stripper.block_depth += 1;
                scan = p + n;
            }
            PairMatch::Second(n) => {
                stripper.block_depth -= 1;
                scan = p + n;
                if stripper.block_depth == 0 {
                    return InsideResult::ClosedAt(scan);
                }
            }
            PairMatch::Incomplete => return InsideResult::StillOpen(p),
            PairMatch::None => scan = p + 1,
        }
    }

    if is_eof {
        InsideResult::UnclosedEof
    } else {
        InsideResult::StillOpen(len.saturating_sub(tail).max(scan))
    }
}

/// # Safety
/// Caller must be executing under the target features required by `V`.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn scan_inside_nested<V: SimdBlock>(
    stripper: &mut BlockStripper<'_>,
    chunk: &[u8],
    mut scan: usize,
    is_eof: bool,
) -> InsideResult {
    let len = chunk.len();
    let open = stripper.open;
    let close = stripper.close;
    let tail = open.delimiter_len().max(close.delimiter_len()) - 1;

    if open.second_byte().is_some() && close.second_byte() == Some(open.first_byte()) {
        // SAFETY: caller guarantees `V`'s target features are active.
        return unsafe { scan_inside_nested_pivot::<V>(stripper, chunk, scan, tail, is_eof) };
    }

    // General nested delimiters: SIMD block scan with 2-byte prefix filtering.
    let ptr = chunk.as_ptr();
    let simd_end = if is_eof {
        len
    } else {
        len.saturating_sub(tail)
    };
    let prep_open = PreparedSearcher::<V>::new(open);
    let prep_close = PreparedSearcher::<V>::new(close);

    while scan + V::LANES <= simd_end {
        // SAFETY: `scan + V::LANES <= simd_end <= len`.
        let v = unsafe { V::load_unaligned(ptr.add(scan)) };
        // SAFETY: `scan + V::LANES <= len`.
        let mut mask = unsafe {
            match_searcher_block(open, prep_open, v, chunk, scan)
                | match_searcher_block(close, prep_close, v, chunk, scan)
        };

        if mask == 0 {
            scan += V::LANES;
            continue;
        }

        let mut jumped = false;
        while mask != 0 {
            let pos = scan + mask.trailing_zeros() as usize;
            match classify_pair(open, close, chunk, pos, is_eof) {
                PairMatch::First(n) => {
                    stripper.block_depth += 1;
                    scan = pos + n;
                    jumped = true;
                    break;
                }
                PairMatch::Second(n) => {
                    stripper.block_depth -= 1;
                    scan = pos + n;
                    if stripper.block_depth == 0 {
                        return InsideResult::ClosedAt(scan);
                    }
                    jumped = true;
                    break;
                }
                PairMatch::Incomplete => return InsideResult::StillOpen(pos),
                PairMatch::None => mask &= mask - 1,
            }
        }
        if !jumped {
            scan += V::LANES;
        }
    }

    // SAFETY: caller guarantees `V`'s target features are active.
    unsafe { scan_inside_nested_tail::<V>(stripper, chunk, scan, tail, is_eof) }
}

/// # Safety
/// Caller must be executing under the target features required by `V`.
#[inline(never)]
unsafe fn scan_inside_nested_tail<V: SimdBlock>(
    stripper: &mut BlockStripper<'_>,
    chunk: &[u8],
    mut scan: usize,
    tail: usize,
    is_eof: bool,
) -> InsideResult {
    let len = chunk.len();
    let open = stripper.open;
    let close = stripper.close;
    let b_open = open.first_byte();
    let b_close = close.first_byte();
    let same_first = b_open == b_close;
    while scan < len {
        // SAFETY: `scan < len` and caller guarantees `V`'s target features.
        let sub = unsafe { chunk.get_unchecked(scan..) };
        let rel = if same_first {
            unsafe { V::find_byte(b_open, sub) }
        } else {
            unsafe { V::find_byte2(b_open, b_close, sub) }.map(|(idx, _)| idx)
        };
        let Some(idx) = rel else {
            break;
        };
        let pos = scan + idx;
        match classify_pair(open, close, chunk, pos, is_eof) {
            PairMatch::First(n) => {
                stripper.block_depth += 1;
                scan = pos + n;
            }
            PairMatch::Second(n) => {
                stripper.block_depth -= 1;
                scan = pos + n;
                if stripper.block_depth == 0 {
                    return InsideResult::ClosedAt(scan);
                }
            }
            PairMatch::Incomplete => return InsideResult::StillOpen(pos),
            PairMatch::None => scan = pos + 1,
        }
    }

    if is_eof {
        InsideResult::UnclosedEof
    } else {
        InsideResult::StillOpen(len.saturating_sub(tail).max(scan))
    }
}

// ---------------------------------------------------------------------------
// Inline-line helpers
// ---------------------------------------------------------------------------

/// Finalizes a logical line that contained at least one block comment.
///
/// Trims trailing ASCII whitespace (`' '`, `'\t'`, `'\r'`, `0x0c`) in place.
/// If non-empty, appends `'\n'` and clears `*consecutive_empty` (in Squeeze mode).
/// If empty, drops the line in all modes without modifying `*consecutive_empty`.
///
/// # Safety
/// `inline_out_start <= *out_ptr`, and `*out_ptr` has capacity for at least 1 more byte.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn finalize_inline_line<M: Mode>(
    inline_out_start: *mut u8,
    out_ptr: &mut *mut u8,
    consecutive_empty: &mut bool,
) {
    let mut end = *out_ptr;
    while end > inline_out_start {
        // SAFETY: `end > inline_out_start`, so `end.sub(1)` is within initialized output.
        let b = unsafe { *end.sub(1) };
        if matches!(b, b' ' | b'\t' | b'\r' | 0x0c) {
            // SAFETY: `end > inline_out_start`.
            end = unsafe { end.sub(1) };
        } else {
            break;
        }
    }
    *out_ptr = end;
    if end > inline_out_start {
        // SAFETY: caller guarantees capacity for 1 more byte.
        unsafe {
            **out_ptr = b'\n';
            *out_ptr = out_ptr.add(1);
        }
        if M::IS_SQUEEZE {
            *consecutive_empty = false;
        }
    }
}

/// Stashes `inline_out_start..*out_ptr` into `pending_line` and rewinds `*out_ptr`.
///
/// # Safety
/// `inline_out_start <= *out_ptr` and all bytes in `inline_out_start..*out_ptr` are initialized.
#[cold]
#[inline(never)]
unsafe fn stash_inline_line(
    inline_out_start: *mut u8,
    out_ptr: &mut *mut u8,
    pending_line: &mut Vec<u8>,
) {
    // SAFETY: `inline_out_start <= *out_ptr`.
    let count = unsafe { out_ptr.offset_from_unsigned(inline_out_start) };
    pending_line.clear();
    if count > 0 {
        // SAFETY: `inline_out_start..*out_ptr` is initialized and non-overlapping with `pending_line`.
        let slice = unsafe { std::slice::from_raw_parts(inline_out_start, count) };
        pending_line.extend_from_slice(slice);
    }
    *out_ptr = inline_out_start;
}

/// Materializes `pending_line` into `*out_ptr`, clears `pending_line`, and returns `inline_out_start`.
///
/// # Safety
/// `*out_ptr` must have capacity for at least `pending_line.len()` bytes.
#[cold]
#[inline(never)]
unsafe fn materialize_pending(pending_line: &mut Vec<u8>, out_ptr: &mut *mut u8) -> *mut u8 {
    let inline_out_start = *out_ptr;
    let count = pending_line.len();
    if count > 0 {
        // SAFETY: `*out_ptr` has reserved capacity for `pending_line.len()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(pending_line.as_ptr(), *out_ptr, count);
            *out_ptr = out_ptr.add(count);
        }
        pending_line.clear();
    }
    inline_out_start
}

// ---------------------------------------------------------------------------
// Core SIMD block + inline-line engine
// ---------------------------------------------------------------------------

/// If `chunk[pos]` immediately terminates the logical line (`\n` or `\r\n`), finalizes the
/// inline line in place and returns `Some(next_line_start)` so callers skip Case B entirely.
///
/// # Safety
/// `pos <= chunk.len()`, `inline_out_start <= *out_ptr`, and `*out_ptr` has
/// capacity for at least 1 more byte.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn try_finish_immediate_nl<M: Mode>(
    chunk: &[u8],
    pos: usize,
    inline_out_start: *mut u8,
    stripper: &mut BlockStripper<'_>,
    (out_ptr, consecutive_empty): (&mut *mut u8, &mut bool),
) -> Option<usize> {
    let len = chunk.len();
    if pos < len {
        // SAFETY: `pos < len`.
        let b = unsafe { *chunk.get_unchecked(pos) };
        let next = if b == b'\n' {
            Some(pos + 1)
        } else if b == b'\r' && pos + 1 < len && unsafe { *chunk.get_unchecked(pos + 1) } == b'\n' {
            Some(pos + 2)
        } else {
            None
        };
        if let Some(next_scan) = next {
            // SAFETY: caller guarantees `inline_out_start <= *out_ptr` and capacity.
            unsafe {
                finalize_inline_line::<M>(inline_out_start, out_ptr, consecutive_empty);
            }
            stripper.line_had_block = false;
            return Some(next_scan);
        }
    }
    None
}

/// Finalizes or stashes an in-progress inline line when a chunk ends or hits an incomplete delimiter.
///
/// # Safety
/// `inline_out_start <= *out_ptr` and `*out_ptr` has capacity for 1 byte at EOF.
#[cold]
#[inline(never)]
unsafe fn finish_inline_boundary<M: Mode>(
    inline_out_start: *mut u8,
    stripper: &mut BlockStripper<'_>,
    out_ptr: &mut *mut u8,
    consecutive_empty: &mut bool,
    is_eof: bool,
    consumed: usize,
) -> usize {
    if is_eof {
        // SAFETY: caller guarantees capacity for 1 byte.
        unsafe {
            finalize_inline_line::<M>(inline_out_start, out_ptr, consecutive_empty);
        }
        stripper.line_had_block = false;
    } else {
        // SAFETY: caller guarantees `inline_out_start <= *out_ptr`.
        unsafe {
            stash_inline_line(inline_out_start, out_ptr, &mut stripper.pending_line);
        }
    }
    consumed
}

enum BlockOpenStep {
    /// Block closed and immediately hit `\n` / `\r\n`; resume Case A at `next_scan`.
    LineEnded(usize),
    /// Block closed with remaining content on the same line; enter Case B at `(next_pos, inline_out_start)`.
    ContinueInline(usize, *mut u8),
    /// Chunk ended while still inside block or at EOF; return `consumed`.
    Return(usize),
}

/// Handles a `BlockEvent::BlockOpen` encountered on a clean (Case A) line.
///
/// # Safety
/// `state.copy_start <= state.line_start <= event_pos`, `event_pos + open_len <= chunk.len()`,
/// and `*state.out_ptr` has sufficient reserved capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn enter_block_from_clean<V: SimdBlock, M: Mode>(
    stripper: &mut BlockStripper<'_>,
    prep_close: PreparedSearcher<V>,
    (chunk, event_pos, open_len, is_eof): (&[u8], usize, usize, bool),
    state: &mut ScanState<'_>,
) -> BlockOpenStep {
    // Coalesce pending clean lines and this line's pre-block prefix into a single copy.
    // SAFETY: caller guarantees `copy_start <= line_start <= event_pos <= chunk.len()` and capacity.
    let inline_out_start = unsafe { (*state.out_ptr).add(state.line_start - state.copy_start) };
    unsafe {
        flush_range(chunk, state.copy_start, event_pos, state.out_ptr);
    }

    // SAFETY: caller guarantees `V`'s target features are active.
    let scan_res = unsafe {
        if stripper.nested {
            stripper.block_depth = 1;
            scan_inside_nested::<V>(stripper, chunk, event_pos + open_len, is_eof)
        } else {
            scan_inside_non_nested::<V>(stripper, prep_close, chunk, event_pos + open_len, is_eof)
        }
    };

    match scan_res {
        InsideResult::ClosedAt(next_pos) => {
            // SAFETY: `next_pos <= chunk.len()` and capacity guaranteed.
            if let Some(next_scan) = unsafe {
                try_finish_immediate_nl::<M>(
                    chunk,
                    next_pos,
                    inline_out_start,
                    stripper,
                    (state.out_ptr, state.consecutive_empty),
                )
            } {
                state.line_start = next_scan;
                state.copy_start = next_scan;
                state.line_non_ws = false;
                BlockOpenStep::LineEnded(next_scan)
            } else {
                stripper.line_had_block = true;
                BlockOpenStep::ContinueInline(next_pos, inline_out_start)
            }
        }
        InsideResult::StillOpen(consumed) => {
            stripper.line_had_block = true;
            if !stripper.nested {
                stripper.block_depth = 1;
            }
            // SAFETY: `inline_out_start <= *state.out_ptr`.
            let c = unsafe {
                finish_inline_boundary::<M>(
                    inline_out_start,
                    stripper,
                    state.out_ptr,
                    state.consecutive_empty,
                    false,
                    consumed,
                )
            };
            BlockOpenStep::Return(c)
        }
        InsideResult::UnclosedEof => {
            // SAFETY: `inline_out_start <= *state.out_ptr` and capacity guaranteed.
            let c = unsafe {
                finish_inline_boundary::<M>(
                    inline_out_start,
                    stripper,
                    state.out_ptr,
                    state.consecutive_empty,
                    true,
                    chunk.len(),
                )
            };
            BlockOpenStep::Return(c)
        }
    }
}

enum InlineStep {
    /// Logical line ended; resume Case A at `next_scan`.
    LineEnded(usize),
    /// Chunk ended (EOF, still open, or incomplete delimiter); return `consumed`.
    Return(usize),
}

enum InlineBlockOutcome {
    /// Block closed with remaining text on the same line at `next_pos`.
    ContinueAt(usize),
    /// Logical line ended or chunk terminated.
    Done(InlineStep),
}

/// Handles a `BlockEvent::BlockOpen` encountered while already on an inline line (Case B).
///
/// # Safety
/// `pos + open_len <= chunk.len()`, `inline_out_start <= *out_ptr`, and capacity guaranteed.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn handle_inline_block_open<V: SimdBlock, M: Mode>(
    stripper: &mut BlockStripper<'_>,
    prep_close: PreparedSearcher<V>,
    (chunk, pos, open_len, is_eof): (&[u8], usize, usize, bool),
    inline_out_start: *mut u8,
    (out_ptr, consecutive_empty): (&mut *mut u8, &mut bool),
) -> InlineBlockOutcome {
    stripper.block_depth = 1;
    // SAFETY: caller guarantees `V`'s target features are active.
    match unsafe { scan_inside_block::<V>(stripper, prep_close, chunk, pos + open_len, is_eof) } {
        InsideResult::ClosedAt(next_pos) => {
            // SAFETY: `next_pos <= chunk.len()` and capacity guaranteed.
            unsafe {
                try_finish_immediate_nl::<M>(
                    chunk,
                    next_pos,
                    inline_out_start,
                    stripper,
                    (out_ptr, consecutive_empty),
                )
            }
            .map_or(InlineBlockOutcome::ContinueAt(next_pos), |next_scan| {
                InlineBlockOutcome::Done(InlineStep::LineEnded(next_scan))
            })
        }
        InsideResult::StillOpen(consumed) => {
            // SAFETY: `inline_out_start <= *out_ptr`.
            InlineBlockOutcome::Done(InlineStep::Return(unsafe {
                finish_inline_boundary::<M>(
                    inline_out_start,
                    stripper,
                    out_ptr,
                    consecutive_empty,
                    false,
                    consumed,
                )
            }))
        }
        InsideResult::UnclosedEof => {
            // SAFETY: `inline_out_start <= *out_ptr` and capacity guaranteed.
            InlineBlockOutcome::Done(InlineStep::Return(unsafe {
                finish_inline_boundary::<M>(
                    inline_out_start,
                    stripper,
                    out_ptr,
                    consecutive_empty,
                    true,
                    chunk.len(),
                )
            }))
        }
    }
}

/// Flushes `chunk[scan..pos]` and finalizes the inline line at `\n`.
///
/// # Safety
/// `scan <= pos < chunk.len()`, `inline_out_start <= *out_ptr`, and capacity guaranteed.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn finish_inline_nl<M: Mode>(
    chunk: &[u8],
    scan: usize,
    pos: usize,
    inline_out_start: *mut u8,
    stripper: &mut BlockStripper<'_>,
    (out_ptr, consecutive_empty): (&mut *mut u8, &mut bool),
) -> InlineStep {
    // SAFETY: caller guarantees bounds and output capacity.
    unsafe {
        flush_range(chunk, scan, pos, out_ptr);
        finalize_inline_line::<M>(inline_out_start, out_ptr, consecutive_empty);
    }
    stripper.line_had_block = false;
    InlineStep::LineEnded(pos + 1)
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn classify_simd_event<B: BlockEventMatcher>(
    matcher: B,
    open_mask: u64,
    bit: usize,
    chunk: &[u8],
    pos: usize,
    is_eof: bool,
) -> BlockEvent {
    if B::EXACT {
        if (open_mask >> bit) & 1 != 0 {
            BlockEvent::BlockOpen(matcher.open_len())
        } else {
            BlockEvent::LineComment(matcher.line_len())
        }
    } else {
        matcher.classify(chunk, pos, is_eof)
    }
}

/// Handles a non-newline `BlockEvent` inside Case B after flushing `chunk[scan..pos]`.
///
/// # Safety
/// `scan <= pos <= chunk.len()`, `inline_out_start <= *out_ptr`, and capacity guaranteed.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn handle_inline_event<V: SimdBlock, M: Mode>(
    event: BlockEvent,
    prep_close: PreparedSearcher<V>,
    stripper: &mut BlockStripper<'_>,
    (chunk, scan, pos, is_eof): (&[u8], usize, usize, bool),
    inline_out_start: *mut u8,
    (out_ptr, consecutive_empty): (&mut *mut u8, &mut bool),
) -> InlineBlockOutcome {
    match event {
        BlockEvent::NoMatch => unreachable!("caller filters BlockEvent::NoMatch"),
        BlockEvent::Incomplete => {
            // SAFETY: caller guarantees bounds and output capacity.
            unsafe {
                flush_range(chunk, scan, pos, out_ptr);
                InlineBlockOutcome::Done(InlineStep::Return(finish_inline_boundary::<M>(
                    inline_out_start,
                    stripper,
                    out_ptr,
                    consecutive_empty,
                    false,
                    pos,
                )))
            }
        }
        BlockEvent::LineComment(delim_len) => {
            // SAFETY: caller guarantees bounds and output capacity.
            unsafe {
                flush_range(chunk, scan, pos, out_ptr);
                InlineBlockOutcome::Done(finish_inline_line_comment::<V, M>(
                    stripper,
                    (chunk, pos, delim_len, is_eof),
                    inline_out_start,
                    (out_ptr, consecutive_empty),
                ))
            }
        }
        BlockEvent::BlockOpen(open_len) => {
            // SAFETY: caller guarantees bounds and output capacity.
            unsafe {
                flush_range(chunk, scan, pos, out_ptr);
                handle_inline_block_open::<V, M>(
                    stripper,
                    prep_close,
                    (chunk, pos, open_len, is_eof),
                    inline_out_start,
                    (out_ptr, consecutive_empty),
                )
            }
        }
    }
}

/// Processes a logical line that already had at least one block comment erased (Case B).
///
/// # Safety
/// `scan <= chunk.len()`, `inline_out_start <= *out_ptr`, and `*out_ptr` has
/// sufficient reserved capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn process_inline_line<V: SimdBlock, M: Mode, B: BlockEventMatcher>(
    matcher: B,
    (prepared, prep_close, v_nl): (B::Prepared<V>, PreparedSearcher<V>, V),
    stripper: &mut BlockStripper<'_>,
    (chunk, mut scan, is_eof): (&[u8], usize, bool),
    inline_out_start: *mut u8,
    out: (&mut *mut u8, &mut bool),
) -> InlineStep {
    let (out_ptr, consecutive_empty) = out;
    let (len, ptr) = (chunk.len(), chunk.as_ptr());
    let simd_end = if is_eof {
        len
    } else {
        len.saturating_sub(matcher.max_tail_len())
    };

    // Immediate newline check (handles trailing `/* ... */\n` in 2 cycles with no SIMD scan).
    // SAFETY: `scan <= len` and capacity guaranteed.
    if let Some(next_scan) = unsafe {
        try_finish_immediate_nl::<M>(
            chunk,
            scan,
            inline_out_start,
            stripper,
            (out_ptr, consecutive_empty),
        )
    } {
        return InlineStep::LineEnded(next_scan);
    }

    // SIMD inline scan: stays inside `#[target_feature]` and uses 2-byte prefix filtering.
    'simd: while scan + V::LANES <= simd_end {
        // SAFETY: `scan + V::LANES <= simd_end <= len`.
        let v = unsafe { V::load_unaligned(ptr.add(scan)) };
        let nl_mask = v.eq_mask(v_nl);
        // SAFETY: `scan + V::LANES <= len`.
        let (line_mask, open_mask) = unsafe { matcher.match_block(prepared, v, chunk, scan) };
        let mut combined = nl_mask | line_mask | open_mask;

        while combined != 0 {
            let bit = combined.trailing_zeros() as usize;
            let pos = scan + bit;

            if (nl_mask >> bit) & 1 != 0 {
                // SAFETY: `scan <= pos < len` and capacity guaranteed.
                return unsafe {
                    finish_inline_nl::<M>(
                        chunk,
                        scan,
                        pos,
                        inline_out_start,
                        stripper,
                        (out_ptr, consecutive_empty),
                    )
                };
            }

            let event = classify_simd_event(matcher, open_mask, bit, chunk, pos, is_eof);
            if event == BlockEvent::NoMatch {
                combined &= combined - 1;
                continue;
            }
            // SAFETY: `scan <= pos <= len` and output capacity guaranteed.
            match unsafe {
                handle_inline_event::<V, M>(
                    event,
                    prep_close,
                    stripper,
                    (chunk, scan, pos, is_eof),
                    inline_out_start,
                    (out_ptr, consecutive_empty),
                )
            } {
                InlineBlockOutcome::ContinueAt(next_pos) => {
                    scan = next_pos;
                    continue 'simd;
                }
                InlineBlockOutcome::Done(step) => return step,
            }
        }

        // SAFETY: `scan + V::LANES <= len` and capacity guaranteed.
        unsafe {
            flush_range(chunk, scan, scan + V::LANES, out_ptr);
        }
        scan += V::LANES;
    }

    // SAFETY: `scan <= len`, `inline_out_start <= *out_ptr`, capacity guaranteed.
    unsafe {
        process_inline_tail::<V, M, B>(
            matcher,
            prep_close,
            stripper,
            (chunk, scan, is_eof),
            inline_out_start,
            (out_ptr, consecutive_empty),
        )
    }
}

/// Scalar tail for Case B (`< V::LANES` bytes or chunk-end incomplete-prefix zone).
///
/// # Safety
/// `scan <= chunk.len()`, `inline_out_start <= *out_ptr`, and capacity guaranteed.
#[cold]
#[inline(never)]
unsafe fn process_inline_tail<V: SimdBlock, M: Mode, B: BlockEventMatcher>(
    matcher: B,
    prep_close: PreparedSearcher<V>,
    stripper: &mut BlockStripper<'_>,
    (chunk, mut scan, is_eof): (&[u8], usize, bool),
    inline_out_start: *mut u8,
    (out_ptr, consecutive_empty): (&mut *mut u8, &mut bool),
) -> InlineStep {
    let len = chunk.len();
    while scan < len {
        // SAFETY: `scan < len` and caller guarantees `V`'s target features.
        let Some((pos, is_nl)) = (unsafe { matcher.find_next_nl_or_event::<V>(chunk, scan) })
        else {
            // SAFETY: `scan <= len` and capacity guaranteed.
            unsafe {
                flush_range(chunk, scan, len, out_ptr);
            }
            // SAFETY: `inline_out_start <= *out_ptr` and capacity guaranteed.
            return InlineStep::Return(unsafe {
                finish_inline_boundary::<M>(
                    inline_out_start,
                    stripper,
                    out_ptr,
                    consecutive_empty,
                    is_eof,
                    len,
                )
            });
        };

        if is_nl {
            // SAFETY: `scan <= pos < len` and capacity guaranteed.
            return unsafe {
                finish_inline_nl::<M>(
                    chunk,
                    scan,
                    pos,
                    inline_out_start,
                    stripper,
                    (out_ptr, consecutive_empty),
                )
            };
        }

        let event = matcher.classify(chunk, pos, is_eof);
        if event == BlockEvent::NoMatch {
            // SAFETY: `scan <= pos + 1 <= len` and capacity guaranteed.
            unsafe {
                flush_range(chunk, scan, pos + 1, out_ptr);
            }
            scan = pos + 1;
            continue;
        }
        // SAFETY: `scan <= pos <= len` and output capacity guaranteed.
        match unsafe {
            handle_inline_event::<V, M>(
                event,
                prep_close,
                stripper,
                (chunk, scan, pos, is_eof),
                inline_out_start,
                (out_ptr, consecutive_empty),
            )
        } {
            InlineBlockOutcome::ContinueAt(next_pos) => scan = next_pos,
            InlineBlockOutcome::Done(step) => return step,
        }
    }

    // Reached `scan == len` while `line_had_block == true`.
    // SAFETY: `inline_out_start <= *out_ptr` and capacity guaranteed.
    InlineStep::Return(unsafe {
        finish_inline_boundary::<M>(
            inline_out_start,
            stripper,
            out_ptr,
            consecutive_empty,
            is_eof,
            len,
        )
    })
}

/// Finishes a line comment encountered while already on an inline block-comment line (Case B).
///
/// # Safety
/// `pos + delim_len <= chunk.len()`, `inline_out_start <= *out_ptr`, and capacity guaranteed.
#[cold]
#[inline(never)]
unsafe fn finish_inline_line_comment<V: SimdBlock, M: Mode>(
    stripper: &mut BlockStripper<'_>,
    (chunk, pos, delim_len, is_eof): (&[u8], usize, usize, bool),
    inline_out_start: *mut u8,
    (out_ptr, consecutive_empty): (&mut *mut u8, &mut bool),
) -> InlineStep {
    let after_delim = pos + delim_len;
    // SAFETY: `after_delim <= chunk.len()` and caller guarantees `V`'s target features.
    let rest = unsafe { chunk.get_unchecked(after_delim..) };
    if let Some(rel_nl) = unsafe { V::find_byte(b'\n', rest) } {
        // SAFETY: caller guarantees `inline_out_start <= *out_ptr` and capacity.
        unsafe {
            finalize_inline_line::<M>(inline_out_start, out_ptr, consecutive_empty);
        }
        stripper.line_had_block = false;
        return InlineStep::LineEnded(after_delim + rel_nl + 1);
    }
    let consumed = if is_eof { chunk.len() } else { pos };
    // SAFETY: caller guarantees `inline_out_start <= *out_ptr` and capacity.
    InlineStep::Return(unsafe {
        finish_inline_boundary::<M>(
            inline_out_start,
            stripper,
            out_ptr,
            consecutive_empty,
            is_eof,
            consumed,
        )
    })
}

enum BlockGeneralStep {
    /// Continue clean Case A scanning at `next_scan`.
    ContinueClean(usize),
    /// Switch to Case B inline scanning at `(next_pos, inline_out_start)`.
    ContinueInline(usize, *mut u8),
    /// Return early from `process_block_simd` with `consumed` bytes.
    Return(usize),
}

/// Processes a Case A block containing at least one delimiter candidate or CRLF.
///
/// Reuses the same in-block line-comment continuation as the line-only engine so combined
/// line + block stripping avoids reloading vectors or leaving `#[target_feature]`.
///
/// # Safety
/// `block_start + V::LANES <= chunk.len()` and `*state.out_ptr` has sufficient reserved capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn process_block_general<V: SimdBlock, M: Mode, B: BlockEventMatcher>(
    matcher: B,
    (prepared, prep_close, v_nl, v_space): (B::Prepared<V>, PreparedSearcher<V>, V, V),
    (mut v, mut nl_mask, line_mask, mut open_mask): (V, u64, u64, u64),
    (stripper, chunk, mut block_start, is_eof): (&mut BlockStripper<'_>, &[u8], usize, bool),
    state: &mut ScanState<'_>,
) -> BlockGeneralStep {
    let mut non_ws_mask = if M::IS_KEEP { 0 } else { v.gt_mask(v_space) };
    let mut combined = nl_mask | line_mask | open_mask;

    while combined != 0 {
        let bit = combined.trailing_zeros() as usize;
        let event_pos = block_start + bit;

        if (nl_mask >> bit) & 1 != 0 {
            // SAFETY: `event_pos < len` and output capacity guaranteed.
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

        match classify_simd_event(matcher, open_mask, bit, chunk, event_pos, is_eof) {
            BlockEvent::NoMatch => combined &= combined - 1,
            BlockEvent::Incomplete => {
                // SAFETY: `state.copy_start <= state.line_start <= len`.
                unsafe {
                    flush_range(chunk, state.copy_start, state.line_start, state.out_ptr);
                }
                return BlockGeneralStep::Return(state.line_start);
            }
            BlockEvent::LineComment(delim_len) => {
                // SAFETY: `block_start + V::LANES <= len` and output capacity guaranteed.
                match unsafe {
                    advance_line_comment_in_general::<V, M, B>(
                        matcher,
                        prepared,
                        (v_nl, v_space),
                        (chunk, is_eof, bit, delim_len),
                        (
                            &mut block_start,
                            &mut v,
                            &mut nl_mask,
                            &mut open_mask,
                            &mut non_ws_mask,
                        ),
                        combined,
                        state,
                    )
                } {
                    Ok(next_combined) => combined = next_combined,
                    Err(step) => return step,
                }
            }
            BlockEvent::BlockOpen(open_len) => {
                // SAFETY: `state.copy_start <= state.line_start <= event_pos` and capacity guaranteed.
                match unsafe {
                    enter_block_from_clean::<V, M>(
                        stripper,
                        prep_close,
                        (chunk, event_pos, open_len, is_eof),
                        state,
                    )
                } {
                    BlockOpenStep::LineEnded(next_scan) => {
                        if next_scan < block_start + V::LANES {
                            combined &= !0u64 << (next_scan - block_start);
                            continue;
                        }
                        return BlockGeneralStep::ContinueClean(next_scan);
                    }
                    BlockOpenStep::ContinueInline(next_pos, inline_start) => {
                        return BlockGeneralStep::ContinueInline(next_pos, inline_start);
                    }
                    BlockOpenStep::Return(consumed) => {
                        return BlockGeneralStep::Return(consumed);
                    }
                }
            }
        }
    }

    let block_end = block_start + V::LANES;
    update_open_line_non_ws::<M>(block_start, block_end, non_ws_mask, state);
    BlockGeneralStep::ContinueClean(block_end)
}

/// Continues past a `BlockEvent::LineComment` inside `process_block_general`, staying inside
/// the current block or jumping to the block containing the terminating `\n`.
///
/// # Safety
/// `*block_start + V::LANES <= chunk.len()` and `*state.out_ptr` has sufficient capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn advance_line_comment_in_general<V: SimdBlock, M: Mode, B: BlockEventMatcher>(
    matcher: B,
    prepared: B::Prepared<V>,
    (v_nl, v_space): (V, V),
    (chunk, is_eof, bit, delim_len): (&[u8], bool, usize, usize),
    (block_start, v, nl_mask, open_mask, non_ws_mask): (
        &mut usize,
        &mut V,
        &mut u64,
        &mut u64,
        &mut u64,
    ),
    combined: u64,
    state: &mut ScanState<'_>,
) -> Result<u64, BlockGeneralStep> {
    let event_pos = *block_start + bit;
    let comment_start = event_pos + delim_len;
    let comment_in_block = bit + delim_len;
    let rem_nl = if comment_in_block < V::LANES {
        *nl_mask & (!0u64 << comment_in_block)
    } else {
        0
    };

    if rem_nl != 0 {
        let nl_bit = rem_nl.trailing_zeros() as usize;
        // SAFETY: `state.copy_start <= state.line_start <= event_pos < chunk.len()`.
        return Ok(unsafe {
            finish_comment_in_block::<V, M>(chunk, *block_start, event_pos, nl_bit, combined, state)
        });
    }

    let len = chunk.len();
    // SAFETY: `*block_start + V::LANES <= len`.
    let (scan_block, found) = unsafe {
        scan_comment_next_blocks::<V>(
            chunk.as_ptr(),
            len,
            v_nl,
            *block_start + V::LANES,
            comment_start,
        )
    };
    let Some((found_v, found_nl_mask, nl_bit)) = found else {
        // SAFETY: `comment_start.max(scan_block) <= len`.
        let Some(next_line) = (unsafe {
            finish_comment_in_tail::<V, M>(
                chunk,
                comment_start.max(scan_block),
                event_pos,
                is_eof,
                state,
            )
        }) else {
            return Err(BlockGeneralStep::Return(if is_eof {
                len
            } else {
                state.line_start
            }));
        };
        return Err(BlockGeneralStep::ContinueClean(next_line));
    };

    *block_start = scan_block;
    *v = found_v;
    *nl_mask = found_nl_mask;
    let next_combined = if nl_bit + 1 < V::LANES {
        // SAFETY: `*block_start + V::LANES <= len`.
        let (lm, om) = unsafe { matcher.match_block(prepared, *v, chunk, *block_start) };
        *open_mask = om;
        *non_ws_mask = if M::IS_KEEP { 0 } else { v.gt_mask(v_space) };
        *nl_mask | lm | om
    } else {
        *open_mask = 0;
        0
    };
    // SAFETY: `state.copy_start <= state.line_start <= event_pos < len`.
    Ok(unsafe {
        finish_comment_in_block::<V, M>(
            chunk,
            *block_start,
            event_pos,
            nl_bit,
            next_combined,
            state,
        )
    })
}

/// Processes the `< V::LANES` tail bytes in Case A.
///
/// Takes `(copy_start, line_start, line_non_ws)` by value so `process_block_simd`'s hot
/// `ScanState` stays purely in CPU registers rather than spilling to the stack.
///
/// # Safety
/// `copy_start <= line_start <= scan <= chunk.len()` and `*out_ptr` has sufficient capacity.
#[cold]
#[inline(never)]
unsafe fn process_block_tail<V: SimdBlock, M: Mode, B: BlockEventMatcher>(
    matcher: B,
    prep_close: PreparedSearcher<V>,
    stripper: &mut BlockStripper<'_>,
    (chunk, mut scan, is_eof): (&[u8], usize, bool),
    (copy_start, line_start, line_non_ws): (usize, usize, bool),
    (out_ptr, consecutive_empty): (&mut *mut u8, &mut bool),
) -> BlockGeneralStep {
    let mut state = ScanState {
        copy_start,
        line_start,
        line_non_ws,
        consecutive_empty,
        out_ptr,
    };
    let len = chunk.len();
    while scan < len {
        // SAFETY: `scan < len` and caller guarantees `V`'s target features.
        let Some((pos, is_nl)) = (unsafe { matcher.find_next_nl_or_event::<V>(chunk, scan) })
        else {
            break;
        };
        if is_nl {
            // SAFETY: `pos < len` and output capacity guaranteed.
            unsafe {
                handle_tail_newline::<M>(chunk, pos, &mut state);
            }
            scan = state.line_start;
            continue;
        }

        match matcher.classify(chunk, pos, is_eof) {
            BlockEvent::NoMatch => scan = pos + 1,
            BlockEvent::Incomplete => {
                // SAFETY: `state.copy_start <= state.line_start <= len`.
                unsafe {
                    flush_range(chunk, state.copy_start, state.line_start, state.out_ptr);
                }
                return BlockGeneralStep::Return(state.line_start);
            }
            BlockEvent::LineComment(delim_len) => {
                // SAFETY: `pos + delim_len <= len` and output capacity guaranteed.
                let Some(next_line) = (unsafe {
                    finish_comment_in_tail::<V, M>(chunk, pos + delim_len, pos, is_eof, &mut state)
                }) else {
                    return BlockGeneralStep::Return(if is_eof { len } else { state.line_start });
                };
                scan = next_line;
            }
            BlockEvent::BlockOpen(open_len) => {
                // SAFETY: `state.copy_start <= state.line_start <= pos` and capacity guaranteed.
                match unsafe {
                    enter_block_from_clean::<V, M>(
                        stripper,
                        prep_close,
                        (chunk, pos, open_len, is_eof),
                        &mut state,
                    )
                } {
                    BlockOpenStep::LineEnded(next_scan) => scan = next_scan,
                    BlockOpenStep::ContinueInline(next_pos, inline_start) => {
                        return BlockGeneralStep::ContinueInline(next_pos, inline_start);
                    }
                    BlockOpenStep::Return(consumed) => return BlockGeneralStep::Return(consumed),
                }
            }
        }
    }

    if unlikely(is_eof && state.line_start < len) {
        // SAFETY: `state.line_start < len` and output capacity guaranteed.
        unsafe {
            handle_tail_eof::<M>(chunk, &mut state);
        }
        return BlockGeneralStep::Return(len);
    }
    // SAFETY: `state.copy_start <= state.line_start <= len`.
    unsafe {
        flush_range(chunk, state.copy_start, state.line_start, state.out_ptr);
    }
    BlockGeneralStep::Return(state.line_start)
}

/// Resumes block-comment or pending-inline-line state carried over from a previous chunk.
///
/// Returns `Ok((scan, inline_out_start))` to continue processing, or `Err(consumed)` if the
/// chunk finished before exiting the block comment.
///
/// # Safety
/// `*out_ptr` must have capacity for `stripper.pending_line.len() + 1` bytes.
#[cold]
#[inline(never)]
unsafe fn resume_chunk_entry<V: SimdBlock, M: Mode>(
    stripper: &mut BlockStripper<'_>,
    prep_close: PreparedSearcher<V>,
    consecutive_empty: &mut bool,
    chunk: &[u8],
    is_eof: bool,
    out_ptr: &mut *mut u8,
) -> Result<(usize, *mut u8), usize> {
    if stripper.block_depth > 0 {
        // SAFETY: caller guarantees `V`'s target features are active.
        return match unsafe { scan_inside_block::<V>(stripper, prep_close, chunk, 0, is_eof) } {
            InsideResult::ClosedAt(next_pos) => {
                stripper.line_had_block = true;
                // SAFETY: caller guarantees capacity for `pending_line.len()`.
                let inline_start =
                    unsafe { materialize_pending(&mut stripper.pending_line, out_ptr) };
                Ok((next_pos, inline_start))
            }
            InsideResult::StillOpen(consumed) => Err(consumed),
            InsideResult::UnclosedEof => {
                // SAFETY: caller guarantees capacity for `pending_line.len() + 1`.
                let inline_start =
                    unsafe { materialize_pending(&mut stripper.pending_line, out_ptr) };
                // SAFETY: `inline_start <= *out_ptr` with capacity for `\n`.
                unsafe {
                    finalize_inline_line::<M>(inline_start, out_ptr, consecutive_empty);
                }
                Err(chunk.len())
            }
        };
    }
    if stripper.line_had_block {
        // SAFETY: caller guarantees capacity for `pending_line.len()`.
        let inline_start = unsafe { materialize_pending(&mut stripper.pending_line, out_ptr) };
        return Ok((0, inline_start));
    }
    Ok((0, *out_ptr))
}

/// Scans full `V::LANES`-byte clean blocks (Case A) until reaching the `< V::LANES` tail,
/// entering an inline block-comment line, or finishing the chunk.
///
/// # Safety
/// `scan <= chunk.len()` and `*state.out_ptr` has sufficient reserved capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn scan_clean_blocks<V: SimdBlock, M: Mode, B: BlockEventMatcher>(
    matcher: B,
    (prepared, prep_close): (B::Prepared<V>, PreparedSearcher<V>),
    (v_nl, v_cr, v_space): (V, V, V),
    stripper: &mut BlockStripper<'_>,
    (chunk, mut scan, is_eof): (&[u8], usize, bool),
    state: &mut ScanState<'_>,
) -> BlockGeneralStep {
    let (len, ptr) = (chunk.len(), chunk.as_ptr());
    while scan + V::LANES <= len {
        // SAFETY: `scan + V::LANES <= len`.
        let v = unsafe { V::load_unaligned(ptr.add(scan)) };
        let nl_mask = v.eq_mask(v_nl);
        // SAFETY: `scan + V::LANES <= len`.
        let (line_mask, open_mask) = unsafe { matcher.match_block(prepared, v, chunk, scan) };

        if (line_mask | open_mask) == 0
            // SAFETY: `scan + V::LANES <= len` and output capacity guaranteed.
            && unsafe {
                try_skip_clean_block::<V, M>(v, (v_cr, v_space), chunk, scan, nl_mask, state)
            }
        {
            scan += V::LANES;
            continue;
        }

        // SAFETY: `scan + V::LANES <= len` and output capacity guaranteed.
        match unsafe {
            process_block_general::<V, M, B>(
                matcher,
                (prepared, prep_close, v_nl, v_space),
                (v, nl_mask, line_mask, open_mask),
                (stripper, chunk, scan, is_eof),
                state,
            )
        } {
            BlockGeneralStep::ContinueClean(next) => scan = next,
            step => return step,
        }
    }
    BlockGeneralStep::ContinueClean(scan)
}

/// # Safety
/// `*out_ptr` must have reserved capacity for at least `stripper.pending_line.len() + chunk.len() + 64` bytes.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn process_block_simd<V: SimdBlock, M: Mode, B: BlockEventMatcher>(
    matcher: B,
    stripper: &mut BlockStripper<'_>,
    consecutive_empty: &mut bool,
    chunk: &[u8],
    is_eof: bool,
    out_ptr: &mut *mut u8,
) -> usize {
    let prep_close = PreparedSearcher::<V>::new(stripper.close);
    let (mut scan, mut inline_out_start) =
        if unlikely(stripper.block_depth > 0 || stripper.line_had_block) {
            // SAFETY: caller guarantees `*out_ptr` capacity and `V`'s target features.
            match unsafe {
                resume_chunk_entry::<V, M>(
                    stripper,
                    prep_close,
                    consecutive_empty,
                    chunk,
                    is_eof,
                    out_ptr,
                )
            } {
                Ok(res) => res,
                Err(consumed) => return consumed,
            }
        } else {
            (0, *out_ptr)
        };

    let len = chunk.len();
    let (v_nl, v_cr, v_space) = (V::splat(b'\n'), V::splat(b'\r'), V::splat(b' '));
    let prepared = matcher.prepare::<V>();
    let mut state = ScanState {
        copy_start: scan,
        line_start: scan,
        line_non_ws: false,
        consecutive_empty,
        out_ptr,
    };

    'outer: while scan < len {
        if stripper.line_had_block {
            // SAFETY: `scan <= len`, `inline_out_start <= *state.out_ptr`, capacity guaranteed.
            match unsafe {
                process_inline_line::<V, M, B>(
                    matcher,
                    (prepared, prep_close, v_nl),
                    stripper,
                    (chunk, scan, is_eof),
                    inline_out_start,
                    (state.out_ptr, state.consecutive_empty),
                )
            } {
                InlineStep::LineEnded(next) => {
                    (scan, state.line_start, state.copy_start, state.line_non_ws) =
                        (next, next, next, false);
                    continue 'outer;
                }
                InlineStep::Return(consumed) => return consumed,
            }
        }

        // SAFETY: `scan <= len` and output capacity guaranteed.
        match unsafe {
            scan_clean_blocks::<V, M, B>(
                matcher,
                (prepared, prep_close),
                (v_nl, v_cr, v_space),
                stripper,
                (chunk, scan, is_eof),
                &mut state,
            )
        } {
            BlockGeneralStep::ContinueClean(next) => scan = next,
            BlockGeneralStep::ContinueInline(next_pos, inline_start) => {
                (scan, inline_out_start) = (next_pos, inline_start);
                continue 'outer;
            }
            BlockGeneralStep::Return(consumed) => return consumed,
        }

        // SAFETY: `state.copy_start <= state.line_start <= scan <= len`, capacity guaranteed.
        match unsafe {
            process_block_tail::<V, M, B>(
                matcher,
                prep_close,
                stripper,
                (chunk, scan, is_eof),
                (state.copy_start, state.line_start, state.line_non_ws),
                (state.out_ptr, state.consecutive_empty),
            )
        } {
            BlockGeneralStep::ContinueClean(next) => scan = next,
            BlockGeneralStep::ContinueInline(next_pos, inline_start) => {
                (scan, inline_out_start) = (next_pos, inline_start);
            }
            BlockGeneralStep::Return(consumed) => return consumed,
        }
    }

    if stripper.line_had_block {
        // SAFETY: `inline_out_start <= *state.out_ptr` and capacity guaranteed.
        return unsafe {
            finish_inline_boundary::<M>(
                inline_out_start,
                stripper,
                state.out_ptr,
                state.consecutive_empty,
                is_eof,
                len,
            )
        };
    }

    // SAFETY: `state.copy_start <= state.line_start <= len`.
    unsafe {
        flush_range(chunk, state.copy_start, state.line_start, state.out_ptr);
    }
    state.line_start
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::CommentStripper;

    /// Simple byte-by-byte reference oracle implementing Complete Block Erasure.
    #[allow(clippy::too_many_lines)]
    fn reference_strip_block(
        input: &[u8],
        line_delim: Option<&[u8]>,
        block: BlockDelimiter<'_>,
        mode: EmptyLineMode,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cur_line: Vec<u8> = Vec::new();
        let mut line_had_block = false;
        let mut depth = 0usize;
        let mut consecutive_empty = false;
        let mut i = 0usize;
        let n = input.len();

        let emit_clean_line = |line: &[u8], out: &mut Vec<u8>, ce: &mut bool| {
            let line = line.strip_suffix(b"\r").unwrap_or(line);
            let is_blank = line
                .iter()
                .all(|&b| matches!(b, b' ' | b'\t' | b'\r' | 0x0c));
            match mode {
                EmptyLineMode::Keep => {
                    out.extend_from_slice(line);
                    out.push(b'\n');
                }
                EmptyLineMode::Remove => {
                    if !is_blank {
                        out.extend_from_slice(line);
                        out.push(b'\n');
                    }
                }
                EmptyLineMode::Squeeze => {
                    if is_blank {
                        if !*ce {
                            *ce = true;
                            out.push(b'\n');
                        }
                    } else {
                        *ce = false;
                        out.extend_from_slice(line);
                        out.push(b'\n');
                    }
                }
            }
        };

        let emit_line_comment = |line: &[u8], out: &mut Vec<u8>, ce: &mut bool| {
            let trimmed = trim_trailing_ascii_whitespace(line);
            match mode {
                EmptyLineMode::Keep => {
                    out.extend_from_slice(trimmed);
                    out.push(b'\n');
                }
                EmptyLineMode::Remove => {
                    if !trimmed.is_empty() {
                        out.extend_from_slice(trimmed);
                        out.push(b'\n');
                    }
                }
                EmptyLineMode::Squeeze => {
                    if !trimmed.is_empty() {
                        *ce = false;
                        out.extend_from_slice(trimmed);
                        out.push(b'\n');
                    } else if !*ce {
                        *ce = true;
                        out.push(b'\n');
                    }
                }
            }
        };

        let emit_block_line = |line: &[u8], out: &mut Vec<u8>, ce: &mut bool| {
            let trimmed = trim_trailing_ascii_whitespace(line);
            if !trimmed.is_empty() {
                if mode == EmptyLineMode::Squeeze {
                    *ce = false;
                }
                out.extend_from_slice(trimmed);
                out.push(b'\n');
            }
        };

        while i < n {
            if depth > 0 {
                if block.nested {
                    let o_match = input[i..].starts_with(block.open);
                    let c_match = input[i..].starts_with(block.close);
                    match (o_match, c_match) {
                        (true, true) => {
                            if block.open.len() >= block.close.len() {
                                depth += 1;
                                i += block.open.len();
                            } else {
                                depth -= 1;
                                i += block.close.len();
                            }
                        }
                        (true, false) => {
                            depth += 1;
                            i += block.open.len();
                        }
                        (false, true) => {
                            depth -= 1;
                            i += block.close.len();
                        }
                        (false, false) => {
                            i += 1;
                        }
                    }
                } else if input[i..].starts_with(block.close) {
                    depth = 0;
                    i += block.close.len();
                } else {
                    i += 1;
                }
                continue;
            }

            if input[i] == b'\n' {
                if line_had_block {
                    emit_block_line(&cur_line, &mut out, &mut consecutive_empty);
                } else {
                    emit_clean_line(&cur_line, &mut out, &mut consecutive_empty);
                }
                cur_line.clear();
                line_had_block = false;
                i += 1;
                continue;
            }

            let o_match = input[i..].starts_with(block.open);
            let l_match = line_delim.is_some_and(|ld| input[i..].starts_with(ld));
            let take_block = match (o_match, l_match) {
                (true, true) => block.open.len() >= line_delim.unwrap().len(),
                (true, false) => true,
                _ => false,
            };
            let take_line = match (o_match, l_match) {
                (true, true) => line_delim.unwrap().len() > block.open.len(),
                (false, true) => true,
                _ => false,
            };

            if take_block {
                line_had_block = true;
                depth = 1;
                i += block.open.len();
                continue;
            }
            if take_line {
                let ld_len = line_delim.unwrap().len();
                i += ld_len;
                while i < n && input[i] != b'\n' {
                    i += 1;
                }
                if i < n && input[i] == b'\n' {
                    i += 1;
                }
                if line_had_block {
                    emit_block_line(&cur_line, &mut out, &mut consecutive_empty);
                } else {
                    emit_line_comment(&cur_line, &mut out, &mut consecutive_empty);
                }
                cur_line.clear();
                line_had_block = false;
                continue;
            }

            cur_line.push(input[i]);
            i += 1;
        }

        if depth > 0 || line_had_block {
            emit_block_line(&cur_line, &mut out, &mut consecutive_empty);
        } else if !cur_line.is_empty() {
            emit_clean_line(&cur_line, &mut out, &mut consecutive_empty);
        }

        out
    }

    fn run_chunked(
        input: &[u8],
        line_delim: Option<&[u8]>,
        block: BlockDelimiter<'_>,
        mode: EmptyLineMode,
        chunk_size: usize,
    ) -> Vec<u8> {
        let mut stripper = CommentStripper::with_block(line_delim, block, mode);
        crate::engine::run_chunked_chunks(input, chunk_size, |chunk, is_eof, out| {
            stripper.process_chunk(chunk, is_eof, out)
        })
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_fused_clean_keep_block_mode_boundaries() {
        let configs: &[(Option<&[u8]>, BlockDelimiter<'_>)] = &[
            (
                None,
                BlockDelimiter {
                    open: b"/*",
                    close: b"*/",
                    nested: false,
                },
            ),
            (
                Some(b"//"),
                BlockDelimiter {
                    open: b"/*",
                    close: b"*/",
                    nested: false,
                },
            ),
            (
                Some(b"--"),
                BlockDelimiter {
                    open: b"<!--",
                    close: b"-->",
                    nested: false,
                },
            ),
            (
                Some(b"#"),
                BlockDelimiter {
                    open: b"<!--",
                    close: b"-->",
                    nested: false,
                },
            ),
        ];

        for &(ld, blk) in configs {
            // Clean multi-block input containing no opener, line delimiter, or CR.
            let mut clean = Vec::new();
            for _ in 0..9 {
                clean.extend_from_slice(b"let value = compute(alpha, beta) + 1;\n");
            }
            clean.extend_from_slice(b"tail without newline");
            let expected_clean = reference_strip_block(&clean, ld, blk, EmptyLineMode::Keep);

            for cs in [7, 17, 63, 64, 65, clean.len()] {
                assert_eq!(
                    run_chunked(&clean, ld, blk, EmptyLineMode::Keep, cs),
                    expected_clean,
                    "clean open={:?} ld={ld:?} cs={cs}",
                    blk.open
                );
            }

            // Non-EOF clean chunk consumes through its last newline.
            let mut stripper = CommentStripper::with_block(ld, blk, EmptyLineMode::Keep);
            let mut out = Vec::new();
            let last_nl = clean.iter().rposition(|&b| b == b'\n').unwrap();
            assert_eq!(stripper.process_chunk(&clean, false, &mut out), last_nl + 1);
            assert_eq!(out, &clean[..=last_nl]);

            // Clean no-newline chunk returns 0 when !is_eof and appends newline at EOF.
            let no_nl = vec![b'a'; 130];
            let mut stripper = CommentStripper::with_block(ld, blk, EmptyLineMode::Keep);
            let mut out = Vec::new();
            assert_eq!(stripper.process_chunk(&no_nl, false, &mut out), 0);
            assert_eq!(out.len(), 0);
            assert_eq!(stripper.process_chunk(&no_nl, true, &mut out), no_nl.len());
            assert_eq!(out.len(), no_nl.len() + 1);
            assert_eq!(out.last(), Some(&b'\n'));

            // Opener starting at lane 63 spans a 64-byte SIMD block boundary and is split
            // across chunk boundaries (including partial-prefix chunk ends).
            let mut open_hit = vec![b'k'; 63];
            open_hit.extend_from_slice(blk.open);
            open_hit.extend_from_slice(b" secret ");
            open_hit.extend_from_slice(blk.close);
            open_hit.extend_from_slice(b" after\nkeep\n");
            let expected_open = reference_strip_block(&open_hit, ld, blk, EmptyLineMode::Keep);
            for cs in [17, 63, 64, 65, open_hit.len()] {
                assert_eq!(
                    run_chunked(&open_hit, ld, blk, EmptyLineMode::Keep, cs),
                    expected_open,
                    "open hit open={:?} ld={ld:?} cs={cs}",
                    blk.open
                );
            }

            // Line delimiter starting at lane 63 spans a block boundary.
            if let Some(line_delim) = ld {
                let mut line_hit = vec![b'k'; 63];
                line_hit.extend_from_slice(line_delim);
                line_hit.extend_from_slice(b" line comment text\nkeep = 2;\n");
                let expected_line = reference_strip_block(&line_hit, ld, blk, EmptyLineMode::Keep);
                for cs in [17, 63, 64, 65, line_hit.len()] {
                    assert_eq!(
                        run_chunked(&line_hit, ld, blk, EmptyLineMode::Keep, cs),
                        expected_line,
                        "line hit open={:?} ld={ld:?} cs={cs}",
                        blk.open
                    );
                }
            }

            // CR anywhere bails out of the fast path and preserves Keep-mode semantics.
            let mut cr_hit = vec![b'x'; 63];
            cr_hit.extend_from_slice(b"\r\nbeta\rgamma\nend");
            let expected_cr = reference_strip_block(&cr_hit, ld, blk, EmptyLineMode::Keep);
            for cs in [7, 17, 63, 64, 65, cr_hit.len()] {
                assert_eq!(
                    run_chunked(&cr_hit, ld, blk, EmptyLineMode::Keep, cs),
                    expected_cr,
                    "cr hit open={:?} ld={ld:?} cs={cs}",
                    blk.open
                );
            }
        }
    }

    #[test]
    fn test_confirmed_complete_block_erasure_semantics() {
        let blk = BlockDelimiter {
            open: b"/*",
            close: b"*/",
            nested: false,
        };

        // 1. Code before and after a multi-line comment -> joined on one line in all modes.
        let inp1 = b"foo(); /* line 1\nline 2\nline 3 */ bar();\n";
        for mode in [
            EmptyLineMode::Remove,
            EmptyLineMode::Keep,
            EmptyLineMode::Squeeze,
        ] {
            let out = run_chunked(inp1, None, blk, mode, 1024);
            assert_eq!(out, b"foo();  bar();\n", "mode={mode:?}");
        }

        // 2. Full-line multi-line block comment -> completely erased in all modes.
        let inp2 = b"code1();\n/* line 1\nline 2\nline 3 */\ncode2();\n";
        for mode in [
            EmptyLineMode::Remove,
            EmptyLineMode::Keep,
            EmptyLineMode::Squeeze,
        ] {
            let out = run_chunked(inp2, None, blk, mode, 1024);
            assert_eq!(out, b"code1();\ncode2();\n", "mode={mode:?}");
        }

        // 3. Real blank lines outside block comments preserve normal -r / -k / -s behavior.
        let inp3 = b"code1();\n\n/* line 1\nline 2 */\n\ncode2();\n";
        assert_eq!(
            run_chunked(inp3, None, blk, EmptyLineMode::Remove, 1024),
            b"code1();\ncode2();\n"
        );
        assert_eq!(
            run_chunked(inp3, None, blk, EmptyLineMode::Keep, 1024),
            b"code1();\n\n\ncode2();\n"
        );
        assert_eq!(
            run_chunked(inp3, None, blk, EmptyLineMode::Squeeze, 1024),
            b"code1();\n\ncode2();\n"
        );

        // 4. Unclosed block comment at EOF.
        let unclosed_full = b"code1();\n/* unclosed\nline 2";
        let unclosed_inline = b"code1(); /* unclosed\nline 2";
        for mode in [
            EmptyLineMode::Remove,
            EmptyLineMode::Keep,
            EmptyLineMode::Squeeze,
        ] {
            assert_eq!(
                run_chunked(unclosed_full, None, blk, mode, 1024),
                b"code1();\n"
            );
            assert_eq!(
                run_chunked(unclosed_inline, None, blk, mode, 1024),
                b"code1();\n"
            );
            // Also verify 1-byte chunks (exercises empty final EOF flush with stashed pending_line).
            assert_eq!(
                run_chunked(unclosed_inline, None, blk, mode, 1),
                b"code1();\n"
            );
        }
    }

    #[test]
    fn test_combined_lua_overlapping_and_nested_traps() {
        // Lua: `--` vs `--[[ ... ]]` (longest match wins).
        let lua_blk = BlockDelimiter {
            open: b"--[[",
            close: b"]]",
            nested: false,
        };
        let lua_in = b"x = 1 -- line comment\n--[[ block\ncomment ]] y = 2\n";
        for cs in [1, 2, 3, 7, 64, 1024] {
            let got = run_chunked(lua_in, Some(b"--"), lua_blk, EmptyLineMode::Remove, cs);
            assert_eq!(got, b"x = 1\n y = 2\n", "chunk_size={cs}");
        }

        // Nested self-overlap traps: `/*/`, `/*/*/`, `/**/`.
        let nested_blk = BlockDelimiter {
            open: b"/*",
            close: b"*/",
            nested: true,
        };
        let trap_in = b"a /*/ still open */ b\nc /* /*/ still depth 2 */ */ d\ne /**/ f\n";
        for cs in [1, 2, 3, 5, 64, 1024] {
            let got = run_chunked(trap_in, None, nested_blk, EmptyLineMode::Remove, cs);
            let exp = reference_strip_block(trap_in, None, nested_blk, EmptyLineMode::Remove);
            assert_eq!(got, exp, "chunk_size={cs}");
        }
    }

    #[test]
    fn test_identical_open_close_and_long_delimiters_and_eof_reset() {
        let py_blk = BlockDelimiter {
            open: b"\"\"\"",
            close: b"\"\"\"",
            nested: false,
        };
        let py_in = b"x = 1\n\"\"\"doc\nstring\"\"\"\ny = 2\n";
        assert_eq!(
            run_chunked(py_in, Some(b"#"), py_blk, EmptyLineMode::Remove, 2),
            b"x = 1\ny = 2\n"
        );

        // > 64-byte delimiters.
        let long_open = [b'['; 70];
        let long_close = [b']'; 70];
        let long_blk = BlockDelimiter {
            open: &long_open,
            close: &long_close,
            nested: false,
        };
        let mut long_in = Vec::new();
        long_in.extend_from_slice(b"before ");
        long_in.extend_from_slice(&long_open);
        long_in.extend_from_slice(b"secret\nlines");
        long_in.extend_from_slice(&long_close);
        long_in.extend_from_slice(b" after\n");
        assert_eq!(
            run_chunked(&long_in, None, long_blk, EmptyLineMode::Remove, 17),
            b"before  after\n"
        );

        // EOF state reset: reusing the same stripper after an unclosed block comment.
        let blk = BlockDelimiter {
            open: b"/*",
            close: b"*/",
            nested: false,
        };
        let mut stripper = CommentStripper::with_block(None, blk, EmptyLineMode::Squeeze);
        let mut out1 = Vec::new();
        let _ = stripper.process_chunk(b"a /* unclosed", true, &mut out1);
        assert_eq!(out1, b"a\n");
        assert!(!stripper.in_block_comment());

        let mut out2 = Vec::new();
        let _ = stripper.process_chunk(b"b\n", true, &mut out2);
        assert_eq!(out2, b"b\n");
    }

    #[test]
    fn test_exhaustive_pseudorandom_against_reference() {
        let mut seed = 0x5EED_CAFE_1234_5678u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let configs: &[(Option<&[u8]>, BlockDelimiter<'_>)] = &[
            (
                None,
                BlockDelimiter {
                    open: b"/*",
                    close: b"*/",
                    nested: false,
                },
            ),
            (
                Some(b"//"),
                BlockDelimiter {
                    open: b"/*",
                    close: b"*/",
                    nested: false,
                },
            ),
            (
                Some(b"--"),
                BlockDelimiter {
                    open: b"--[[",
                    close: b"]]",
                    nested: false,
                },
            ),
            (
                Some(b"//"),
                BlockDelimiter {
                    open: b"/*",
                    close: b"*/",
                    nested: true,
                },
            ),
            (
                None,
                BlockDelimiter {
                    open: b"\"\"\"",
                    close: b"\"\"\"",
                    nested: false,
                },
            ),
            (
                None,
                BlockDelimiter {
                    open: b"{",
                    close: b"}",
                    nested: true,
                },
            ),
        ];

        for &(line_delim, blk) in configs {
            let mut input = Vec::with_capacity(600);
            for _ in 0..120 {
                match next_u64() % 14 {
                    0 => input.extend_from_slice(blk.open),
                    1 => input.extend_from_slice(blk.close),
                    2 => {
                        if let Some(ld) = line_delim {
                            input.extend_from_slice(ld);
                        } else {
                            input.extend_from_slice(b"code");
                        }
                    }
                    3 => input.push(b'\n'),
                    4 => input.extend_from_slice(b"\r\n"),
                    5 => input.extend_from_slice(b"   \t"),
                    6 => input.extend_from_slice(b"foo();"),
                    7 => input.push(b'/'),
                    8 => input.push(b'*'),
                    9 => input.push(b'-'),
                    10 => input.push(b'"'),
                    11 => input.extend_from_slice(&[0xC3, 0xA9, 0xFF]),
                    12 => input.extend_from_slice(b"abcdefghijklmnopqrstuvwxyz0123456789"),
                    _ => input.push(b' '),
                }
            }

            for mode in [
                EmptyLineMode::Remove,
                EmptyLineMode::Keep,
                EmptyLineMode::Squeeze,
            ] {
                let expected = reference_strip_block(&input, line_delim, blk, mode);
                for cs in [1, 2, 3, 7, 17, 64, 71, input.len().max(1)] {
                    let actual = run_chunked(&input, line_delim, blk, mode, cs);
                    assert_eq!(
                        actual, expected,
                        "mismatch for mode={mode:?}, nested={}, chunk_size={cs}",
                        blk.nested
                    );
                }
            }
        }
    }

    #[test]
    fn test_block_simd_boundaries_inline_long_lines_and_nested_pivot_edge_cases() {
        // 1. Short-comment 64-byte probe boundaries, CRLF vs bare CR after `*/`, and long Case B inline lines.
        let mut long_inline = Vec::new();
        long_inline.extend_from_slice(b"let r = a / b; /* c1 */ ");
        long_inline.extend(std::iter::repeat_n(b'x', 90));
        long_inline.extend_from_slice(b" /* c2 */ ");
        long_inline.extend(std::iter::repeat_n(b'y', 70));
        long_inline.extend_from_slice(b" // trailing\r\n");
        // Comment closing right at 63/64/65 bytes after `/*`, followed by `\r\n`, `\rfoo`, and `\n`.
        for body_len in [61usize, 62, 63, 64, 65] {
            long_inline.extend_from_slice(b"/*");
            long_inline.extend(std::iter::repeat_n(b'*', body_len));
            long_inline.extend_from_slice(b"*/\r\n");
            long_inline.extend_from_slice(b"p /*");
            long_inline.extend(std::iter::repeat_n(b'a', body_len));
            long_inline.extend_from_slice(b"*/\rq\n");
        }

        let configs: &[(Option<&[u8]>, BlockDelimiter<'_>)] = &[
            (
                Some(b"//"),
                BlockDelimiter {
                    open: b"/*",
                    close: b"*/",
                    nested: false,
                },
            ),
            (
                Some(b"--"),
                BlockDelimiter {
                    open: b"/*",
                    close: b"*/",
                    nested: false,
                },
            ),
            (
                Some(b"//"),
                BlockDelimiter {
                    open: b"/*",
                    close: b"*/",
                    nested: true,
                },
            ),
        ];

        for &(ld, blk) in configs {
            for mode in [
                EmptyLineMode::Remove,
                EmptyLineMode::Keep,
                EmptyLineMode::Squeeze,
            ] {
                let expected = reference_strip_block(&long_inline, ld, blk, mode);
                for cs in [1, 2, 17, 63, 64, 65, 128, long_inline.len()] {
                    let actual = run_chunked(&long_inline, ld, blk, mode, cs);
                    assert_eq!(
                        actual, expected,
                        "ld={ld:?} nested={} mode={mode:?} cs={cs}",
                        blk.nested
                    );
                }
            }
        }

        // 2. Nested pivot edge cases: `open[0] == close[1]` with multi-byte and same-first delimiters.
        let pivot_cases: &[(BlockDelimiter<'_>, &[u8])] = &[
            (
                BlockDelimiter {
                    open: b"/*!",
                    close: b"*/!",
                    nested: true,
                },
                b"a /*! outer /*! inner */! a*/* still */! b\n",
            ),
            (
                BlockDelimiter {
                    open: b"/*",
                    close: b"//",
                    nested: true,
                },
                b"x /* outer /* inner // still // y\n",
            ),
            (
                BlockDelimiter {
                    open: b"{-",
                    close: b"-}",
                    nested: true,
                },
                b"f x {- a {- b -} c -} y\n",
            ),
        ];

        for &(blk, input) in pivot_cases {
            let expected = reference_strip_block(input, None, blk, EmptyLineMode::Remove);
            for cs in [1, 2, 3, 5, 64, input.len()] {
                let actual = run_chunked(input, None, blk, EmptyLineMode::Remove, cs);
                assert_eq!(
                    actual, expected,
                    "open={:?} close={:?} cs={cs}",
                    blk.open, blk.close
                );
            }
        }
    }
}
