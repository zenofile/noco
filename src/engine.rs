// SPDX-License-Identifier: MIT

//! High-performance comment stripping engine with zero dynamic allocations in the processing loop.

pub use crate::block::BlockDelimiter;
use crate::block::BlockStripper;
#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
use crate::simd::BaselineChunk;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::simd::{memchr_avx2, memchr2_avx2, memmem_2byte_avx2, memmem_avx2};
use crate::simd::{
    memchr_impl, memchr_simd, memchr2_impl, memmem_2byte_impl, memmem_2byte_simd, memmem_impl,
    memmem_simd, memrchr_simd,
};
use core::hint::{cold_path, likely, unlikely};
#[cfg(target_arch = "x86")]
use std::arch::x86 as x86_arch;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64 as x86_arch;
use std::simd::cmp::{SimdPartialEq, SimdPartialOrd};
use std::simd::prelude::*;

/// Returns `mask >> 1` with the lane-boundary bit supplied from the lookahead byte.
#[inline(always)]
#[allow(clippy::inline_always)]
fn shifted_mask_with_lookahead(mask: u64, next_is_match: bool, lanes: usize) -> u64 {
    (mask >> 1) | (u64::from(next_is_match) << (lanes - 1))
}

/// Returns the highest set lane index in a nonzero bitmask.
#[inline(always)]
#[allow(clippy::inline_always)]
const fn last_set_lane(mask: u64) -> usize {
    63 - mask.leading_zeros() as usize
}

/// Mode for handling empty/blank lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EmptyLineMode {
    /// Remove lines that are empty or whitespace-only after comment stripping. (Default)
    #[default]
    Remove,
    /// Keep blank/empty lines intact (preserving original line numbers).
    Keep,
    /// Squeeze multiple consecutive blank lines into a single blank line.
    Squeeze,
}

#[derive(Clone, Copy)]
pub enum DelimiterSearcher<'a> {
    Single(u8),
    Two(u8, u8),
    Multi(&'a [u8]),
}

impl<'a> DelimiterSearcher<'a> {
    /// Create a new delimiter searcher.
    ///
    /// # Panics
    /// Panics if `delimiter` is empty.
    #[must_use]
    pub const fn new(delimiter: &'a [u8]) -> Self {
        match delimiter.len() {
            0 => panic!("delimiter cannot be empty"),
            1 => Self::Single(delimiter[0]),
            2 => Self::Two(delimiter[0], delimiter[1]),
            _ => Self::Multi(delimiter),
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub fn find_in(&self, haystack: &[u8]) -> Option<usize> {
        match self {
            Self::Single(b) => memchr_simd(*b, haystack),
            Self::Two(b0, b1) => memmem_2byte_simd(*b0, *b1, haystack),
            Self::Multi(needle) => memmem_simd(needle, haystack),
        }
    }

    /// Searches `haystack` using the backend `V`'s native fast search routine without
    /// runtime CPU-feature re-dispatch or EVEX `k`-mask pollution on Zen 4.
    ///
    /// # Safety
    /// Must only be called when the CPU features required by `V` are active.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub(crate) unsafe fn find_in_block<V: SimdBlock>(&self, haystack: &[u8]) -> Option<usize> {
        // SAFETY: caller guarantees `V`'s target features are active.
        unsafe {
            match self {
                Self::Single(b) => V::find_byte(*b, haystack),
                Self::Two(b0, b1) => V::find_2byte(*b0, *b1, haystack),
                Self::Multi(needle) => V::find_multi(needle, haystack),
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub const fn first_byte(&self) -> u8 {
        match self {
            Self::Single(b) | Self::Two(b, _) => *b,
            Self::Multi(needle) => needle[0],
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub const fn second_byte(&self) -> Option<u8> {
        match self {
            Self::Single(_) => None,
            Self::Two(_, b1) => Some(*b1),
            Self::Multi(needle) => Some(needle[1]),
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub const fn delimiter_len(&self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Two(_, _) => 2,
            Self::Multi(needle) => needle.len(),
        }
    }
}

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
        let mut i = 0;
        while i < delimiter.len() {
            assert!(
                delimiter[i] != b'\n' && delimiter[i] != b'\r',
                "comment delimiter cannot contain newline characters"
            );
            i += 1;
        }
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
                None => dispatch_no_comments(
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

/// Delimiter set that invalidates the fused clean-Keep fast path.
#[derive(Clone, Copy)]
pub(crate) struct CleanKeepFilter<'a> {
    line: Option<DelimiterSearcher<'a>>,
    open: Option<DelimiterSearcher<'a>>,
}

impl<'a> CleanKeepFilter<'a> {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub(crate) const fn line_only(delim: DelimiterSearcher<'a>) -> Self {
        Self {
            line: Some(delim),
            open: None,
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub(crate) const fn block(
        line: Option<DelimiterSearcher<'a>>,
        open: DelimiterSearcher<'a>,
    ) -> Self {
        Self {
            line,
            open: Some(open),
        }
    }
}

#[derive(Clone, Copy)]
struct CleanKeepPrepared<V: SimdBlock> {
    v_cr: V,
    line_b0: V,
    line_b1: V,
    line_b1_byte: u8,
    open_b0: V,
    open_b1: V,
    open_b1_byte: u8,
    has_multi: bool,
}

impl<V: SimdBlock> CleanKeepPrepared<V> {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn new(filter: CleanKeepFilter<'_>) -> Self {
        let line_b0 = filter.line.map_or(b'\0', |d| d.first_byte());
        let line_b1 = filter.line.and_then(|d| d.second_byte()).unwrap_or(line_b0);
        let open_b0 = filter.open.map_or(b'\0', |d| d.first_byte());
        let open_b1 = filter.open.and_then(|d| d.second_byte()).unwrap_or(open_b0);
        let has_multi = filter
            .line
            .is_some_and(|d| matches!(d, DelimiterSearcher::Multi(_)))
            || filter
                .open
                .is_some_and(|d| matches!(d, DelimiterSearcher::Multi(_)));
        Self {
            v_cr: V::splat(b'\r'),
            line_b0: V::splat(line_b0),
            line_b1: V::splat(line_b1),
            line_b1_byte: line_b1,
            open_b0: V::splat(open_b0),
            open_b1: V::splat(open_b1),
            open_b1_byte: open_b1,
            has_multi,
        }
    }
}

/// Returns `true` if `searcher` has a full exact match starting at `pos`.
///
/// # Safety
/// `pos < chunk.len()`.
#[inline(always)]
#[allow(clippy::inline_always)]
fn clean_delim_matches_at(searcher: DelimiterSearcher<'_>, chunk: &[u8], pos: usize) -> bool {
    matches!(
        verify_searcher(searcher, chunk, pos, true),
        MatchStatus::Match
    )
}

/// Returns a candidate start bitmask for `searcher` in a full SIMD block, using the
/// precomputed `(v0, v1)` splats.
///
/// # Safety
/// `block_start + V::LANES <= chunk.len()`.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) unsafe fn match_searcher_prepared<V: SimdBlock>(
    searcher: DelimiterSearcher<'_>,
    prepared: (V, V),
    v: V,
    chunk: &[u8],
    block_start: usize,
) -> u64 {
    match searcher {
        DelimiterSearcher::Single(_) => v.eq_mask_sparse(prepared.0),
        DelimiterSearcher::Two(b0, b1) => {
            // SAFETY: caller guarantees `block_start + V::LANES <= chunk.len()`.
            unsafe { match_two_byte_prefix(b0, b1, prepared, v, chunk, block_start) }
        }
        DelimiterSearcher::Multi(needle) => {
            // SAFETY: caller guarantees `block_start + V::LANES <= chunk.len()`.
            unsafe { match_two_byte_prefix(needle[0], needle[1], prepared, v, chunk, block_start) }
        }
    }
}

/// Verifies candidate start positions from block candidate masks, returning `true` if any
/// candidate is a full exact delimiter match. Single/two-byte candidates are already exact.
///
/// # Safety
/// Candidate bits must come from a candidate-mask computation at `block_start`.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn clean_delim_candidates_match(
    searcher: DelimiterSearcher<'_>,
    chunk: &[u8],
    block_start: usize,
    mut candidates: u64,
) -> bool {
    match searcher {
        DelimiterSearcher::Single(_) | DelimiterSearcher::Two(..) => candidates != 0,
        DelimiterSearcher::Multi(needle) => {
            while candidates != 0 {
                let pos = block_start + candidates.trailing_zeros() as usize;
                // A partial delimiter at chunk end is not a delimiter event, matching the
                // whole-chunk clean predicate; only a full match invalidates the fast path.
                // Multi-byte matches can span SIMD block boundaries because verification
                // reads the full chunk.
                if matches!(
                    verify_searcher(DelimiterSearcher::Multi(needle), chunk, pos, true),
                    MatchStatus::Match
                ) {
                    return true;
                }
                candidates &= candidates - 1;
            }
            false
        }
    }
}

/// Branchless candidate mask for one full interior block whose lookahead byte at
/// `block_start + V::LANES` is in bounds.
///
/// `KIND`: `0` = inactive, `1` = single-byte delimiter, `2` = two-or-more-byte delimiter.
#[inline(always)]
#[allow(clippy::inline_always)]
fn clean_candidates_block<V: SimdBlock, const KIND: u8>(
    v: V,
    p0: V,
    p1: V,
    b1: u8,
    next_byte: u8,
) -> u64 {
    if const { KIND == 0 } {
        return 0;
    }
    let b0_mask = v.eq_mask_sparse(p0);
    if const { KIND == 1 } {
        return b0_mask;
    }
    let b1_mask = v.eq_mask_sparse(p1);
    let b1_shifted = shifted_mask_with_lookahead(b1_mask, next_byte == b1, V::LANES);
    b0_mask & b1_shifted
}

/// Returns `true` if a full SIMD block contains CR or any exact delimiter/open match.
///
/// This is only reached on candidate events; keeping it out of line avoids duplicating the
/// shared matcher fast path into every call site of the clean-Keep hot loop.
///
/// # Safety
/// `block_start + V::LANES <= chunk.len()`.
#[inline(never)]
unsafe fn clean_block_has_exact_event<V: SimdBlock>(
    filter: CleanKeepFilter<'_>,
    prepared: CleanKeepPrepared<V>,
    chunk: &[u8],
    block_start: usize,
) -> bool {
    // SAFETY: caller guarantees `block_start + V::LANES <= chunk.len()`.
    let v = unsafe { V::load_unaligned(chunk.as_ptr().add(block_start)) };
    if v.eq_mask_sparse(prepared.v_cr) != 0 {
        return true;
    }
    if let Some(line) = filter.line {
        // SAFETY: caller guarantees block bounds.
        let candidates = unsafe {
            match_searcher_prepared::<V>(
                line,
                (prepared.line_b0, prepared.line_b1),
                v,
                chunk,
                block_start,
            )
        };
        // SAFETY: candidates came from the same block/start.
        if unsafe { clean_delim_candidates_match(line, chunk, block_start, candidates) } {
            return true;
        }
    }
    if let Some(open) = filter.open {
        // SAFETY: caller guarantees block bounds.
        let candidates = unsafe {
            match_searcher_prepared::<V>(
                open,
                (prepared.open_b0, prepared.open_b1),
                v,
                chunk,
                block_start,
            )
        };
        // SAFETY: candidates came from the same block/start.
        if unsafe { clean_delim_candidates_match(open, chunk, block_start, candidates) } {
            return true;
        }
    }
    false
}

/// Fused single-pass clean-Keep scanner specialized on delimiter shape.
///
/// # Safety
/// Caller guarantees `chunk` is non-empty, `*out_ptr` has capacity for at least
/// `chunk.len() + 64` bytes, and the target features required by `V` are active.
#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_lines)]
unsafe fn try_process_clean_keep_inner<V: SimdBlock, const LINE_KIND: u8, const OPEN_KIND: u8>(
    filter: CleanKeepFilter<'_>,
    prepared: CleanKeepPrepared<V>,
    chunk: &[u8],
    is_eof: bool,
    out_ptr: &mut *mut u8,
) -> Option<usize> {
    let len = chunk.len();
    let ptr = chunk.as_ptr();
    let mut block_start = 0usize;
    let stride = V::LANES * 4;

    // 4x unrolled group loop.
    //
    // Single-delimiter chunks only need to know whether CR or the delimiter appears,
    // so comparison masks are ORed in vector registers across all four blocks before a
    // single mask test. Other shapes compute per-block candidate bitmasks (which also
    // support two-byte shift lookahead) and branch once per group.
    if const { (LINE_KIND == 1 && OPEN_KIND == 0) || (LINE_KIND == 0 && OPEN_KIND == 1) } {
        let delim_v = if const { LINE_KIND == 1 } {
            prepared.line_b0
        } else {
            prepared.open_b0
        };
        while block_start + stride <= len {
            let base = block_start;
            // SAFETY: `base + 4 * V::LANES <= len`.
            let blocks = unsafe {
                let p = ptr.add(base);
                [
                    V::load_unaligned(p),
                    V::load_unaligned(p.add(V::LANES)),
                    V::load_unaligned(p.add(V::LANES * 2)),
                    V::load_unaligned(p.add(V::LANES * 3)),
                ]
            };
            if V::any_eq2_4(blocks, prepared.v_cr, delim_v) {
                return None;
            }
            block_start += stride;
        }
    } else {
        // Requiring one lookahead byte past the four blocks keeps all loads and two-byte
        // delimiter shift lookaheads in bounds without per-block checks.
        while block_start + stride < len {
            let base = block_start;
            // SAFETY: `base + 4 * V::LANES < len`, so four loads and four lookahead bytes are valid.
            let (v0, v1, v2, v3, next0, next1, next2, next3) = unsafe {
                let p = ptr.add(base);
                (
                    V::load_unaligned(p),
                    V::load_unaligned(p.add(V::LANES)),
                    V::load_unaligned(p.add(V::LANES * 2)),
                    V::load_unaligned(p.add(V::LANES * 3)),
                    *p.add(V::LANES),
                    *p.add(V::LANES * 2),
                    *p.add(V::LANES * 3),
                    *p.add(V::LANES * 4),
                )
            };

            let e0 = v0.eq_mask_sparse(prepared.v_cr)
                | clean_candidates_block::<V, LINE_KIND>(
                    v0,
                    prepared.line_b0,
                    prepared.line_b1,
                    prepared.line_b1_byte,
                    next0,
                )
                | clean_candidates_block::<V, OPEN_KIND>(
                    v0,
                    prepared.open_b0,
                    prepared.open_b1,
                    prepared.open_b1_byte,
                    next0,
                );
            let e1 = v1.eq_mask_sparse(prepared.v_cr)
                | clean_candidates_block::<V, LINE_KIND>(
                    v1,
                    prepared.line_b0,
                    prepared.line_b1,
                    prepared.line_b1_byte,
                    next1,
                )
                | clean_candidates_block::<V, OPEN_KIND>(
                    v1,
                    prepared.open_b0,
                    prepared.open_b1,
                    prepared.open_b1_byte,
                    next1,
                );
            let e2 = v2.eq_mask_sparse(prepared.v_cr)
                | clean_candidates_block::<V, LINE_KIND>(
                    v2,
                    prepared.line_b0,
                    prepared.line_b1,
                    prepared.line_b1_byte,
                    next2,
                )
                | clean_candidates_block::<V, OPEN_KIND>(
                    v2,
                    prepared.open_b0,
                    prepared.open_b1,
                    prepared.open_b1_byte,
                    next2,
                );
            let e3 = v3.eq_mask_sparse(prepared.v_cr)
                | clean_candidates_block::<V, LINE_KIND>(
                    v3,
                    prepared.line_b0,
                    prepared.line_b1,
                    prepared.line_b1_byte,
                    next3,
                )
                | clean_candidates_block::<V, OPEN_KIND>(
                    v3,
                    prepared.open_b0,
                    prepared.open_b1,
                    prepared.open_b1_byte,
                    next3,
                );

            // Any CR or single/two-byte candidate is an exact event; for multi-byte delimiters
            // candidate prefixes need exact verification so only full matches bail out.
            if unlikely((e0 | e1 | e2 | e3) != 0) {
                if !prepared.has_multi {
                    return None;
                }
                // SAFETY: all four blocks are in bounds; exact verification handles cross-block
                // matches because it reads from the full chunk.
                if unsafe {
                    clean_block_has_exact_event::<V>(filter, prepared, chunk, base)
                        || clean_block_has_exact_event::<V>(
                            filter,
                            prepared,
                            chunk,
                            base + V::LANES,
                        )
                        || clean_block_has_exact_event::<V>(
                            filter,
                            prepared,
                            chunk,
                            base + V::LANES * 2,
                        )
                        || clean_block_has_exact_event::<V>(
                            filter,
                            prepared,
                            chunk,
                            base + V::LANES * 3,
                        )
                } {
                    return None;
                }
            }

            block_start += stride;
        }
    }

    // Leftover full blocks use the bounds-checked exact block path.
    while block_start + V::LANES <= len {
        // SAFETY: `block_start + V::LANES <= len`.
        if unsafe { clean_block_has_exact_event::<V>(filter, prepared, chunk, block_start) } {
            return None;
        }
        block_start += V::LANES;
    }

    // Scalar tail: reject CR or any complete delimiter whose start lies in the tail.
    // Delimiters starting in the final full block were already verified against the entire
    // chunk, so matches spanning the block/tail boundary are covered.
    let mut pos = block_start;
    while pos < len {
        // SAFETY: `pos < len`.
        let b = unsafe { *chunk.get_unchecked(pos) };
        if b == b'\r' {
            return None;
        }
        if let Some(line) = filter.line
            && b == line.first_byte()
            && clean_delim_matches_at(line, chunk, pos)
        {
            return None;
        }
        if let Some(open) = filter.open
            && b == open.first_byte()
            && clean_delim_matches_at(open, chunk, pos)
        {
            return None;
        }
        pos += 1;
    }

    // The old fast path found the final newline with a reverse search from the chunk end,
    // which stops after the last (usually short) line. Tracking newline masks across the
    // whole fused scan costs more than that tail scan for non-EOF chunks.
    let last_nl = if is_eof {
        None
    } else {
        memrchr_simd(b'\n', chunk)
    };

    // SAFETY: callers guarantee output capacity and `chunk` is non-empty.
    Some(unsafe { process_keep_clean_chunk(chunk, is_eof, last_nl, out_ptr) })
}

#[inline(always)]
#[allow(clippy::inline_always)]
const fn clean_delim_kind(searcher: DelimiterSearcher<'_>) -> u8 {
    if matches!(searcher, DelimiterSearcher::Single(_)) {
        1
    } else {
        2
    }
}

/// Dispatches the fused scanner over delimiter shapes so the hot block loop has no
/// per-delimiter kind branches.
///
/// # Safety
/// Caller guarantees capacity, non-empty chunk, and `V` target features.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn try_process_clean_keep_dispatch<V: SimdBlock>(
    filter: CleanKeepFilter<'_>,
    prepared: CleanKeepPrepared<V>,
    chunk: &[u8],
    is_eof: bool,
    out_ptr: &mut *mut u8,
) -> Option<usize> {
    let line_kind = filter.line.map_or(0, clean_delim_kind);
    let open_kind = filter.open.map_or(0, clean_delim_kind);
    // SAFETY: caller guarantees capacity, non-empty chunk, and `V` target features.
    unsafe {
        match (line_kind, open_kind) {
            (1, 0) => {
                try_process_clean_keep_inner::<V, 1, 0>(filter, prepared, chunk, is_eof, out_ptr)
            }
            (2, 0) => {
                try_process_clean_keep_inner::<V, 2, 0>(filter, prepared, chunk, is_eof, out_ptr)
            }
            (0, 1) => {
                try_process_clean_keep_inner::<V, 0, 1>(filter, prepared, chunk, is_eof, out_ptr)
            }
            (0, 2) => {
                try_process_clean_keep_inner::<V, 0, 2>(filter, prepared, chunk, is_eof, out_ptr)
            }
            (1, 1) => {
                try_process_clean_keep_inner::<V, 1, 1>(filter, prepared, chunk, is_eof, out_ptr)
            }
            (1, 2) => {
                try_process_clean_keep_inner::<V, 1, 2>(filter, prepared, chunk, is_eof, out_ptr)
            }
            (2, 1) => {
                try_process_clean_keep_inner::<V, 2, 1>(filter, prepared, chunk, is_eof, out_ptr)
            }
            (2, 2) => {
                try_process_clean_keep_inner::<V, 2, 2>(filter, prepared, chunk, is_eof, out_ptr)
            }
            _ => unreachable!("clean-Keep filter must contain at least one delimiter"),
        }
    }
}

/// Fused single-pass clean-Keep scanner over `V`.
///
/// # Safety
/// Caller guarantees `chunk` is non-empty, `*out_ptr` has capacity for at least
/// `chunk.len() + 64` bytes, and the target features required by `V` are active.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn try_process_clean_keep_simd<V: SimdBlock>(
    filter: CleanKeepFilter<'_>,
    chunk: &[u8],
    is_eof: bool,
    out_ptr: &mut *mut u8,
) -> Option<usize> {
    let prepared = CleanKeepPrepared::<V>::new(filter);
    // SAFETY: caller guarantees capacity and `V` target features.
    unsafe { try_process_clean_keep_dispatch::<V>(filter, prepared, chunk, is_eof, out_ptr) }
}

/// Fused single-pass clean-Keep fast path over the runtime-selected SIMD backend.
///
/// Returns `Some(consumed)` after scanning `chunk` once and copying the consumed prefix once.
/// Returns `None` on the first non-newline event (`\r`, comment delimiter, or block opener),
/// leaving output untouched for the general path.
///
/// # Safety
/// Caller guarantees `chunk` is non-empty and `*out_ptr` has capacity for at least
/// `chunk.len() + 64` bytes.
pub(crate) unsafe fn try_process_clean_keep_chunk(
    filter: CleanKeepFilter<'_>,
    chunk: &[u8],
    is_eof: bool,
    out_ptr: &mut *mut u8,
) -> Option<usize> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        // A single-byte delimiter scan is faster with the AVX2 backend on current x86
        // hardware: the AVX-512BW loop is a chain of k-mask comparisons and ORs, while the
        // AVX2 loop uses cheaper vector ORs. Two/multi-byte and mixed filters still benefit
        // from the 64-byte AVX-512BW scanner.
        let single_delimiter_only = matches!(
            (&filter.line, &filter.open),
            (Some(DelimiterSearcher::Single(_)), None) | (None, Some(DelimiterSearcher::Single(_)))
        );
        if !single_delimiter_only && std::arch::is_x86_feature_detected!("avx512bw") {
            // Clean-Keep only uses 64-lane equality masks; AVX-512BW (`u8x64`) is sufficient
            // and matches the VBMI2 backend's generated code, so avoid duplicating it.
            // SAFETY: AVX-512BW verified above; caller guarantees capacity.
            return unsafe { try_process_clean_keep_avx512(filter, chunk, is_eof, out_ptr) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support verified above; caller guarantees capacity.
            return unsafe { try_process_clean_keep_avx2(filter, chunk, is_eof, out_ptr) };
        }
    }
    // SAFETY: caller guarantees capacity and `BaselineBlock` needs no extra target features.
    unsafe { try_process_clean_keep_simd::<BaselineBlock>(filter, chunk, is_eof, out_ptr) }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512bw")]
unsafe fn try_process_clean_keep_avx512(
    filter: CleanKeepFilter<'_>,
    chunk: &[u8],
    is_eof: bool,
    out_ptr: &mut *mut u8,
) -> Option<usize> {
    // SAFETY: caller guarantees capacity.
    unsafe { try_process_clean_keep_simd::<u8x64>(filter, chunk, is_eof, out_ptr) }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn try_process_clean_keep_avx2(
    filter: CleanKeepFilter<'_>,
    chunk: &[u8],
    is_eof: bool,
    out_ptr: &mut *mut u8,
) -> Option<usize> {
    // SAFETY: caller guarantees capacity.
    unsafe { try_process_clean_keep_simd::<Avx2Block>(filter, chunk, is_eof, out_ptr) }
}

/// # Safety
/// `*out_ptr` must have reserved capacity for at least `chunk.len() + 64` bytes.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn dispatch_no_comments(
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
                dispatch_process::<Remove, _>(NoDelim, ce, chunk, is_eof, out_ptr)
            }
            EmptyLineMode::Keep => dispatch_process::<Keep, _>(NoDelim, ce, chunk, is_eof, out_ptr),
            EmptyLineMode::Squeeze => {
                dispatch_process::<Squeeze, _>(NoDelim, ce, chunk, is_eof, out_ptr)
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
        match (searcher, empty_mode) {
            (DelimiterSearcher::Single(b), EmptyLineMode::Remove) => {
                dispatch_process::<Remove, _>(SingleDelim(b), ce, chunk, is_eof, out_ptr)
            }
            (DelimiterSearcher::Single(b), EmptyLineMode::Keep) => {
                dispatch_process::<Keep, _>(SingleDelim(b), ce, chunk, is_eof, out_ptr)
            }
            (DelimiterSearcher::Single(b), EmptyLineMode::Squeeze) => {
                dispatch_process::<Squeeze, _>(SingleDelim(b), ce, chunk, is_eof, out_ptr)
            }
            (DelimiterSearcher::Two(b0, b1), EmptyLineMode::Remove) => {
                dispatch_process::<Remove, _>(TwoDelim(b0, b1), ce, chunk, is_eof, out_ptr)
            }
            (DelimiterSearcher::Two(b0, b1), EmptyLineMode::Keep) => {
                dispatch_process::<Keep, _>(TwoDelim(b0, b1), ce, chunk, is_eof, out_ptr)
            }
            (DelimiterSearcher::Two(b0, b1), EmptyLineMode::Squeeze) => {
                dispatch_process::<Squeeze, _>(TwoDelim(b0, b1), ce, chunk, is_eof, out_ptr)
            }
            (DelimiterSearcher::Multi(needle), EmptyLineMode::Remove) => {
                dispatch_process::<Remove, _>(MultiDelim(needle), ce, chunk, is_eof, out_ptr)
            }
            (DelimiterSearcher::Multi(needle), EmptyLineMode::Keep) => {
                dispatch_process::<Keep, _>(MultiDelim(needle), ce, chunk, is_eof, out_ptr)
            }
            (DelimiterSearcher::Multi(needle), EmptyLineMode::Squeeze) => {
                dispatch_process::<Squeeze, _>(MultiDelim(needle), ce, chunk, is_eof, out_ptr)
            }
        }
    }
}

/// Copies an already-verified clean `Keep` chunk using its precomputed `last_nl`.
///
/// # Safety
/// Caller guarantees `chunk` is non-empty and `*out_ptr` has capacity for at least
/// `chunk.len() + 1` bytes. When `!is_eof`, `last_nl` must be the last newline in `chunk`.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn process_keep_clean_chunk(
    chunk: &[u8],
    is_eof: bool,
    last_nl: Option<usize>,
    out_ptr: &mut *mut u8,
) -> usize {
    if is_eof {
        // SAFETY: *out_ptr has capacity for chunk.len() + 1 bytes; chunk is non-empty.
        unsafe {
            std::ptr::copy_nonoverlapping(chunk.as_ptr(), *out_ptr, chunk.len());
            *out_ptr = out_ptr.add(chunk.len());
            if *chunk.get_unchecked(chunk.len() - 1) != b'\n' {
                **out_ptr = b'\n';
                *out_ptr = out_ptr.add(1);
            }
        }
        return chunk.len();
    }

    if let Some(last_nl) = last_nl {
        let consumed = last_nl + 1;
        // SAFETY: *out_ptr has capacity for consumed bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(chunk.as_ptr(), *out_ptr, consumed);
            *out_ptr = out_ptr.add(consumed);
        }
        return consumed;
    }

    0
}

// ---------------------------------------------------------------------------
// Compile-time mode markers
// ---------------------------------------------------------------------------

pub(crate) trait Mode {
    const IS_KEEP: bool = false;
    const IS_SQUEEZE: bool = false;
}

pub(crate) struct Remove;
impl Mode for Remove {}

pub(crate) struct Keep;
impl Mode for Keep {
    const IS_KEEP: bool = true;
}

pub(crate) struct Squeeze;
impl Mode for Squeeze {
    const IS_SQUEEZE: bool = true;
}

// ---------------------------------------------------------------------------
// SIMD block abstraction
// ---------------------------------------------------------------------------

/// Compile-time 2 KiB shuffle lookup table mapping an 8-bit `keep_mask` to
/// packed lane indices `0..8` for `pshufb` (AVX2) and `vqtbl1_u8` (ARM64 NEON).
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    )
))]
const COMPACT_LUT: [[u8; 8]; 256] = {
    let mut lut = [[0u8; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut out_idx = 0usize;
        let mut bit = 0u8;
        while bit < 8 {
            if (mask >> bit) & 1 != 0 {
                lut[mask][out_idx] = bit;
                out_idx += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    lut
};

pub(crate) trait SimdBlock: Copy {
    const LANES: usize;
    const ALL_MASK: u64 = if Self::LANES == 64 {
        u64::MAX
    } else {
        (1u64 << Self::LANES) - 1
    };
    /// Whether this backend provides a branchless hardware `compact_store`.
    const HAS_COMPACT: bool = false;
    /// Minimum dropped bytes in a block before preferring `compact_store` over run-copying.
    const COMPACT_MIN_DROPS: u32 = u32::MAX;

    fn splat(byte: u8) -> Self;

    /// # Safety
    /// `ptr` must be valid for reads of `Self::LANES` bytes.
    unsafe fn load_unaligned(ptr: *const u8) -> Self;

    fn eq_mask(self, other: Self) -> u64;

    /// Equality bitmask optimized for sparse needles (e.g. delimiters, `\r`) that are
    /// absent in most blocks. On NEON this skips the `addp` bitmask tree when zero lanes match.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn eq_mask_sparse(self, other: Self) -> u64 {
        self.eq_mask(other)
    }

    fn gt_mask(self, other: Self) -> u64;

    /// Returns `true` if any lane in any of the four `blocks` equals `a` or `b`.
    ///
    /// The default extracts one bitmask per comparison; vector backends override this to
    /// OR comparison masks across all four blocks before a single mask test.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn any_eq2_4(blocks: [Self; 4], a: Self, b: Self) -> bool {
        blocks
            .iter()
            .any(|&v| v.eq_mask(a) != 0 || v.eq_mask(b) != 0)
    }

    /// Compacts all bytes whose bit in `keep_mask` is `1` contiguously into `dst`,
    /// returning the number of kept bytes written (`keep_mask.count_ones() as usize`).
    ///
    /// # Safety
    /// `dst` must have writable capacity for at least `Self::LANES + 8` bytes.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn compact_store(self, _keep_mask: u64, _dst: *mut u8) -> usize {
        unreachable!("compact_store called on backend with HAS_COMPACT == false")
    }

    /// Single-byte SIMD search without runtime CPU-feature re-dispatch.
    ///
    /// # Safety
    /// Caller must be executing under the target features required by `Self`.
    unsafe fn find_byte(needle: u8, haystack: &[u8]) -> Option<usize>;

    /// Dual-byte SIMD search without runtime CPU-feature re-dispatch.
    ///
    /// # Safety
    /// Caller must be executing under the target features required by `Self`.
    unsafe fn find_byte2(n1: u8, n2: u8, haystack: &[u8]) -> Option<(usize, u8)>;

    /// Two-byte sequence SIMD search without runtime CPU-feature re-dispatch.
    ///
    /// # Safety
    /// Caller must be executing under the target features required by `Self`.
    unsafe fn find_2byte(c0: u8, c1: u8, haystack: &[u8]) -> Option<usize>;

    /// Multi-byte substring SIMD search without runtime CPU-feature re-dispatch.
    ///
    /// # Safety
    /// Caller must be executing under the target features required by `Self`.
    unsafe fn find_multi(needle: &[u8], haystack: &[u8]) -> Option<usize>;
}

macro_rules! impl_any_eq2_4 {
    (plain) => {
        #[inline(always)]
        #[allow(clippy::inline_always)]
        fn any_eq2_4(blocks: [Self; 4], a: Self, b: Self) -> bool {
            let m0 = blocks[0].simd_eq(a) | blocks[0].simd_eq(b);
            let m1 = blocks[1].simd_eq(a) | blocks[1].simd_eq(b);
            let m2 = blocks[2].simd_eq(a) | blocks[2].simd_eq(b);
            let m3 = blocks[3].simd_eq(a) | blocks[3].simd_eq(b);
            (m0 | m1 | m2 | m3).any()
        }
    };
    (wrapped) => {
        #[inline(always)]
        #[allow(clippy::inline_always)]
        fn any_eq2_4(blocks: [Self; 4], a: Self, b: Self) -> bool {
            let m0 = blocks[0].0.simd_eq(a.0) | blocks[0].0.simd_eq(b.0);
            let m1 = blocks[1].0.simd_eq(a.0) | blocks[1].0.simd_eq(b.0);
            let m2 = blocks[2].0.simd_eq(a.0) | blocks[2].0.simd_eq(b.0);
            let m3 = blocks[3].0.simd_eq(a.0) | blocks[3].0.simd_eq(b.0);
            (m0 | m1 | m2 | m3).any()
        }
    };
}

macro_rules! impl_simd_block {
    ($vec:ty, $lanes:expr, avx2_search) => {
        impl SimdBlock for $vec {
            const LANES: usize = $lanes;

            #[inline(always)]
            #[allow(clippy::inline_always)]
            fn splat(byte: u8) -> Self {
                Self::splat(byte)
            }

            #[inline(always)]
            #[allow(clippy::inline_always)]
            unsafe fn load_unaligned(ptr: *const u8) -> Self {
                // SAFETY: caller guarantees `ptr` is valid for `$lanes` bytes.
                let arr = unsafe { ptr.cast::<[u8; $lanes]>().read_unaligned() };
                Self::from_array(arr)
            }

            #[inline(always)]
            #[allow(clippy::inline_always)]
            fn eq_mask(self, other: Self) -> u64 {
                self.simd_eq(other).to_bitmask()
            }

            #[inline(always)]
            #[allow(clippy::inline_always)]
            fn gt_mask(self, other: Self) -> u64 {
                self.simd_gt(other).to_bitmask()
            }

            impl_any_eq2_4!(plain);

            #[inline(always)]
            #[allow(clippy::inline_always)]
            unsafe fn find_byte(needle: u8, haystack: &[u8]) -> Option<usize> {
                // SAFETY: caller guarantees AVX2 (implied by AVX-512BW) is enabled.
                unsafe { memchr_avx2(needle, haystack) }
            }

            #[inline(always)]
            #[allow(clippy::inline_always)]
            unsafe fn find_byte2(n1: u8, n2: u8, haystack: &[u8]) -> Option<(usize, u8)> {
                // SAFETY: caller guarantees AVX2 (implied by AVX-512BW) is enabled.
                unsafe { memchr2_avx2(n1, n2, haystack) }
            }

            #[inline(always)]
            #[allow(clippy::inline_always)]
            unsafe fn find_2byte(c0: u8, c1: u8, haystack: &[u8]) -> Option<usize> {
                // SAFETY: caller guarantees AVX2 (implied by AVX-512BW) is enabled.
                unsafe { memmem_2byte_avx2(c0, c1, haystack) }
            }

            #[inline(always)]
            #[allow(clippy::inline_always)]
            unsafe fn find_multi(needle: &[u8], haystack: &[u8]) -> Option<usize> {
                // SAFETY: caller guarantees AVX2 (implied by AVX-512BW) is enabled.
                unsafe { memmem_avx2(needle, haystack) }
            }
        }
    };
    ($vec:ty, $lanes:expr, baseline_search) => {
        impl SimdBlock for $vec {
            const LANES: usize = $lanes;

            #[inline(always)]
            #[allow(clippy::inline_always)]
            fn splat(byte: u8) -> Self {
                Self::splat(byte)
            }

            #[inline(always)]
            #[allow(clippy::inline_always)]
            unsafe fn load_unaligned(ptr: *const u8) -> Self {
                // SAFETY: caller guarantees `ptr` is valid for `$lanes` bytes.
                let arr = unsafe { ptr.cast::<[u8; $lanes]>().read_unaligned() };
                Self::from_array(arr)
            }

            #[inline(always)]
            #[allow(clippy::inline_always)]
            fn eq_mask(self, other: Self) -> u64 {
                self.simd_eq(other).to_bitmask()
            }

            #[inline(always)]
            #[allow(clippy::inline_always)]
            fn gt_mask(self, other: Self) -> u64 {
                self.simd_gt(other).to_bitmask()
            }

            impl_any_eq2_4!(plain);

            #[inline(always)]
            #[allow(clippy::inline_always)]
            unsafe fn find_byte(needle: u8, haystack: &[u8]) -> Option<usize> {
                memchr_impl::<u8x16>(needle, haystack)
            }

            #[inline(always)]
            #[allow(clippy::inline_always)]
            unsafe fn find_byte2(n1: u8, n2: u8, haystack: &[u8]) -> Option<(usize, u8)> {
                memchr2_impl::<u8x16>(n1, n2, haystack)
            }

            #[inline(always)]
            #[allow(clippy::inline_always)]
            unsafe fn find_2byte(c0: u8, c1: u8, haystack: &[u8]) -> Option<usize> {
                memmem_2byte_impl::<u8x16>(c0, c1, haystack)
            }

            #[inline(always)]
            #[allow(clippy::inline_always)]
            unsafe fn find_multi(needle: &[u8], haystack: &[u8]) -> Option<usize> {
                memmem_impl::<u8x16>(needle, haystack)
            }
        }
    };
}

impl_simd_block!(u8x16, 16, baseline_search);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl_simd_block!(u8x64, 64, avx2_search);

/// AVX-512BW + AVX-512VBMI2 64-byte block with single-instruction `vpcompressb` compaction.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[derive(Clone, Copy)]
pub(crate) struct Avx512Vbmi2(u8x64);

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl SimdBlock for Avx512Vbmi2 {
    const LANES: usize = 64;
    const HAS_COMPACT: bool = true;
    const COMPACT_MIN_DROPS: u32 = 1;

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn splat(byte: u8) -> Self {
        Self(u8x64::splat(byte))
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn load_unaligned(ptr: *const u8) -> Self {
        // SAFETY: caller guarantees `ptr` is valid for 64 bytes.
        let arr = unsafe { ptr.cast::<[u8; 64]>().read_unaligned() };
        Self(u8x64::from_array(arr))
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn eq_mask(self, other: Self) -> u64 {
        self.0.simd_eq(other.0).to_bitmask()
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn gt_mask(self, other: Self) -> u64 {
        self.0.simd_gt(other.0).to_bitmask()
    }

    impl_any_eq2_4!(wrapped);

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn compact_store(self, keep_mask: u64, dst: *mut u8) -> usize {
        // Use register-to-register `vpcompressb` + unaligned 64-byte wild store instead of
        // memory-destination `_mm512_mask_compressstoreu_epi8`, which is heavily microcoded on Zen 4.
        // SAFETY: `process_avx512_vbmi2` enables `avx512vbmi2`, and `dst` has >= 64 bytes capacity.
        unsafe {
            let raw = x86_arch::__m512i::from(self.0);
            let compressed = x86_arch::_mm512_maskz_compress_epi8(keep_mask, raw);
            dst.cast::<[u8; 64]>()
                .write_unaligned(u8x64::from(compressed).to_array());
        }
        keep_mask.count_ones() as usize
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn find_byte(needle: u8, haystack: &[u8]) -> Option<usize> {
        // SAFETY: caller guarantees AVX-512BW + VBMI2 (which implies AVX2) is enabled.
        unsafe { memchr_avx2(needle, haystack) }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn find_byte2(n1: u8, n2: u8, haystack: &[u8]) -> Option<(usize, u8)> {
        // SAFETY: caller guarantees AVX-512BW + VBMI2 (which implies AVX2) is enabled.
        unsafe { memchr2_avx2(n1, n2, haystack) }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn find_2byte(c0: u8, c1: u8, haystack: &[u8]) -> Option<usize> {
        // SAFETY: caller guarantees AVX-512BW + VBMI2 (which implies AVX2) is enabled.
        unsafe { memmem_2byte_avx2(c0, c1, haystack) }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn find_multi(needle: &[u8], haystack: &[u8]) -> Option<usize> {
        // SAFETY: caller guarantees AVX-512BW + VBMI2 (which implies AVX2) is enabled.
        unsafe { memmem_avx2(needle, haystack) }
    }
}

/// AVX2 32-byte block with `pshufb` + 2 KiB LUT branchless compaction for dense drops.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[derive(Clone, Copy)]
pub(crate) struct Avx2Block(u8x32);

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl SimdBlock for Avx2Block {
    const LANES: usize = 32;
    const HAS_COMPACT: bool = true;
    const COMPACT_MIN_DROPS: u32 = 3;

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn splat(byte: u8) -> Self {
        Self(u8x32::splat(byte))
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn load_unaligned(ptr: *const u8) -> Self {
        // SAFETY: caller guarantees `ptr` is valid for 32 bytes.
        let arr = unsafe { ptr.cast::<[u8; 32]>().read_unaligned() };
        Self(u8x32::from_array(arr))
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn eq_mask(self, other: Self) -> u64 {
        self.0.simd_eq(other.0).to_bitmask()
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn gt_mask(self, other: Self) -> u64 {
        self.0.simd_gt(other.0).to_bitmask()
    }

    impl_any_eq2_4!(wrapped);

    #[inline(always)]
    #[allow(clippy::inline_always, clippy::cast_ptr_alignment)]
    unsafe fn compact_store(self, keep_mask: u64, mut dst: *mut u8) -> usize {
        let arr = self.0.to_array();
        let masks = keep_mask.to_le_bytes();
        let start = dst;
        // SAFETY: `process_avx2` enables `avx2` (which implies `ssse3`), `_mm_loadl_epi64` /
        // `_mm_storel_epi64` accept unaligned pointers, and `dst` has >= 40 bytes capacity.
        unsafe {
            for (i, &k) in masks.iter().enumerate().take(4) {
                let lane_ptr = arr.as_ptr().add(i * 8);
                if k == 0xFF {
                    let word = lane_ptr.cast::<u64>().read_unaligned();
                    dst.cast::<u64>().write_unaligned(word);
                    dst = dst.add(8);
                } else if k != 0 {
                    let src_v = x86_arch::_mm_loadl_epi64(lane_ptr.cast::<x86_arch::__m128i>());
                    let idx_v = x86_arch::_mm_loadl_epi64(
                        COMPACT_LUT[k as usize].as_ptr().cast::<x86_arch::__m128i>(),
                    );
                    let packed = x86_arch::_mm_shuffle_epi8(src_v, idx_v);
                    x86_arch::_mm_storel_epi64(dst.cast::<x86_arch::__m128i>(), packed);
                    dst = dst.add(k.count_ones() as usize);
                }
            }
            dst.offset_from_unsigned(start)
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn find_byte(needle: u8, haystack: &[u8]) -> Option<usize> {
        // SAFETY: caller guarantees AVX2 is enabled.
        unsafe { memchr_avx2(needle, haystack) }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn find_byte2(n1: u8, n2: u8, haystack: &[u8]) -> Option<(usize, u8)> {
        // SAFETY: caller guarantees AVX2 is enabled.
        unsafe { memchr2_avx2(n1, n2, haystack) }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn find_2byte(c0: u8, c1: u8, haystack: &[u8]) -> Option<usize> {
        // SAFETY: caller guarantees AVX2 is enabled.
        unsafe { memmem_2byte_avx2(c0, c1, haystack) }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn find_multi(needle: &[u8], haystack: &[u8]) -> Option<usize> {
        // SAFETY: caller guarantees AVX2 is enabled.
        unsafe { memmem_avx2(needle, haystack) }
    }
}

/// 64-byte NEON block (`4 × uint8x16_t`) for `aarch64` (little-endian).
///
/// Packs four 16-byte NEON comparison masks into a single `u64` bitmask using the
/// 9-instruction `vandq_u8` + `vpaddq_u8` reduction tree (avoiding per-16-byte `movemask`
/// emulation), short-circuits sparse needles (`delim`, `\r`) via `vorrq_u8` + `vmaxvq_u32`,
/// and compacts dense drops via single-cycle `vqtbl1_u8` (`tbl`).
#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
#[derive(Clone, Copy)]
pub(crate) struct Neon64([std::arch::aarch64::uint8x16_t; 4]);

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
impl Neon64 {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn pack_masks(
        m0: std::arch::aarch64::uint8x16_t,
        m1: std::arch::aarch64::uint8x16_t,
        m2: std::arch::aarch64::uint8x16_t,
        m3: std::arch::aarch64::uint8x16_t,
    ) -> u64 {
        use std::arch::aarch64::{
            vandq_u8, vgetq_lane_u64, vld1q_u8, vpaddq_u8, vreinterpretq_u64_u8,
        };
        const BIT_WEIGHTS: [u8; 16] = [
            0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20,
            0x40, 0x80,
        ];
        // SAFETY: `target_feature = "neon"` is enabled on this target and `BIT_WEIGHTS` is 16 bytes.
        unsafe {
            let weights = vld1q_u8(BIT_WEIGHTS.as_ptr());
            let t0 = vandq_u8(m0, weights);
            let t1 = vandq_u8(m1, weights);
            let t2 = vandq_u8(m2, weights);
            let t3 = vandq_u8(m3, weights);
            let s0 = vpaddq_u8(t0, t1);
            let s1 = vpaddq_u8(t2, t3);
            let s = vpaddq_u8(s0, s1);
            let packed = vpaddq_u8(s, s);
            vgetq_lane_u64::<0>(vreinterpretq_u64_u8(packed))
        }
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
impl SimdBlock for Neon64 {
    const LANES: usize = 64;
    const HAS_COMPACT: bool = true;
    const COMPACT_MIN_DROPS: u32 = 4;

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn splat(byte: u8) -> Self {
        // SAFETY: `target_feature = "neon"` is enabled on this target.
        let v = unsafe { std::arch::aarch64::vdupq_n_u8(byte) };
        Self([v, v, v, v])
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn load_unaligned(ptr: *const u8) -> Self {
        use std::arch::aarch64::vld1q_u8;
        // SAFETY: `target_feature = "neon"` is enabled and caller guarantees `ptr` is valid for 64 bytes.
        unsafe {
            Self([
                vld1q_u8(ptr),
                vld1q_u8(ptr.add(16)),
                vld1q_u8(ptr.add(32)),
                vld1q_u8(ptr.add(48)),
            ])
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn eq_mask(self, other: Self) -> u64 {
        use std::arch::aarch64::vceqq_u8;
        // SAFETY: `target_feature = "neon"` is enabled on this target.
        unsafe {
            Self::pack_masks(
                vceqq_u8(self.0[0], other.0[0]),
                vceqq_u8(self.0[1], other.0[1]),
                vceqq_u8(self.0[2], other.0[2]),
                vceqq_u8(self.0[3], other.0[3]),
            )
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn eq_mask_sparse(self, other: Self) -> u64 {
        use std::arch::aarch64::{vceqq_u8, vmaxvq_u32, vorrq_u8, vreinterpretq_u32_u8};
        // SAFETY: `target_feature = "neon"` is enabled on this target.
        unsafe {
            let m0 = vceqq_u8(self.0[0], other.0[0]);
            let m1 = vceqq_u8(self.0[1], other.0[1]);
            let m2 = vceqq_u8(self.0[2], other.0[2]);
            let m3 = vceqq_u8(self.0[3], other.0[3]);
            let any = vorrq_u8(vorrq_u8(m0, m1), vorrq_u8(m2, m3));
            if likely(vmaxvq_u32(vreinterpretq_u32_u8(any)) == 0) {
                return 0;
            }
            Self::pack_masks(m0, m1, m2, m3)
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn gt_mask(self, other: Self) -> u64 {
        use std::arch::aarch64::vcgtq_u8;
        // SAFETY: `target_feature = "neon"` is enabled on this target.
        unsafe {
            Self::pack_masks(
                vcgtq_u8(self.0[0], other.0[0]),
                vcgtq_u8(self.0[1], other.0[1]),
                vcgtq_u8(self.0[2], other.0[2]),
                vcgtq_u8(self.0[3], other.0[3]),
            )
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn compact_store(self, keep_mask: u64, mut dst: *mut u8) -> usize {
        use std::arch::aarch64::{
            vadd_u8, vdup_n_u8, vget_high_u8, vget_low_u8, vld1_u8, vqtbl1_u8, vst1_u8,
        };
        let masks = keep_mask.to_le_bytes();
        let start = dst;
        // SAFETY: `target_feature = "neon"` is enabled on this target and `dst` has >= 72 bytes capacity.
        unsafe {
            let hi_off = vdup_n_u8(8);
            for (i, &vec) in self.0.iter().enumerate() {
                let k_lo = masks[i * 2];
                if k_lo == 0xFF {
                    vst1_u8(dst, vget_low_u8(vec));
                    dst = dst.add(8);
                } else if k_lo != 0 {
                    let idx = vld1_u8(COMPACT_LUT[k_lo as usize].as_ptr());
                    vst1_u8(dst, vqtbl1_u8(vec, idx));
                    dst = dst.add(k_lo.count_ones() as usize);
                }
                let k_hi = masks[i * 2 + 1];
                if k_hi == 0xFF {
                    vst1_u8(dst, vget_high_u8(vec));
                    dst = dst.add(8);
                } else if k_hi != 0 {
                    let idx = vadd_u8(vld1_u8(COMPACT_LUT[k_hi as usize].as_ptr()), hi_off);
                    vst1_u8(dst, vqtbl1_u8(vec, idx));
                    dst = dst.add(k_hi.count_ones() as usize);
                }
            }
            dst.offset_from_unsigned(start)
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn find_byte(needle: u8, haystack: &[u8]) -> Option<usize> {
        memchr_impl::<BaselineChunk>(needle, haystack)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn find_byte2(n1: u8, n2: u8, haystack: &[u8]) -> Option<(usize, u8)> {
        memchr2_impl::<BaselineChunk>(n1, n2, haystack)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn find_2byte(c0: u8, c1: u8, haystack: &[u8]) -> Option<usize> {
        memmem_2byte_impl::<BaselineChunk>(c0, c1, haystack)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn find_multi(needle: &[u8], haystack: &[u8]) -> Option<usize> {
        memmem_impl::<BaselineChunk>(needle, haystack)
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
pub(crate) type BaselineBlock = Neon64;

#[cfg(not(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
)))]
pub(crate) type BaselineBlock = u8x16;

// ---------------------------------------------------------------------------
// Delimiter matchers
// ---------------------------------------------------------------------------

/// Returns a bitmask whose bit `i` is set iff the byte at `block_start + i + 1`
/// equals `b1`, matching a 2-byte prefix starting at lane `i`.
///
/// When `b0 == b1`, the shifted mask derives from `b0_mask` plus the scalar lookahead
/// byte at `block_start + V::LANES`, avoiding a second vector load. Otherwise interior
/// full blocks with a lookahead byte use an unaligned vector load starting one byte ahead.
/// The final full block at chunk end has no lookahead byte, so it falls back to shifting
/// the in-block second-byte mask with a zero top bit.
///
/// # Safety
/// `block_start + V::LANES <= chunk.len()`.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) unsafe fn shifted_second_byte_mask<V: SimdBlock>(
    b0: u8,
    b1: u8,
    prepared: (V, V),
    b0_mask: u64,
    v: V,
    chunk: &[u8],
    block_start: usize,
) -> u64 {
    let (_, v1) = prepared;
    let next_pos = block_start + V::LANES;
    if b0 == b1 {
        let next_is_b1 = next_pos < chunk.len()
            // SAFETY: `next_pos < chunk.len()`.
            && unsafe { *chunk.get_unchecked(next_pos) } == b1;
        return shifted_mask_with_lookahead(b0_mask, next_is_b1, V::LANES);
    }
    if next_pos < chunk.len() {
        // SAFETY: caller guarantees `block_start + V::LANES <= chunk.len()` and
        // `next_pos < chunk.len()`, so reading `V::LANES` bytes at `block_start + 1`
        // stays within the chunk (`block_start + 1 + V::LANES <= chunk.len()`).
        let next = unsafe { V::load_unaligned(chunk.as_ptr().add(block_start + 1)) };
        next.eq_mask_sparse(v1)
    } else {
        let b1_mask = v.eq_mask_sparse(v1);
        shifted_mask_with_lookahead(b1_mask, false, V::LANES)
    }
}

/// Refines a shared first-byte candidate mask `b0_mask` for two delimiters whose first
/// byte is `b0`, returning their final candidate masks. Each delimiter supplies its second
/// byte (`None` for a single-byte delimiter) and prepared second-byte splat; the +1
/// lookahead is loaded at most once and delimiters with `b1 == b0` use the scalar
/// lookahead path instead of a vector compare.
///
/// # Safety
/// `block_start + V::LANES <= chunk.len()`.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) unsafe fn match_shared_first_byte_pair<V: SimdBlock>(
    b0: u8,
    (b1_a, b1_b): (Option<u8>, Option<u8>),
    (v1_a, v1_b): (V, V),
    b0_mask: u64,
    v: V,
    chunk: &[u8],
    block_start: usize,
) -> (u64, u64) {
    let next_pos = block_start + V::LANES;
    if next_pos < chunk.len() {
        // SAFETY: `next_pos < chunk.len()`.
        let next_scalar = unsafe { *chunk.get_unchecked(next_pos) };
        let a_needs_vec = b1_a.is_some_and(|b1| b1 != b0);
        let b_needs_vec = b1_b.is_some_and(|b1| b1 != b0);
        if a_needs_vec || b_needs_vec {
            // SAFETY: `block_start + V::LANES <= chunk.len()` and `next_pos < chunk.len()`,
            // so reading `V::LANES` bytes at `block_start + 1` stays in bounds.
            let next = unsafe { V::load_unaligned(chunk.as_ptr().add(block_start + 1)) };
            let ma = match b1_a {
                None => b0_mask,
                Some(b1) if b1 == b0 => {
                    let shifted = shifted_mask_with_lookahead(b0_mask, next_scalar == b1, V::LANES);
                    b0_mask & shifted
                }
                Some(_) => b0_mask & next.eq_mask_sparse(v1_a),
            };
            let mb = match b1_b {
                None => b0_mask,
                Some(b1) if b1 == b0 => {
                    let shifted = shifted_mask_with_lookahead(b0_mask, next_scalar == b1, V::LANES);
                    b0_mask & shifted
                }
                Some(_) => b0_mask & next.eq_mask_sparse(v1_b),
            };
            return (ma, mb);
        }
        let ma = b1_a.map_or(b0_mask, |b1| {
            let shifted = shifted_mask_with_lookahead(b0_mask, next_scalar == b1, V::LANES);
            b0_mask & shifted
        });
        let mb = b1_b.map_or(b0_mask, |b1| {
            let shifted = shifted_mask_with_lookahead(b0_mask, next_scalar == b1, V::LANES);
            b0_mask & shifted
        });
        (ma, mb)
    } else {
        let ma = match b1_a {
            None => b0_mask,
            Some(b1) if b1 == b0 => b0_mask & shifted_mask_with_lookahead(b0_mask, false, V::LANES),
            Some(_) => {
                let shifted = shifted_mask_with_lookahead(v.eq_mask_sparse(v1_a), false, V::LANES);
                b0_mask & shifted
            }
        };
        let mb = match b1_b {
            None => b0_mask,
            Some(b1) if b1 == b0 => b0_mask & shifted_mask_with_lookahead(b0_mask, false, V::LANES),
            Some(_) => {
                let shifted = shifted_mask_with_lookahead(v.eq_mask_sparse(v1_b), false, V::LANES);
                b0_mask & shifted
            }
        };
        (ma, mb)
    }
}

/// Computes final candidate masks for two delimiters sharing the same first byte `b0`
/// and two explicit second bytes, loading the +1 lookahead vector at most once. Uses the
/// `b0_mask` scalar-lookahead fast path for delimiters whose second byte equals `b0`.
///
/// # Safety
/// `block_start + V::LANES <= chunk.len()`.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) unsafe fn match_two_second_bytes<V: SimdBlock>(
    b0: u8,
    (b1_a, b1_b): (u8, u8),
    (v1_a, v1_b): (V, V),
    b0_mask: u64,
    v: V,
    chunk: &[u8],
    block_start: usize,
) -> (u64, u64) {
    let next_pos = block_start + V::LANES;
    if next_pos < chunk.len() {
        // SAFETY: `next_pos < chunk.len()`, and `block_start + V::LANES <= chunk.len()`
        // guarantees reading `V::LANES` bytes at `block_start + 1` stays in bounds.
        let next_scalar = unsafe { *chunk.get_unchecked(next_pos) };
        let next = unsafe { V::load_unaligned(chunk.as_ptr().add(block_start + 1)) };
        let sa = if b0 == b1_a {
            shifted_mask_with_lookahead(b0_mask, next_scalar == b1_a, V::LANES)
        } else {
            next.eq_mask_sparse(v1_a)
        };
        let sb = if b0 == b1_b {
            shifted_mask_with_lookahead(b0_mask, next_scalar == b1_b, V::LANES)
        } else {
            next.eq_mask_sparse(v1_b)
        };
        (b0_mask & sa, b0_mask & sb)
    } else {
        let sa = if b0 == b1_a {
            shifted_mask_with_lookahead(b0_mask, false, V::LANES)
        } else {
            shifted_mask_with_lookahead(v.eq_mask_sparse(v1_a), false, V::LANES)
        };
        let sb = if b0 == b1_b {
            shifted_mask_with_lookahead(b0_mask, false, V::LANES)
        } else {
            shifted_mask_with_lookahead(v.eq_mask_sparse(v1_b), false, V::LANES)
        };
        (b0_mask & sa, b0_mask & sb)
    }
}

/// Shared 2-byte prefix bitmask matcher used by both `TwoDelim` and `MultiDelim`.
///
/// # Safety
/// `block_start + V::LANES <= chunk.len()`.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) unsafe fn match_two_byte_prefix<V: SimdBlock>(
    b0: u8,
    b1: u8,
    prepared: (V, V),
    v: V,
    chunk: &[u8],
    block_start: usize,
) -> u64 {
    let b0_mask = v.eq_mask_sparse(prepared.0);
    if b0_mask == 0 {
        return 0;
    }
    // SAFETY: caller guarantees `block_start + V::LANES <= chunk.len()`.
    let b1_shifted =
        unsafe { shifted_second_byte_mask(b0, b1, prepared, b0_mask, v, chunk, block_start) };
    b0_mask & b1_shifted
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MatchStatus {
    Match,
    NoMatch,
    Incomplete,
}

/// Classifies a candidate delimiter match at `pos`, including whether a partial match at
/// chunk end should wait for more bytes when `!is_eof`.
///
/// # Safety
/// `pos < chunk.len()`.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn verify_searcher(
    searcher: DelimiterSearcher<'_>,
    chunk: &[u8],
    pos: usize,
    is_eof: bool,
) -> MatchStatus {
    match searcher {
        DelimiterSearcher::Single(b) => {
            // SAFETY: `pos < chunk.len()` guaranteed by caller.
            if unsafe { *chunk.get_unchecked(pos) } == b {
                MatchStatus::Match
            } else {
                MatchStatus::NoMatch
            }
        }
        DelimiterSearcher::Two(b0, b1) => {
            // SAFETY: `pos < chunk.len()` guaranteed by caller.
            if unsafe { *chunk.get_unchecked(pos) } != b0 {
                return MatchStatus::NoMatch;
            }
            if likely(pos + 1 < chunk.len()) {
                // SAFETY: `pos + 1 < chunk.len()`.
                if unsafe { *chunk.get_unchecked(pos + 1) } == b1 {
                    MatchStatus::Match
                } else {
                    MatchStatus::NoMatch
                }
            } else if is_eof {
                MatchStatus::NoMatch
            } else {
                MatchStatus::Incomplete
            }
        }
        DelimiterSearcher::Multi(needle) => {
            let rem = chunk.len() - pos;
            if likely(rem >= needle.len()) {
                // SAFETY: `pos + needle.len() <= chunk.len()`.
                if unsafe { chunk.get_unchecked(pos..pos + needle.len()) } == needle {
                    MatchStatus::Match
                } else {
                    MatchStatus::NoMatch
                }
            } else if !is_eof
                // SAFETY: `rem == chunk.len() - pos < needle.len()`.
                && unsafe { chunk.get_unchecked(pos..) == needle.get_unchecked(..rem) }
            {
                MatchStatus::Incomplete
            } else {
                MatchStatus::NoMatch
            }
        }
    }
}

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
        if likely(pos + 1 < chunk.len()) {
            // SAFETY: `pos + 1 < chunk.len()`.
            if unsafe { *chunk.get_unchecked(pos + 1) } == self.1 {
                MatchStatus::Match
            } else {
                MatchStatus::NoMatch
            }
        } else if is_eof {
            MatchStatus::NoMatch
        } else {
            MatchStatus::Incomplete
        }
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
        let needle = self.0;
        let rem = chunk.len() - pos;
        if likely(rem >= needle.len()) {
            // SAFETY: `pos + needle.len() <= chunk.len()`.
            if unsafe { chunk.get_unchecked(pos..pos + needle.len()) } == needle {
                MatchStatus::Match
            } else {
                MatchStatus::NoMatch
            }
        } else if !is_eof
            // SAFETY: `rem == chunk.len() - pos < needle.len()`.
            && unsafe { chunk.get_unchecked(pos..) == needle.get_unchecked(..rem) }
        {
            MatchStatus::Incomplete
        } else {
            MatchStatus::NoMatch
        }
    }
}

// ---------------------------------------------------------------------------
// Runtime SIMD dispatch + core block-processing engine
// ---------------------------------------------------------------------------

/// # Safety
/// `*out_ptr` must have reserved capacity for at least `chunk.len() + 64` bytes.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn dispatch_process<M: Mode, D: DelimMatcher>(
    delim: D,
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
                // SAFETY: AVX-512BW + AVX-512VBMI2 support verified above; caller guarantees out_ptr capacity.
                return unsafe {
                    process_avx512_vbmi2::<M, D>(delim, consecutive_empty, chunk, is_eof, out_ptr)
                };
            }
            // SAFETY: AVX-512BW support verified above; caller guarantees out_ptr capacity.
            return unsafe {
                process_avx512::<M, D>(delim, consecutive_empty, chunk, is_eof, out_ptr)
            };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support verified above; caller guarantees out_ptr capacity.
            return unsafe {
                process_avx2::<M, D>(delim, consecutive_empty, chunk, is_eof, out_ptr)
            };
        }
    }
    // SAFETY: caller guarantees out_ptr capacity.
    unsafe { process_simd::<BaselineBlock, M, D>(delim, consecutive_empty, chunk, is_eof, out_ptr) }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512bw,avx512vbmi2")]
unsafe fn process_avx512_vbmi2<M: Mode, D: DelimMatcher>(
    delim: D,
    consecutive_empty: &mut bool,
    chunk: &[u8],
    is_eof: bool,
    out_ptr: &mut *mut u8,
) -> usize {
    // SAFETY: caller guarantees out_ptr capacity.
    unsafe { process_simd::<Avx512Vbmi2, M, D>(delim, consecutive_empty, chunk, is_eof, out_ptr) }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512bw")]
unsafe fn process_avx512<M: Mode, D: DelimMatcher>(
    delim: D,
    consecutive_empty: &mut bool,
    chunk: &[u8],
    is_eof: bool,
    out_ptr: &mut *mut u8,
) -> usize {
    // SAFETY: caller guarantees out_ptr capacity.
    unsafe { process_simd::<u8x64, M, D>(delim, consecutive_empty, chunk, is_eof, out_ptr) }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn process_avx2<M: Mode, D: DelimMatcher>(
    delim: D,
    consecutive_empty: &mut bool,
    chunk: &[u8],
    is_eof: bool,
    out_ptr: &mut *mut u8,
) -> usize {
    // SAFETY: caller guarantees out_ptr capacity.
    unsafe { process_simd::<Avx2Block, M, D>(delim, consecutive_empty, chunk, is_eof, out_ptr) }
}

/// Computes `(maybe_blank_nls, end_is_blank)` for a `V::LANES`-byte block using SWAR carry propagation.
///
/// A bit is set in `maybe_blank_nls` iff the corresponding `\n` terminated a line containing
/// no byte `> b' '` (which conservatively catches all blank lines and control-only lines).
/// `end_is_blank` is `true` iff the open partial line at the end of the block contains no byte `> b' '`.
#[inline(always)]
#[allow(clippy::inline_always)]
const fn swar_blank_check<V: SimdBlock>(
    nl_mask: u64,
    non_ws_mask: u64,
    line_non_ws: bool,
) -> (u64, bool) {
    let ws = (!non_ws_mask & !nl_mask) & V::ALL_MASK;
    let start = ((nl_mask << 1) & V::ALL_MASK) | (!line_non_ws as u64);
    if V::LANES == 64 {
        let (sum, carry_out) = start.overflowing_add(ws);
        let maybe_blank_nls = sum & nl_mask;
        let end_is_blank = carry_out || ((nl_mask >> 63) != 0);
        (maybe_blank_nls, end_is_blank)
    } else {
        let sum = start + ws;
        let maybe_blank_nls = sum & nl_mask;
        let end_is_blank = ((sum >> V::LANES) != 0) || ((nl_mask >> (V::LANES - 1)) != 0);
        (maybe_blank_nls, end_is_blank)
    }
}

/// Computes the bitmask of `\n` positions in `nl_mask` that are immediately preceded by `\r`.
///
/// Uses `non_ws_mask` (when available) to skip the `\r` SIMD compare whenever every `\n`
/// is already known to be preceded by a byte `> b' '`.
///
/// # Safety
/// `block_start + V::LANES <= chunk.len()`.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn cr_before_nl_mask<V: SimdBlock>(
    ptr: *const u8,
    block_start: usize,
    v: V,
    v_cr: V,
    nl_mask: u64,
    non_ws_mask: u64,
    use_non_ws_shortcut: bool,
) -> u64 {
    if nl_mask == 0 {
        return 0;
    }
    let bit0_cr =
        // SAFETY: `block_start > 0` guarantees `block_start - 1` is in bounds.
        (nl_mask & 1) != 0 && block_start > 0 && unsafe { *ptr.add(block_start - 1) } == b'\r';
    if use_non_ws_shortcut
        && likely((((non_ws_mask | nl_mask) << 1) & nl_mask) == (nl_mask & !1u64))
    {
        return u64::from(bit0_cr);
    }
    let cr_mask = v.eq_mask_sparse(v_cr);
    ((cr_mask << 1) | u64::from(bit0_cr)) & nl_mask
}

/// Mutable cursor and output state threaded through the SIMD block and tail scanners.
///
/// With `#[inline(always)]` helpers, LLVM keeps all fields directly in registers.
pub(crate) struct ScanState<'a> {
    pub(crate) copy_start: usize,
    pub(crate) line_start: usize,
    pub(crate) line_non_ws: bool,
    pub(crate) consecutive_empty: &'a mut bool,
    pub(crate) out_ptr: &'a mut *mut u8,
}

enum BlockStep {
    /// Continue scanning at the given `block_start` offset.
    ContinueAt(usize),
    /// Return early from `process_simd` with the given consumed byte count.
    Return(usize),
}

/// Fast path for a `V::LANES`-byte block with no delimiter candidates (`event_mask == 0`).
///
/// Returns `true` if the block was fully handled (caller should advance by `V::LANES`),
/// or `false` if CRLF requires falling back to the general block path.
///
/// # Safety
/// `block_start + V::LANES <= chunk.len()` and `*state.out_ptr` has sufficient reserved capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) unsafe fn try_skip_clean_block<V: SimdBlock, M: Mode>(
    v: V,
    (v_cr, v_space): (V, V),
    chunk: &[u8],
    block_start: usize,
    nl_mask: u64,
    state: &mut ScanState<'_>,
) -> bool {
    let ptr = chunk.as_ptr();
    if M::IS_KEEP {
        // SAFETY: caller guarantees `block_start + V::LANES <= chunk.len()`.
        let cr_before_nl =
            unsafe { cr_before_nl_mask(ptr, block_start, v, v_cr, nl_mask, 0, false) };
        if likely(cr_before_nl == 0) {
            if nl_mask != 0 {
                let last_nl = last_set_lane(nl_mask);
                state.line_start = block_start + last_nl + 1;
            }
            return true;
        }
        return false;
    }

    if unlikely(nl_mask == 0) {
        if !state.line_non_ws && v.gt_mask(v_space) != 0 {
            state.line_non_ws = true;
        }
        return true;
    }

    let non_ws_mask = v.gt_mask(v_space);
    // SAFETY: caller guarantees `block_start + V::LANES <= chunk.len()`.
    let cr_before_nl =
        unsafe { cr_before_nl_mask(ptr, block_start, v, v_cr, nl_mask, non_ws_mask, true) };
    if likely(cr_before_nl == 0) {
        let (maybe_blank_nls, end_is_blank) =
            swar_blank_check::<V>(nl_mask, non_ws_mask, state.line_non_ws);
        // SAFETY: caller guarantees block bounds and output capacity.
        unsafe {
            handle_comment_free_block::<V, M>(
                v,
                chunk,
                block_start,
                nl_mask,
                maybe_blank_nls,
                end_is_blank,
                state,
            );
        }
        return true;
    }
    false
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
    let len = chunk.len();
    let ptr = chunk.as_ptr();
    let v_nl = V::splat(b'\n');
    let v_cr = V::splat(b'\r');
    let v_space = V::splat(b' ');
    let prepared = delim.prepare::<V>();

    let mut state = ScanState {
        copy_start: 0,
        line_start: 0,
        line_non_ws: false,
        consecutive_empty,
        out_ptr,
    };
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
                    &mut state,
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
                &mut state,
            )
        } {
            BlockStep::ContinueAt(next) => block_start = next,
            BlockStep::Return(consumed) => return consumed,
        }
    }

    // SAFETY: `state.copy_start <= state.line_start <= block_start <= len`, capacity guaranteed.
    unsafe { process_tail::<V, M, D>(delim, chunk, is_eof, block_start, &mut state) }
}

/// Processes a block containing at least one delimiter candidate or CRLF.
///
/// # Safety
/// `block_start + V::LANES <= chunk.len()` and `*state.out_ptr` has sufficient reserved capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn process_general_block<V: SimdBlock, M: Mode, D: DelimMatcher>(
    delim: D,
    prepared: D::Prepared<V>,
    (v_nl, v_space): (V, V),
    (mut v, mut nl_mask, mut delim_mask): (V, u64, u64),
    (chunk, mut block_start, is_eof): (&[u8], usize, bool),
    state: &mut ScanState<'_>,
) -> BlockStep {
    let ptr = chunk.as_ptr();
    let len = chunk.len();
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
                        flush_range(chunk, state.copy_start, state.line_start, state.out_ptr);
                    }
                    return BlockStep::Return(state.line_start);
                }
            }
        }

        let comment_start = event_pos + delim.len();
        let comment_in_block = bit + delim.len();
        let rem_nl = if comment_in_block < V::LANES {
            nl_mask & (!0u64 << comment_in_block)
        } else {
            0
        };

        if rem_nl != 0 {
            let nl_bit = rem_nl.trailing_zeros() as usize;
            // SAFETY: `state.copy_start <= state.line_start <= event_pos < len`.
            combined = unsafe {
                finish_comment_in_block::<V, M>(
                    chunk,
                    block_start,
                    event_pos,
                    nl_bit,
                    combined,
                    state,
                )
            };
            continue;
        }

        // SAFETY: `block_start + V::LANES <= len`.
        let (scan_block, found) = unsafe {
            scan_comment_next_blocks::<V>(ptr, len, v_nl, block_start + V::LANES, comment_start)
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
                return BlockStep::Return(if is_eof { len } else { state.line_start });
            };
            return BlockStep::ContinueAt(next_line);
        };

        block_start = scan_block;
        v = found_v;
        nl_mask = found_nl_mask;
        let next_combined = if nl_bit + 1 < V::LANES {
            // SAFETY: `block_start + V::LANES <= len`.
            delim_mask = unsafe { delim.match_block(prepared, v, chunk, block_start) };
            non_ws_mask = if M::IS_KEEP { 0 } else { v.gt_mask(v_space) };
            nl_mask | delim_mask
        } else {
            0
        };
        // SAFETY: `state.copy_start <= state.line_start <= event_pos < len`.
        combined = unsafe {
            finish_comment_in_block::<V, M>(
                chunk,
                block_start,
                event_pos,
                nl_bit,
                next_combined,
                state,
            )
        };
    }

    let block_end = block_start + V::LANES;
    update_open_line_non_ws::<M>(block_start, block_end, non_ws_mask, state);
    BlockStep::ContinueAt(block_end)
}

#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) const fn update_open_line_non_ws<M: Mode>(
    block_start: usize,
    block_end: usize,
    non_ws_mask: u64,
    state: &mut ScanState<'_>,
) {
    if !M::IS_KEEP && state.line_start < block_end && !state.line_non_ws {
        let rem_start = state.line_start.saturating_sub(block_start);
        let tail_mask = !((1u64 << rem_start) - 1);
        state.line_non_ws = (non_ws_mask & tail_mask) != 0;
    }
}

/// Emits a comment line that terminates at `block_start + nl_bit` within the current block,
/// returning the remaining `combined` bitmask past the comment's newline.
///
/// # Safety
/// `state.copy_start <= state.line_start <= event_pos < chunk.len()` and `*state.out_ptr` has capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) unsafe fn finish_comment_in_block<V: SimdBlock, M: Mode>(
    chunk: &[u8],
    block_start: usize,
    event_pos: usize,
    nl_bit: usize,
    combined: u64,
    state: &mut ScanState<'_>,
) -> u64 {
    // SAFETY: caller guarantees bounds and output capacity.
    unsafe {
        emit_comment_line::<M>(
            state.consecutive_empty,
            chunk,
            state.copy_start,
            state.line_start,
            event_pos,
            state.out_ptr,
        );
    }
    let next_bit = nl_bit + 1;
    state.line_start = block_start + next_bit;
    state.copy_start = state.line_start;
    state.line_non_ws = false;
    if next_bit < V::LANES {
        combined & (!0u64 << next_bit)
    } else {
        0
    }
}

/// Handles a comment-free, CR-free `V::LANES`-byte block in `Remove` or `Squeeze` mode.
///
/// Dispatches to the O(1) clean skip, the pure-empty `drop_mask` / compaction fast path,
/// or the mixed whitespace/control-char blank-line loop.
///
/// # Safety
/// `block_start + V::LANES <= chunk.len()` and `*state.out_ptr` has sufficient reserved capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn handle_comment_free_block<V: SimdBlock, M: Mode>(
    v: V,
    chunk: &[u8],
    block_start: usize,
    nl_mask: u64,
    maybe_blank_nls: u64,
    end_is_blank: bool,
    state: &mut ScanState<'_>,
) {
    if maybe_blank_nls == 0 {
        if nl_mask != 0 {
            let last_nl = last_set_lane(nl_mask);
            state.line_start = block_start + last_nl + 1;
            if M::IS_SQUEEZE {
                *state.consecutive_empty = false;
            }
        }
        state.line_non_ws = !end_is_blank;
        return;
    }

    let at_line_start = state.line_start == block_start;
    let pure_empty = nl_mask & (((nl_mask << 1) & V::ALL_MASK) | u64::from(at_line_start));
    if likely((maybe_blank_nls & !pure_empty) == 0) {
        // SAFETY: caller guarantees block bounds and output capacity.
        unsafe {
            handle_pure_empty_block::<V, M>(
                v,
                chunk,
                block_start,
                nl_mask,
                pure_empty,
                end_is_blank,
                state,
            );
        }
    } else {
        // SAFETY: caller guarantees block bounds and output capacity.
        unsafe {
            handle_mixed_blank_block::<V, M>(
                chunk,
                block_start,
                nl_mask,
                maybe_blank_nls,
                end_is_blank,
                state,
            );
        }
    }
}

/// Fast path for a comment-free, CR-free block whose only blank lines are bare `\n` bytes.
///
/// # Safety
/// `block_start + V::LANES <= chunk.len()`, `pure_empty != 0`, and `*state.out_ptr` has
/// sufficient reserved capacity (including 64-byte wild-copy slack).
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn handle_pure_empty_block<V: SimdBlock, M: Mode>(
    v: V,
    chunk: &[u8],
    block_start: usize,
    nl_mask: u64,
    pure_empty: u64,
    end_is_blank: bool,
    state: &mut ScanState<'_>,
) {
    let drop_mask = if M::IS_SQUEEZE {
        pure_empty & (((pure_empty << 1) & V::ALL_MASK) | u64::from(*state.consecutive_empty))
    } else {
        pure_empty
    };

    let last_nl = last_set_lane(nl_mask);
    let new_line_start = block_start + last_nl + 1;

    if drop_mask == 0 {
        // Squeeze mode with only single non-consecutive `\n` blank lines: keep verbatim in O(1).
        state.line_start = new_line_start;
    } else if V::HAS_COMPACT
        && (V::COMPACT_MIN_DROPS <= 1 || drop_mask.count_ones() >= V::COMPACT_MIN_DROPS)
    {
        // Flush pending prefix from prior blocks, then branchlessly compact completed lines
        // (`0..=last_nl`). Any trailing open partial line stays pending via `copy_start`.
        // SAFETY: `state.copy_start <= block_start <= chunk.len()`, capacity includes 64-byte slack.
        unsafe {
            flush_range(chunk, state.copy_start, block_start, state.out_ptr);
        }
        let complete_mask = if last_nl + 1 == V::LANES {
            V::ALL_MASK
        } else {
            (1u64 << (last_nl + 1)) - 1
        };
        let keep_mask = (!drop_mask) & complete_mask;
        // SAFETY: `*state.out_ptr` has capacity for `V::LANES + 8` bytes.
        let written = unsafe { v.compact_store(keep_mask, *state.out_ptr) };
        // SAFETY: `written <= last_nl + 1 <= V::LANES`.
        unsafe {
            *state.out_ptr = state.out_ptr.add(written);
        }
        state.line_start = new_line_start;
        state.copy_start = new_line_start;
    } else {
        let mut drops = drop_mask;
        while drops != 0 {
            let d_start = drops.trailing_zeros() as usize;
            let drop_pos = block_start + d_start;
            // SAFETY: `state.copy_start <= drop_pos < chunk.len()`.
            unsafe {
                flush_range(chunk, state.copy_start, drop_pos, state.out_ptr);
            }
            let run_len = ((!drops) >> d_start).trailing_zeros() as usize;
            let d_end = (d_start + run_len).min(V::LANES);
            state.copy_start = block_start + d_end;
            drops = if d_end < V::LANES {
                drops & (!0u64 << d_end)
            } else {
                0
            };
        }
        state.line_start = new_line_start;
    }

    if M::IS_SQUEEZE {
        *state.consecutive_empty = ((pure_empty >> last_nl) & 1) != 0;
    }
    state.line_non_ws = !end_is_blank;
}

/// Emits or drops a confirmed blank line ending at `event_pos` in `Remove` or `Squeeze` mode.
///
/// # Safety
/// `state.copy_start <= state.line_start <= event_pos < chunk.len()` and `*state.out_ptr` has
/// sufficient reserved capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn emit_blank_line<M: Mode>(chunk: &[u8], event_pos: usize, state: &mut ScanState<'_>) {
    if M::IS_SQUEEZE && !*state.consecutive_empty {
        *state.consecutive_empty = true;
        if state.line_start != event_pos {
            // SAFETY: `state.copy_start <= state.line_start < chunk.len()`.
            unsafe {
                flush_range_with_nl(chunk, state.copy_start, state.line_start, state.out_ptr);
            }
            state.copy_start = event_pos + 1;
        }
    } else {
        // SAFETY: `state.copy_start <= state.line_start < chunk.len()`.
        unsafe {
            flush_range(chunk, state.copy_start, state.line_start, state.out_ptr);
        }
        state.copy_start = event_pos + 1;
    }
    state.line_start = event_pos + 1;
}

/// Skips any contiguous run of bare `\n` bytes immediately following `bit` in the current block.
///
/// Returns `Some(next_bit)` if at least one trailing `\n` was skipped, after flushing any pending
/// clean prefix (such as a single kept `\n` in `Squeeze` mode) and advancing `line_start`/`copy_start`.
///
/// # Safety
/// `state.copy_start <= state.line_start <= block_start + V::LANES <= chunk.len()` and
/// `*state.out_ptr` has sufficient reserved capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn skip_consecutive_newlines<V: SimdBlock>(
    chunk: &[u8],
    block_start: usize,
    bit: usize,
    nl_mask: u64,
    state: &mut ScanState<'_>,
) -> Option<usize> {
    let after_bit = bit + 1;
    if after_bit < V::LANES {
        let non_nl_shifted = (!nl_mask) >> after_bit;
        let skip = (non_nl_shifted.trailing_zeros() as usize).min(V::LANES - after_bit);
        if skip > 0 {
            // SAFETY: `state.copy_start <= state.line_start <= chunk.len()`.
            unsafe {
                flush_range(chunk, state.copy_start, state.line_start, state.out_ptr);
            }
            let next_bit = after_bit + skip;
            state.line_start = block_start + next_bit;
            state.copy_start = state.line_start;
            return Some(next_bit);
        }
    }
    None
}

/// Handles a comment-free, CR-free block that contains whitespace-only or control-only lines.
///
/// # Safety
/// `block_start + V::LANES <= chunk.len()` and `*state.out_ptr` has sufficient reserved capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn handle_mixed_blank_block<V: SimdBlock, M: Mode>(
    chunk: &[u8],
    block_start: usize,
    nl_mask: u64,
    mut maybe_blank_nls: u64,
    end_is_blank: bool,
    state: &mut ScanState<'_>,
) {
    let mut prev_end_bit = 0usize;

    while maybe_blank_nls != 0 {
        let bit = maybe_blank_nls.trailing_zeros() as usize;
        let event_pos = block_start + bit;

        let prior_mask = (1u64 << bit) - (1u64 << prev_end_bit);
        let prior_nls = nl_mask & prior_mask;
        if prior_nls != 0 {
            let last_prior_nl = last_set_lane(prior_nls);
            state.line_start = block_start + last_prior_nl + 1;
            if M::IS_SQUEEZE {
                *state.consecutive_empty = false;
            }
        }

        // SAFETY: `state.line_start <= event_pos < chunk.len()`.
        let is_actually_blank = state.line_start == event_pos
            || is_blank_slow(unsafe { chunk.get_unchecked(state.line_start..event_pos) });

        if likely(is_actually_blank) {
            // SAFETY: `state.copy_start <= state.line_start <= event_pos < chunk.len()`.
            unsafe {
                emit_blank_line::<M>(chunk, event_pos, state);
            }
            // SAFETY: caller guarantees block bounds and output capacity.
            if let Some(next_bit) =
                unsafe { skip_consecutive_newlines::<V>(chunk, block_start, bit, nl_mask, state) }
            {
                prev_end_bit = next_bit;
                maybe_blank_nls = if next_bit < V::LANES {
                    maybe_blank_nls & (!0u64 << next_bit)
                } else {
                    0
                };
                continue;
            }
        } else {
            if M::IS_SQUEEZE {
                *state.consecutive_empty = false;
            }
            state.line_start = event_pos + 1;
        }

        prev_end_bit = bit + 1;
        maybe_blank_nls &= maybe_blank_nls - 1;
    }

    if prev_end_bit < V::LANES {
        let tail_nls = nl_mask & (!0u64 << prev_end_bit);
        if tail_nls != 0 {
            let last_tail_nl = last_set_lane(tail_nls);
            state.line_start = block_start + last_tail_nl + 1;
            if M::IS_SQUEEZE {
                *state.consecutive_empty = false;
            }
        }
    }
    state.line_non_ws = !end_is_blank;
}

/// Handles a clean newline at `block_start + bit` in the general block loop,
/// returning the remaining `combined` event bitmask.
///
/// # Safety
/// `block_start + bit < chunk.len()` and `*state.out_ptr` has sufficient reserved capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) unsafe fn handle_general_newline<V: SimdBlock, M: Mode>(
    chunk: &[u8],
    block_start: usize,
    bit: usize,
    nl_mask: u64,
    non_ws_mask: u64,
    combined: u64,
    state: &mut ScanState<'_>,
) -> u64 {
    let event_pos = block_start + bit;
    // SAFETY: `event_pos > state.line_start` ensures `event_pos - 1 < chunk.len()`.
    let has_cr =
        event_pos > state.line_start && unsafe { *chunk.get_unchecked(event_pos - 1) } == b'\r';

    if M::IS_KEEP {
        if unlikely(has_cr) {
            // SAFETY: `state.copy_start <= event_pos - 1 < chunk.len()`.
            unsafe {
                flush_range_with_nl(chunk, state.copy_start, event_pos - 1, state.out_ptr);
            }
            state.copy_start = event_pos + 1;
        }
        state.line_start = event_pos + 1;
        return combined & (combined - 1);
    }

    let in_block_start = state.line_start.saturating_sub(block_start);
    let range_mask = (1u64 << bit) - (1u64 << in_block_start);
    let known_non_blank = state.line_non_ws || ((non_ws_mask & range_mask) != 0);

    let blank = if likely(known_non_blank) {
        false
    } else if state.line_start == event_pos {
        true
    } else {
        // SAFETY: `state.line_start <= event_pos < chunk.len()`.
        is_blank_slow(unsafe { chunk.get_unchecked(state.line_start..event_pos) })
    };

    if blank {
        // SAFETY: `state.copy_start <= state.line_start <= event_pos < chunk.len()`.
        unsafe {
            emit_blank_line::<M>(chunk, event_pos, state);
        }
        state.line_non_ws = false;

        // SAFETY: caller guarantees block bounds and output capacity.
        if let Some(next_bit) =
            unsafe { skip_consecutive_newlines::<V>(chunk, block_start, bit, nl_mask, state) }
        {
            return if next_bit < V::LANES {
                combined & (!0u64 << next_bit)
            } else {
                0
            };
        }
    } else {
        if M::IS_SQUEEZE {
            *state.consecutive_empty = false;
        }
        if unlikely(has_cr) {
            // SAFETY: `state.copy_start <= event_pos - 1 < chunk.len()`.
            unsafe {
                flush_range_with_nl(chunk, state.copy_start, event_pos - 1, state.out_ptr);
            }
            state.copy_start = event_pos + 1;
        }
        state.line_start = event_pos + 1;
        state.line_non_ws = false;
    }

    combined & (combined - 1)
}

/// Scans subsequent `V::LANES`-byte blocks for a comment's terminating `\n` using the
/// already-loaded `v_nl` register.
///
/// Returns `(scan_block, Some((vec, nl_mask, nl_bit)))` if found in a full block,
/// or `(scan_block, None)` pointing to the start of the remaining `< V::LANES` tail.
///
/// # Safety
/// `ptr[..len]` must be readable and `scan_block <= len`.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) unsafe fn scan_comment_next_blocks<V: SimdBlock>(
    ptr: *const u8,
    len: usize,
    v_nl: V,
    mut scan_block: usize,
    comment_start: usize,
) -> (usize, Option<(V, u64, usize)>) {
    if unlikely(comment_start >= scan_block + V::LANES) {
        scan_block = comment_start;
    }
    while scan_block + V::LANES <= len {
        // SAFETY: `scan_block + V::LANES <= len`.
        let v2 = unsafe { V::load_unaligned(ptr.add(scan_block)) };
        let nl2 = v2.eq_mask(v_nl);
        if nl2 != 0 {
            let min_bit = comment_start.saturating_sub(scan_block);
            let valid_nl = if min_bit < V::LANES {
                nl2 & (!0u64 << min_bit)
            } else {
                0
            };
            if valid_nl != 0 {
                return (
                    scan_block,
                    Some((v2, nl2, valid_nl.trailing_zeros() as usize)),
                );
            }
        }
        scan_block += V::LANES;
    }
    (scan_block, None)
}

/// Searches the final `< V::LANES` tail bytes for a comment's terminating `\n`.
///
/// Returns `Some(next_line_start)` if a newline was found (so the outer loop can continue),
/// or `None` if the chunk ended (having already emitted at EOF or flushed pending clean lines).
///
/// # Safety
/// `state.copy_start <= state.line_start <= event_pos < chunk.len()`, `search_from <= chunk.len()`,
/// `*state.out_ptr` has sufficient reserved capacity, and caller must be executing under the
/// target features required by `V`.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) unsafe fn finish_comment_in_tail<V: SimdBlock, M: Mode>(
    chunk: &[u8],
    search_from: usize,
    event_pos: usize,
    is_eof: bool,
    state: &mut ScanState<'_>,
) -> Option<usize> {
    // SAFETY: `search_from <= chunk.len()`.
    let rest = unsafe { chunk.get_unchecked(search_from..) };
    // SAFETY: caller guarantees `V`'s target features are active.
    if let Some(rel_nl) = unsafe { V::find_byte(b'\n', rest) } {
        // SAFETY: `state.copy_start <= state.line_start <= event_pos < chunk.len()`.
        unsafe {
            emit_comment_line::<M>(
                state.consecutive_empty,
                chunk,
                state.copy_start,
                state.line_start,
                event_pos,
                state.out_ptr,
            );
        }
        let next_line = search_from + rel_nl + 1;
        state.line_start = next_line;
        state.copy_start = next_line;
        state.line_non_ws = false;
        return Some(next_line);
    }

    cold_path();
    if is_eof {
        // SAFETY: `state.copy_start <= state.line_start <= event_pos < chunk.len()`.
        unsafe {
            emit_comment_line::<M>(
                state.consecutive_empty,
                chunk,
                state.copy_start,
                state.line_start,
                event_pos,
                state.out_ptr,
            );
        }
    } else {
        // SAFETY: `state.copy_start <= state.line_start <= chunk.len()`.
        unsafe {
            flush_range(chunk, state.copy_start, state.line_start, state.out_ptr);
        }
    }
    None
}

/// Processes the `< V::LANES` tail bytes (and small chunks) with the same coalescing invariants.
///
/// # Safety
/// `state.copy_start <= state.line_start <= scan <= chunk.len()`, `*state.out_ptr` has
/// sufficient reserved capacity, and caller must be executing under the target features
/// required by `V`.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn process_tail<V: SimdBlock, M: Mode, D: DelimMatcher>(
    delim: D,
    chunk: &[u8],
    is_eof: bool,
    mut scan: usize,
    state: &mut ScanState<'_>,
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
                            flush_range(chunk, state.copy_start, state.line_start, state.out_ptr);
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
        flush_range(chunk, state.copy_start, state.line_start, state.out_ptr);
    }
    state.line_start
}

/// Handles a clean newline at `pos` inside `process_tail`.
///
/// # Safety
/// `state.copy_start <= state.line_start <= pos < chunk.len()` and `*state.out_ptr` has capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) unsafe fn handle_tail_newline<M: Mode>(
    chunk: &[u8],
    pos: usize,
    state: &mut ScanState<'_>,
) {
    // SAFETY: `pos > state.line_start` implies `pos - 1 < chunk.len()`.
    let has_cr = pos > state.line_start && unsafe { *chunk.get_unchecked(pos - 1) } == b'\r';

    if M::IS_KEEP {
        if unlikely(has_cr) {
            // SAFETY: `state.copy_start <= pos - 1 < chunk.len()`.
            unsafe {
                flush_range_with_nl(chunk, state.copy_start, pos - 1, state.out_ptr);
            }
            state.copy_start = pos + 1;
        }
        state.line_start = pos + 1;
    } else {
        // SAFETY: `state.line_start <= pos < chunk.len()`.
        let blank =
            !state.line_non_ws && is_blank(unsafe { chunk.get_unchecked(state.line_start..pos) });
        if blank {
            // SAFETY: `state.copy_start <= state.line_start <= pos < chunk.len()`.
            unsafe {
                emit_blank_line::<M>(chunk, pos, state);
            }
        } else {
            if M::IS_SQUEEZE {
                *state.consecutive_empty = false;
            }
            if unlikely(has_cr) {
                // SAFETY: `state.copy_start <= pos - 1 < chunk.len()`.
                unsafe {
                    flush_range_with_nl(chunk, state.copy_start, pos - 1, state.out_ptr);
                }
                state.copy_start = pos + 1;
            }
            state.line_start = pos + 1;
        }
    }

    state.line_non_ws = false;
}

/// Emits or drops the final trailing line without `\n` at EOF.
///
/// # Safety
/// `state.copy_start <= state.line_start < chunk.len()` and `*state.out_ptr` has capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) unsafe fn handle_tail_eof<M: Mode>(chunk: &[u8], state: &mut ScanState<'_>) {
    let len = chunk.len();
    // SAFETY: `state.line_start < len`.
    let has_cr = unsafe { *chunk.get_unchecked(len - 1) } == b'\r';
    let end = if has_cr { len - 1 } else { len };

    if M::IS_KEEP {
        // SAFETY: `state.copy_start <= end <= len`.
        unsafe {
            flush_range_with_nl(chunk, state.copy_start, end, state.out_ptr);
        }
        return;
    }

    // SAFETY: `state.line_start <= end <= len`.
    let blank =
        !state.line_non_ws && is_blank(unsafe { chunk.get_unchecked(state.line_start..end) });
    if !blank {
        if M::IS_SQUEEZE {
            *state.consecutive_empty = false;
        }
        // SAFETY: `state.copy_start <= end <= len`.
        unsafe {
            flush_range_with_nl(chunk, state.copy_start, end, state.out_ptr);
        }
    } else if M::IS_SQUEEZE && !*state.consecutive_empty {
        *state.consecutive_empty = true;
        // SAFETY: `state.copy_start <= state.line_start <= len`.
        unsafe {
            flush_range_with_nl(chunk, state.copy_start, state.line_start, state.out_ptr);
        }
    } else {
        // SAFETY: `state.copy_start <= state.line_start <= len`.
        unsafe {
            flush_range(chunk, state.copy_start, state.line_start, state.out_ptr);
        }
    }
}

// ---------------------------------------------------------------------------
// Output helpers
// ---------------------------------------------------------------------------

/// Copies `chunk[start..end]` to `*out_ptr` if `start < end`.
///
/// Uses fixed-width wild copies (16/32 bytes) when source and destination slack allow,
/// two overlapping 32-byte copies for `33..=64` bytes, a cold out-of-line helper for
/// chunk-end copies `< 32` bytes without source slack, and `copy_nonoverlapping` above 64 bytes.
///
/// # Safety
/// `start <= end <= chunk.len()` and `*out_ptr` has capacity for `end - start + 32` bytes.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) unsafe fn flush_range(chunk: &[u8], start: usize, end: usize, out_ptr: &mut *mut u8) {
    let count = end - start;
    if count == 0 {
        return;
    }
    let len = chunk.len();
    // SAFETY: caller guarantees `start <= end <= len` and `*out_ptr` capacity with >= 32 bytes slack.
    unsafe {
        let src = chunk.as_ptr().add(start);
        let dst = *out_ptr;
        if count <= 16 && likely(start + 16 <= len) {
            let v = src.cast::<[u8; 16]>().read_unaligned();
            dst.cast::<[u8; 16]>().write_unaligned(v);
        } else if count <= 32 && likely(start + 32 <= len) {
            let v = src.cast::<[u8; 32]>().read_unaligned();
            dst.cast::<[u8; 32]>().write_unaligned(v);
        } else if (32..=64).contains(&count) {
            let a = src.cast::<[u8; 32]>().read_unaligned();
            let b = src.add(count - 32).cast::<[u8; 32]>().read_unaligned();
            dst.cast::<[u8; 32]>().write_unaligned(a);
            dst.add(count - 32).cast::<[u8; 32]>().write_unaligned(b);
        } else if count < 32 {
            copy_lt32_cold(src, dst, count);
        } else {
            std::ptr::copy_nonoverlapping(src, dst, count);
        }
        *out_ptr = dst.add(count);
    }
}

/// Out-of-line copy for `1 <= count < 32` when near chunk end without wild-copy source slack.
///
/// Keeping this cold prevents duplicating 4 sub-32B branches at every inlined `flush_range` site.
///
/// # Safety
/// `1 <= count < 32`, `src[..count]` is readable, `dst[..count]` is writable and non-overlapping.
#[cold]
#[inline(never)]
unsafe fn copy_lt32_cold(src: *const u8, dst: *mut u8, count: usize) {
    // SAFETY: every branch accesses strictly within `0..count`.
    unsafe {
        if count >= 16 {
            let a = src.cast::<[u8; 16]>().read_unaligned();
            let b = src.add(count - 16).cast::<[u8; 16]>().read_unaligned();
            dst.cast::<[u8; 16]>().write_unaligned(a);
            dst.add(count - 16).cast::<[u8; 16]>().write_unaligned(b);
        } else if count >= 8 {
            let a = src.cast::<u64>().read_unaligned();
            let b = src.add(count - 8).cast::<u64>().read_unaligned();
            dst.cast::<u64>().write_unaligned(a);
            dst.add(count - 8).cast::<u64>().write_unaligned(b);
        } else if count >= 4 {
            let a = src.cast::<u32>().read_unaligned();
            let b = src.add(count - 4).cast::<u32>().read_unaligned();
            dst.cast::<u32>().write_unaligned(a);
            dst.add(count - 4).cast::<u32>().write_unaligned(b);
        } else {
            *dst = *src;
            if count >= 2 {
                *dst.add(1) = *src.add(1);
                if count == 3 {
                    *dst.add(2) = *src.add(2);
                }
            }
        }
    }
}

/// Copies `chunk[start..end]` and appends a single `\n` byte to `*out_ptr`.
///
/// # Safety
/// `start <= end <= chunk.len()` and `*out_ptr` has capacity for `end - start + 33` bytes.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) unsafe fn flush_range_with_nl(
    chunk: &[u8],
    start: usize,
    end: usize,
    out_ptr: &mut *mut u8,
) {
    // SAFETY: caller guarantees bounds and output capacity.
    unsafe {
        flush_range(chunk, start, end, out_ptr);
        **out_ptr = b'\n';
        *out_ptr = out_ptr.add(1);
    }
}

/// Emits the code portion `chunk[line_start..delim_pos]` of a commented line,
/// coalescing with the pending clean run `chunk[copy_start..line_start]` whenever possible.
///
/// # Safety
/// `copy_start <= line_start <= delim_pos <= chunk.len()` and `*out_ptr` has sufficient capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) unsafe fn emit_comment_line<M: Mode>(
    consecutive_empty: &mut bool,
    chunk: &[u8],
    copy_start: usize,
    line_start: usize,
    delim_pos: usize,
    out_ptr: &mut *mut u8,
) {
    // Fast path for full-line comments starting at column 0 with no pending clean run.
    if !M::IS_KEEP && !M::IS_SQUEEZE && copy_start == line_start && line_start == delim_pos {
        return;
    }

    // SAFETY: `line_start <= delim_pos <= chunk.len()`.
    let code = unsafe { chunk.get_unchecked(line_start..delim_pos) };
    let trimmed = trim_trailing_ascii_whitespace(code);
    let trimmed_end = line_start + trimmed.len();

    if M::IS_KEEP {
        // SAFETY: `copy_start <= trimmed_end <= chunk.len()`.
        unsafe {
            flush_range_with_nl(chunk, copy_start, trimmed_end, out_ptr);
        }
    } else if !trimmed.is_empty() {
        // After trimming trailing ASCII whitespace (`' '`, `'\t'`, `'\r'`, `0x0c`),
        // a non-empty slice (which contains no `'\n'`) is guaranteed non-blank.
        if M::IS_SQUEEZE {
            *consecutive_empty = false;
        }
        // SAFETY: `copy_start <= trimmed_end <= chunk.len()`.
        unsafe {
            flush_range_with_nl(chunk, copy_start, trimmed_end, out_ptr);
        }
    } else if M::IS_SQUEEZE && !*consecutive_empty {
        *consecutive_empty = true;
        // SAFETY: `copy_start <= line_start <= chunk.len()`.
        unsafe {
            flush_range_with_nl(chunk, copy_start, line_start, out_ptr);
        }
    } else {
        // SAFETY: `copy_start <= line_start <= chunk.len()`.
        unsafe {
            flush_range(chunk, copy_start, line_start, out_ptr);
        }
    }
}

/// Trims trailing ASCII whitespace from a slice.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) const fn trim_trailing_ascii_whitespace(mut slice: &[u8]) -> &[u8] {
    while let Some((&b, rest)) = slice.split_last() {
        if matches!(b, b' ' | b'\t' | b'\r' | 0x0c) {
            slice = rest;
        } else {
            break;
        }
    }
    slice
}

/// Check if a byte slice is empty or contains only ASCII whitespace.
#[inline(always)]
#[allow(clippy::inline_always)]
#[must_use]
pub fn is_blank(slice: &[u8]) -> bool {
    let Some(&last) = slice.last() else {
        return true;
    };
    // Any character > b' ' (0x20) in ASCII cannot be whitespace.
    // In code, checking the end character first immediately matches tokens
    // like ';', ')', '}', identifiers, and digits in 1 CPU instruction.
    if likely(last > b' ') {
        return false;
    }
    // SAFETY: slice is verified non-empty above.
    if likely(unsafe { *slice.get_unchecked(0) } > b' ') {
        return false;
    }
    cold_path();
    is_blank_slow(slice)
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn is_blank_slow(slice: &[u8]) -> bool {
    slice
        .iter()
        .all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0c))
}

/// Feeds `input` through `process` in fixed-size `chunk_size` slices, carrying over
/// unconsumed bytes, and returns the produced output.
#[cfg(test)]
pub(crate) fn run_chunked_chunks(
    input: &[u8],
    chunk_size: usize,
    mut process: impl FnMut(&[u8], bool, &mut Vec<u8>) -> usize,
) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = Vec::new();
    let mut pos = 0;
    while pos < input.len() {
        let end = (pos + chunk_size).min(input.len());
        buf.extend_from_slice(&input[pos..end]);
        pos = end;
        let is_eof = pos == input.len();
        let consumed = process(&buf, is_eof, &mut out);
        buf.drain(..consumed);
    }
    if buf.is_empty() {
        let _ = process(&[], true, &mut out);
    } else {
        let consumed = process(&buf, true, &mut out);
        assert_eq!(consumed, buf.len());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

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
