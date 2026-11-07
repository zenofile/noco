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
    memchr_impl, memchr_simd, memchr2_impl, memchr2_simd, memmem_2byte_impl, memmem_2byte_simd,
    memmem_impl, memmem_simd, memrchr_simd,
};
use core::hint::{cold_path, likely, unlikely};
#[cfg(target_arch = "x86")]
use std::arch::x86 as x86_arch;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64 as x86_arch;
use std::simd::cmp::{SimdPartialEq, SimdPartialOrd};
use std::simd::prelude::*;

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
            StripperMode::LineOnly(_) => false,
            StripperMode::Block(blk) => blk.in_block_comment(),
        }
    }

    /// Returns the first byte of the block opening delimiter, or `None` in line-only mode.
    #[must_use]
    pub const fn block_open_first_byte(&self) -> Option<u8> {
        match &self.mode {
            StripperMode::LineOnly(_) => None,
            StripperMode::Block(blk) => Some(blk.open_first_byte()),
        }
    }

    /// Returns `true` if `buf` ends with a non-empty strict prefix of the block opening delimiter.
    #[must_use]
    pub fn ends_with_block_open_prefix(&self, buf: &[u8]) -> bool {
        match &self.mode {
            StripperMode::LineOnly(_) => false,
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
            StripperMode::LineOnly(searcher) => *searcher,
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

        // Fast path for Keep mode when there are no comments and no CR in the chunk.
        if self.empty_mode == EmptyLineMode::Keep && is_clean_keep_chunk(searcher, chunk) {
            // SAFETY: out_ptr has reserved capacity for chunk.len() + 64 bytes.
            let consumed = unsafe { process_keep_clean_chunk(chunk, is_eof, &mut out_ptr) };
            // SAFETY: All bytes up to out_ptr are initialized.
            unsafe {
                out.set_len(out_ptr.offset_from_unsigned(out_base));
            }
            return consumed;
        }

        // SAFETY: out_ptr has reserved capacity for at least chunk.len() + 64 bytes.
        let consumed = unsafe {
            dispatch_by_mode(
                searcher,
                self.empty_mode,
                &mut self.consecutive_empty,
                chunk,
                is_eof,
                &mut out_ptr,
            )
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

#[inline(always)]
#[allow(clippy::inline_always)]
fn is_clean_keep_chunk(searcher: DelimiterSearcher<'_>, chunk: &[u8]) -> bool {
    match searcher {
        DelimiterSearcher::Single(b) => memchr2_simd(b'\r', b, chunk).is_none(),
        DelimiterSearcher::Two(b0, b1) => {
            memmem_2byte_simd(b0, b1, chunk).is_none() && memchr_simd(b'\r', chunk).is_none()
        }
        DelimiterSearcher::Multi(needle) => {
            memmem_simd(needle, chunk).is_none() && memchr_simd(b'\r', chunk).is_none()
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

/// Fast path for clean chunks in `Keep` mode without comments or CR.
///
/// # Safety
/// Caller guarantees `chunk` is non-empty and `*out_ptr` has capacity for at least `chunk.len() + 1` bytes.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) unsafe fn process_keep_clean_chunk(
    chunk: &[u8],
    is_eof: bool,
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

    if let Some(last_nl) = memrchr_simd(b'\n', chunk) {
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
    let b1_mask = if b0 == b1 {
        b0_mask
    } else {
        v.eq_mask_sparse(prepared.1)
    };
    let next_pos = block_start + V::LANES;
    // SAFETY: `next_pos < chunk.len()` is checked before dereferencing.
    let next_is_b1 = next_pos < chunk.len() && unsafe { *chunk.get_unchecked(next_pos) } == b1;
    let b1_shifted = (b1_mask >> 1) | (u64::from(next_is_b1) << (V::LANES - 1));
    b0_mask & b1_shifted
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MatchStatus {
    Match,
    NoMatch,
    Incomplete,
}

trait DelimMatcher: Copy {
    type Prepared<V: SimdBlock>: Copy;
    const EXACT: bool;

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
            if std::arch::is_x86_feature_detected!("avx512vbmi2") {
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
                let last_nl = 63 - nl_mask.leading_zeros() as usize;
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
    unsafe { process_tail::<M, D>(delim, chunk, is_eof, block_start, &mut state) }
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

        if (nl_mask >> bit) & 1 != 0 {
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
                finish_comment_in_tail::<M>(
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
            let last_nl = 63 - nl_mask.leading_zeros() as usize;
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

    let last_nl = 63 - nl_mask.leading_zeros() as usize;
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
            let last_prior_nl = 63 - prior_nls.leading_zeros() as usize;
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
            let last_tail_nl = 63 - tail_nls.leading_zeros() as usize;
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
/// and `*state.out_ptr` has sufficient reserved capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) unsafe fn finish_comment_in_tail<M: Mode>(
    chunk: &[u8],
    search_from: usize,
    event_pos: usize,
    is_eof: bool,
    state: &mut ScanState<'_>,
) -> Option<usize> {
    // SAFETY: `search_from <= chunk.len()`.
    let rest = unsafe { chunk.get_unchecked(search_from..) };
    if let Some(rel_nl) = memchr_simd(b'\n', rest) {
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
/// `state.copy_start <= state.line_start <= scan <= chunk.len()` and `*state.out_ptr` has
/// sufficient reserved capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn process_tail<M: Mode, D: DelimMatcher>(
    delim: D,
    chunk: &[u8],
    is_eof: bool,
    mut scan: usize,
    state: &mut ScanState<'_>,
) -> usize {
    let len = chunk.len();
    let b0 = delim.first_byte();

    while scan < len {
        // SAFETY: `scan < len`.
        let sub = unsafe { chunk.get_unchecked(scan..) };
        let Some((idx, matched)) = memchr2_simd(b'\n', b0, sub) else {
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
                        finish_comment_in_tail::<M>(chunk, pos + delim.len(), pos, is_eof, state)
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
}
