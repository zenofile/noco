// SPDX-License-Identifier: MIT

//! Shared SIMD-block scanning primitives, backends, and output helpers.
//!
//! This internal layer sits below both `block` and `engine` so the crate forms a strict
//! acyclic dependency graph (`simd` -> `scan` -> `block` -> `engine`).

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

/// Returns `true` if `bytes` contains `\n` or `\r`.
#[must_use]
pub const fn contains_newline(bytes: &[u8]) -> bool {
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\n' || bytes[i] == b'\r' {
            return true;
        }
        i += 1;
    }
    false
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
    pub unsafe fn find_in_block<V: SimdBlock>(&self, haystack: &[u8]) -> Option<usize> {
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

// ---------------------------------------------------------------------------
// Compile-time mode markers
// ---------------------------------------------------------------------------

pub trait Mode {
    const IS_KEEP: bool = false;
    const IS_SQUEEZE: bool = false;
}

pub struct Remove;
impl Mode for Remove {}

pub struct Keep;
impl Mode for Keep {
    const IS_KEEP: bool = true;
}

pub struct Squeeze;
impl Mode for Squeeze {
    const IS_SQUEEZE: bool = true;
}

// ---------------------------------------------------------------------------
// SIMD block abstraction & backends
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

pub trait SimdBlock: Copy {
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

macro_rules! impl_simd_block_search {
    (avx2) => {
        #[inline(always)]
        #[allow(clippy::inline_always)]
        unsafe fn find_byte(needle: u8, haystack: &[u8]) -> Option<usize> {
            // SAFETY: caller guarantees AVX2 (or AVX-512BW, which implies AVX2) is enabled.
            unsafe { memchr_avx2(needle, haystack) }
        }

        #[inline(always)]
        #[allow(clippy::inline_always)]
        unsafe fn find_byte2(n1: u8, n2: u8, haystack: &[u8]) -> Option<(usize, u8)> {
            // SAFETY: caller guarantees AVX2 (or AVX-512BW, which implies AVX2) is enabled.
            unsafe { memchr2_avx2(n1, n2, haystack) }
        }

        #[inline(always)]
        #[allow(clippy::inline_always)]
        unsafe fn find_2byte(c0: u8, c1: u8, haystack: &[u8]) -> Option<usize> {
            // SAFETY: caller guarantees AVX2 (or AVX-512BW, which implies AVX2) is enabled.
            unsafe { memmem_2byte_avx2(c0, c1, haystack) }
        }

        #[inline(always)]
        #[allow(clippy::inline_always)]
        unsafe fn find_multi(needle: &[u8], haystack: &[u8]) -> Option<usize> {
            // SAFETY: caller guarantees AVX2 (or AVX-512BW, which implies AVX2) is enabled.
            unsafe { memmem_avx2(needle, haystack) }
        }
    };
    (chunk $chunk:ty) => {
        #[inline(always)]
        #[allow(clippy::inline_always)]
        unsafe fn find_byte(needle: u8, haystack: &[u8]) -> Option<usize> {
            memchr_impl::<$chunk>(needle, haystack)
        }

        #[inline(always)]
        #[allow(clippy::inline_always)]
        unsafe fn find_byte2(n1: u8, n2: u8, haystack: &[u8]) -> Option<(usize, u8)> {
            memchr2_impl::<$chunk>(n1, n2, haystack)
        }

        #[inline(always)]
        #[allow(clippy::inline_always)]
        unsafe fn find_2byte(c0: u8, c1: u8, haystack: &[u8]) -> Option<usize> {
            memmem_2byte_impl::<$chunk>(c0, c1, haystack)
        }

        #[inline(always)]
        #[allow(clippy::inline_always)]
        unsafe fn find_multi(needle: &[u8], haystack: &[u8]) -> Option<usize> {
            memmem_impl::<$chunk>(needle, haystack)
        }
    };
}

macro_rules! impl_portable_simd_ops {
    (plain, $lanes:expr) => {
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
        fn any_eq2_4(blocks: [Self; 4], a: Self, b: Self) -> bool {
            let m0 = blocks[0].simd_eq(a) | blocks[0].simd_eq(b);
            let m1 = blocks[1].simd_eq(a) | blocks[1].simd_eq(b);
            let m2 = blocks[2].simd_eq(a) | blocks[2].simd_eq(b);
            let m3 = blocks[3].simd_eq(a) | blocks[3].simd_eq(b);
            (m0 | m1 | m2 | m3).any()
        }
    };
    (wrapped, $inner:ty, $lanes:expr) => {
        const LANES: usize = $lanes;

        #[inline(always)]
        #[allow(clippy::inline_always)]
        fn splat(byte: u8) -> Self {
            Self(<$inner>::splat(byte))
        }

        #[inline(always)]
        #[allow(clippy::inline_always)]
        unsafe fn load_unaligned(ptr: *const u8) -> Self {
            // SAFETY: caller guarantees `ptr` is valid for `$lanes` bytes.
            let arr = unsafe { ptr.cast::<[u8; $lanes]>().read_unaligned() };
            Self(<$inner>::from_array(arr))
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
        fn any_eq2_4(blocks: [Self; 4], a: Self, b: Self) -> bool {
            let m0 = blocks[0].0.simd_eq(a.0) | blocks[0].0.simd_eq(b.0);
            let m1 = blocks[1].0.simd_eq(a.0) | blocks[1].0.simd_eq(b.0);
            let m2 = blocks[2].0.simd_eq(a.0) | blocks[2].0.simd_eq(b.0);
            let m3 = blocks[3].0.simd_eq(a.0) | blocks[3].0.simd_eq(b.0);
            (m0 | m1 | m2 | m3).any()
        }
    };
}

impl SimdBlock for u8x16 {
    impl_portable_simd_ops!(plain, 16);
    impl_simd_block_search!(chunk u8x16);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl SimdBlock for u8x64 {
    impl_portable_simd_ops!(plain, 64);
    impl_simd_block_search!(avx2);
}

/// AVX-512BW + AVX-512VBMI2 64-byte block with single-instruction `vpcompressb` compaction.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[derive(Clone, Copy)]
pub struct Avx512Vbmi2(u8x64);

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl SimdBlock for Avx512Vbmi2 {
    const HAS_COMPACT: bool = true;
    const COMPACT_MIN_DROPS: u32 = 1;

    impl_portable_simd_ops!(wrapped, u8x64, 64);

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn compact_store(self, keep_mask: u64, dst: *mut u8) -> usize {
        // Use register-to-register `vpcompressb` + unaligned 64-byte wild store instead of
        // memory-destination `_mm512_mask_compressstoreu_epi8`, which is heavily microcoded on Zen 4.
        // SAFETY: callers enable `avx512vbmi2`, and `dst` has >= 64 bytes capacity.
        unsafe {
            let raw = x86_arch::__m512i::from(self.0);
            let compressed = x86_arch::_mm512_maskz_compress_epi8(keep_mask, raw);
            dst.cast::<[u8; 64]>()
                .write_unaligned(u8x64::from(compressed).to_array());
        }
        keep_mask.count_ones() as usize
    }

    impl_simd_block_search!(avx2);
}

/// AVX2 32-byte block with `pshufb` + 2 KiB LUT branchless compaction for dense drops.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[derive(Clone, Copy)]
pub struct Avx2Block(u8x32);

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl SimdBlock for Avx2Block {
    const HAS_COMPACT: bool = true;
    const COMPACT_MIN_DROPS: u32 = 3;

    impl_portable_simd_ops!(wrapped, u8x32, 32);

    #[inline(always)]
    #[allow(clippy::inline_always, clippy::cast_ptr_alignment)]
    unsafe fn compact_store(self, keep_mask: u64, mut dst: *mut u8) -> usize {
        let arr = self.0.to_array();
        let masks = keep_mask.to_le_bytes();
        let start = dst;
        // SAFETY: callers enable `avx2` (which implies `ssse3`), `_mm_loadl_epi64` /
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

    impl_simd_block_search!(avx2);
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
struct Neon64([std::arch::aarch64::uint8x16_t; 4]);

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

    impl_simd_block_search!(chunk BaselineChunk);
}

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
pub type BaselineBlock = Neon64;

#[cfg(not(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
)))]
pub type BaselineBlock = u8x16;

/// Generates runtime SIMD backend dispatch (`AVX-512VBMI2` -> `AVX-512BW` -> `AVX2` ->
/// `BaselineBlock`) and matching `#[target_feature]` trampolines for a generic SIMD kernel
/// `kernel<V: SimdBlock, M: Mode, D: Bound>(...) -> usize`.
macro_rules! define_simd_block_dispatch {
    (
        dispatch: $dispatch:ident,
        avx512_vbmi2: $vbmi2_fn:ident,
        avx512: $avx512_fn:ident,
        avx2: $avx2_fn:ident,
        kernel: $kernel:ident,
        matcher_bound: $bound:path,
        params: ($($param:ident : $pty:ty),* $(,)?)
    ) => {
        /// # Safety
        /// Caller must guarantee `*out_ptr` has sufficient reserved capacity for `$kernel`.
        #[inline(always)]
        #[allow(clippy::inline_always)]
        unsafe fn $dispatch<M: $crate::scan::Mode, D: $bound>(
            $($param: $pty,)*
        ) -> usize {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                if std::arch::is_x86_feature_detected!("avx512bw") {
                    // Keep mode never compacts, so the VBMI2 backend generates code identical to
                    // the AVX-512BW backend; only pay for the extra instantiation in non-Keep modes.
                    if !M::IS_KEEP && std::arch::is_x86_feature_detected!("avx512vbmi2") {
                        // SAFETY: AVX-512BW + AVX-512VBMI2 verified; caller guarantees capacity.
                        return unsafe { $vbmi2_fn::<M, D>($($param,)*) };
                    }
                    // SAFETY: AVX-512BW verified; caller guarantees capacity.
                    return unsafe { $avx512_fn::<M, D>($($param,)*) };
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 verified; caller guarantees capacity.
                    return unsafe { $avx2_fn::<M, D>($($param,)*) };
                }
            }
            // SAFETY: caller guarantees capacity.
            unsafe { $kernel::<$crate::scan::BaselineBlock, M, D>($($param,)*) }
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = "avx512bw,avx512vbmi2")]
        unsafe fn $vbmi2_fn<M: $crate::scan::Mode, D: $bound>(
            $($param: $pty,)*
        ) -> usize {
            // SAFETY: caller guarantees capacity.
            unsafe { $kernel::<$crate::scan::Avx512Vbmi2, M, D>($($param,)*) }
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = "avx512bw")]
        unsafe fn $avx512_fn<M: $crate::scan::Mode, D: $bound>(
            $($param: $pty,)*
        ) -> usize {
            // SAFETY: caller guarantees capacity.
            unsafe { $kernel::<std::simd::prelude::u8x64, M, D>($($param,)*) }
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = "avx2")]
        unsafe fn $avx2_fn<M: $crate::scan::Mode, D: $bound>(
            $($param: $pty,)*
        ) -> usize {
            // SAFETY: caller guarantees capacity.
            unsafe { $kernel::<$crate::scan::Avx2Block, M, D>($($param,)*) }
        }
    };
}
pub(crate) use define_simd_block_dispatch;

// ---------------------------------------------------------------------------
// Delimiter prefix matching & verification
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
unsafe fn shifted_second_byte_mask<V: SimdBlock>(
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

#[inline(always)]
#[allow(clippy::inline_always)]
fn refine_shared_b1_with_next<V: SimdBlock>(
    b0: u8,
    b1: Option<u8>,
    v1: V,
    b0_mask: u64,
    next: V,
    next_scalar: u8,
) -> u64 {
    match b1 {
        None => b0_mask,
        Some(b1) if b1 == b0 => {
            b0_mask & shifted_mask_with_lookahead(b0_mask, next_scalar == b1, V::LANES)
        }
        Some(_) => b0_mask & next.eq_mask_sparse(v1),
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn refine_shared_b1_scalar<V: SimdBlock>(b1: Option<u8>, b0_mask: u64, next_scalar: u8) -> u64 {
    b1.map_or(b0_mask, |b1| {
        b0_mask & shifted_mask_with_lookahead(b0_mask, next_scalar == b1, V::LANES)
    })
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn refine_shared_b1_at_end<V: SimdBlock>(b0: u8, b1: Option<u8>, v1: V, b0_mask: u64, v: V) -> u64 {
    match b1 {
        None => b0_mask,
        Some(b1) if b1 == b0 => b0_mask & shifted_mask_with_lookahead(b0_mask, false, V::LANES),
        Some(_) => b0_mask & shifted_mask_with_lookahead(v.eq_mask_sparse(v1), false, V::LANES),
    }
}

/// Refines a shared first-byte candidate mask `b0_mask` for two delimiters whose first
/// byte is `b0`, returning their final candidate masks. Each delimiter supplies its second
/// byte (`None` for a single-byte delimiter) and prepared second-byte splat; the `+1`
/// lookahead is loaded at most once and delimiters with `b1 == b0` use the scalar
/// lookahead path instead of a vector compare.
///
/// Set `ALWAYS_NEEDS_VEC = true` when the caller statically guarantees at least one
/// delimiter has `b1 != b0` (e.g. distinct 2-byte delimiters sharing `b0`), eliminating
/// the scalar-only branch in hot callers.
///
/// # Safety
/// `block_start + V::LANES <= chunk.len()`.
#[inline(always)]
#[allow(clippy::inline_always)]
pub unsafe fn match_shared_first_byte_pair<V: SimdBlock, const ALWAYS_NEEDS_VEC: bool>(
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
        let needs_vec =
            ALWAYS_NEEDS_VEC || b1_a.is_some_and(|b1| b1 != b0) || b1_b.is_some_and(|b1| b1 != b0);
        if needs_vec {
            // SAFETY: `block_start + V::LANES <= chunk.len()` and `next_pos < chunk.len()`,
            // so reading `V::LANES` bytes at `block_start + 1` stays in bounds.
            let next = unsafe { V::load_unaligned(chunk.as_ptr().add(block_start + 1)) };
            return (
                refine_shared_b1_with_next(b0, b1_a, v1_a, b0_mask, next, next_scalar),
                refine_shared_b1_with_next(b0, b1_b, v1_b, b0_mask, next, next_scalar),
            );
        }
        (
            refine_shared_b1_scalar::<V>(b1_a, b0_mask, next_scalar),
            refine_shared_b1_scalar::<V>(b1_b, b0_mask, next_scalar),
        )
    } else {
        (
            refine_shared_b1_at_end(b0, b1_a, v1_a, b0_mask, v),
            refine_shared_b1_at_end(b0, b1_b, v1_b, b0_mask, v),
        )
    }
}

/// Shared 2-byte prefix bitmask matcher used by both `TwoDelim` and `MultiDelim`.
///
/// # Safety
/// `block_start + V::LANES <= chunk.len()`.
#[inline(always)]
#[allow(clippy::inline_always)]
pub unsafe fn match_two_byte_prefix<V: SimdBlock>(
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

/// Returns a candidate start bitmask for `searcher` in a full SIMD block, using the
/// precomputed `(v0, v1)` splats.
///
/// # Safety
/// `block_start + V::LANES <= chunk.len()`.
#[inline(always)]
#[allow(clippy::inline_always)]
pub unsafe fn match_searcher_prepared<V: SimdBlock>(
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchStatus {
    Match,
    NoMatch,
    Incomplete,
}

/// Verifies the second byte of a 2-byte delimiter at `pos` when `chunk[pos]` is already known
/// to match the first byte.
#[inline(always)]
#[allow(clippy::inline_always)]
pub fn verify_two_second_byte(b1: u8, chunk: &[u8], pos: usize, is_eof: bool) -> MatchStatus {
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

/// Verifies a multi-byte `needle` starting at `pos`.
#[inline(always)]
#[allow(clippy::inline_always)]
pub fn verify_multi(needle: &[u8], chunk: &[u8], pos: usize, is_eof: bool) -> MatchStatus {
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

/// Classifies a candidate delimiter match at `pos`, including whether a partial match at
/// chunk end should wait for more bytes when `!is_eof`.
///
/// # Safety
/// `pos < chunk.len()`.
#[inline(always)]
#[allow(clippy::inline_always)]
pub fn verify_searcher(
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
            verify_two_second_byte(b1, chunk, pos, is_eof)
        }
        DelimiterSearcher::Multi(needle) => verify_multi(needle, chunk, pos, is_eof),
    }
}

// ---------------------------------------------------------------------------
// Fused single-pass clean-Keep fast path
// ---------------------------------------------------------------------------

/// Delimiter set that invalidates the fused clean-Keep fast path.
///
/// Always contains at least one delimiter (`primary`) and canonicalizes delimiter order so
/// symmetric `(line, open)` pairs share a single monomorphized scanner instantiation.
#[derive(Clone, Copy)]
pub struct CleanKeepFilter<'a> {
    primary: DelimiterSearcher<'a>,
    secondary: Option<DelimiterSearcher<'a>>,
}

impl<'a> CleanKeepFilter<'a> {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub const fn line_only(delim: DelimiterSearcher<'a>) -> Self {
        Self {
            primary: delim,
            secondary: None,
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub const fn block(line: Option<DelimiterSearcher<'a>>, open: DelimiterSearcher<'a>) -> Self {
        match line {
            None => Self {
                primary: open,
                secondary: None,
            },
            Some(line) => {
                // Canonicalize: place a single-byte delimiter first so `(2, 1)` shares `(1, 2)`.
                if matches!(open, DelimiterSearcher::Single(_))
                    && !matches!(line, DelimiterSearcher::Single(_))
                {
                    Self {
                        primary: open,
                        secondary: Some(line),
                    }
                } else {
                    Self {
                        primary: line,
                        secondary: Some(open),
                    }
                }
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    const fn is_single_byte_only(self) -> bool {
        self.secondary.is_none() && matches!(self.primary, DelimiterSearcher::Single(_))
    }
}

#[derive(Clone, Copy)]
struct CleanKeepPrepared<V: SimdBlock> {
    v_cr: V,
    primary_b0: V,
    primary_b1: V,
    primary_b1_byte: u8,
    secondary_b0: V,
    secondary_b1: V,
    secondary_b1_byte: u8,
    has_multi: bool,
}

impl<V: SimdBlock> CleanKeepPrepared<V> {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn new(filter: CleanKeepFilter<'_>) -> Self {
        let primary_b0 = filter.primary.first_byte();
        let primary_b1 = filter.primary.second_byte().unwrap_or(primary_b0);
        let secondary_b0 = filter.secondary.map_or(b'\0', |d| d.first_byte());
        let secondary_b1 = filter
            .secondary
            .and_then(|d| d.second_byte())
            .unwrap_or(secondary_b0);
        let has_multi = matches!(filter.primary, DelimiterSearcher::Multi(_))
            || filter
                .secondary
                .is_some_and(|d| matches!(d, DelimiterSearcher::Multi(_)));
        Self {
            v_cr: V::splat(b'\r'),
            primary_b0: V::splat(primary_b0),
            primary_b1: V::splat(primary_b1),
            primary_b1_byte: primary_b1,
            secondary_b0: V::splat(secondary_b0),
            secondary_b1: V::splat(secondary_b1),
            secondary_b1_byte: secondary_b1,
            has_multi,
        }
    }
}

/// Returns `true` if `searcher` has a full exact match starting at `pos` (given `first == chunk[pos]`).
#[inline(always)]
#[allow(clippy::inline_always)]
fn clean_delim_matches_at_byte(
    searcher: DelimiterSearcher<'_>,
    first: u8,
    chunk: &[u8],
    pos: usize,
) -> bool {
    first == searcher.first_byte()
        && matches!(
            verify_searcher(searcher, chunk, pos, true),
            MatchStatus::Match
        )
}

/// Verifies candidate start positions from block candidate masks, returning `true` if any
/// candidate is a full exact delimiter match. Single/two-byte candidates are already exact.
#[inline(always)]
#[allow(clippy::inline_always)]
fn clean_delim_candidates_match(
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
                if matches!(verify_multi(needle, chunk, pos, true), MatchStatus::Match) {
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

#[inline(always)]
#[allow(clippy::inline_always)]
fn clean_block_events<V: SimdBlock, const PRIMARY_KIND: u8, const SECONDARY_KIND: u8>(
    v: V,
    prepared: CleanKeepPrepared<V>,
    next_byte: u8,
) -> u64 {
    v.eq_mask_sparse(prepared.v_cr)
        | clean_candidates_block::<V, PRIMARY_KIND>(
            v,
            prepared.primary_b0,
            prepared.primary_b1,
            prepared.primary_b1_byte,
            next_byte,
        )
        | clean_candidates_block::<V, SECONDARY_KIND>(
            v,
            prepared.secondary_b0,
            prepared.secondary_b1,
            prepared.secondary_b1_byte,
            next_byte,
        )
}

/// # Safety
/// `block_start + V::LANES <= chunk.len()`.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn clean_delim_matches_block<V: SimdBlock>(
    searcher: DelimiterSearcher<'_>,
    prepared_pair: (V, V),
    v: V,
    chunk: &[u8],
    block_start: usize,
) -> bool {
    // SAFETY: caller guarantees `block_start + V::LANES <= chunk.len()`.
    let candidates =
        unsafe { match_searcher_prepared::<V>(searcher, prepared_pair, v, chunk, block_start) };
    clean_delim_candidates_match(searcher, chunk, block_start, candidates)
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
    // SAFETY: caller guarantees block bounds.
    if unsafe {
        clean_delim_matches_block(
            filter.primary,
            (prepared.primary_b0, prepared.primary_b1),
            v,
            chunk,
            block_start,
        )
    } {
        return true;
    }
    filter.secondary.is_some_and(|secondary| {
        // SAFETY: caller guarantees block bounds.
        unsafe {
            clean_delim_matches_block(
                secondary,
                (prepared.secondary_b0, prepared.secondary_b1),
                v,
                chunk,
                block_start,
            )
        }
    })
}

/// Fused single-pass clean-Keep scanner specialized on canonical delimiter shape.
///
/// # Safety
/// Caller guarantees `chunk` is non-empty, `*out_ptr` has capacity for at least
/// `chunk.len() + 64` bytes, and the target features required by `V` are active.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn try_process_clean_keep_inner<
    V: SimdBlock,
    const PRIMARY_KIND: u8,
    const SECONDARY_KIND: u8,
>(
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
    if const { PRIMARY_KIND == 1 && SECONDARY_KIND == 0 } {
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
            if V::any_eq2_4(blocks, prepared.v_cr, prepared.primary_b0) {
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

            let e0 = clean_block_events::<V, PRIMARY_KIND, SECONDARY_KIND>(v0, prepared, next0);
            let e1 = clean_block_events::<V, PRIMARY_KIND, SECONDARY_KIND>(v1, prepared, next1);
            let e2 = clean_block_events::<V, PRIMARY_KIND, SECONDARY_KIND>(v2, prepared, next2);
            let e3 = clean_block_events::<V, PRIMARY_KIND, SECONDARY_KIND>(v3, prepared, next3);

            // Any CR or single/two-byte candidate is an exact event; for multi-byte delimiters
            // candidate prefixes need exact verification so only full matches bail out.
            if unlikely((e0 | e1 | e2 | e3) != 0) {
                if !prepared.has_multi {
                    return None;
                }
                for block_idx in 0..4 {
                    // SAFETY: all four blocks are in bounds; exact verification handles cross-block
                    // matches because it reads from the full chunk.
                    if unsafe {
                        clean_block_has_exact_event::<V>(
                            filter,
                            prepared,
                            chunk,
                            base + block_idx * V::LANES,
                        )
                    } {
                        return None;
                    }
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
        if b == b'\r'
            || clean_delim_matches_at_byte(filter.primary, b, chunk, pos)
            || filter
                .secondary
                .is_some_and(|s| clean_delim_matches_at_byte(s, b, chunk, pos))
        {
            return None;
        }
        pos += 1;
    }

    // Finding the final newline via reverse search from chunk end stops after the last
    // (usually short) line; tracking newline masks across the fused scan costs more.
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

/// Fused single-pass clean-Keep scanner over `V`.
///
/// # Safety
/// Caller guarantees `chunk` is non-empty, `*out_ptr` has capacity for at least
/// `chunk.len() + 64` bytes, and the target features required by `V` are active.
#[inline(always)]
#[allow(clippy::inline_always)]
pub unsafe fn try_process_clean_keep_simd<V: SimdBlock>(
    filter: CleanKeepFilter<'_>,
    chunk: &[u8],
    is_eof: bool,
    out_ptr: &mut *mut u8,
) -> Option<usize> {
    let prepared = CleanKeepPrepared::<V>::new(filter);
    let primary_kind = clean_delim_kind(filter.primary);
    let secondary_kind = filter.secondary.map_or(0, clean_delim_kind);
    debug_assert!(matches!(
        (primary_kind, secondary_kind),
        (1 | 2, 0) | (1, 1 | 2) | (2, 2)
    ));
    // SAFETY: caller guarantees capacity, non-empty chunk, and `V` target features.
    unsafe {
        match (primary_kind, secondary_kind) {
            (1, 0) => {
                try_process_clean_keep_inner::<V, 1, 0>(filter, prepared, chunk, is_eof, out_ptr)
            }
            (2, 0) => {
                try_process_clean_keep_inner::<V, 2, 0>(filter, prepared, chunk, is_eof, out_ptr)
            }
            (1, 1) => {
                try_process_clean_keep_inner::<V, 1, 1>(filter, prepared, chunk, is_eof, out_ptr)
            }
            (1, 2) => {
                try_process_clean_keep_inner::<V, 1, 2>(filter, prepared, chunk, is_eof, out_ptr)
            }
            // Canonical ordering in `CleanKeepFilter::block` maps `(2, 1)` to `(1, 2)`,
            // so the remaining reachable shape is `(2, 2)`.
            _ => try_process_clean_keep_inner::<V, 2, 2>(filter, prepared, chunk, is_eof, out_ptr),
        }
    }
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
pub unsafe fn try_process_clean_keep_chunk(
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
        if !filter.is_single_byte_only() && std::arch::is_x86_feature_detected!("avx512bw") {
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

/// Copies an already-verified clean `Keep` chunk using its precomputed `last_nl`.
///
/// # Safety
/// Caller guarantees `chunk` is non-empty and `*out_ptr` has capacity for at least
/// `chunk.len() + 1` bytes. When `!is_eof`, `last_nl` must be the last newline in `chunk`.
#[inline(always)]
#[allow(clippy::inline_always)]
pub unsafe fn process_keep_clean_chunk(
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
// Shared SWAR clean-block, newline, comment, and tail scan helpers
// ---------------------------------------------------------------------------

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
/// Holds `consecutive_empty` and `out_ptr` by value so LLVM SROA keeps every field in
/// SSA registers without aliasing them against writes through `out_ptr`.
#[derive(Clone, Copy)]
pub struct ScanState {
    pub copy_start: usize,
    pub line_start: usize,
    pub line_non_ws: bool,
    pub consecutive_empty: bool,
    pub out_ptr: *mut u8,
}

impl ScanState {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub const fn new(start: usize, consecutive_empty: bool, out_ptr: *mut u8) -> Self {
        Self {
            copy_start: start,
            line_start: start,
            line_non_ws: false,
            consecutive_empty,
            out_ptr,
        }
    }

    /// Commits the register-resident cursor state back to the caller's out-parameters.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub const fn write_back(self, consecutive_empty: &mut bool, out_ptr: &mut *mut u8) {
        *consecutive_empty = self.consecutive_empty;
        *out_ptr = self.out_ptr;
    }
}

/// Fast path for a `V::LANES`-byte block with no delimiter candidates (`event_mask == 0`).
///
/// Returns `true` if the block was fully handled (caller should advance by `V::LANES`),
/// or `false` if CRLF requires falling back to the general block path.
///
/// # Safety
/// `block_start + V::LANES <= chunk.len()` and `state.out_ptr` has sufficient reserved capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
pub unsafe fn try_skip_clean_block<V: SimdBlock, M: Mode>(
    v: V,
    (v_cr, v_space): (V, V),
    chunk: &[u8],
    block_start: usize,
    nl_mask: u64,
    state: &mut ScanState,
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

/// Outcome of advancing past a line comment discovered inside a general SIMD block loop.
pub enum LineCommentStep {
    /// Comment terminated within the (possibly updated) SIMD block; continue with the new `combined` mask.
    InBlock(u64),
    /// Comment terminated in the `< V::LANES` tail; resume outer scanning at `next_line`.
    ContinueAt(usize),
    /// Chunk ended before the comment terminated (or at EOF); return `consumed` bytes.
    Return(usize),
}

/// Continues past a line comment starting at `*block_start + bit` of length `delim_len`,
/// staying inside the current block, jumping forward across full blocks to the terminating `\n`,
/// or finishing in the `< V::LANES` tail.
///
/// When a multi-block comment ends before the last lane of its terminating block,
/// `rematch_events(v, block_start)` computes that block's non-newline event bitmask.
///
/// # Safety
/// `*block_start + V::LANES <= chunk.len()`, `*state.out_ptr` has sufficient reserved capacity,
/// and caller must be executing under the target features required by `V`.
#[inline(always)]
#[allow(clippy::inline_always)]
pub unsafe fn advance_line_comment_in_block<V: SimdBlock, M: Mode>(
    (v_nl, v_space): (V, V),
    (chunk, is_eof, bit, delim_len): (&[u8], bool, usize, usize),
    (block_start, v, nl_mask, non_ws_mask): (&mut usize, &mut V, &mut u64, &mut u64),
    combined: u64,
    state: &mut ScanState,
    rematch_events: impl FnOnce(V, usize) -> u64,
) -> LineCommentStep {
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
        return LineCommentStep::InBlock(unsafe {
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
            return LineCommentStep::Return(if is_eof { len } else { state.line_start });
        };
        return LineCommentStep::ContinueAt(next_line);
    };

    *block_start = scan_block;
    *v = found_v;
    *nl_mask = found_nl_mask;
    let next_combined = if nl_bit + 1 < V::LANES {
        let event_mask = rematch_events(*v, *block_start);
        *non_ws_mask = if M::IS_KEEP { 0 } else { v.gt_mask(v_space) };
        *nl_mask | event_mask
    } else {
        0
    };
    // SAFETY: `state.copy_start <= state.line_start <= event_pos < len`.
    LineCommentStep::InBlock(unsafe {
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

#[inline(always)]
#[allow(clippy::inline_always)]
pub const fn update_open_line_non_ws<M: Mode>(
    block_start: usize,
    block_end: usize,
    non_ws_mask: u64,
    state: &mut ScanState,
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
/// `state.copy_start <= state.line_start <= event_pos < chunk.len()` and `state.out_ptr` has capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn finish_comment_in_block<V: SimdBlock, M: Mode>(
    chunk: &[u8],
    block_start: usize,
    event_pos: usize,
    nl_bit: usize,
    combined: u64,
    state: &mut ScanState,
) -> u64 {
    // SAFETY: caller guarantees bounds and output capacity.
    unsafe {
        emit_comment_line::<M>(
            &mut state.consecutive_empty,
            chunk,
            state.copy_start,
            state.line_start,
            event_pos,
            &mut state.out_ptr,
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
/// `block_start + V::LANES <= chunk.len()` and `state.out_ptr` has sufficient reserved capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn handle_comment_free_block<V: SimdBlock, M: Mode>(
    v: V,
    chunk: &[u8],
    block_start: usize,
    nl_mask: u64,
    maybe_blank_nls: u64,
    end_is_blank: bool,
    state: &mut ScanState,
) {
    if maybe_blank_nls == 0 {
        if nl_mask != 0 {
            let last_nl = last_set_lane(nl_mask);
            state.line_start = block_start + last_nl + 1;
            if M::IS_SQUEEZE {
                state.consecutive_empty = false;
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
/// `block_start + V::LANES <= chunk.len()`, `pure_empty != 0`, and `state.out_ptr` has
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
    state: &mut ScanState,
) {
    let drop_mask = if M::IS_SQUEEZE {
        pure_empty & (((pure_empty << 1) & V::ALL_MASK) | u64::from(state.consecutive_empty))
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
            flush_range(chunk, state.copy_start, block_start, &mut state.out_ptr);
        }
        let complete_mask = if last_nl + 1 == V::LANES {
            V::ALL_MASK
        } else {
            (1u64 << (last_nl + 1)) - 1
        };
        let keep_mask = (!drop_mask) & complete_mask;
        // SAFETY: `state.out_ptr` has capacity for `V::LANES + 8` bytes.
        let written = unsafe { v.compact_store(keep_mask, state.out_ptr) };
        // SAFETY: `written <= last_nl + 1 <= V::LANES`.
        unsafe {
            state.out_ptr = state.out_ptr.add(written);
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
                flush_range(chunk, state.copy_start, drop_pos, &mut state.out_ptr);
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
        state.consecutive_empty = ((pure_empty >> last_nl) & 1) != 0;
    }
    state.line_non_ws = !end_is_blank;
}

/// Emits or drops a confirmed blank line ending at `event_pos` in `Remove` or `Squeeze` mode.
///
/// # Safety
/// `state.copy_start <= state.line_start <= event_pos < chunk.len()` and `state.out_ptr` has
/// sufficient reserved capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn emit_blank_line<M: Mode>(chunk: &[u8], event_pos: usize, state: &mut ScanState) {
    if M::IS_SQUEEZE && !state.consecutive_empty {
        state.consecutive_empty = true;
        if state.line_start != event_pos {
            // SAFETY: `state.copy_start <= state.line_start < chunk.len()`.
            unsafe {
                flush_range_with_nl(
                    chunk,
                    state.copy_start,
                    state.line_start,
                    &mut state.out_ptr,
                );
            }
            state.copy_start = event_pos + 1;
        }
    } else {
        // SAFETY: `state.copy_start <= state.line_start < chunk.len()`.
        unsafe {
            flush_range(
                chunk,
                state.copy_start,
                state.line_start,
                &mut state.out_ptr,
            );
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
/// `state.out_ptr` has sufficient reserved capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn skip_consecutive_newlines<V: SimdBlock>(
    chunk: &[u8],
    block_start: usize,
    bit: usize,
    nl_mask: u64,
    state: &mut ScanState,
) -> Option<usize> {
    let after_bit = bit + 1;
    if after_bit < V::LANES {
        let non_nl_shifted = (!nl_mask) >> after_bit;
        let skip = (non_nl_shifted.trailing_zeros() as usize).min(V::LANES - after_bit);
        if skip > 0 {
            // SAFETY: `state.copy_start <= state.line_start <= chunk.len()`.
            unsafe {
                flush_range(
                    chunk,
                    state.copy_start,
                    state.line_start,
                    &mut state.out_ptr,
                );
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
/// `block_start + V::LANES <= chunk.len()` and `state.out_ptr` has sufficient reserved capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn handle_mixed_blank_block<V: SimdBlock, M: Mode>(
    chunk: &[u8],
    block_start: usize,
    nl_mask: u64,
    mut maybe_blank_nls: u64,
    end_is_blank: bool,
    state: &mut ScanState,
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
                state.consecutive_empty = false;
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
                state.consecutive_empty = false;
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
                state.consecutive_empty = false;
            }
        }
    }
    state.line_non_ws = !end_is_blank;
}

/// Completes a non-blank (or `Keep`-mode) newline at `pos`, stripping a preceding `\r`
/// when `has_cr` is set and advancing `state.line_start`.
///
/// # Safety
/// `state.copy_start <= pos < chunk.len()`, `has_cr` implies `pos > state.line_start`,
/// and `state.out_ptr` has sufficient reserved capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn finish_non_blank_newline(chunk: &[u8], pos: usize, has_cr: bool, state: &mut ScanState) {
    if unlikely(has_cr) {
        // SAFETY: `has_cr` guarantees `pos > state.line_start >= state.copy_start`.
        unsafe {
            flush_range_with_nl(chunk, state.copy_start, pos - 1, &mut state.out_ptr);
        }
        state.copy_start = pos + 1;
    }
    state.line_start = pos + 1;
}

/// Handles a clean newline at `block_start + bit` in the general block loop,
/// returning the remaining `combined` event bitmask.
///
/// # Safety
/// `block_start + bit < chunk.len()` and `state.out_ptr` has sufficient reserved capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
pub unsafe fn handle_general_newline<V: SimdBlock, M: Mode>(
    chunk: &[u8],
    block_start: usize,
    bit: usize,
    nl_mask: u64,
    non_ws_mask: u64,
    combined: u64,
    state: &mut ScanState,
) -> u64 {
    let event_pos = block_start + bit;
    // SAFETY: `event_pos > state.line_start` ensures `event_pos - 1 < chunk.len()`.
    let has_cr =
        event_pos > state.line_start && unsafe { *chunk.get_unchecked(event_pos - 1) } == b'\r';

    if M::IS_KEEP {
        // SAFETY: caller guarantees bounds and output capacity.
        unsafe {
            finish_non_blank_newline(chunk, event_pos, has_cr, state);
        }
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
            state.consecutive_empty = false;
        }
        // SAFETY: caller guarantees bounds and output capacity.
        unsafe {
            finish_non_blank_newline(chunk, event_pos, has_cr, state);
        }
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
unsafe fn scan_comment_next_blocks<V: SimdBlock>(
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
pub unsafe fn finish_comment_in_tail<V: SimdBlock, M: Mode>(
    chunk: &[u8],
    search_from: usize,
    event_pos: usize,
    is_eof: bool,
    state: &mut ScanState,
) -> Option<usize> {
    // SAFETY: `search_from <= chunk.len()`.
    let rest = unsafe { chunk.get_unchecked(search_from..) };
    // SAFETY: caller guarantees `V`'s target features are active.
    if let Some(rel_nl) = unsafe { V::find_byte(b'\n', rest) } {
        // SAFETY: `state.copy_start <= state.line_start <= event_pos < chunk.len()`.
        unsafe {
            emit_comment_line::<M>(
                &mut state.consecutive_empty,
                chunk,
                state.copy_start,
                state.line_start,
                event_pos,
                &mut state.out_ptr,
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
                &mut state.consecutive_empty,
                chunk,
                state.copy_start,
                state.line_start,
                event_pos,
                &mut state.out_ptr,
            );
        }
    } else {
        // SAFETY: `state.copy_start <= state.line_start <= chunk.len()`.
        unsafe {
            flush_range(
                chunk,
                state.copy_start,
                state.line_start,
                &mut state.out_ptr,
            );
        }
    }
    None
}

/// Handles a clean newline at `pos` inside a tail loop.
///
/// # Safety
/// `state.copy_start <= state.line_start <= pos < chunk.len()` and `state.out_ptr` has capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
pub unsafe fn handle_tail_newline<M: Mode>(chunk: &[u8], pos: usize, state: &mut ScanState) {
    // SAFETY: `pos > state.line_start` implies `pos - 1 < chunk.len()`.
    let has_cr = pos > state.line_start && unsafe { *chunk.get_unchecked(pos - 1) } == b'\r';

    if M::IS_KEEP {
        // SAFETY: caller guarantees bounds and output capacity.
        unsafe {
            finish_non_blank_newline(chunk, pos, has_cr, state);
        }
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
                state.consecutive_empty = false;
            }
            // SAFETY: caller guarantees bounds and output capacity.
            unsafe {
                finish_non_blank_newline(chunk, pos, has_cr, state);
            }
        }
    }

    state.line_non_ws = false;
}

/// Emits or drops the final trailing line without `\n` at EOF.
///
/// # Safety
/// `state.copy_start <= state.line_start < chunk.len()` and `state.out_ptr` has capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
pub unsafe fn handle_tail_eof<M: Mode>(chunk: &[u8], state: &mut ScanState) {
    let len = chunk.len();
    // SAFETY: `state.line_start < len`.
    let has_cr = unsafe { *chunk.get_unchecked(len - 1) } == b'\r';
    let end = if has_cr { len - 1 } else { len };
    let blank = if M::IS_KEEP {
        false
    } else {
        // SAFETY: `state.line_start <= end <= len`.
        !state.line_non_ws && is_blank(unsafe { chunk.get_unchecked(state.line_start..end) })
    };
    // SAFETY: `state.copy_start <= state.line_start <= end <= len` and capacity guaranteed.
    unsafe {
        emit_line_by_mode::<M>(
            &mut state.consecutive_empty,
            chunk,
            (state.copy_start, state.line_start, end),
            blank,
            &mut state.out_ptr,
        );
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
pub unsafe fn flush_range(chunk: &[u8], start: usize, end: usize, out_ptr: &mut *mut u8) {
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
unsafe fn flush_range_with_nl(chunk: &[u8], start: usize, end: usize, out_ptr: &mut *mut u8) {
    // SAFETY: caller guarantees bounds and output capacity.
    unsafe {
        flush_range(chunk, start, end, out_ptr);
        **out_ptr = b'\n';
        *out_ptr = out_ptr.add(1);
    }
}

/// Emits `chunk[copy_start..content_end]` + `\n`, emits a single squeezed `\n`, or drops
/// the blank line depending on `M` and `blank`.
///
/// # Safety
/// `copy_start <= line_start <= content_end <= chunk.len()` and `*out_ptr` has capacity
/// for `(content_end - copy_start) + 33` bytes.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn emit_line_by_mode<M: Mode>(
    consecutive_empty: &mut bool,
    chunk: &[u8],
    (copy_start, line_start, content_end): (usize, usize, usize),
    blank: bool,
    out_ptr: &mut *mut u8,
) {
    if M::IS_KEEP {
        // SAFETY: `copy_start <= content_end <= chunk.len()`.
        unsafe {
            flush_range_with_nl(chunk, copy_start, content_end, out_ptr);
        }
    } else if !blank {
        if M::IS_SQUEEZE {
            *consecutive_empty = false;
        }
        // SAFETY: `copy_start <= content_end <= chunk.len()`.
        unsafe {
            flush_range_with_nl(chunk, copy_start, content_end, out_ptr);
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

/// Emits the code portion `chunk[line_start..delim_pos]` of a commented line,
/// coalescing with the pending clean run `chunk[copy_start..line_start]` whenever possible.
///
/// # Safety
/// `copy_start <= line_start <= delim_pos <= chunk.len()` and `*out_ptr` has sufficient capacity.
#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn emit_comment_line<M: Mode>(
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
    // After trimming trailing ASCII whitespace (`' '`, `'\t'`, `'\r'`, `0x0c`),
    // a non-empty slice (which contains no `'\n'`) is guaranteed non-blank.
    // SAFETY: `copy_start <= line_start <= trimmed_end <= chunk.len()`.
    unsafe {
        emit_line_by_mode::<M>(
            consecutive_empty,
            chunk,
            (copy_start, line_start, trimmed_end),
            trimmed.is_empty(),
            out_ptr,
        );
    }
}

/// Trims trailing ASCII whitespace from a slice.
#[inline(always)]
#[allow(clippy::inline_always)]
pub const fn trim_trailing_ascii_whitespace(mut slice: &[u8]) -> &[u8] {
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
pub fn run_chunked_chunks(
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

    #[test]
    fn test_contains_newline() {
        assert!(!contains_newline(b""));
        assert!(!contains_newline(b"//"));
        assert!(!contains_newline(b"<!--"));
        assert!(contains_newline(b"\n"));
        assert!(contains_newline(b"\r"));
        assert!(contains_newline(b"ab\ncd"));
        assert!(contains_newline(b"ab\rcd"));
    }

    fn run_clean_keep_both(
        filter: CleanKeepFilter<'_>,
        input: &[u8],
        is_eof: bool,
    ) -> (Option<usize>, Vec<u8>) {
        let mut out_rt = vec![0u8; input.len() + 64];
        let mut ptr_rt = out_rt.as_mut_ptr();
        let res_rt = unsafe { try_process_clean_keep_chunk(filter, input, is_eof, &mut ptr_rt) };
        let written_rt = unsafe { ptr_rt.offset_from_unsigned(out_rt.as_ptr()) };

        let mut out_16 = vec![0u8; input.len() + 64];
        let mut ptr_16 = out_16.as_mut_ptr();
        let res_16 =
            unsafe { try_process_clean_keep_simd::<u8x16>(filter, input, is_eof, &mut ptr_16) };
        let written_16 = unsafe { ptr_16.offset_from_unsigned(out_16.as_ptr()) };

        assert_eq!(res_rt, res_16);
        assert_eq!(written_rt, written_16);
        assert_eq!(&out_rt[..written_rt], &out_16[..written_16]);
        (res_rt, out_rt[..written_rt].to_vec())
    }

    #[test]
    fn test_clean_keep_filter_canonical_shapes_and_boundaries() {
        struct Case<'a> {
            name: &'a str,
            filter: CleanKeepFilter<'a>,
            triggers: &'a [&'a [u8]],
        }

        // Cover all 5 canonical shapes, including the swapped `(2, 1) -> (1, 2)` and
        // block-only single-byte `(0, 1) -> (1, 0)` cases.
        let filters = [
            Case {
                name: "block_single_only",
                filter: CleanKeepFilter::block(None, DelimiterSearcher::new(b"{")),
                triggers: &[b"{"],
            },
            Case {
                name: "two_plus_single_swapped",
                filter: CleanKeepFilter::block(
                    Some(DelimiterSearcher::new(b"//")),
                    DelimiterSearcher::new(b"{"),
                ),
                triggers: &[b"//", b"{"],
            },
            Case {
                name: "multi_plus_single_swapped",
                filter: CleanKeepFilter::block(
                    Some(DelimiterSearcher::new(b"<!--")),
                    DelimiterSearcher::new(b"{"),
                ),
                triggers: &[b"<!--", b"{"],
            },
            Case {
                name: "single_plus_single",
                filter: CleanKeepFilter::block(
                    Some(DelimiterSearcher::new(b"#")),
                    DelimiterSearcher::new(b"{"),
                ),
                triggers: &[b"#", b"{"],
            },
            Case {
                name: "single_plus_multi",
                filter: CleanKeepFilter::block(
                    Some(DelimiterSearcher::new(b"#")),
                    DelimiterSearcher::new(b"<!--"),
                ),
                triggers: &[b"#", b"<!--"],
            },
            Case {
                name: "multi_plus_multi",
                filter: CleanKeepFilter::block(
                    Some(DelimiterSearcher::new(b"<!--")),
                    DelimiterSearcher::new(b"\"\"\""),
                ),
                triggers: &[b"<!--", b"\"\"\""],
            },
        ];

        assert!(filters[0].filter.is_single_byte_only());
        for case in &filters[1..] {
            assert!(!case.filter.is_single_byte_only());
        }

        let mut clean = vec![b'a'; 63];
        clean.extend_from_slice(b"<!- / \"\" near-miss\n");
        clean.extend_from_slice(&[b'b'; 200]);
        clean.extend_from_slice(b"\ntail");
        let last_nl = clean.iter().rposition(|&b| b == b'\n').unwrap();

        for Case {
            name,
            filter,
            triggers,
        } in filters
        {
            let (consumed, out) = run_clean_keep_both(filter, &clean, true);
            assert_eq!(consumed, Some(clean.len()), "{name} clean eof");
            assert_eq!(&out[..clean.len()], clean.as_slice(), "{name} clean eof");
            assert_eq!(out.last(), Some(&b'\n'), "{name} eof trailing nl");

            let (consumed, out) = run_clean_keep_both(filter, &clean, false);
            assert_eq!(consumed, Some(last_nl + 1), "{name} clean non-eof");
            assert_eq!(out, &clean[..=last_nl], "{name} clean non-eof bytes");

            for &trigger in triggers {
                for offset in [0usize, 15, 63, 64, 255, 256, 270] {
                    let mut dirty = vec![b'x'; offset + 20];
                    dirty[offset..offset + trigger.len()].copy_from_slice(trigger);
                    let (consumed, out) = run_clean_keep_both(filter, &dirty, true);
                    assert_eq!(consumed, None, "{name} trigger={trigger:?} off={offset}");
                    assert!(out.is_empty(), "{name} wrote bytes on bailout");
                }
            }
        }
    }

    fn expected_shared_mask(chunk: &[u8], b0: u8, b1: Option<u8>) -> u64 {
        let mut mask = 0u64;
        for i in 0..16 {
            let ok = b1.map_or_else(
                || chunk[i] == b0,
                |sec| chunk[i] == b0 && i + 1 < chunk.len() && chunk[i + 1] == sec,
            );
            if ok {
                mask |= 1u64 << i;
            }
        }
        mask
    }

    #[test]
    fn test_match_shared_first_byte_pair_all_shapes_and_end_of_chunk() {
        struct PairCase<'a> {
            b0: u8,
            b1_a: Option<u8>,
            b1_b: Option<u8>,
            always_vec: bool,
            pattern: &'a [u8],
        }

        let cases = [
            PairCase {
                b0: b'/',
                b1_a: Some(b'/'),
                b1_b: Some(b'*'),
                always_vec: true,
                pattern: b"a//b/*c/d///////*/",
            },
            PairCase {
                b0: b'/',
                b1_a: Some(b'/'),
                b1_b: Some(b'*'),
                always_vec: false,
                pattern: b"a//b/*c/d///////*/",
            },
            PairCase {
                b0: b'-',
                b1_a: Some(b'-'),
                b1_b: Some(b'-'),
                always_vec: false,
                pattern: b"a--b-c---d------",
            },
            PairCase {
                b0: b'#',
                b1_a: None,
                b1_b: Some(b'#'),
                always_vec: false,
                pattern: b"a#b##c###d#e####",
            },
            PairCase {
                b0: b'#',
                b1_a: None,
                b1_b: Some(b'*'),
                always_vec: false,
                pattern: b"a#b#*c##*d#*#e#*",
            },
        ];

        for PairCase {
            b0,
            b1_a,
            b1_b,
            always_vec,
            pattern,
        } in cases
        {
            let v0 = u8x16::splat(b0);
            let v1_a = u8x16::splat(b1_a.unwrap_or(b0));
            let v1_b = u8x16::splat(b1_b.unwrap_or(b0));

            for chunk_len in [16usize, 17] {
                for start_shift in 0..pattern.len() {
                    let chunk: Vec<u8> = (0..chunk_len)
                        .map(|i| pattern[(start_shift + i) % pattern.len()])
                        .collect();
                    let v = unsafe { u8x16::load_unaligned(chunk.as_ptr()) };
                    let b0_mask = v.eq_mask_sparse(v0);
                    let (ma, mb) = if always_vec {
                        unsafe {
                            match_shared_first_byte_pair::<u8x16, true>(
                                b0,
                                (b1_a, b1_b),
                                (v1_a, v1_b),
                                b0_mask,
                                v,
                                &chunk,
                                0,
                            )
                        }
                    } else {
                        unsafe {
                            match_shared_first_byte_pair::<u8x16, false>(
                                b0,
                                (b1_a, b1_b),
                                (v1_a, v1_b),
                                b0_mask,
                                v,
                                &chunk,
                                0,
                            )
                        }
                    };

                    assert_eq!(ma, expected_shared_mask(&chunk, b0, b1_a));
                    assert_eq!(mb, expected_shared_mask(&chunk, b0, b1_b));
                }
            }
        }
    }

    #[test]
    fn test_verify_helpers_match_verify_searcher() {
        assert_eq!(
            verify_two_second_byte(b'/', b"//", 0, false),
            MatchStatus::Match
        );
        assert_eq!(
            verify_two_second_byte(b'/', b"/*", 0, false),
            MatchStatus::NoMatch
        );
        assert_eq!(
            verify_two_second_byte(b'/', b"/", 0, false),
            MatchStatus::Incomplete
        );
        assert_eq!(
            verify_two_second_byte(b'/', b"/", 0, true),
            MatchStatus::NoMatch
        );

        assert_eq!(
            verify_searcher(DelimiterSearcher::Two(b'/', b'/'), b"x/", 0, false),
            MatchStatus::NoMatch
        );
        assert_eq!(
            verify_searcher(DelimiterSearcher::Two(b'/', b'/'), b"/", 0, false),
            MatchStatus::Incomplete
        );
        assert_eq!(
            verify_searcher(DelimiterSearcher::Two(b'/', b'/'), b"/", 0, true),
            MatchStatus::NoMatch
        );

        let needle = b"<!--";
        assert_eq!(verify_multi(needle, b"<!--x", 0, false), MatchStatus::Match);
        assert_eq!(
            verify_multi(needle, b"<!-x", 0, false),
            MatchStatus::NoMatch
        );
        assert_eq!(
            verify_multi(needle, b"<!-", 0, false),
            MatchStatus::Incomplete
        );
        assert_eq!(verify_multi(needle, b"<!-", 0, true), MatchStatus::NoMatch);
        assert_eq!(verify_multi(needle, b"<!x", 0, false), MatchStatus::NoMatch);
        assert_eq!(
            verify_searcher(DelimiterSearcher::Multi(needle), b"<!-", 0, false),
            MatchStatus::Incomplete
        );
    }

    #[test]
    fn test_advance_line_comment_in_block_and_state_write_back() {
        // Long comment spanning 3 full 16-byte blocks, ending at lane 15 of block 2
        // (rematch_events should NOT run when nl_bit + 1 == V::LANES) and another ending
        // at lane 3 of block 2 (rematch_events MUST run).
        let v_nl = u8x16::splat(b'\n');
        let v_space = u8x16::splat(b' ');

        for (nl_lane, expect_rematch) in [(3usize, true), (15usize, false)] {
            let mut chunk = vec![b'c'; 48];
            chunk[0..4].copy_from_slice(b"x //");
            chunk[32 + nl_lane] = b'\n';
            if nl_lane + 1 < 16 {
                chunk[32 + nl_lane + 1] = b'z';
            }

            let mut out_buf = vec![0u8; chunk.len() + 64];
            let mut out_ptr = out_buf.as_mut_ptr();
            let mut ce = true;
            let mut state = ScanState::new(0, ce, out_ptr);
            let mut block_start = 0usize;
            let mut v = unsafe { u8x16::load_unaligned(chunk.as_ptr()) };
            let mut nl_mask = v.eq_mask(v_nl);
            let mut non_ws_mask = v.gt_mask(v_space);
            let mut rematched = false;

            let step = unsafe {
                advance_line_comment_in_block::<u8x16, Squeeze>(
                    (v_nl, v_space),
                    (&chunk, true, 2, 2),
                    (&mut block_start, &mut v, &mut nl_mask, &mut non_ws_mask),
                    1u64 << 2,
                    &mut state,
                    |_new_v, new_bs| {
                        rematched = true;
                        assert_eq!(new_bs, 32);
                        0
                    },
                )
            };
            state.write_back(&mut ce, &mut out_ptr);

            assert_eq!(rematched, expect_rematch);
            assert_eq!(block_start, 32);
            assert!(!ce, "non-blank code 'x' should clear consecutive_empty");
            assert!(matches!(step, LineCommentStep::InBlock(0)));
            let written = unsafe { out_ptr.offset_from_unsigned(out_buf.as_ptr()) };
            assert_eq!(&out_buf[..written], b"x\n");
        }
    }
}
