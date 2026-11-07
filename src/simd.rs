// SPDX-License-Identifier: MIT

//! SIMD search primitives using nightly `portable_simd` and target-specific dispatch.
//!
//! Provides vector-accelerated single-byte, reverse single-byte, two-byte, and multi-byte search
//! routines with dispatch to AVX2 (`u8x32`) on `x86`/`x86_64`, NEON (`u8x16` + `vshrn_n_u16`
//! lane extraction) on `aarch64`, and portable SIMD (`u8x16`) elsewhere.

use std::ops::{BitAnd, BitOr};
use std::simd::cmp::SimdPartialEq;
use std::simd::prelude::*;

pub(crate) trait SimdChunk: Copy {
    const LANES: usize;
    type Mask: Copy + BitOr<Output = Self::Mask> + BitAnd<Output = Self::Mask>;

    fn splat(byte: u8) -> Self;

    /// # Safety
    /// `ptr` must be valid for reads of `Self::LANES` bytes.
    unsafe fn load_unaligned(ptr: *const u8) -> Self;

    fn eq(self, other: Self) -> Self::Mask;
    fn mask_any(mask: Self::Mask) -> bool;
    fn first_set_lane(mask: Self::Mask) -> usize;
    fn last_set_lane(mask: Self::Mask) -> usize;
    fn find_matching_lane(mask: Self::Mask, f: impl FnMut(usize) -> bool) -> Option<usize>;
}

macro_rules! impl_simd_chunk {
    ($vec:ty, $mask:ty, $lanes:expr) => {
        impl SimdChunk for $vec {
            const LANES: usize = $lanes;
            type Mask = $mask;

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
            fn eq(self, other: Self) -> Self::Mask {
                self.simd_eq(other)
            }

            #[inline(always)]
            #[allow(clippy::inline_always)]
            fn mask_any(mask: Self::Mask) -> bool {
                mask.any()
            }

            #[inline(always)]
            #[allow(clippy::inline_always)]
            fn first_set_lane(mask: Self::Mask) -> usize {
                mask.to_bitmask().trailing_zeros() as usize
            }

            #[inline(always)]
            #[allow(clippy::inline_always)]
            fn last_set_lane(mask: Self::Mask) -> usize {
                63 - mask.to_bitmask().leading_zeros() as usize
            }

            #[inline(always)]
            #[allow(clippy::inline_always)]
            fn find_matching_lane(
                mask: Self::Mask,
                mut f: impl FnMut(usize) -> bool,
            ) -> Option<usize> {
                let mut bits = mask.to_bitmask();
                while bits != 0 {
                    let lane = bits.trailing_zeros() as usize;
                    if f(lane) {
                        return Some(lane);
                    }
                    bits &= bits - 1;
                }
                None
            }
        }
    };
}

impl_simd_chunk!(u8x16, mask8x16, 16);
impl_simd_chunk!(u8x32, mask8x32, 32);

/// Dedicated 128-bit NEON chunk for `aarch64` (little-endian).
///
/// Uses `vmaxvq_u32` for 1-instruction non-zero checks in the 4x-unrolled hot loop
/// and `vshrn_n_u16::<4>` (4-bit-per-lane nibble mask) to locate matches without the
/// multi-instruction `addp` bitmask extraction.
#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
#[derive(Clone, Copy)]
pub(crate) struct Neon16(std::arch::aarch64::uint8x16_t);

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
#[derive(Clone, Copy)]
pub(crate) struct NeonMask(std::arch::aarch64::uint8x16_t);

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
impl BitOr for NeonMask {
    type Output = Self;

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn bitor(self, rhs: Self) -> Self {
        // SAFETY: `target_feature = "neon"` is enabled on this target.
        Self(unsafe { std::arch::aarch64::vorrq_u8(self.0, rhs.0) })
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
impl BitAnd for NeonMask {
    type Output = Self;

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn bitand(self, rhs: Self) -> Self {
        // SAFETY: `target_feature = "neon"` is enabled on this target.
        Self(unsafe { std::arch::aarch64::vandq_u8(self.0, rhs.0) })
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
impl Neon16 {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn nibble_mask(mask: NeonMask) -> u64 {
        use std::arch::aarch64::{
            vget_lane_u64, vreinterpret_u64_u8, vreinterpretq_u16_u8, vshrn_n_u16,
        };
        // SAFETY: `target_feature = "neon"` is enabled on this target.
        unsafe {
            let nibbles = vshrn_n_u16::<4>(vreinterpretq_u16_u8(mask.0));
            vget_lane_u64::<0>(vreinterpret_u64_u8(nibbles))
        }
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
impl SimdChunk for Neon16 {
    const LANES: usize = 16;
    type Mask = NeonMask;

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn splat(byte: u8) -> Self {
        // SAFETY: `target_feature = "neon"` is enabled on this target.
        Self(unsafe { std::arch::aarch64::vdupq_n_u8(byte) })
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn load_unaligned(ptr: *const u8) -> Self {
        // SAFETY: `target_feature = "neon"` is enabled and caller guarantees `ptr` is valid for 16 bytes.
        Self(unsafe { std::arch::aarch64::vld1q_u8(ptr) })
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn eq(self, other: Self) -> Self::Mask {
        // SAFETY: `target_feature = "neon"` is enabled on this target.
        NeonMask(unsafe { std::arch::aarch64::vceqq_u8(self.0, other.0) })
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn mask_any(mask: Self::Mask) -> bool {
        use std::arch::aarch64::{vmaxvq_u32, vreinterpretq_u32_u8};
        // SAFETY: `target_feature = "neon"` is enabled on this target.
        unsafe { vmaxvq_u32(vreinterpretq_u32_u8(mask.0)) != 0 }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn first_set_lane(mask: Self::Mask) -> usize {
        (Self::nibble_mask(mask).trailing_zeros() >> 2) as usize
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn last_set_lane(mask: Self::Mask) -> usize {
        15 - (Self::nibble_mask(mask).leading_zeros() >> 2) as usize
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn find_matching_lane(mask: Self::Mask, mut f: impl FnMut(usize) -> bool) -> Option<usize> {
        let mut bits = Self::nibble_mask(mask);
        while bits != 0 {
            let lane = (bits.trailing_zeros() >> 2) as usize;
            if f(lane) {
                return Some(lane);
            }
            bits &= !(0xFu64 << (lane << 2));
        }
        None
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
pub(crate) type BaselineChunk = Neon16;

#[cfg(not(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
)))]
pub(crate) type BaselineChunk = u8x16;

#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn memchr_impl<V: SimdChunk>(needle: u8, haystack: &[u8]) -> Option<usize> {
    let len = haystack.len();
    let lanes = V::LANES;

    if len < lanes {
        if const { V::LANES > 16 } && len >= 16 {
            return memchr_impl::<u8x16>(needle, haystack);
        }
        return haystack.iter().position(|&b| b == needle);
    }

    let ptr = haystack.as_ptr();
    let v_needle = V::splat(needle);
    let mut offset = 0;

    // 4x unrolled loop: 1 branch per 4 * LANES bytes (128 B on AVX2, 64 B on NEON).
    let step = lanes * 4;
    while offset + step <= len {
        // SAFETY: `offset + 4 * lanes <= len`.
        let (m0, m1, m2, m3) = unsafe {
            let p = ptr.add(offset);
            (
                V::load_unaligned(p).eq(v_needle),
                V::load_unaligned(p.add(lanes)).eq(v_needle),
                V::load_unaligned(p.add(lanes * 2)).eq(v_needle),
                V::load_unaligned(p.add(lanes * 3)).eq(v_needle),
            )
        };
        if V::mask_any(m0 | m1 | m2 | m3) {
            if V::mask_any(m0) {
                return Some(offset + V::first_set_lane(m0));
            }
            if V::mask_any(m1) {
                return Some(offset + lanes + V::first_set_lane(m1));
            }
            if V::mask_any(m2) {
                return Some(offset + lanes * 2 + V::first_set_lane(m2));
            }
            return Some(offset + lanes * 3 + V::first_set_lane(m3));
        }
        offset += step;
    }

    while offset + lanes <= len {
        // SAFETY: `offset + lanes <= len`.
        let m = unsafe { V::load_unaligned(ptr.add(offset)) }.eq(v_needle);
        if V::mask_any(m) {
            return Some(offset + V::first_set_lane(m));
        }
        offset += lanes;
    }

    // Final overlapping vector load covering the tail.
    if offset < len {
        let tail = len - lanes;
        // SAFETY: `len >= lanes`, so `tail + lanes == len`.
        let m = unsafe { V::load_unaligned(ptr.add(tail)) }.eq(v_needle);
        if V::mask_any(m) {
            return Some(tail + V::first_set_lane(m));
        }
    }

    None
}

#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn memrchr_impl<V: SimdChunk>(needle: u8, haystack: &[u8]) -> Option<usize> {
    let len = haystack.len();
    let lanes = V::LANES;

    if len < lanes {
        if const { V::LANES > 16 } && len >= 16 {
            return memrchr_impl::<u8x16>(needle, haystack);
        }
        return haystack.iter().rposition(|&b| b == needle);
    }

    let ptr = haystack.as_ptr();
    let v_needle = V::splat(needle);
    let mut end = len;

    // Check the last vector first: for line-oriented text, `\n` is usually within the last ~80 bytes.
    let tail = end - lanes;
    // SAFETY: `tail + lanes == len`.
    let m = unsafe { V::load_unaligned(ptr.add(tail)) }.eq(v_needle);
    if V::mask_any(m) {
        return Some(tail + V::last_set_lane(m));
    }
    end = tail;

    let step = lanes * 4;
    while end >= step {
        let base = end - step;
        // SAFETY: `base + 4 * lanes == end <= len`.
        let (m0, m1, m2, m3) = unsafe {
            let p = ptr.add(base);
            (
                V::load_unaligned(p).eq(v_needle),
                V::load_unaligned(p.add(lanes)).eq(v_needle),
                V::load_unaligned(p.add(lanes * 2)).eq(v_needle),
                V::load_unaligned(p.add(lanes * 3)).eq(v_needle),
            )
        };
        if V::mask_any(m0 | m1 | m2 | m3) {
            if V::mask_any(m3) {
                return Some(base + lanes * 3 + V::last_set_lane(m3));
            }
            if V::mask_any(m2) {
                return Some(base + lanes * 2 + V::last_set_lane(m2));
            }
            if V::mask_any(m1) {
                return Some(base + lanes + V::last_set_lane(m1));
            }
            return Some(base + V::last_set_lane(m0));
        }
        end = base;
    }

    while end >= lanes {
        end -= lanes;
        // SAFETY: `end + lanes <= len`.
        let m = unsafe { V::load_unaligned(ptr.add(end)) }.eq(v_needle);
        if V::mask_any(m) {
            return Some(end + V::last_set_lane(m));
        }
    }

    if end > 0 {
        // SAFETY: `len >= lanes`, so overlapping load at 0 is in bounds.
        // By loop invariant, `haystack[end..len]` has no matches, so any set lane is `< end`.
        let m = unsafe { V::load_unaligned(ptr) }.eq(v_needle);
        if V::mask_any(m) {
            return Some(V::last_set_lane(m));
        }
    }

    None
}

#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn memchr2_impl<V: SimdChunk>(
    needle1: u8,
    needle2: u8,
    haystack: &[u8],
) -> Option<(usize, u8)> {
    let len = haystack.len();
    let lanes = V::LANES;

    if len < lanes {
        if const { V::LANES > 16 } && len >= 16 {
            return memchr2_impl::<u8x16>(needle1, needle2, haystack);
        }
        return haystack
            .iter()
            .enumerate()
            .find_map(|(i, &b)| (b == needle1 || b == needle2).then_some((i, b)));
    }

    let ptr = haystack.as_ptr();
    let v1 = V::splat(needle1);
    let v2 = V::splat(needle2);
    let mut offset = 0;

    let step = lanes * 4;
    while offset + step <= len {
        // SAFETY: `offset + 4 * lanes <= len`.
        let (m0, m1, m2, m3) = unsafe {
            let p = ptr.add(offset);
            let c0 = V::load_unaligned(p);
            let c1 = V::load_unaligned(p.add(lanes));
            let c2 = V::load_unaligned(p.add(lanes * 2));
            let c3 = V::load_unaligned(p.add(lanes * 3));
            (
                c0.eq(v1) | c0.eq(v2),
                c1.eq(v1) | c1.eq(v2),
                c2.eq(v1) | c2.eq(v2),
                c3.eq(v1) | c3.eq(v2),
            )
        };
        if V::mask_any(m0 | m1 | m2 | m3) {
            let pos = if V::mask_any(m0) {
                offset + V::first_set_lane(m0)
            } else if V::mask_any(m1) {
                offset + lanes + V::first_set_lane(m1)
            } else if V::mask_any(m2) {
                offset + lanes * 2 + V::first_set_lane(m2)
            } else {
                offset + lanes * 3 + V::first_set_lane(m3)
            };
            // SAFETY: `pos < len`.
            return Some((pos, unsafe { *ptr.add(pos) }));
        }
        offset += step;
    }

    while offset + lanes <= len {
        // SAFETY: `offset + lanes <= len`.
        let c = unsafe { V::load_unaligned(ptr.add(offset)) };
        let m = c.eq(v1) | c.eq(v2);
        if V::mask_any(m) {
            let pos = offset + V::first_set_lane(m);
            // SAFETY: `pos < len`.
            return Some((pos, unsafe { *ptr.add(pos) }));
        }
        offset += lanes;
    }

    if offset < len {
        let tail = len - lanes;
        // SAFETY: `len >= lanes`, so `tail + lanes == len`.
        let c = unsafe { V::load_unaligned(ptr.add(tail)) };
        let m = c.eq(v1) | c.eq(v2);
        if V::mask_any(m) {
            let pos = tail + V::first_set_lane(m);
            // SAFETY: `pos < len`.
            return Some((pos, unsafe { *ptr.add(pos) }));
        }
    }

    None
}

#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn memmem_2byte_impl<V: SimdChunk>(c0: u8, c1: u8, haystack: &[u8]) -> Option<usize> {
    let len = haystack.len();
    if len < 2 {
        return None;
    }

    let lanes = V::LANES;
    if len <= lanes {
        if const { V::LANES > 16 } && len > 16 {
            return memmem_2byte_impl::<u8x16>(c0, c1, haystack);
        }
        return haystack.windows(2).position(|w| w[0] == c0 && w[1] == c1);
    }

    let ptr = haystack.as_ptr();
    let vc0 = V::splat(c0);
    let vc1 = V::splat(c1);
    let mut offset = 0;

    let step = lanes * 4;
    while offset + step < len {
        // SAFETY: `offset + 4 * lanes + 1 <= len`, so shifted loads at `+1` are in bounds.
        let (m0, m1, m2, m3) = unsafe {
            let p = ptr.add(offset);
            (
                V::load_unaligned(p).eq(vc0) & V::load_unaligned(p.add(1)).eq(vc1),
                V::load_unaligned(p.add(lanes)).eq(vc0)
                    & V::load_unaligned(p.add(lanes + 1)).eq(vc1),
                V::load_unaligned(p.add(lanes * 2)).eq(vc0)
                    & V::load_unaligned(p.add(lanes * 2 + 1)).eq(vc1),
                V::load_unaligned(p.add(lanes * 3)).eq(vc0)
                    & V::load_unaligned(p.add(lanes * 3 + 1)).eq(vc1),
            )
        };
        if V::mask_any(m0 | m1 | m2 | m3) {
            if V::mask_any(m0) {
                return Some(offset + V::first_set_lane(m0));
            }
            if V::mask_any(m1) {
                return Some(offset + lanes + V::first_set_lane(m1));
            }
            if V::mask_any(m2) {
                return Some(offset + lanes * 2 + V::first_set_lane(m2));
            }
            return Some(offset + lanes * 3 + V::first_set_lane(m3));
        }
        offset += step;
    }

    while offset + lanes < len {
        // SAFETY: `offset + lanes + 1 <= len`.
        let m = unsafe {
            let p = ptr.add(offset);
            V::load_unaligned(p).eq(vc0) & V::load_unaligned(p.add(1)).eq(vc1)
        };
        if V::mask_any(m) {
            return Some(offset + V::first_set_lane(m));
        }
        offset += lanes;
    }

    // Final overlapping vector load covering indices `(len - 1 - lanes)..(len - 1)`.
    if offset < len - 1 {
        let tail = len - 1 - lanes;
        // SAFETY: `len > lanes`, so `tail + lanes + 1 == len`.
        let m = unsafe {
            let p = ptr.add(tail);
            V::load_unaligned(p).eq(vc0) & V::load_unaligned(p.add(1)).eq(vc1)
        };
        if V::mask_any(m) {
            return Some(tail + V::first_set_lane(m));
        }
    }

    None
}

#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn memmem_impl<V: SimdChunk>(needle: &[u8], haystack: &[u8]) -> Option<usize> {
    let nlen = needle.len();
    let hlen = haystack.len();
    if nlen == 0 {
        return Some(0);
    }
    if hlen < nlen {
        return None;
    }

    let lanes = V::LANES;
    let last = nlen - 1;
    let max_start = hlen - nlen;

    if max_start + 1 < lanes {
        if const { V::LANES > 16 } && max_start + 1 >= 16 {
            return memmem_impl::<u8x16>(needle, haystack);
        }
        return haystack.windows(nlen).position(|w| w == needle);
    }

    let ptr = haystack.as_ptr();
    let v_first = V::splat(needle[0]);
    let v_last = V::splat(needle[last]);
    let mut offset = 0;

    let check_candidates = |base: usize, m: V::Mask| -> Option<usize> {
        V::find_matching_lane(m, |lane| {
            let idx = base + lane;
            debug_assert!(idx + nlen <= hlen);
            // SAFETY: every caller ensures `base + lanes <= max_start + 1`, so `idx + nlen <= hlen`.
            unsafe { haystack.get_unchecked(idx..idx + nlen) == needle }
        })
        .map(|lane| base + lane)
    };

    let step = lanes * 4;
    while offset + step <= max_start + 1 {
        // SAFETY: `offset + 4 * lanes + last <= hlen`.
        let (m0, m1, m2, m3) = unsafe {
            let p = ptr.add(offset);
            (
                V::load_unaligned(p).eq(v_first) & V::load_unaligned(p.add(last)).eq(v_last),
                V::load_unaligned(p.add(lanes)).eq(v_first)
                    & V::load_unaligned(p.add(lanes + last)).eq(v_last),
                V::load_unaligned(p.add(lanes * 2)).eq(v_first)
                    & V::load_unaligned(p.add(lanes * 2 + last)).eq(v_last),
                V::load_unaligned(p.add(lanes * 3)).eq(v_first)
                    & V::load_unaligned(p.add(lanes * 3 + last)).eq(v_last),
            )
        };
        if V::mask_any(m0 | m1 | m2 | m3) {
            if V::mask_any(m0)
                && let Some(pos) = check_candidates(offset, m0)
            {
                return Some(pos);
            }
            if V::mask_any(m1)
                && let Some(pos) = check_candidates(offset + lanes, m1)
            {
                return Some(pos);
            }
            if V::mask_any(m2)
                && let Some(pos) = check_candidates(offset + lanes * 2, m2)
            {
                return Some(pos);
            }
            if V::mask_any(m3)
                && let Some(pos) = check_candidates(offset + lanes * 3, m3)
            {
                return Some(pos);
            }
        }
        offset += step;
    }

    while offset + lanes <= max_start + 1 {
        // SAFETY: `offset + lanes + last <= hlen`.
        let m = unsafe {
            let p = ptr.add(offset);
            V::load_unaligned(p).eq(v_first) & V::load_unaligned(p.add(last)).eq(v_last)
        };
        if V::mask_any(m)
            && let Some(pos) = check_candidates(offset, m)
        {
            return Some(pos);
        }
        offset += lanes;
    }

    if offset <= max_start {
        let tail = max_start + 1 - lanes;
        // SAFETY: `tail + lanes + last == hlen`.
        let m = unsafe {
            let p = ptr.add(tail);
            V::load_unaligned(p).eq(v_first) & V::load_unaligned(p.add(last)).eq(v_last)
        };
        if V::mask_any(m)
            && let Some(pos) = check_candidates(tail, m)
        {
            return Some(pos);
        }
    }

    None
}

// AVX2 (`u8x32`) avoids `k`-mask ALU port contention on Zen 4 for 4x-unrolled OR-combined scans
// and hits full L1 bandwidth (~170+ GB/s) on both Intel and AMD x86_64 CPUs.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline(never)]
pub(crate) unsafe fn memchr_avx2(needle: u8, haystack: &[u8]) -> Option<usize> {
    memchr_impl::<u8x32>(needle, haystack)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn memrchr_avx2(needle: u8, haystack: &[u8]) -> Option<usize> {
    memrchr_impl::<u8x32>(needle, haystack)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline(never)]
pub(crate) unsafe fn memchr2_avx2(
    needle1: u8,
    needle2: u8,
    haystack: &[u8],
) -> Option<(usize, u8)> {
    memchr2_impl::<u8x32>(needle1, needle2, haystack)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline(never)]
pub(crate) unsafe fn memmem_2byte_avx2(c0: u8, c1: u8, haystack: &[u8]) -> Option<usize> {
    memmem_2byte_impl::<u8x32>(c0, c1, haystack)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline(never)]
pub(crate) unsafe fn memmem_avx2(needle: &[u8], haystack: &[u8]) -> Option<usize> {
    memmem_impl::<u8x32>(needle, haystack)
}

/// Find the first occurrence of `needle` in `haystack` using SIMD vectors.
#[inline]
#[must_use]
pub fn memchr_simd(needle: u8, haystack: &[u8]) -> Option<usize> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support verified above.
        return unsafe { memchr_avx2(needle, haystack) };
    }
    memchr_impl::<BaselineChunk>(needle, haystack)
}

/// Find the last occurrence of `needle` in `haystack` using SIMD vectors.
#[inline]
#[must_use]
pub fn memrchr_simd(needle: u8, haystack: &[u8]) -> Option<usize> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support verified above.
        return unsafe { memrchr_avx2(needle, haystack) };
    }
    memrchr_impl::<BaselineChunk>(needle, haystack)
}

/// Find the first occurrence of either `needle1` or `needle2` in `haystack`.
/// Returns `Some((index, matched_byte))`.
#[inline]
#[must_use]
pub fn memchr2_simd(needle1: u8, needle2: u8, haystack: &[u8]) -> Option<(usize, u8)> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support verified above.
        return unsafe { memchr2_avx2(needle1, needle2, haystack) };
    }
    memchr2_impl::<BaselineChunk>(needle1, needle2, haystack)
}

/// Vectorized 2-byte sequence search (e.g. `//` or `--`).
/// Scans SIMD windows checking whether `haystack[i] == c0 && haystack[i+1] == c1`.
#[inline]
#[must_use]
pub fn memmem_2byte_simd(c0: u8, c1: u8, haystack: &[u8]) -> Option<usize> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support verified above.
        return unsafe { memmem_2byte_avx2(c0, c1, haystack) };
    }
    memmem_2byte_impl::<BaselineChunk>(c0, c1, haystack)
}

/// Vectorized general substring search using a first/last-byte SIMD prefilter.
#[inline]
#[must_use]
pub fn memmem_simd(needle: &[u8], haystack: &[u8]) -> Option<usize> {
    match needle {
        [] => Some(0),
        [b] => memchr_simd(*b, haystack),
        [b0, b1] => memmem_2byte_simd(*b0, *b1, haystack),
        _ => {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 support verified above.
                return unsafe { memmem_avx2(needle, haystack) };
            }
            memmem_impl::<BaselineChunk>(needle, haystack)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_memchr_simd() {
        let data = b"hello world this is a test string for memchr simd with length over 64 bytes to ensure vector matching works!";
        assert_eq!(memchr_simd(b'w', data), Some(6));
        assert_eq!(memchr_simd(b'!', data), Some(data.len() - 1));
        assert_eq!(memchr_simd(b'z', data), None);

        for len in [0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257, 300] {
            let mut buf = vec![b'a'; len];
            assert_eq!(memchr_simd(b'#', &buf), None);
            if len > 0 {
                buf[len - 1] = b'#';
                assert_eq!(memchr_simd(b'#', &buf), Some(len - 1));
                buf[0] = b'#';
                assert_eq!(memchr_simd(b'#', &buf), Some(0));
            }
        }
    }

    #[test]
    fn test_memrchr_simd() {
        for len in [0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 300] {
            let mut buf = vec![b'a'; len];
            assert_eq!(memrchr_simd(b'\n', &buf), None);
            if len > 0 {
                buf[0] = b'\n';
                assert_eq!(memrchr_simd(b'\n', &buf), Some(0));
                buf[len / 2] = b'\n';
                assert_eq!(memrchr_simd(b'\n', &buf), Some(len / 2));
                buf[len - 1] = b'\n';
                assert_eq!(memrchr_simd(b'\n', &buf), Some(len - 1));
            }
        }
    }

    #[test]
    fn test_memchr2_simd() {
        let data = b"hello world\nthis is a # comment test string over 64 bytes to exercise simd";
        assert_eq!(memchr2_simd(b'#', b'\n', data), Some((11, b'\n')));
        assert_eq!(memchr2_simd(b'#', b'z', data), Some((22, b'#')));
        assert_eq!(memchr2_simd(b'1', b'2', data), None);

        for len in [0, 1, 16, 32, 64, 256, 300] {
            let mut buf = vec![b'a'; len];
            assert_eq!(memchr2_simd(b'#', b'\n', &buf), None);
            if len > 0 {
                buf[len - 1] = b'\n';
                assert_eq!(memchr2_simd(b'#', b'\n', &buf), Some((len - 1, b'\n')));
            }
        }
    }

    #[test]
    fn test_memmem_2byte_simd() {
        let data = b"int x = 10; // inline comment in c++ style line longer than 64 bytes for vector matching!";
        assert_eq!(memmem_2byte_simd(b'/', b'/', data), Some(12));
        assert_eq!(memmem_2byte_simd(b'-', b'-', data), None);

        let near_end = b"0123456789012345678901234567890123456789012345678901234567890123456789//";
        assert_eq!(memmem_2byte_simd(b'/', b'/', near_end), Some(70));

        for len in [0, 1, 2, 16, 17, 32, 33, 64, 65, 256, 257, 300] {
            let mut buf = vec![b'a'; len];
            assert_eq!(memmem_2byte_simd(b'/', b'*', &buf), None);
            if len >= 2 {
                buf[len - 2] = b'/';
                buf[len - 1] = b'*';
                assert_eq!(memmem_2byte_simd(b'/', b'*', &buf), Some(len - 2));
                if len >= 3 {
                    buf[len - 3] = b'/';
                    assert_eq!(memmem_2byte_simd(b'/', b'*', &buf), Some(len - 2));
                }
            }
        }
    }

    #[test]
    fn test_memmem_simd() {
        let needle = b"<!--";
        for len in [0, 1, 3, 4, 15, 16, 17, 32, 64, 65, 256, 257, 300] {
            let mut buf = vec![b'a'; len];
            assert_eq!(memmem_simd(needle, &buf), None);
            if len >= needle.len() {
                let pos = len - needle.len();
                buf[pos..].copy_from_slice(needle);
                assert_eq!(memmem_simd(needle, &buf), Some(pos));
                if pos >= 3 {
                    // False positive on first/last byte before the real match
                    buf[0] = b'<';
                    buf[3] = b'-';
                    assert_eq!(memmem_simd(needle, &buf), Some(pos));
                }
            }
        }
    }

    #[test]
    fn test_memmem_simd_dense_false_positives() {
        let needle = b"<!--";
        // Every 4-byte window matches needle[0] ('<') and needle[3] ('-') without matching needle.
        let base: Vec<u8> = b"<xx-".iter().copied().cycle().take(320).collect();
        assert_eq!(memmem_simd(needle, &base), None);

        for pos in [0, 1, 15, 16, 31, 32, 63, 64, 65, 127, 128, 255, 316] {
            let mut buf = base.clone();
            buf[pos..pos + needle.len()].copy_from_slice(needle);
            assert_eq!(memmem_simd(needle, &buf), Some(pos), "pos={pos}");
        }
    }

    #[test]
    fn test_memrchr_simd_prefix_overlap() {
        for len in [17, 19, 31, 33, 47, 63, 65, 95, 129, 143] {
            for pos in [0, 1, 7, 15].into_iter().filter(|&p| p < len) {
                let mut buf = vec![b'a'; len];
                buf[pos] = b'\n';
                assert_eq!(memrchr_simd(b'\n', &buf), Some(pos), "len={len} pos={pos}");
            }
        }
    }

    #[test]
    fn test_short_16_to_31_byte_simd_fallback() {
        for len in [16, 17, 23, 30, 31] {
            let mut buf = vec![b'a'; len];
            assert_eq!(memchr_simd(b'#', &buf), None);
            assert_eq!(memrchr_simd(b'#', &buf), None);
            assert_eq!(memchr2_simd(b'#', b'\n', &buf), None);
            assert_eq!(memmem_2byte_simd(b'*', b'/', &buf), None);
            assert_eq!(memmem_simd(b"<!--", &buf), None);

            buf[len - 1] = b'#';
            assert_eq!(memchr_simd(b'#', &buf), Some(len - 1));
            assert_eq!(memrchr_simd(b'#', &buf), Some(len - 1));
            assert_eq!(memchr2_simd(b'#', b'\n', &buf), Some((len - 1, b'#')));

            buf[len - 2] = b'*';
            buf[len - 1] = b'/';
            assert_eq!(memmem_2byte_simd(b'*', b'/', &buf), Some(len - 2));

            buf[len - 4..].copy_from_slice(b"<!--");
            assert_eq!(memmem_simd(b"<!--", &buf), Some(len - 4));
        }
    }
}
