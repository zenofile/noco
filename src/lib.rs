// SPDX-License-Identifier: MIT

//! noco - Ultra-high-performance streaming comment stripper.

#![feature(portable_simd, likely_unlikely)]

pub mod args;
pub mod block;
pub mod engine;
pub(crate) mod scan;
pub mod simd;
