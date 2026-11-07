// SPDX-License-Identifier: MIT

#![feature(test)]
#![allow(clippy::pedantic, clippy::nursery, clippy::cargo)]

extern crate test;

use noco::args::EmptyLineMode;
use noco::engine::{BlockDelimiter, CommentStripper};
use noco::simd::{memchr_simd, memchr2_simd, memmem_2byte_simd, memmem_simd, memrchr_simd};
use test::{Bencher, black_box};

fn generate_haystack(len: usize, needle: u8) -> Vec<u8> {
    let mut data = vec![b'a'; len];
    if len > 0 {
        // Place needle near the end to stress scan throughput
        data[len - 1] = needle;
    }
    data
}

fn generate_typical_code(target_bytes: usize) -> Vec<u8> {
    let lines = [
        "use std::collections::HashMap;\n",
        "pub struct Cache<K, V> {\n",
        "    // internal map storage\n",
        "    map: HashMap<K, V>,\n",
        "    capacity: usize,\n",
        "}\n",
        "\n",
        "impl<K, V> Cache<K, V> {\n",
        "    pub fn new(capacity: usize) -> Self {\n",
        "        Self { map: HashMap::new(), capacity } // inline construct\n",
        "    }\n",
        "}\n",
    ];

    let mut buf = Vec::with_capacity(target_bytes);
    while buf.len() < target_bytes {
        for line in &lines {
            buf.extend_from_slice(line.as_bytes());
        }
    }
    buf
}

fn generate_dense_comment_code(target_bytes: usize) -> Vec<u8> {
    let lines = [
        "// Copyright (c) 2026 noco contributors\n",
        "// All rights reserved.\n",
        "// Licensed under MIT or Apache 2.0.\n",
        "// See LICENSE for details.\n",
        "// Additional documentation line 1\n",
        "// Additional documentation line 2\n",
        "// Additional documentation line 3\n",
        "let active = true;\n",
    ];

    let mut buf = Vec::with_capacity(target_bytes);
    while buf.len() < target_bytes {
        for line in &lines {
            buf.extend_from_slice(line.as_bytes());
        }
    }
    buf
}

// ---------------------------------------------------------------------------
// Micro-benchmarks: 1-byte search
// ---------------------------------------------------------------------------

#[bench]
fn bench_memchr_simd_1byte(b: &mut Bencher) {
    let data = generate_haystack(64 * 1024, b'#');
    b.bytes = data.len() as u64;
    b.iter(|| black_box(memchr_simd(b'#', black_box(&data))));
}

#[bench]
fn bench_memrchr_simd_1byte(b: &mut Bencher) {
    let mut data = vec![b'a'; 64 * 1024];
    data[0] = b'#';
    b.bytes = data.len() as u64;
    b.iter(|| black_box(memrchr_simd(b'#', black_box(&data))));
}

#[bench]
fn bench_memchr_scalar_1byte(b: &mut Bencher) {
    let data = generate_haystack(64 * 1024, b'#');
    b.bytes = data.len() as u64;
    b.iter(|| black_box(data.iter().position(|&byte| byte == b'#').map(black_box)));
}

// ---------------------------------------------------------------------------
// Micro-benchmarks: 2-byte & multi-byte search
// ---------------------------------------------------------------------------

#[bench]
fn bench_memchr2_simd_search(b: &mut Bencher) {
    let data = generate_haystack(64 * 1024, b'#');
    b.bytes = data.len() as u64;
    b.iter(|| black_box(memchr2_simd(b'#', b'\n', black_box(&data))));
}

#[bench]
fn bench_memmem_simd_2byte(b: &mut Bencher) {
    let mut data = vec![b'a'; 64 * 1024];
    data[64 * 1024 - 2] = b'/';
    data[64 * 1024 - 1] = b'/';
    b.bytes = data.len() as u64;
    b.iter(|| black_box(memmem_2byte_simd(b'/', b'/', black_box(&data))));
}

#[bench]
fn bench_memmem_simd_multi(b: &mut Bencher) {
    let mut data = vec![b'a'; 64 * 1024];
    data[64 * 1024 - 4..].copy_from_slice(b"<!--");
    b.bytes = data.len() as u64;
    b.iter(|| black_box(memmem_simd(b"<!--", black_box(&data))));
}

// ---------------------------------------------------------------------------
// End-to-End Stripper Throughput Benchmarks (~1 MB datasets)
// ---------------------------------------------------------------------------

#[bench]
fn bench_stripper_no_comments_keep(b: &mut Bencher) {
    // Pure code, no comments, Keep mode -> fast path memcpy test
    let data = vec![b'x'; 1024 * 1024];
    // Add newlines every 80 chars
    let mut chunk = Vec::with_capacity(data.len() + data.len() / 80);
    for window in data.chunks(80) {
        chunk.extend_from_slice(window);
        chunk.push(b'\n');
    }

    let mut out = Vec::with_capacity(chunk.len());
    let mut stripper = CommentStripper::new(b"#", EmptyLineMode::Keep);
    b.bytes = chunk.len() as u64;

    b.iter(|| {
        out.clear();
        black_box(stripper.process_chunk(black_box(&chunk), true, &mut out));
        black_box(out.len());
    });
}

#[bench]
fn bench_stripper_no_comments_remove(b: &mut Bencher) {
    let data = vec![b'x'; 1024 * 1024];
    let mut chunk = Vec::with_capacity(data.len() + data.len() / 80);
    for window in data.chunks(80) {
        chunk.extend_from_slice(window);
        chunk.push(b'\n');
    }

    let mut out = Vec::with_capacity(chunk.len());
    let mut stripper = CommentStripper::new(b"#", EmptyLineMode::Remove);
    b.bytes = chunk.len() as u64;

    b.iter(|| {
        out.clear();
        black_box(stripper.process_chunk(black_box(&chunk), true, &mut out));
        black_box(out.len());
    });
}

#[bench]
fn bench_stripper_typical_code_1byte_remove(b: &mut Bencher) {
    let typical_code_slash = generate_typical_code(1024 * 1024);
    // Replace // with # in data
    let mut data = Vec::with_capacity(typical_code_slash.len());
    let mut i = 0;
    while i < typical_code_slash.len() {
        if i + 1 < typical_code_slash.len()
            && typical_code_slash[i] == b'/'
            && typical_code_slash[i + 1] == b'/'
        {
            data.push(b'#');
            i += 2;
        } else {
            data.push(typical_code_slash[i]);
            i += 1;
        }
    }

    let mut out = Vec::with_capacity(data.len());
    let mut stripper = CommentStripper::new(b"#", EmptyLineMode::Remove);
    b.bytes = data.len() as u64;

    b.iter(|| {
        out.clear();
        black_box(stripper.process_chunk(black_box(&data), true, &mut out));
        black_box(out.len());
    });
}

#[bench]
fn bench_stripper_typical_code_remove(b: &mut Bencher) {
    let data = generate_typical_code(1024 * 1024);
    let mut out = Vec::with_capacity(data.len());
    let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Remove);
    b.bytes = data.len() as u64;

    b.iter(|| {
        out.clear();
        black_box(stripper.process_chunk(black_box(&data), true, &mut out));
        black_box(out.len());
    });
}

#[bench]
fn bench_stripper_dense_comments_remove(b: &mut Bencher) {
    let data = generate_dense_comment_code(1024 * 1024);
    let mut out = Vec::with_capacity(data.len());
    let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Remove);
    b.bytes = data.len() as u64;

    b.iter(|| {
        out.clear();
        black_box(stripper.process_chunk(black_box(&data), true, &mut out));
        black_box(out.len());
    });
}

#[bench]
fn bench_stripper_squeeze_empty(b: &mut Bencher) {
    let mut data = Vec::with_capacity(1024 * 1024);
    while data.len() < 1024 * 1024 {
        data.extend_from_slice(b"let val = 42;\n\n\n\n\n");
    }

    let mut out = Vec::with_capacity(data.len());
    let mut stripper = CommentStripper::new(b"#", EmptyLineMode::Squeeze);
    b.bytes = data.len() as u64;

    b.iter(|| {
        out.clear();
        black_box(stripper.process_chunk(black_box(&data), true, &mut out));
        black_box(out.len());
    });
}

#[bench]
fn bench_stripper_typical_code_squeeze(b: &mut Bencher) {
    let data = generate_typical_code(1024 * 1024);
    let mut out = Vec::with_capacity(data.len());
    let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Squeeze);
    b.bytes = data.len() as u64;

    b.iter(|| {
        out.clear();
        black_box(stripper.process_chunk(black_box(&data), true, &mut out));
        black_box(out.len());
    });
}

// ---------------------------------------------------------------------------
// Block Comment Stripper Throughput Benchmarks (~1 MB datasets)
// ---------------------------------------------------------------------------

fn generate_typical_c_rust_block_code(target_bytes: usize) -> Vec<u8> {
    let lines = [
        "/* Module header comment\n",
        " * spanning multiple lines\n",
        " */\n",
        "pub struct Cache<K, V> {\n",
        "    // internal map storage\n",
        "    map: HashMap<K, V>, /* inline note */\n",
        "    capacity: usize,\n",
        "}\n",
        "\n",
        "impl<K, V> Cache<K, V> {\n",
        "    pub fn new(capacity: usize) -> Self {\n",
        "        Self { map: HashMap::new(), capacity } // inline construct\n",
        "    }\n",
        "}\n",
    ];
    let mut buf = Vec::with_capacity(target_bytes);
    while buf.len() < target_bytes {
        for line in &lines {
            buf.extend_from_slice(line.as_bytes());
        }
    }
    buf
}

fn generate_large_block_comments(target_bytes: usize) -> Vec<u8> {
    let mut buf = Vec::with_capacity(target_bytes);
    while buf.len() < target_bytes {
        buf.extend_from_slice(b"fn active() -> i32 { 42 }\n/*\n");
        for _ in 0..32 {
            buf.extend_from_slice(
                b" * Large multi-line block comment body with documentation text.\n",
            );
        }
        buf.extend_from_slice(b" */\n");
    }
    buf
}

#[bench]
fn bench_block_typical_c_rust_combined(b: &mut Bencher) {
    let data = generate_typical_c_rust_block_code(1024 * 1024);
    let mut out = Vec::with_capacity(data.len());
    let blk = BlockDelimiter {
        open: b"/*",
        close: b"*/",
        nested: false,
    };
    let mut stripper = CommentStripper::with_block(Some(b"//"), blk, EmptyLineMode::Remove);
    b.bytes = data.len() as u64;

    b.iter(|| {
        out.clear();
        black_box(stripper.process_chunk(black_box(&data), true, &mut out));
        black_box(out.len());
    });
}

#[bench]
fn bench_block_large_comments_remove(b: &mut Bencher) {
    let data = generate_large_block_comments(1024 * 1024);
    let mut out = Vec::with_capacity(data.len());
    let blk = BlockDelimiter {
        open: b"/*",
        close: b"*/",
        nested: false,
    };
    let mut stripper = CommentStripper::with_block(None, blk, EmptyLineMode::Remove);
    b.bytes = data.len() as u64;

    b.iter(|| {
        out.clear();
        black_box(stripper.process_chunk(black_box(&data), true, &mut out));
        black_box(out.len());
    });
}

#[bench]
fn bench_block_large_comments_keep(b: &mut Bencher) {
    let data = generate_large_block_comments(1024 * 1024);
    let mut out = Vec::with_capacity(data.len());
    let blk = BlockDelimiter {
        open: b"/*",
        close: b"*/",
        nested: false,
    };
    let mut stripper = CommentStripper::with_block(None, blk, EmptyLineMode::Keep);
    b.bytes = data.len() as u64;

    b.iter(|| {
        out.clear();
        black_box(stripper.process_chunk(black_box(&data), true, &mut out));
        black_box(out.len());
    });
}

#[bench]
fn bench_block_nested_comments_remove(b: &mut Bencher) {
    let data = generate_large_block_comments(1024 * 1024);
    let mut out = Vec::with_capacity(data.len());
    let blk = BlockDelimiter {
        open: b"/*",
        close: b"*/",
        nested: true,
    };
    let mut stripper = CommentStripper::with_block(Some(b"//"), blk, EmptyLineMode::Remove);
    b.bytes = data.len() as u64;

    b.iter(|| {
        out.clear();
        black_box(stripper.process_chunk(black_box(&data), true, &mut out));
        black_box(out.len());
    });
}
