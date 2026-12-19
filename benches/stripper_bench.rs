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

fn run_whole_chunk_bench(b: &mut Bencher, stripper: &mut CommentStripper<'_>, data: &[u8]) {
    let mut out = Vec::with_capacity(data.len());
    b.bytes = data.len() as u64;

    b.iter(|| {
        out.clear();
        black_box(stripper.process_chunk(black_box(data), true, &mut out));
        black_box(out.len());
    });
}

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

    let mut stripper = CommentStripper::new(b"#", EmptyLineMode::Keep);
    run_whole_chunk_bench(b, &mut stripper, &chunk);
}

#[bench]
fn bench_stripper_no_comments_remove(b: &mut Bencher) {
    let data = vec![b'x'; 1024 * 1024];
    let mut chunk = Vec::with_capacity(data.len() + data.len() / 80);
    for window in data.chunks(80) {
        chunk.extend_from_slice(window);
        chunk.push(b'\n');
    }

    let mut stripper = CommentStripper::new(b"#", EmptyLineMode::Remove);
    run_whole_chunk_bench(b, &mut stripper, &chunk);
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

    let mut stripper = CommentStripper::new(b"#", EmptyLineMode::Remove);
    run_whole_chunk_bench(b, &mut stripper, &data);
}

#[bench]
fn bench_stripper_typical_code_remove(b: &mut Bencher) {
    let data = generate_typical_code(1024 * 1024);
    let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Remove);
    run_whole_chunk_bench(b, &mut stripper, &data);
}

#[bench]
fn bench_stripper_dense_comments_remove(b: &mut Bencher) {
    let data = generate_dense_comment_code(1024 * 1024);
    let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Remove);
    run_whole_chunk_bench(b, &mut stripper, &data);
}

#[bench]
fn bench_stripper_squeeze_empty(b: &mut Bencher) {
    let mut data = Vec::with_capacity(1024 * 1024);
    while data.len() < 1024 * 1024 {
        data.extend_from_slice(b"let val = 42;\n\n\n\n\n");
    }

    let mut stripper = CommentStripper::new(b"#", EmptyLineMode::Squeeze);
    run_whole_chunk_bench(b, &mut stripper, &data);
}

#[bench]
fn bench_stripper_typical_code_squeeze(b: &mut Bencher) {
    let data = generate_typical_code(1024 * 1024);
    let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Squeeze);
    run_whole_chunk_bench(b, &mut stripper, &data);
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
    let blk = BlockDelimiter {
        open: b"/*",
        close: b"*/",
        nested: false,
    };
    let mut stripper = CommentStripper::with_block(Some(b"//"), blk, EmptyLineMode::Remove);
    run_whole_chunk_bench(b, &mut stripper, &data);
}

#[bench]
fn bench_block_large_comments_remove(b: &mut Bencher) {
    let data = generate_large_block_comments(1024 * 1024);
    let blk = BlockDelimiter {
        open: b"/*",
        close: b"*/",
        nested: false,
    };
    let mut stripper = CommentStripper::with_block(None, blk, EmptyLineMode::Remove);
    run_whole_chunk_bench(b, &mut stripper, &data);
}

#[bench]
fn bench_block_large_comments_keep(b: &mut Bencher) {
    let data = generate_large_block_comments(1024 * 1024);
    let blk = BlockDelimiter {
        open: b"/*",
        close: b"*/",
        nested: false,
    };
    let mut stripper = CommentStripper::with_block(None, blk, EmptyLineMode::Keep);
    run_whole_chunk_bench(b, &mut stripper, &data);
}

#[bench]
fn bench_block_nested_comments_remove(b: &mut Bencher) {
    let data = generate_large_block_comments(1024 * 1024);
    let blk = BlockDelimiter {
        open: b"/*",
        close: b"*/",
        nested: true,
    };
    let mut stripper = CommentStripper::with_block(Some(b"//"), blk, EmptyLineMode::Remove);
    run_whole_chunk_bench(b, &mut stripper, &data);
}

// ---------------------------------------------------------------------------
// Clean-Keep fast-path benchmarks (comment-free input)
// ---------------------------------------------------------------------------

fn generate_clean_code(target_bytes: usize) -> Vec<u8> {
    let lines = [
        "pub fn compute(value: usize) -> usize {\n",
        "    let doubled = value * 2;\n",
        "    doubled + 1\n",
        "}\n",
        "fn main() {\n",
        "    let answer = compute(21);\n",
        "    println!(\"{}\", answer);\n",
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

#[bench]
fn bench_stripper_clean_keep_line_2byte(b: &mut Bencher) {
    let data = generate_clean_code(1024 * 1024);
    let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Keep);
    run_whole_chunk_bench(b, &mut stripper, &data);
}

#[bench]
fn bench_stripper_clean_keep_line_multibyte(b: &mut Bencher) {
    let data = generate_clean_code(1024 * 1024);
    let mut stripper = CommentStripper::new(b"<!--", EmptyLineMode::Keep);
    run_whole_chunk_bench(b, &mut stripper, &data);
}

#[bench]
fn bench_stripper_clean_keep_block(b: &mut Bencher) {
    let data = generate_clean_code(1024 * 1024);
    let blk = BlockDelimiter {
        open: b"/*",
        close: b"*/",
        nested: false,
    };
    let mut stripper = CommentStripper::with_block(None, blk, EmptyLineMode::Keep);
    run_whole_chunk_bench(b, &mut stripper, &data);
}

// ---------------------------------------------------------------------------
// Streaming chunk-loop benchmarks (mirroring run_stream chunk carry-over)
// ---------------------------------------------------------------------------

fn run_streaming_bench(
    b: &mut Bencher,
    stripper: &mut CommentStripper<'_>,
    data: &[u8],
    chunk_size: usize,
) {
    let mut out = Vec::with_capacity(data.len() + 64);
    let mut in_buf: Vec<u8> = Vec::with_capacity(chunk_size + 4096);
    b.bytes = data.len() as u64;

    b.iter(|| {
        out.clear();
        in_buf.clear();
        let mut pos = 0;
        while pos < data.len() {
            let end = (pos + chunk_size).min(data.len());
            let is_eof = end == data.len();
            in_buf.extend_from_slice(&data[pos..end]);
            let consumed = stripper.process_chunk(black_box(&in_buf), is_eof, &mut out);
            if consumed > 0 {
                let remaining = in_buf.len() - consumed;
                if remaining > 0 {
                    in_buf.copy_within(consumed.., 0);
                }
                in_buf.truncate(remaining);
            }
            pos = end;
            black_box(consumed);
        }
        black_box(out.len());
    });
}

#[bench]
fn bench_stream_typical_code_32k(b: &mut Bencher) {
    let data = generate_typical_code(1024 * 1024);
    let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Remove);
    run_streaming_bench(b, &mut stripper, &data, 32 * 1024);
}

#[bench]
fn bench_stream_typical_code_64k(b: &mut Bencher) {
    let data = generate_typical_code(1024 * 1024);
    let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Remove);
    run_streaming_bench(b, &mut stripper, &data, 64 * 1024);
}

#[bench]
fn bench_stream_typical_code_128k(b: &mut Bencher) {
    let data = generate_typical_code(1024 * 1024);
    let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Remove);
    run_streaming_bench(b, &mut stripper, &data, 128 * 1024);
}

#[bench]
fn bench_stream_typical_code_256k(b: &mut Bencher) {
    let data = generate_typical_code(1024 * 1024);
    let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Remove);
    run_streaming_bench(b, &mut stripper, &data, 256 * 1024);
}

#[bench]
fn bench_stream_dense_comments_32k(b: &mut Bencher) {
    let data = generate_dense_comment_code(1024 * 1024);
    let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Remove);
    run_streaming_bench(b, &mut stripper, &data, 32 * 1024);
}

#[bench]
fn bench_stream_dense_comments_64k(b: &mut Bencher) {
    let data = generate_dense_comment_code(1024 * 1024);
    let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Remove);
    run_streaming_bench(b, &mut stripper, &data, 64 * 1024);
}

#[bench]
fn bench_stream_dense_comments_128k(b: &mut Bencher) {
    let data = generate_dense_comment_code(1024 * 1024);
    let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Remove);
    run_streaming_bench(b, &mut stripper, &data, 128 * 1024);
}

#[bench]
fn bench_stream_dense_comments_256k(b: &mut Bencher) {
    let data = generate_dense_comment_code(1024 * 1024);
    let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Remove);
    run_streaming_bench(b, &mut stripper, &data, 256 * 1024);
}

// ---------------------------------------------------------------------------
// Small-input / short-line streaming latency benchmarks
// ---------------------------------------------------------------------------

#[bench]
fn bench_stream_small_typical_code_1k_chunks(b: &mut Bencher) {
    let data = generate_typical_code(64 * 1024);
    let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Remove);
    run_streaming_bench(b, &mut stripper, &data, 1024);
}

#[bench]
fn bench_stream_short_lines_remove(b: &mut Bencher) {
    let mut data = Vec::with_capacity(256 * 1024);
    while data.len() < 256 * 1024 {
        data.extend_from_slice(b"let n = 1;\n");
    }
    let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Remove);
    run_streaming_bench(b, &mut stripper, &data, 64 * 1024);
}

// ---------------------------------------------------------------------------
// Realistic combined workloads: heavy inline block comments and CRLF
// ---------------------------------------------------------------------------

fn generate_heavy_inline_block_code(target_bytes: usize) -> Vec<u8> {
    let lines = [
        "let total = sum(/* first */ a, /* second */ b); /* trailing */\n",
        "if ready { /* fast path */ run(/* args */ 1, 2); }\n",
        "let value = /* seed */ 42 + /* offset */ 8; // adjust\n",
        "items.push(/* item */ entry); /* end of loop */\n",
    ];

    let mut buf = Vec::with_capacity(target_bytes);
    while buf.len() < target_bytes {
        for line in &lines {
            buf.extend_from_slice(line.as_bytes());
        }
    }
    buf
}

fn convert_to_crlf(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len() + input.len() / 32);
    for &byte in input {
        if byte == b'\n' {
            out.push(b'\r');
        }
        out.push(byte);
    }
    out
}

#[bench]
fn bench_block_heavy_inline_comments_remove(b: &mut Bencher) {
    let data = generate_heavy_inline_block_code(1024 * 1024);
    let blk = BlockDelimiter {
        open: b"/*",
        close: b"*/",
        nested: false,
    };
    let mut stripper = CommentStripper::with_block(Some(b"//"), blk, EmptyLineMode::Remove);
    run_whole_chunk_bench(b, &mut stripper, &data);
}

#[bench]
fn bench_block_crlf_combined_remove(b: &mut Bencher) {
    let data = convert_to_crlf(&generate_typical_c_rust_block_code(1024 * 1024));
    let blk = BlockDelimiter {
        open: b"/*",
        close: b"*/",
        nested: false,
    };
    let mut stripper = CommentStripper::with_block(Some(b"//"), blk, EmptyLineMode::Remove);
    run_whole_chunk_bench(b, &mut stripper, &data);
}

#[bench]
fn bench_stripper_crlf_typical_remove(b: &mut Bencher) {
    let data = convert_to_crlf(&generate_typical_code(1024 * 1024));
    let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Remove);
    run_whole_chunk_bench(b, &mut stripper, &data);
}
