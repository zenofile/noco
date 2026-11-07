// SPDX-License-Identifier: MIT

//! Main CLI executable for noco.

#![feature(read_buf, core_io_borrowed_buf, likely_unlikely)]

use noco::args::parse_args;
use noco::engine::{BlockDelimiter, CommentStripper};
use noco::simd::{memchr_simd, memchr2_simd};
use std::hint::{cold_path, likely, unlikely};
use std::io::{self, BorrowedBuf, Read, Write};

const IN_CHUNK_SIZE: usize = 128 * 1024; // 128 KiB input arena
const OUT_CHUNK_SIZE: usize = 256 * 1024; // 256 KiB output arena
const OUT_FLUSH_THRESHOLD: usize = 64 * 1024; // 64 KiB flush threshold

#[allow(clippy::significant_drop_tightening)]
fn main() -> io::Result<()> {
    let config = parse_args();
    let mut stripper = match config.block {
        Some(ref blk) => CommentStripper::with_block(
            config.delimiter.as_deref(),
            BlockDelimiter {
                open: &blk.open,
                close: &blk.close,
                nested: blk.nested,
            },
            config.empty_mode,
        ),
        None => CommentStripper::new(
            config.delimiter.as_deref().unwrap_or(b"#"),
            config.empty_mode,
        ),
    };

    let mut stdin_lock = io::stdin().lock();
    let mut stdout_lock = io::stdout().lock();

    run_stream(&mut stdin_lock, &mut stdout_lock, &mut stripper)
}

/// Streams bytes from `reader` through `stripper` into `writer` using reusable arenas.
///
/// Handles `BrokenPipe` cleanly (exiting with `Ok(())`) and avoids quadratic re-scanning
/// when a single line spans multiple reads without a newline.
fn run_stream<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
    stripper: &mut CommentStripper<'_>,
) -> io::Result<()> {
    // `Vec::with_capacity` allocates uninitialized storage without zero-filling.
    let mut in_buf: Vec<u8> = Vec::with_capacity(IN_CHUNK_SIZE);
    let mut out_buf: Vec<u8> = Vec::with_capacity(OUT_CHUNK_SIZE);
    let mut awaiting_nl = false;
    let block_open_b0 = stripper.block_open_first_byte();

    loop {
        let prev_len = in_buf.len();
        let n = read_into_spare(reader, &mut in_buf)?;
        let is_eof = n == 0;

        if unlikely(in_buf.is_empty() && is_eof) {
            let _ = stripper.process_chunk(&in_buf, true, &mut out_buf);
            break;
        }

        if unlikely(awaiting_nl && !is_eof) {
            let wake = block_open_b0.map_or_else(
                || memchr_simd(b'\n', &in_buf[prev_len..]).is_some(),
                |b0| memchr2_simd(b'\n', b0, &in_buf[prev_len..]).is_some(),
            );
            if !wake {
                if in_buf.len() == in_buf.capacity() {
                    expand_buffer(&mut in_buf);
                }
                continue;
            }
            awaiting_nl = false;
        }

        let consumed = stripper.process_chunk(&in_buf, is_eof, &mut out_buf);

        if out_buf.len() >= OUT_FLUSH_THRESHOLD && flush_output(writer, &mut out_buf)? {
            return Ok(());
        }

        if unlikely(is_eof) {
            break;
        }

        if likely(consumed > 0) {
            let unconsumed = in_buf.len() - consumed;
            if unconsumed > 0 {
                in_buf.copy_within(consumed.., 0);
            }
            in_buf.truncate(unconsumed);
        } else {
            if !stripper.in_block_comment() && !stripper.ends_with_block_open_prefix(&in_buf) {
                awaiting_nl = true;
            }
            if unlikely(in_buf.len() == in_buf.capacity()) {
                expand_buffer(&mut in_buf);
            }
        }
    }

    if flush_output(writer, &mut out_buf)? {
        return Ok(());
    }

    if let Err(e) = writer.flush()
        && e.kind() != io::ErrorKind::BrokenPipe
    {
        cold_path();
        return Err(e);
    }

    Ok(())
}

/// Reads directly into `buf`'s uninitialized spare capacity using nightly `read_buf`,
/// retrying transparently on `Interrupted`.
#[inline]
fn read_into_spare<R: Read>(reader: &mut R, buf: &mut Vec<u8>) -> io::Result<usize> {
    loop {
        let mut borrowed: BorrowedBuf<'_, u8> = BorrowedBuf::from(buf.spare_capacity_mut());
        match reader.read_buf(borrowed.unfilled()) {
            Ok(()) => {
                let n = borrowed.len();
                // SAFETY: `read_buf` initialized the first `n` bytes of `spare_capacity_mut()`.
                unsafe {
                    buf.set_len(buf.len() + n);
                }
                return Ok(n);
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {
                cold_path();
            }
            Err(e) => {
                cold_path();
                return Err(e);
            }
        }
    }
}

/// Flushes buffer contents to `writer`.
/// Returns `Ok(true)` if `writer` closed with `BrokenPipe` (caller should stop cleanly).
#[inline]
fn flush_output<W: Write>(writer: &mut W, buf: &mut Vec<u8>) -> io::Result<bool> {
    if buf.is_empty() {
        return Ok(false);
    }
    match writer.write_all(buf) {
        Ok(()) => {
            buf.clear();
            Ok(false)
        }
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => {
            cold_path();
            buf.clear();
            Ok(true)
        }
        Err(e) => {
            cold_path();
            Err(e)
        }
    }
}

/// Cold path for handling extremely long single lines exceeding buffer capacity.
#[cold]
fn expand_buffer(buf: &mut Vec<u8>) {
    buf.reserve(buf.len());
}

#[cfg(test)]
mod tests {
    use super::*;
    use noco::engine::EmptyLineMode;

    struct ChunkedReader<'a> {
        data: &'a [u8],
        pos: usize,
        max_read: usize,
        interrupt_every: usize,
        calls: usize,
    }

    impl Read for ChunkedReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.calls += 1;
            if self.interrupt_every > 0 && self.calls.is_multiple_of(self.interrupt_every) {
                return Err(io::Error::from(io::ErrorKind::Interrupted));
            }
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            let n = (self.data.len() - self.pos)
                .min(self.max_read)
                .min(buf.len());
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }

    struct FailingWriter {
        fail_on_write: Option<io::ErrorKind>,
        fail_on_flush: Option<io::ErrorKind>,
        written: Vec<u8>,
    }

    impl Write for FailingWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if let Some(kind) = self.fail_on_write {
                return Err(io::Error::from(kind));
            }
            self.written.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            if let Some(kind) = self.fail_on_flush {
                return Err(io::Error::from(kind));
            }
            Ok(())
        }
    }

    #[test]
    fn test_run_stream_empty_and_interrupted_small_reads() {
        let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Remove);
        let mut empty = &b""[..];
        let mut out = Vec::new();
        run_stream(&mut empty, &mut out, &mut stripper).unwrap();
        assert_eq!(out, b"");

        let input = b"// header\nlet x = 1; // inline\n\nlet y = 2;\n";
        let mut reader = ChunkedReader {
            data: input,
            pos: 0,
            max_read: 3,
            interrupt_every: 2,
            calls: 0,
        };
        run_stream(&mut reader, &mut out, &mut stripper).unwrap();
        assert_eq!(out, b"let x = 1;\nlet y = 2;\n");
    }

    #[test]
    fn test_run_stream_broken_pipe_is_clean_ok() {
        let mut stripper = CommentStripper::new(b"#", EmptyLineMode::Remove);
        let payload = b"code line\n".repeat(10_000);

        // BrokenPipe during write (both mid-stream and final flush)
        let mut reader = payload.as_slice();
        let mut writer = FailingWriter {
            fail_on_write: Some(io::ErrorKind::BrokenPipe),
            fail_on_flush: None,
            written: Vec::new(),
        };
        run_stream(&mut reader, &mut writer, &mut stripper).unwrap();

        // BrokenPipe during final flush
        let mut reader2 = &b"short\n"[..];
        let mut writer2 = FailingWriter {
            fail_on_write: None,
            fail_on_flush: Some(io::ErrorKind::BrokenPipe),
            written: Vec::new(),
        };
        run_stream(&mut reader2, &mut writer2, &mut stripper).unwrap();
        assert_eq!(writer2.written, b"short\n");
    }

    #[test]
    fn test_run_stream_propagates_non_broken_pipe_errors() {
        let mut stripper = CommentStripper::new(b"#", EmptyLineMode::Remove);
        let mut reader = &b"short\n"[..];
        let mut writer = FailingWriter {
            fail_on_write: Some(io::ErrorKind::PermissionDenied),
            fail_on_flush: None,
            written: Vec::new(),
        };
        let err = run_stream(&mut reader, &mut writer, &mut stripper).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
    }

    #[test]
    fn test_run_stream_oversized_single_line_small_reads() {
        let mut input = vec![b'x'; 300 * 1024];
        input.extend_from_slice(b" // trailing comment\nsecond\n");

        let mut reader = ChunkedReader {
            data: &input,
            pos: 0,
            max_read: 1024,
            interrupt_every: 0,
            calls: 0,
        };
        let mut out = Vec::new();
        let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Remove);
        run_stream(&mut reader, &mut out, &mut stripper).unwrap();

        assert_eq!(out.len(), 300 * 1024 + 1 + b"second\n".len());
        assert!(out[..300 * 1024].iter().all(|&b| b == b'x'));
        assert_eq!(&out[300 * 1024..], b"\nsecond\n");
    }

    #[test]
    fn test_run_stream_oversized_block_comments_with_and_without_newlines() {
        let blk = BlockDelimiter {
            open: b"/*",
            close: b"*/",
            nested: false,
        };

        // 1. 300 KiB newline-free block comment under small reads.
        let mut no_nl = Vec::new();
        no_nl.extend_from_slice(b"before(); /*");
        no_nl.extend(std::iter::repeat_n(b'a', 300 * 1024));
        no_nl.extend_from_slice(b"*/ after();\n");

        let mut reader = ChunkedReader {
            data: &no_nl,
            pos: 0,
            max_read: 512,
            interrupt_every: 0,
            calls: 0,
        };
        let mut out = Vec::new();
        let mut stripper = CommentStripper::with_block(None, blk, EmptyLineMode::Remove);
        run_stream(&mut reader, &mut out, &mut stripper).unwrap();
        assert_eq!(out, b"before();  after();\n");

        // 2. 300 KiB multi-line block comment with newlines.
        let mut with_nl = Vec::new();
        with_nl.extend_from_slice(b"line1();\n/*\n");
        for _ in 0..10_000 {
            with_nl.extend_from_slice(b"comment line inside block\n");
        }
        with_nl.extend_from_slice(b"*/\nline2();\n");

        let mut reader2 = ChunkedReader {
            data: &with_nl,
            pos: 0,
            max_read: 777,
            interrupt_every: 0,
            calls: 0,
        };
        let mut out2 = Vec::new();
        let mut stripper2 = CommentStripper::with_block(None, blk, EmptyLineMode::Keep);
        run_stream(&mut reader2, &mut out2, &mut stripper2).unwrap();
        assert_eq!(out2, b"line1();\nline2();\n");
    }

    #[test]
    fn test_run_stream_block_one_byte_reads_and_unclosed_eof() {
        let blk = BlockDelimiter {
            open: b"/*",
            close: b"*/",
            nested: false,
        };
        let input = b"a(); /* c1\nc2 */ b();\nc(); /* unclosed\nstill inside";
        let mut reader = ChunkedReader {
            data: input,
            pos: 0,
            max_read: 1,
            interrupt_every: 0,
            calls: 0,
        };
        let mut out = Vec::new();
        let mut stripper = CommentStripper::with_block(None, blk, EmptyLineMode::Remove);
        run_stream(&mut reader, &mut out, &mut stripper).unwrap();
        assert_eq!(out, b"a();  b();\nc();\n");

        // Split opening delimiter (`/` then `*`) followed by a 300 KiB newline-free block comment.
        let mut split_open = Vec::with_capacity(300 * 1024 + 5);
        split_open.extend_from_slice(b"/*");
        split_open.extend(std::iter::repeat_n(b'a', 300 * 1024));
        split_open.extend_from_slice(b"*/\n");
        let mut reader2 = ChunkedReader {
            data: &split_open,
            pos: 0,
            max_read: 1,
            interrupt_every: 0,
            calls: 0,
        };
        let mut out2 = Vec::new();
        let mut stripper2 = CommentStripper::with_block(None, blk, EmptyLineMode::Remove);
        run_stream(&mut reader2, &mut out2, &mut stripper2).unwrap();
        assert_eq!(out2, b"");
    }
}
