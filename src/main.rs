// SPDX-License-Identifier: MIT

//! Main CLI executable for noco.

#![feature(read_buf, core_io_borrowed_buf, likely_unlikely)]

use noco::args::parse_args;
use noco::engine::{BlockDelimiter, CommentStripper, EmptyLineMode};
use noco::simd::{memchr_simd, memchr2_simd};
use std::hint::{cold_path, likely, unlikely};
use std::io::{self, BorrowedBuf, Read, Write};

const IN_CHUNK_SIZE: usize = 256 * 1024; // 256 KiB input arena
const OUT_FLUSH_THRESHOLD: usize = 64 * 1024; // 64 KiB flush threshold
// Invariant: OUT_CHUNK_SIZE >= OUT_FLUSH_THRESHOLD + IN_CHUNK_SIZE + 64.
// Before each `process_chunk` call `out_buf.len() < OUT_FLUSH_THRESHOLD`, and
// `process_chunk` reserves `chunk.len() + 64` (at most `IN_CHUNK_SIZE + 64`)
// output bytes. Sizing the arena to the exact sum keeps the hot path
// allocation-free (no `reserve` reallocation for nominal-sized chunks).
const OUT_CHUNK_SIZE: usize = OUT_FLUSH_THRESHOLD + IN_CHUNK_SIZE + 64;

/// First-byte wake sources used while `run_stream` is waiting on an incomplete line.
#[derive(Clone, Copy)]
struct WakeBytes {
    /// First byte of the block opening delimiter, when in block-comment mode.
    block_open_first: Option<u8>,
    /// First byte of the line-comment delimiter, when one is configured.
    line_delim_first: Option<u8>,
}

/// Result of scanning freshly read bytes for wake bytes.
#[derive(Clone, Copy)]
enum WakeKind {
    /// A newline or block-open first byte was found.
    Hard,
    /// The line-delimiter first byte was found (when line-delimiter wakes are enabled).
    Line,
}

/// Scans newly read `bytes` for a byte that may let a paused `process_chunk` make progress.
///
/// `Hard` covers `\n` and the block-open first byte, which can change block state even
/// before a newline arrives. `Line` covers the line-delimiter first byte (for example when a
/// chunk boundary splits a multi-byte line delimiter) and can be temporarily disabled after
/// a line-only wake fails to consume anything, preventing repeated whole-buffer rescans.
///
/// When at most two distinct wake bytes are active, this collapses to a single
/// `memchr2_simd` pass: line-only mode scans `\n` and the line-delimiter byte together and
/// maps the matched byte to `Hard`/`Line`, while a block-open byte equal to the
/// line-delimiter byte already implies `Hard`. A distinct block-open and line-delimiter byte
/// needs three needles (`\n`, block-open, line-delimiter), so it retains a hard-priority
/// two-pass scan.
#[inline]
fn wake_scan(bytes: &[u8], wake: WakeBytes, allow_line_delim: bool) -> Option<WakeKind> {
    let line_b0 = if allow_line_delim {
        wake.line_delim_first
    } else {
        None
    };
    match (wake.block_open_first, line_b0) {
        (None, Some(line_b0)) => {
            let (idx, matched) = memchr2_simd(b'\n', line_b0, bytes)?;
            // Preserve Hard priority even when the line byte occurs before a newline:
            // the paired scan stopped at `idx`, so search only the remaining suffix.
            if matched == b'\n' || memchr_simd(b'\n', &bytes[idx + 1..]).is_some() {
                Some(WakeKind::Hard)
            } else {
                Some(WakeKind::Line)
            }
        }
        (Some(b0), Some(line_b0)) if b0 == line_b0 => {
            memchr2_simd(b'\n', b0, bytes).map(|_| WakeKind::Hard)
        }
        (block_b0, line_b0) => {
            let hard = block_b0.map_or_else(
                || memchr_simd(b'\n', bytes).is_some(),
                |b0| memchr2_simd(b'\n', b0, bytes).is_some(),
            );
            if hard {
                return Some(WakeKind::Hard);
            }
            line_b0
                .filter(|&b0| memchr_simd(b0, bytes).is_some())
                .map(|_| WakeKind::Line)
        }
    }
}

#[cfg(test)]
mod test_hooks {
    use super::WakeKind;
    use std::cell::Cell;

    thread_local! {
        static COUNTS: Cell<(usize, usize, usize)> = const { Cell::new((0, 0, 0)) };
    }

    pub fn reset() {
        COUNTS.with(|c| c.set((0, 0, 0)));
    }

    pub fn record_process() {
        COUNTS.with(|c| {
            let (process, hard, line) = c.get();
            c.set((process + 1, hard, line));
        });
    }

    pub fn record_wake(kind: WakeKind) {
        COUNTS.with(|c| {
            let (process, hard, line) = c.get();
            let next = match kind {
                WakeKind::Hard => (process, hard + 1, line),
                WakeKind::Line => (process, hard, line + 1),
            };
            c.set(next);
        });
    }

    pub fn snapshot() -> (usize, usize, usize) {
        COUNTS.with(Cell::get)
    }
}

#[allow(clippy::significant_drop_tightening)]
fn main() -> io::Result<()> {
    let config = parse_args();
    if config.keeps_comments() && config.empty_mode == EmptyLineMode::Keep {
        let _ = writeln!(
            io::stderr(),
            "Warning: --keep-comments with --keep-empty does not strip comments or blank lines (only normalizes line endings)."
        );
    }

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
        None => match config.delimiter.as_deref() {
            Some(delim) => CommentStripper::new(delim, config.empty_mode),
            None => CommentStripper::keep_comments(config.empty_mode),
        },
    };

    let mut stdin_lock = io::stdin().lock();
    let mut stdout_lock = io::stdout().lock();

    run_stream(&mut stdin_lock, &mut stdout_lock, &mut stripper)
}

/// Streams bytes from `reader` through `stripper` into `writer` using reusable arenas.
///
/// Handles `BrokenPipe` cleanly (exiting with `Ok(())`) and avoids quadratic re-scanning
/// when a single line spans multiple reads without a newline. While an incomplete line is
/// buffered, `process_chunk` only reruns when the freshly read bytes contain a wake byte:
/// `\n`, the block-open first byte, or the line-delimiter first byte. If a wake caused only
/// by the line-delimiter byte still consumes nothing, further line-delimiter bytes are
/// ignored for the rest of that wait (until a newline, block-open byte, state progress, or
/// EOF), so a long newline-free line containing that byte in every read is rescanned in
/// O(line length), not O(n^2).
///
/// A single line without a newline may grow `in_buf` up to the full line length via
/// `expand_buffer`; this is inherent to the line-level blank-line and trailing-whitespace
/// semantics of the stripper.
///
fn run_stream<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
    stripper: &mut CommentStripper<'_>,
) -> io::Result<()> {
    // `Vec::with_capacity` allocates uninitialized storage without zero-filling.
    let mut in_buf: Vec<u8> = Vec::with_capacity(IN_CHUNK_SIZE);
    let mut out_buf: Vec<u8> = Vec::with_capacity(OUT_CHUNK_SIZE);
    let mut awaiting_nl = false;
    // A line-delimiter-only wake that yields no progress cannot make progress on another
    // copy of the same byte (there is still no line terminator or block state change), so
    // suppress it until a hard wake byte or state progress resets this flag.
    let mut allow_line_delim_wake = true;
    let wake = WakeBytes {
        block_open_first: stripper.block_open_first_byte(),
        line_delim_first: stripper.line_delimiter_first_byte(),
    };

    loop {
        let prev_len = in_buf.len();
        let n = read_into_spare(reader, &mut in_buf)?;
        let is_eof = n == 0;
        let mut woke_by_line_only = false;

        if unlikely(in_buf.is_empty() && is_eof) {
            #[cfg(test)]
            test_hooks::record_process();
            let _ = stripper.process_chunk(&in_buf, true, &mut out_buf);
            break;
        }

        if unlikely(awaiting_nl && !is_eof) {
            let Some(kind) = wake_scan(&in_buf[prev_len..], wake, allow_line_delim_wake) else {
                if in_buf.len() == in_buf.capacity() {
                    expand_buffer(&mut in_buf);
                }
                continue;
            };
            awaiting_nl = false;
            woke_by_line_only = matches!(kind, WakeKind::Line);
            if matches!(kind, WakeKind::Hard) {
                // A newline or block-open byte may change state; re-enable line wakes
                // for any subsequent wait episode.
                allow_line_delim_wake = true;
            }
            #[cfg(test)]
            test_hooks::record_wake(kind);
        }

        #[cfg(test)]
        test_hooks::record_process();
        let consumed = stripper.process_chunk(&in_buf, is_eof, &mut out_buf);

        if out_buf.len() >= OUT_FLUSH_THRESHOLD && flush_output(writer, &mut out_buf)? {
            return Ok(());
        }

        if unlikely(is_eof) {
            break;
        }

        if likely(consumed > 0) {
            allow_line_delim_wake = true;
            let unconsumed = in_buf.len() - consumed;
            if unconsumed > 0 {
                in_buf.copy_within(consumed.., 0);
            }
            in_buf.truncate(unconsumed);
        } else {
            if !stripper.in_block_comment() && !stripper.ends_with_block_open_prefix(&in_buf) {
                awaiting_nl = true;
                if woke_by_line_only {
                    allow_line_delim_wake = false;
                }
            } else {
                allow_line_delim_wake = true;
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
///
/// A single logical line without a newline is buffered until `\n` or EOF because
/// blank-line and trailing-whitespace decisions depend on the complete line, so `in_buf`
/// can grow up to the line length (doubling capacity via `reserve`). This unbounded
/// growth per line is inherent to the stripper's line-level semantics.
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

    struct ScriptedReader<'a> {
        chunks: &'a [&'a [u8]],
        index: usize,
        offset: usize,
    }

    impl Read for ScriptedReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let Some(chunk) = self.chunks.get(self.index) else {
                return Ok(0);
            };
            let n = (chunk.len() - self.offset).min(buf.len());
            buf[..n].copy_from_slice(&chunk[self.offset..self.offset + n]);
            self.offset += n;
            if self.offset == chunk.len() {
                self.index += 1;
                self.offset = 0;
            }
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

    #[test]
    fn test_run_stream_block_split_line_delimiter_wake() {
        let blk = BlockDelimiter {
            open: b"/*",
            close: b"*/",
            nested: false,
        };
        // Read 1 ends with the first byte of the multi-byte line delimiter `--`; read 2
        // completes it followed by a comment body with no `\n` or `/`. The new wake
        // predicate must inspect the line-delimiter first byte so it processes read 2.
        let chunks: &[&[u8]] = &[b"alpha -", b"- comment rest", b"\nbeta\n"];
        let full = b"alpha -- comment rest\nbeta\n";

        let mut single_out = Vec::new();
        let mut single_stripper =
            CommentStripper::with_block(Some(b"--"), blk, EmptyLineMode::Remove);
        run_stream(&mut full.as_slice(), &mut single_out, &mut single_stripper).unwrap();
        assert_eq!(single_out, b"alpha\nbeta\n");

        test_hooks::reset();
        let mut reader = ScriptedReader {
            chunks,
            index: 0,
            offset: 0,
        };
        let mut chunked_out = Vec::new();
        let mut chunked_stripper =
            CommentStripper::with_block(Some(b"--"), blk, EmptyLineMode::Remove);
        run_stream(&mut reader, &mut chunked_out, &mut chunked_stripper).unwrap();
        assert_eq!(chunked_out, single_out);
        let (process_calls, hard_wakes, line_wakes) = test_hooks::snapshot();
        assert_eq!(
            line_wakes, 1,
            "expected the line-delimiter first byte to trigger one wake"
        );
        assert_eq!(hard_wakes, 1);
        assert_eq!(process_calls, 4);
    }

    #[test]
    fn test_wake_scan_single_pass_modes_preserve_priority() {
        let line_only = WakeBytes {
            block_open_first: None,
            line_delim_first: Some(b'/'),
        };
        // Only the line-delimiter byte -> Line.
        assert!(matches!(
            wake_scan(b"abc/def", line_only, true),
            Some(WakeKind::Line)
        ));
        // A newline in the same read takes Hard priority even if the line byte appears first.
        assert!(matches!(
            wake_scan(b"abc/def\nghi", line_only, true),
            Some(WakeKind::Hard)
        ));
        assert!(matches!(
            wake_scan(b"abc\ndef/ghi", line_only, true),
            Some(WakeKind::Hard)
        ));
        assert!(wake_scan(b"abc", line_only, true).is_none());
        // Disabled line-delimiter wakes leave only the newline needle.
        assert!(wake_scan(b"abc/def", line_only, false).is_none());
        assert!(matches!(
            wake_scan(b"abc\ndef", line_only, false),
            Some(WakeKind::Hard)
        ));

        // Defensive: if the configured line byte equals the newline, a hit is still Hard.
        let line_is_nl = WakeBytes {
            block_open_first: None,
            line_delim_first: Some(b'\n'),
        };
        assert!(matches!(
            wake_scan(b"abc\ndef", line_is_nl, true),
            Some(WakeKind::Hard)
        ));

        // Block-open and line-delimiter share a first byte: one hard-priority scan covers both.
        let shared = WakeBytes {
            block_open_first: Some(b'/'),
            line_delim_first: Some(b'/'),
        };
        assert!(matches!(
            wake_scan(b"abc/def", shared, true),
            Some(WakeKind::Hard)
        ));
        assert!(matches!(
            wake_scan(b"abc\ndef", shared, true),
            Some(WakeKind::Hard)
        ));
        assert!(wake_scan(b"abcdef", shared, true).is_none());

        // Three distinct needles keep hard priority over the line-delimiter pass.
        let distinct = WakeBytes {
            block_open_first: Some(b'/'),
            line_delim_first: Some(b'-'),
        };
        assert!(matches!(
            wake_scan(b"abc-def", distinct, true),
            Some(WakeKind::Line)
        ));
        assert!(matches!(
            wake_scan(b"abc-def/ghi", distinct, true),
            Some(WakeKind::Hard)
        ));
        assert!(matches!(
            wake_scan(b"abc-def\nghi", distinct, true),
            Some(WakeKind::Hard)
        ));
        assert!(wake_scan(b"abcdef", distinct, true).is_none());
        assert!(wake_scan(b"abc-def", distinct, false).is_none());
    }

    #[test]
    fn test_run_stream_long_newline_free_line_with_line_delim_byte_is_linear() {
        // Each 4 KiB read contains a single `/` (the line delimiter's first byte), no
        // `//`, no `\n`, and no block-open byte. A naive wake predicate would rescan the
        // growing buffer on every read (O(n^2)); the suppression logic should wake at most
        // once and then skip processing until EOF.
        const CHUNK: usize = 4096;
        const READS: usize = 32;
        let mut input = Vec::with_capacity(CHUNK * READS);
        for _ in 0..READS {
            input.extend(std::iter::repeat_n(b'x', CHUNK - 1));
            input.push(b'/');
        }
        assert_eq!(input.len(), CHUNK * READS);

        let mut reader = ChunkedReader {
            data: &input,
            pos: 0,
            max_read: CHUNK,
            interrupt_every: 0,
            calls: 0,
        };
        let mut out = Vec::new();
        let mut stripper = CommentStripper::new(b"//", EmptyLineMode::Remove);

        test_hooks::reset();
        run_stream(&mut reader, &mut out, &mut stripper).unwrap();

        let mut expected = input.clone();
        expected.push(b'\n');
        assert_eq!(out, expected);

        let (process_calls, hard_wakes, line_wakes) = test_hooks::snapshot();
        assert_eq!(line_wakes, 1);
        assert_eq!(hard_wakes, 0);
        assert!(
            process_calls <= 4,
            "expected O(1) process_chunk calls across {READS} reads, got {process_calls}"
        );
    }

    #[test]
    fn test_run_stream_keep_comments_chunked_and_oversized_line() {
        let input = b"# Heading\n\n\n// comment\n   \n/* block */\n\n\nend\n";
        let mut reader = ChunkedReader {
            data: input,
            pos: 0,
            max_read: 3,
            interrupt_every: 2,
            calls: 0,
        };
        let mut out = Vec::new();
        let mut stripper = CommentStripper::keep_comments(EmptyLineMode::Squeeze);
        run_stream(&mut reader, &mut out, &mut stripper).unwrap();
        assert_eq!(out, b"# Heading\n\n// comment\n\n/* block */\n\nend\n");

        // Oversized newline-free line should not trigger repeated rescans before EOF.
        const CHUNK: usize = 4096;
        const READS: usize = 32;
        let long_line = vec![b'#'; CHUNK * READS];
        let mut reader2 = ChunkedReader {
            data: &long_line,
            pos: 0,
            max_read: CHUNK,
            interrupt_every: 0,
            calls: 0,
        };
        let mut out2 = Vec::new();
        test_hooks::reset();
        run_stream(&mut reader2, &mut out2, &mut stripper).unwrap();
        let mut expected = long_line;
        expected.push(b'\n');
        assert_eq!(out2, expected);

        let (process_calls, hard_wakes, line_wakes) = test_hooks::snapshot();
        assert_eq!(line_wakes, 0);
        assert_eq!(hard_wakes, 0);
        assert!(
            process_calls <= 2,
            "expected O(1) process_chunk calls across {READS} reads, got {process_calls}"
        );
    }
}
