// SPDX-License-Identifier: MIT

#![allow(clippy::pedantic, clippy::nursery, clippy::cargo)]

use noco::args::{BlockComment, EmptyLineMode, ParseError, try_parse_args_from};
use noco::engine::{BlockDelimiter, CommentStripper};
use std::ffi::OsString;
use std::io::Write;
use std::process::{Command, Stdio};

fn strip_all(input: &[u8], delimiter: &[u8], mode: EmptyLineMode) -> Vec<u8> {
    let mut stripper = CommentStripper::new(delimiter, mode);
    let mut out = Vec::new();
    stripper.process_chunk(input, true, &mut out);
    out
}

fn strip_chunked(
    input: &[u8],
    delimiter: &[u8],
    mode: EmptyLineMode,
    chunk_size: usize,
) -> Vec<u8> {
    let mut stripper = CommentStripper::new(delimiter, mode);
    let mut out = Vec::new();
    let mut in_buf = Vec::new();
    let mut offset = 0;

    while offset < input.len() {
        let end = (offset + chunk_size).min(input.len());
        in_buf.extend_from_slice(&input[offset..end]);
        offset = end;

        let is_eof = offset == input.len();
        let consumed = stripper.process_chunk(&in_buf, is_eof, &mut out);

        let unconsumed = in_buf.len() - consumed;
        in_buf.copy_within(consumed.., 0);
        in_buf.truncate(unconsumed);
    }

    out
}

#[test]
fn test_default_delimiter_hash_remove() {
    let input = b"# top level comment\nfn main() {\n    let x = 42; # inline comment\n    \n    # full comment indented\n    println!(\"{x}\");\n}\n";
    let expected = "fn main() {\n    let x = 42;\n    println!(\"{x}\");\n}\n";
    let out = strip_all(input, b"#", EmptyLineMode::Remove);
    assert_eq!(std::str::from_utf8(&out).unwrap(), expected);
}

#[test]
fn test_custom_single_delimiters() {
    // Semicolon delimiter (Assembly / Lisp style)
    let input = b"; comment\nmov eax, 1 ; set eax\n\nret ; return\n";
    let expected = "mov eax, 1\nret\n";
    assert_eq!(
        std::str::from_utf8(&strip_all(input, b";", EmptyLineMode::Remove)).unwrap(),
        expected
    );

    // Percent delimiter (LaTeX / Matlab style)
    let input = b"% doc\nx = 1; % assign\n% empty\ny = 2;\n";
    let expected = "x = 1;\ny = 2;\n";
    assert_eq!(
        std::str::from_utf8(&strip_all(input, b"%", EmptyLineMode::Remove)).unwrap(),
        expected
    );
}

#[test]
fn test_multi_byte_delimiters() {
    // C++ style //
    let input = b"// header\nint a = 1; // inline\n   // full line\nint b = 2;\n";
    let expected = "int a = 1;\nint b = 2;\n";
    assert_eq!(
        std::str::from_utf8(&strip_all(input, b"//", EmptyLineMode::Remove)).unwrap(),
        expected
    );

    // SQL / Haskell style --
    let input = b"-- SQL migration\nSELECT * FROM users; -- get all\n-- filter\nWHERE id = 1;\n";
    let expected = "SELECT * FROM users;\nWHERE id = 1;\n";
    assert_eq!(
        std::str::from_utf8(&strip_all(input, b"--", EmptyLineMode::Remove)).unwrap(),
        expected
    );

    // HTML / XML style <!--
    let input = b"<!-- header -->\n<div class=\"main\"> <!-- container -->\n</div>\n";
    let expected = "<div class=\"main\">\n</div>\n";
    assert_eq!(
        std::str::from_utf8(&strip_all(input, b"<!--", EmptyLineMode::Remove)).unwrap(),
        expected
    );

    // Python triple hash ###
    let input = b"### title\nvar = 'test' ### inline\n### end\n";
    let expected = "var = 'test'\n";
    assert_eq!(
        std::str::from_utf8(&strip_all(input, b"###", EmptyLineMode::Remove)).unwrap(),
        expected
    );
}

#[test]
fn test_keep_empty_lines_preserves_count() {
    let input = b"# comment 1\nline 1\n# comment 2\n\n\nline 2 # inline\n# comment 3\n";
    // Total 7 lines in input -> output should have exactly 7 lines
    let out = strip_all(input, b"#", EmptyLineMode::Keep);
    let expected = "\nline 1\n\n\n\nline 2\n\n";
    assert_eq!(std::str::from_utf8(&out).unwrap(), expected);
    assert_eq!(
        input.iter().filter(|&&b| b == b'\n').count(),
        out.iter().filter(|&&b| b == b'\n').count()
    );
}

#[test]
fn test_squeeze_empty_lines() {
    let input = b"# comment\n\n\n\nline 1\n\n\n\nline 2\n\n\n";
    let out = strip_all(input, b"#", EmptyLineMode::Squeeze);
    let expected = "\nline 1\n\nline 2\n\n";
    assert_eq!(std::str::from_utf8(&out).unwrap(), expected);
}

#[test]
fn test_squeeze_empty_lines_starting_with_code() {
    let input = b"line 1\n\n\n\nline 2\n";
    let out = strip_all(input, b"#", EmptyLineMode::Squeeze);
    let expected = "line 1\n\nline 2\n";
    assert_eq!(std::str::from_utf8(&out).unwrap(), expected);
}

#[test]
fn test_crlf_line_endings() {
    let input = b"line 1\r\n# comment\r\nline 2 # inline\r\n\r\nline 3\r\n";

    // Remove mode
    let out_remove = strip_all(input, b"#", EmptyLineMode::Remove);
    assert_eq!(
        std::str::from_utf8(&out_remove).unwrap(),
        "line 1\nline 2\nline 3\n"
    );

    // Keep mode
    let out_keep = strip_all(input, b"#", EmptyLineMode::Keep);
    assert_eq!(
        std::str::from_utf8(&out_keep).unwrap(),
        "line 1\n\nline 2\n\nline 3\n"
    );

    // Squeeze mode
    let out_squeeze = strip_all(input, b"#", EmptyLineMode::Squeeze);
    assert_eq!(
        std::str::from_utf8(&out_squeeze).unwrap(),
        "line 1\n\nline 2\n\nline 3\n"
    );
}

#[test]
fn test_no_trailing_newline_at_eof() {
    // Single code line without newline
    let input = b"let x = 10; # comment";
    let out = strip_all(input, b"#", EmptyLineMode::Remove);
    assert_eq!(std::str::from_utf8(&out).unwrap(), "let x = 10;\n");

    // Comment-only line without newline
    let input_comm = b"# comment only";
    let out_comm = strip_all(input_comm, b"#", EmptyLineMode::Remove);
    assert_eq!(std::str::from_utf8(&out_comm).unwrap(), "");

    // Comment-only in keep mode
    let out_comm_keep = strip_all(input_comm, b"#", EmptyLineMode::Keep);
    assert_eq!(std::str::from_utf8(&out_comm_keep).unwrap(), "\n");

    // Multiple lines where last line has no newline in keep mode
    let input_multi = b"line 1\nline 2";
    let out_multi = strip_all(input_multi, b"#", EmptyLineMode::Keep);
    assert_eq!(std::str::from_utf8(&out_multi).unwrap(), "line 1\nline 2\n");
}

#[test]
fn test_empty_input() {
    assert_eq!(strip_all(b"", b"#", EmptyLineMode::Remove), b"");
    assert_eq!(strip_all(b"", b"#", EmptyLineMode::Keep), b"");
    assert_eq!(strip_all(b"", b"#", EmptyLineMode::Squeeze), b"");
}

#[test]
fn test_only_comments_input() {
    let input = b"# line 1\n# line 2\n# line 3\n";
    assert_eq!(strip_all(input, b"#", EmptyLineMode::Remove), b"");
    assert_eq!(strip_all(input, b"#", EmptyLineMode::Keep), b"\n\n\n");
    assert_eq!(strip_all(input, b"#", EmptyLineMode::Squeeze), b"\n");
}

#[test]
fn test_multiple_delimiters_on_one_line() {
    let input = b"let x = \"# not a comment\"; # first # second\n";
    let out = strip_all(input, b"#", EmptyLineMode::Remove);
    // Strips from first delimiter
    assert_eq!(std::str::from_utf8(&out).unwrap(), "let x = \"\n");
}

#[test]
fn test_chunked_streaming_across_arbitrary_boundaries() {
    let input =
        b"line 1 = 10; // comment 1\nline 2 = 20; // comment 2\n\n// comment 3\nline 3 = 30;\n";
    let expected = strip_all(input, b"//", EmptyLineMode::Remove);

    // Test with varying tiny chunk sizes to force delimiters and newlines across chunk boundaries
    for chunk_size in [1, 2, 3, 5, 7, 11, 16, 32, 64, 128] {
        let chunked_out = strip_chunked(input, b"//", EmptyLineMode::Remove, chunk_size);
        assert_eq!(
            std::str::from_utf8(&chunked_out).unwrap(),
            std::str::from_utf8(&expected).unwrap(),
            "Failed with chunk size {}",
            chunk_size
        );
    }
}

#[test]
fn test_chunked_streaming_keep_and_squeeze() {
    let input = b"line 1 // comment\n\n\nline 2 // comment\n\n";

    for chunk_size in [2, 5, 9, 17, 33] {
        let out_keep = strip_chunked(input, b"//", EmptyLineMode::Keep, chunk_size);
        let expected_keep = strip_all(input, b"//", EmptyLineMode::Keep);
        assert_eq!(
            out_keep, expected_keep,
            "Keep failed with chunk size {}",
            chunk_size
        );

        let out_squeeze = strip_chunked(input, b"//", EmptyLineMode::Squeeze, chunk_size);
        let expected_squeeze = strip_all(input, b"//", EmptyLineMode::Squeeze);
        assert_eq!(
            out_squeeze, expected_squeeze,
            "Squeeze failed with chunk size {}",
            chunk_size
        );
    }
}

#[test]
fn test_oversized_line() {
    // Generate a line larger than 128 KiB
    let mut input = vec![b'a'; 150 * 1024];
    input.extend_from_slice(b" // inline comment\n");
    input.extend_from_slice(b"next_line = 1;\n");

    let out = strip_all(&input, b"//", EmptyLineMode::Remove);
    assert_eq!(out.len(), 150 * 1024 + 1 + "next_line = 1;\n".len());
    assert_eq!(&out[..10], b"aaaaaaaaaa");
    assert_eq!(&out[150 * 1024..], b"\nnext_line = 1;\n");
}

#[test]
fn test_cli_try_parse_flags() {
    // Test flags and options
    let c1 = try_parse_args_from([OsString::from("-c"), OsString::from("//")]).unwrap();
    assert_eq!(c1.delimiter.as_deref(), Some(b"//".as_slice()));

    let c2 = try_parse_args_from([OsString::from("--comment"), OsString::from("/*")]).unwrap();
    assert_eq!(c2.delimiter.as_deref(), Some(b"/*".as_slice()));

    let c_blk = try_parse_args_from([
        OsString::from("-b"),
        OsString::from("/*"),
        OsString::from("*/"),
        OsString::from("--nested"),
    ])
    .unwrap();
    assert_eq!(c_blk.delimiter, None);
    assert_eq!(
        c_blk.block,
        Some(BlockComment {
            open: b"/*".to_vec(),
            close: b"*/".to_vec(),
            nested: true,
        })
    );

    let c3 = try_parse_args_from([OsString::from("-k")]).unwrap();
    assert_eq!(c3.empty_mode, EmptyLineMode::Keep);

    let c4 = try_parse_args_from([OsString::from("-s")]).unwrap();
    assert_eq!(c4.empty_mode, EmptyLineMode::Squeeze);

    let c5 = try_parse_args_from([OsString::from("--collapse-empty")]).unwrap();
    assert_eq!(c5.empty_mode, EmptyLineMode::Squeeze);

    assert_eq!(
        try_parse_args_from([OsString::from("--unknown")]),
        Err(ParseError::UnrecognizedOption("--unknown".to_string()))
    );

    assert_eq!(
        try_parse_args_from([OsString::from("-c")]),
        Err(ParseError::MissingOptionValue("-c".to_string()))
    );
}

#[test]
fn test_cli_binary_stdin_stdout_pipeline() {
    // Locate the compiled binary
    let bin_path = env!("CARGO_BIN_EXE_noco");

    // Test 1: Default delimiter '#' and remove empty lines
    let mut child = Command::new(bin_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("Failed to spawn noco binary");

    {
        let stdin = child.stdin.as_mut().expect("Failed to open stdin");
        stdin
            .write_all(b"# header\nx = 1 # inline\n\ny = 2\n")
            .unwrap();
    }

    let output = child.wait_with_output().expect("Failed to wait on child");
    assert!(output.status.success());
    assert_eq!(
        std::str::from_utf8(&output.stdout).unwrap(),
        "x = 1\ny = 2\n"
    );

    // Test 2: Multi-byte delimiter '//' and Keep empty lines (-k)
    let mut child = Command::new(bin_path)
        .args(["-c", "//", "-k"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("Failed to spawn noco binary");

    {
        let stdin = child.stdin.as_mut().expect("Failed to open stdin");
        stdin
            .write_all(b"// header\nint a = 1; // inline\n\nint b = 2;\n")
            .unwrap();
    }

    let output = child.wait_with_output().expect("Failed to wait on child");
    assert!(output.status.success());
    assert_eq!(
        std::str::from_utf8(&output.stdout).unwrap(),
        "\nint a = 1;\n\nint b = 2;\n"
    );

    // Test 3: Squeeze empty lines (-s) with positional delimiter
    let mut child = Command::new(bin_path)
        .args(["-s", "//"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("Failed to spawn noco binary");

    {
        let stdin = child.stdin.as_mut().expect("Failed to open stdin");
        stdin
            .write_all(b"// header\n\n\n\nval = 1\n\n\n\nval = 2\n")
            .unwrap();
    }

    let output = child.wait_with_output().expect("Failed to wait on child");
    assert!(output.status.success());
    assert_eq!(
        std::str::from_utf8(&output.stdout).unwrap(),
        "\nval = 1\n\nval = 2\n"
    );

    // Test 4: --help exits 0 and prints usage
    let output = Command::new(bin_path)
        .arg("--help")
        .output()
        .expect("Failed to run noco --help");
    assert!(output.status.success());
    let stdout = std::str::from_utf8(&output.stdout).unwrap();
    assert!(stdout.contains("USAGE:"));
    assert!(stdout.contains("noco"));

    // Test 5: --version exits 0 and prints version
    let output = Command::new(bin_path)
        .arg("--version")
        .output()
        .expect("Failed to run noco --version");
    assert!(output.status.success());
    let stdout = std::str::from_utf8(&output.stdout).unwrap();
    assert!(stdout.contains(concat!("noco ", env!("CARGO_PKG_VERSION"))));

    // Test 6: Invalid flag exits 1
    let output = Command::new(bin_path)
        .arg("--bogus-flag")
        .output()
        .expect("Failed to run noco with bogus flag");
    assert!(!output.status.success());

    // Test 7: -r / --remove-empty explicitly removes empty lines
    let mut child = Command::new(bin_path)
        .args(["-r", "-c", "#"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("Failed to spawn noco binary");
    {
        let stdin = child.stdin.as_mut().expect("Failed to open stdin");
        stdin.write_all(b"# comm\ncode\n   \n").unwrap();
    }
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    assert_eq!(std::str::from_utf8(&output.stdout).unwrap(), "code\n");

    // Test 8: Delimiter containing newline is rejected with exit code 1
    let output = Command::new(bin_path)
        .args(["-c", "foo\nbar"])
        .output()
        .expect("Failed to run noco");
    assert_eq!(output.status.code(), Some(1));
    let stderr = std::str::from_utf8(&output.stderr).unwrap();
    assert!(stderr.contains("cannot contain newline characters"));

    // Test 9: Extra unexpected argument is rejected with exit code 1
    let output = Command::new(bin_path)
        .args(["#", "extra_file.txt"])
        .output()
        .expect("Failed to run noco");
    assert_eq!(output.status.code(), Some(1));
    let stderr = std::str::from_utf8(&output.stderr).unwrap();
    assert!(stderr.contains("unexpected argument"));

    // Test 10: High-volume 10 MB streaming pipeline test
    let mut child = Command::new(bin_path)
        .args(["-c", "//", "-k"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("Failed to spawn noco binary");

    let mut stdin = child.stdin.take().expect("Failed to open stdin");
    let writer_handle = std::thread::spawn(move || {
        let line = b"let data_val = 12345; // some inline comment\n";
        for _ in 0..100_000 {
            stdin.write_all(line).unwrap();
        }
    });

    let output = child.wait_with_output().unwrap();
    writer_handle.join().unwrap();
    assert!(output.status.success());
    assert_eq!(
        output.stdout.len(),
        100_000 * "let data_val = 12345;\n".len()
    );
}

#[test]
fn test_block_comment_api_and_cli_pipeline() {
    let bin_path = env!("CARGO_BIN_EXE_noco");

    // 1. API: block-only + chunked streaming across all 3 empty-line modes.
    let input = b"#include <stdio.h>\n\n/* header\n   line 2 */\n\nint /* t */ x = 1;\n";
    let blk = BlockDelimiter {
        open: b"/*",
        close: b"*/",
        nested: false,
    };
    for (mode, expected) in [
        (
            EmptyLineMode::Remove,
            &b"#include <stdio.h>\nint  x = 1;\n"[..],
        ),
        (
            EmptyLineMode::Keep,
            &b"#include <stdio.h>\n\n\nint  x = 1;\n"[..],
        ),
        (
            EmptyLineMode::Squeeze,
            &b"#include <stdio.h>\n\nint  x = 1;\n"[..],
        ),
    ] {
        for cs in [1, 3, 17, 1024] {
            let mut stripper = CommentStripper::with_block(None, blk, mode);
            let mut out = Vec::new();
            let mut buf = Vec::new();
            let mut pos = 0;
            while pos < input.len() {
                let end = (pos + cs).min(input.len());
                buf.extend_from_slice(&input[pos..end]);
                pos = end;
                let consumed = stripper.process_chunk(&buf, pos == input.len(), &mut out);
                buf.drain(..consumed);
            }
            if !buf.is_empty() {
                let consumed = stripper.process_chunk(&buf, true, &mut out);
                assert_eq!(consumed, buf.len());
            } else {
                let _ = stripper.process_chunk(&[], true, &mut out);
            }
            assert_eq!(out, expected, "mode={mode:?}, cs={cs}");
        }
    }

    // 2. CLI: block-only (-b '/*' '*/') preserves `#include`.
    let mut child = Command::new(bin_path)
        .args(["-b", "/*", "*/"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("Failed to spawn noco");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(b"#include <stdio.h>\n/* multi\nline */\nint main() { return 0; }\n")
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    assert_eq!(
        std::str::from_utf8(&out.stdout).unwrap(),
        "#include <stdio.h>\nint main() { return 0; }\n"
    );

    // 3. CLI: HTML dash-prefixed delimiters (-b '<!--' '-->').
    let mut child = Command::new(bin_path)
        .args(["-b", "<!--", "-->"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("Failed to spawn noco");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(b"<div>\n<!-- hidden\ncomment -->\n<p>hi</p>\n</div>\n")
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    assert_eq!(
        std::str::from_utf8(&out.stdout).unwrap(),
        "<div>\n<p>hi</p>\n</div>\n"
    );

    // 4. CLI: combined line + nested block comments (-c '//' -b '/*' '*/' --nested -k).
    let mut child = Command::new(bin_path)
        .args(["-c", "//", "-b", "/*", "*/", "--nested", "-k"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("Failed to spawn noco");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(b"// line\n\n/* outer /* inner */ outer */\nfn main() {}\n")
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    assert_eq!(
        std::str::from_utf8(&out.stdout).unwrap(),
        "\n\nfn main() {}\n"
    );

    // 5. CLI validation errors.
    for bad_args in [
        &["-b", "/*"][..],
        &["--nested"][..],
        &["-b", "\"\"\"", "\"\"\"", "--nested"][..],
        &["#", "file.txt"][..],
    ] {
        let out = Command::new(bin_path).args(bad_args).output().unwrap();
        assert_eq!(out.status.code(), Some(1), "args={bad_args:?}");
    }
}

#[test]
fn test_cli_keep_comments_pipeline() {
    let bin_path = env!("CARGO_BIN_EXE_noco");
    let input = b"# Heading\r\n\r\n   \t\r\n// comment\n\n\n/* block */\n\n";

    // 1. --keep-comments -s: squeezes blank lines, keeps all comments, no stderr warning.
    let mut child = Command::new(bin_path)
        .args(["--keep-comments", "-s"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("Failed to spawn noco");
    child.stdin.as_mut().unwrap().write_all(input).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    assert!(out.stderr.is_empty());
    assert_eq!(
        std::str::from_utf8(&out.stdout).unwrap(),
        "# Heading\n\n// comment\n\n/* block */\n\n"
    );

    // 2. --keep-comments (default -r): removes all blank lines, keeps all comments, no stderr warning.
    let mut child = Command::new(bin_path)
        .arg("--keep-comments")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("Failed to spawn noco");
    child.stdin.as_mut().unwrap().write_all(input).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    assert!(out.stderr.is_empty());
    assert_eq!(
        std::str::from_utf8(&out.stdout).unwrap(),
        "# Heading\n// comment\n/* block */\n"
    );

    // 3. --keep-comments -k: allowed with stderr warning, normalizes CRLF and trailing newline.
    let mut child = Command::new(bin_path)
        .args(["--keep-comments", "-k"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("Failed to spawn noco");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(b"# Heading\r\n\r\n// comment")
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    assert_eq!(
        std::str::from_utf8(&out.stdout).unwrap(),
        "# Heading\n\n// comment\n"
    );
    let stderr = std::str::from_utf8(&out.stderr).unwrap();
    assert!(stderr.contains("Warning:"));

    // 4. --keep-comments -k -s: last empty-line flag wins, so no warning on stderr.
    let mut child = Command::new(bin_path)
        .args(["--keep-comments", "-k", "-s"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("Failed to spawn noco");
    child.stdin.as_mut().unwrap().write_all(input).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    assert!(out.stderr.is_empty());
    assert_eq!(
        std::str::from_utf8(&out.stdout).unwrap(),
        "# Heading\n\n// comment\n\n/* block */\n\n"
    );

    // 5. Conflicting flags exit with code 1 and descriptive stderr.
    for bad_args in [
        &["--keep-comments", "-c", "//"][..],
        &["--keep-comments", "//"][..],
        &["--keep-comments", "-b", "/*", "*/"][..],
        &["--keep-comments", "--nested"][..],
    ] {
        let out = Command::new(bin_path).args(bad_args).output().unwrap();
        assert_eq!(out.status.code(), Some(1), "args={bad_args:?}");
        let stderr = std::str::from_utf8(&out.stderr).unwrap();
        assert!(
            stderr.contains("--keep-comments"),
            "unexpected stderr for {bad_args:?}: {stderr}"
        );
    }
}
