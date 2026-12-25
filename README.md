# noco (no-comment)

> **Ultra-high-performance, zero-dependency streaming comment stripper in Rust.**

`noco` reads text from `stdin`, strips line comments (`#`, `//`, `--`, `###`) and optional multi-line block comments (`/* ... */`, `<!-- ... -->`, `--[[ ... ]]`, with opt-in `--nested` support), and streams clean output to `stdout` at multi-gigabyte-per-second throughput.

---

## Key Features

- **Blazing Fast Throughput**: Processes gigabytes of code per second using a 64-byte SIMD bitmask engine with target-specific dispatch (AVX-512 / AVX2 / SSE2 on `x86_64`, 64-byte NEON on `aarch64`, and portable SIMD fallback elsewhere).
- **Zero Dependencies**: No runtime or dev crates — instantaneous builds, compact binary size (~2.2 MiB unstripped release, ~2.1 MiB stripped), and instantaneous CLI startup.
- **Zero Allocations in Hot Loop**: Input and output arenas are allocated once at startup; streaming chunks are processed with zero per-line allocations.
- **Uninitialized Startup Arena**: Uses `Vec::with_capacity` + `spare_capacity_mut()` with nightly `read_buf` to read directly into uninitialized memory without zero-filling.
- **Configurable Delimiters**: Full support for single-byte delimiters (`#`, `;`, `%`), multi-byte line-comment delimiters (`//`, `--`, `###`, `REM`), and multi-line block comments (`-b`/`--block <OPEN> <CLOSE>`, with optional `--nested` tracking), either standalone or combined in a single pass.
- **Flexible Empty Line Modes**:
  - **Default (`-r` / `--remove-empty`)**: Strips empty or whitespace-only lines (including lines that become empty after removing comments).
  - **Squeeze (`-s` / `--squeeze-empty`)**: Collapses multiple consecutive blank lines into a single blank line.
  - **Keep (`-k` / `--keep-empty`)**: Preserves all blank lines and original line count intact.
- **Strict Quality Bar**: Passes Clippy with `all = "deny"` and strict `pedantic`, `nursery`, and `cargo` lints. All `unsafe` blocks are documented with explicit `// SAFETY:` invariants.

---

## Installation & Building

`noco` requires Rust nightly (`portable_simd`, `likely_unlikely`, `read_buf`, and `core_io_borrowed_buf`).

```bash
# Build optimized release binary
cargo build --release

# Run unit and integration tests
cargo test

# Run benchmarks
cargo bench
```

The resulting binary will be located at `target/release/noco`.

---

## Usage

```bash
noco [OPTIONS] [DELIMITER]
```

### Options

| Flag | Long Flag | Description | Default |
|:---|:---|:---|:---:|
| `-c <DELIM>` | `--comment <DELIM>` | Set line-comment delimiter (can also be passed as positional argument) | `#` (unless `-b` or `--keep-comments` is set) |
| `-b <OPEN> <CLOSE>` | `--block <OPEN> <CLOSE>` | Strip multi-line block comments from `<OPEN>` through `<CLOSE>` (disables default `#` unless `-c` is also set) | Disabled |
| | `--nested` | Allow nested block comments (requires `-b`/`--block`, `OPEN != CLOSE`) | Disabled |
| | `--keep-comments` | Keep all comments intact and only process blank lines | Disabled |
| `-k` | `--keep-empty` | Keep empty and blank lines intact | Disabled |
| `-s` | `--squeeze-empty` | Squeeze consecutive empty lines into a single blank line | Disabled |
| `-r` | `--remove-empty` | Remove blank lines (default behavior) | Enabled |
| `-h` | `--help` | Print help and exit | |
| `-V` | `--version` | Print version and exit | |

---

## Examples

### 1. Strip Python / Shell comments (`#`)
```bash
noco < script.py > clean.py
# or explicitly with delimiter
noco -c '#' < script.py > clean.py
```

### 2. Strip C / C++ / Rust / Go / Java comments (`//`)
```bash
noco -c '//' < main.rs > clean.rs
# or positional
noco '//' < main.rs > clean.rs
```

### 3. Squeeze consecutive empty lines into one
```bash
noco -s -c '//' < main.cpp > clean.cpp
```

### 4. Preserve line numbers (Keep empty lines)
```bash
noco -k -c '#' < config.yaml > clean.yaml
```

### 5. Multi-character delimiters (e.g. SQL `--` or Batch `REM`)
```bash
noco -c '--' < migration.sql > clean.sql
noco -c 'REM' < script.bat > clean.bat
```

### 6. Multi-line block comments (C / Rust / HTML / Nested)
```bash
# C block comments only (preserves `#include` lines)
noco -b '/*' '*/' < main.c > clean.c

# Combined C / Rust / JS line + block comments in a single pass
noco -c '//' -b '/*' '*/' < main.rs > clean.rs

# Nested Rust / Haskell block comments
noco -c '//' -b '/*' '*/' --nested < lib.rs > clean.rs

# HTML / XML block comments (dash-prefixed delimiters work directly)
noco -b '<!--' '-->' < index.html > clean.html
```

### 7. Squeeze or remove blank lines without stripping comments
```bash
# Collapse consecutive blank lines in Markdown (preserves `#` headings)
noco --keep-comments -s < README.md > clean.md

# Remove all blank lines without stripping comments
noco --keep-comments < notes.txt > compact.txt
```

---

## Performance & Benchmarks

Benchmarked on AMD Ryzen 9 7950X on `tmpfs` (RAM), pinned to a single core. The machine is shared, so the revisions alternate in repeated sessions and results are reported as medians: end-to-end runs used `hyperfine` with 10 warmups and 240 measured runs per command (6 sessions × 40 runs); microbenchmarks used the nightly `cargo bench` harness with 12–20 interleaved runs per revision. Parentheses show the p10–p90 range.

### End-to-End Streaming (`hyperfine`, 100 MiB Real-World Corpora)

| Scenario / Corpus (100 MiB) | Command | Median Wall Time (p10–p90) | Streaming Throughput |
|:---|:---|:---:|:---:|
| **Typical `#` Code** | `noco -c '#' < typical_hash.txt > /dev/null` | **16.78 ms** (16.54–17.06) | **6.25 GB/s** |
| **Typical `//` Code** | `noco -c '//' < typical_slash.txt > /dev/null` | **15.63 ms** (15.54–15.77) | **6.71 GB/s** |
| **Dense Comments `//`** | `noco -c '//' < dense_slash.txt > /dev/null` | **13.72 ms** (13.70–13.76) | **7.64 GB/s** |
| **Zero Comments (Remove)** | `noco -c '#' < no_comments.txt > /dev/null` | **10.55 ms** (10.53–11.00) | **9.94 GB/s** |
| **Zero Comments Fast-Path (Keep)** | `noco -k -c '#' < no_comments.txt > /dev/null` | **9.11 ms** (9.08–10.51) | **11.51 GB/s** |

### In-Memory Engine Microbenchmarks (`cargo bench`)

| Microbenchmark (1 MiB engine / 64 KiB SIMD) | Median Throughput | Notes |
|:---|:---:|:---|
| `bench_stripper_typical_code_1byte_remove` (`#`) | **11.57 GB/s** | Single-byte delimiter stripping |
| `bench_stripper_typical_code_remove` (`//`) | **11.78 GB/s** | 2-byte SIMD bitmask stripping |
| `bench_stripper_typical_code_squeeze` (`//`) | **12.09 GB/s** | O(1) skip of single `\n` blank lines |
| `bench_stripper_dense_comments_remove` (`//`) | **14.24 GB/s** | Block-local comment continuation |
| `bench_stripper_squeeze_empty` (`#`) | **14.39 GB/s** | Branchless `drop_mask` + `vpcompressb` compaction |
| `bench_stripper_no_comments_remove` (`#`) | **26.61 GB/s** | SWAR O(1) clean-block skip + bulk copy |
| `bench_stripper_no_comments_keep` (`#`) | **44.86 GB/s** | Single-pass check + bulk block copy |
| `bench_block_large_comments_keep` (`/* */`) | **61.65 GB/s** | Pure AVX2 SIMD `close.find_in_block` (zero newline work) |
| `bench_block_large_comments_remove` (`/* */`) | **61.23 GB/s** | Pure AVX2 SIMD `close.find_in_block` (zero newline work) |
| `bench_block_nested_comments_remove` (`--nested`) | **73.74 GB/s** | SIMD pivot-byte nested depth scanner |
| `bench_block_typical_c_rust_combined` (`//` + `/* */`) | **7.52 GB/s** | Single-pass combined line + block stripping |
| `bench_memchr_simd_1byte` | **167.18 GB/s** | 4× unrolled SIMD forward scan |
| `bench_memrchr_simd_1byte` | **171.11 GB/s** | 4× unrolled SIMD reverse scan |
| `bench_memchr2_simd_search` | **136.82 GB/s** | 4× unrolled dual-needle SIMD scan |
| `bench_memmem_simd_2byte` | **104.03 GB/s** | 4× unrolled 2-byte SIMD sequence scan |
| `bench_memmem_simd_multi` | **79.25 GB/s** | First/last-byte SIMD substring prefilter |

### Additional Workload Benchmarks (`cargo bench`)

| Microbenchmark | Median Throughput | What it exercises |
|:---|:---:|:---|
| `bench_stripper_clean_keep_line_2byte` (`//`) | **36.67 GB/s** | Clean-Keep fast path, 2-byte line delimiter |
| `bench_stripper_clean_keep_line_multibyte` (`<!--`) | **36.67 GB/s** | Clean-Keep fast path, multi-byte line delimiter |
| `bench_stripper_clean_keep_block` (`/* */`) | **36.60 GB/s** | Clean-Keep fast path, block comments |
| `bench_stream_typical_code_32k` / `64k` / `128k` / `256k` | **10.13 / 10.28 / 10.19 / 10.17 GB/s** | Streaming chunk loop, typical code |
| `bench_stream_dense_comments_32k` / `64k` / `128k` / `256k` | **11.85 / 11.89 / 11.99 / 11.95 GB/s** | Streaming chunk loop, dense comments |
| `bench_stream_small_typical_code_1k_chunks` | **8.79 GB/s** | Small 1 KiB chunks (latency) |
| `bench_stream_short_lines_remove` | **20.20 GB/s** | Short-line streaming |
| `bench_block_heavy_inline_comments_remove` | **1.97 GB/s** | Heavy inline block comments |
| `bench_block_crlf_combined_remove` | **6.36 GB/s** | Combined line/block comments with CRLF |
| `bench_stripper_crlf_typical_remove` | **8.43 GB/s** | Typical line comments with CRLF |

---

## Architecture & Optimizations

1. **Uninitialized Memory Arenas**:
   Input buffering uses `Vec::with_capacity` + `spare_capacity_mut()` with nightly `read_buf` (`BorrowedBuf`), eliminating startup zero-filling while keeping buffer management safe and concise.
2. **Multi-Architecture SIMD Bitmask Engine**:
   Processes input in 64-, 32-, or 16-byte blocks rather than scanning one line at a time:
   - **`x86` / `x86_64`**: Runtime dispatch selects `AVX-512BW + AVX-512VBMI2` (`vpcompressb` compaction), `AVX-512BW` (`u8x64`), `AVX2` (`u8x32` + `pshufb` compaction), or baseline `SSE2` (`u8x16`).
   - **`aarch64`**: Dedicated 64-byte `Neon64` backend packs 4×16-byte NEON masks into a `u64` via a 9-instruction `vandq_u8` + `vpaddq_u8` tree, with `vmaxvq_u32` early-out on sparse needles (delimiters and `\r`) and `vqtbl1_u8` compaction on dense empty-line runs; `simd.rs` uses 4× unrolled `Neon16` with `vshrn_n_u16` nibble extraction.
   - **Other targets**: Portable `std::simd::u8x16` fallback (automatically scalarized by LLVM when hardware SIMD is unavailable).
3. **SWAR Clean-Block Fast Path & Branchless Empty-Line Compaction**:
   Comment-free, CR-free blocks run a 64-bit carry-propagation check (`swar_blank_check`) across whitespace bits. Clean blocks (including single blank lines in `Squeeze` mode) are skipped in O(1); blocks with pure empty lines compute an exact `drop_mask` in 2–3 bitwise ops and compact them branchlessly via register-to-register `vpcompressb` (AVX-512VBMI2), `pshufb` (AVX2), or `vqtbl1_u8` (ARM64 NEON).
4. **Coalesced Run Copying & Fixed-Width Wild Copies**:
   Consecutive clean lines remain in a pending `[copy_start..line_start]` range and are flushed in a single copy only when a blank line, `\r\n`, comment, or chunk end breaks the run. Short flushes use single-instruction 16/32-byte wild copies (backed by a 64-byte output reservation slack) or overlapping small copies (`<= 64` bytes) to avoid `memcpy` call overhead.
5. **Compile-Time Mode & Delimiter Specialization**:
   `EmptyLineMode` (`Remove`, `Keep`, `Squeeze`) and delimiter strategy (`SingleDelim`, `TwoDelim`, `MultiDelim`) are monomorphized via traits and zero-sized markers, eliminating per-line mode branches and unused state tracking.
6. **Branch Prediction Hints (`std::hint`)**:
   Hot loops use `likely`, `unlikely`, and `cold_path` to keep EOF, CRLF, and incomplete-line boundary handling out of the primary instruction path.

---

## License

Licensed under the MIT License ([LICENSE](LICENSE) or https://opensource.org/licenses/MIT).
