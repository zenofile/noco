// SPDX-License-Identifier: MIT

//! Zero-dependency command-line argument parser.

pub use crate::engine::EmptyLineMode;
use std::ffi::OsString;
use std::io::Write;
use std::process;

const HELP_TEXT: &str = "\
noco - Ultra-high-performance streaming comment stripper

USAGE:
    noco [OPTIONS] [DELIMITER]

ARGS:
    <DELIMITER>                  Line-comment string to strip (default: '#' unless -b or
                                 --keep-comments is set). Can be single or multi-character
                                 (e.g. '#', '//', '--').

OPTIONS:
    -c, --comment <DELIMITER>    Set line-comment delimiter (default: '#' unless -b or
                                 --keep-comments is set)
    -b, --block <OPEN> <CLOSE>   Strip multi-line block comments from <OPEN> through <CLOSE>.
                                 Disables the default '#' line comment unless -c or <DELIMITER>
                                 is also specified.
        --nested                 Allow nested block comments (requires -b/--block, OPEN != CLOSE)
        --keep-comments          Keep all comments intact and only process blank lines
    -r, --remove-empty           Remove empty/blank lines (default)
    -k, --keep-empty             Keep empty/blank lines (preserves line count)
    -s, --squeeze-empty          Collapse multiple consecutive blank lines into one
    -h, --help                   Print help information
    -V, --version                Print version information

NOTES:
    Reads text from STDIN and writes stripped output to STDOUT.
    By default, empty and whitespace-only lines (including lines that become empty
    after comment removal) are removed. Block comments are completely erased in all
    empty-line modes without emitting blank lines for internal newlines.
";

/// Multi-line block comment configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockComment {
    /// Opening delimiter bytes (e.g. `b"/*"`).
    pub open: Vec<u8>,
    /// Closing delimiter bytes (e.g. `b"*/"`).
    pub close: Vec<u8>,
    /// Whether nested block comments are tracked (`--nested`).
    pub nested: bool,
}

/// Parsed CLI configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    /// Line-comment delimiter (`Some(b"#")` by default when `block` is `None` and
    /// `--keep-comments` is not set; `None` when `-b`/`--block` is given without `-c`
    /// or a positional delimiter, or when `--keep-comments` is set).
    pub delimiter: Option<Vec<u8>>,
    /// Optional multi-line block comment configuration (`-b`/`--block <OPEN> <CLOSE>`).
    pub block: Option<BlockComment>,
    /// Empty line handling mode.
    pub empty_mode: EmptyLineMode,
}

impl Config {
    /// Returns `true` if comment stripping is disabled (`--keep-comments`).
    #[must_use]
    pub const fn keeps_comments(&self) -> bool {
        self.delimiter.is_none() && self.block.is_none()
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            delimiter: Some(b"#".to_vec()),
            block: None,
            empty_mode: EmptyLineMode::Remove,
        }
    }
}

/// Argument parsing error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseError {
    HelpRequested,
    VersionRequested,
    MissingOptionValue(String),
    UnrecognizedOption(String),
    UnexpectedArgument(String),
    EmptyDelimiter,
    InvalidDelimiter(String),
    ConflictingOptions(String),
    NonUtf8Argument,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::HelpRequested => write!(f, "Help requested"),
            Self::VersionRequested => write!(f, "Version requested"),
            Self::MissingOptionValue(opt) => {
                write!(f, "option '{opt}' requires an argument")
            }
            Self::UnrecognizedOption(opt) => write!(f, "unrecognized option '{opt}'"),
            Self::UnexpectedArgument(arg) => write!(f, "unexpected argument '{arg}'"),
            Self::EmptyDelimiter => write!(f, "comment delimiter cannot be empty"),
            Self::InvalidDelimiter(msg) => write!(f, "invalid delimiter: {msg}"),
            Self::ConflictingOptions(msg) => write!(f, "{msg}"),
            Self::NonUtf8Argument => write!(f, "non-utf8 argument provided"),
        }
    }
}

impl std::error::Error for ParseError {}

#[must_use]
pub fn parse_args() -> Config {
    parse_args_from(std::env::args_os().skip(1))
}

pub fn parse_args_from<I>(args: I) -> Config
where
    I: IntoIterator<Item = OsString>,
{
    match try_parse_args_from(args) {
        Ok(config) => config,
        Err(ParseError::HelpRequested) => {
            print_help();
            process::exit(0);
        }
        Err(ParseError::VersionRequested) => {
            write_stdout(concat!("noco ", env!("CARGO_PKG_VERSION"), "\n").as_bytes());
            process::exit(0);
        }
        Err(err) => {
            eprintln!("Error: {err}");
            if matches!(err, ParseError::UnrecognizedOption(_)) {
                eprintln!("Try 'noco --help' for more information.");
            }
            process::exit(1);
        }
    }
}

/// Parse command-line arguments without exiting on errors or help/version flags.
///
/// # Errors
/// Returns `ParseError` if an invalid option, missing argument, or malformed delimiter is encountered.
pub fn try_parse_args_from<I>(args: I) -> Result<Config, ParseError>
where
    I: IntoIterator<Item = OsString>,
{
    let mut delimiter: Option<Vec<u8>> = None;
    let mut delim_explicit = false;
    let mut block_pair: Option<(Vec<u8>, Vec<u8>)> = None;
    let mut nested = false;
    let mut keep_comments = false;
    let mut empty_mode = EmptyLineMode::Remove;
    let mut iter = args.into_iter();

    while let Some(arg) = iter.next() {
        let Some(arg_str) = arg.to_str() else {
            parse_non_utf8_arg(arg, &mut delimiter, &mut delim_explicit)?;
            continue;
        };

        if let Some(val) = arg_str
            .strip_prefix("--comment=")
            .or_else(|| arg_str.strip_prefix("-c="))
        {
            delimiter = Some(val.as_bytes().to_vec());
            delim_explicit = true;
            continue;
        }

        match arg_str {
            "-h" | "--help" => return Err(ParseError::HelpRequested),
            "-v" | "-V" | "--version" => return Err(ParseError::VersionRequested),
            "-k" | "--keep-empty" => empty_mode = EmptyLineMode::Keep,
            "-r" | "--remove-empty" => empty_mode = EmptyLineMode::Remove,
            "-s" | "--squeeze-empty" | "--collapse-empty" => {
                empty_mode = EmptyLineMode::Squeeze;
            }
            "-c" | "--comment" => {
                let Some(val) = iter.next() else {
                    return Err(ParseError::MissingOptionValue(arg_str.to_string()));
                };
                delimiter = Some(os_to_bytes(val)?);
                delim_explicit = true;
            }
            "-b" | "--block" => {
                let Some(open_os) = iter.next() else {
                    return Err(ParseError::MissingOptionValue(arg_str.to_string()));
                };
                let Some(close_os) = iter.next() else {
                    return Err(ParseError::MissingOptionValue(arg_str.to_string()));
                };
                let open = os_to_bytes(open_os)?;
                let close = os_to_bytes(close_os)?;
                block_pair = Some((open, close));
            }
            "--nested" => nested = true,
            "--keep-comments" => keep_comments = true,
            "--" => {
                // End of options; remaining argument is positional delimiter.
                if let Some(val) = iter.next() {
                    if delim_explicit {
                        return Err(ParseError::UnexpectedArgument(
                            val.to_string_lossy().into_owned(),
                        ));
                    }
                    delimiter = Some(os_to_bytes(val)?);
                    delim_explicit = true;
                }
                if let Some(extra) = iter.next() {
                    return Err(ParseError::UnexpectedArgument(
                        extra.to_string_lossy().into_owned(),
                    ));
                }
                break;
            }
            s if s.starts_with('-') && s != "-" => {
                return Err(ParseError::UnrecognizedOption(s.to_string()));
            }
            _ => {
                if delim_explicit {
                    return Err(ParseError::UnexpectedArgument(arg_str.to_string()));
                }
                delimiter = Some(os_to_bytes(arg)?);
                delim_explicit = true;
            }
        }
    }

    if !keep_comments && block_pair.is_none() && !delim_explicit {
        delimiter = Some(b"#".to_vec());
    }

    validate_config(delimiter, block_pair, nested, keep_comments, empty_mode)
}

#[cfg(unix)]
fn parse_non_utf8_arg(
    arg: OsString,
    delimiter: &mut Option<Vec<u8>>,
    delim_explicit: &mut bool,
) -> Result<(), ParseError> {
    use std::os::unix::ffi::OsStrExt;
    let raw = arg.as_bytes();
    if let Some(val) = raw
        .strip_prefix(b"--comment=")
        .or_else(|| raw.strip_prefix(b"-c="))
    {
        *delimiter = Some(val.to_vec());
        *delim_explicit = true;
        return Ok(());
    }
    if raw.starts_with(b"-") && raw != b"-" {
        return Err(ParseError::UnrecognizedOption(
            arg.to_string_lossy().into_owned(),
        ));
    }
    if *delim_explicit {
        return Err(ParseError::UnexpectedArgument(
            arg.to_string_lossy().into_owned(),
        ));
    }
    *delimiter = Some(os_to_bytes(arg)?);
    *delim_explicit = true;
    Ok(())
}

#[cfg(not(unix))]
fn parse_non_utf8_arg(
    _arg: OsString,
    _delimiter: &mut Option<Vec<u8>>,
    _delim_explicit: &mut bool,
) -> Result<(), ParseError> {
    Err(ParseError::NonUtf8Argument)
}

fn validate_config(
    delimiter: Option<Vec<u8>>,
    block_pair: Option<(Vec<u8>, Vec<u8>)>,
    nested: bool,
    keep_comments: bool,
    empty_mode: EmptyLineMode,
) -> Result<Config, ParseError> {
    if keep_comments {
        if delimiter.is_some() {
            return Err(ParseError::ConflictingOptions(
                "--keep-comments cannot be used with a line-comment delimiter".to_string(),
            ));
        }
        if block_pair.is_some() {
            return Err(ParseError::ConflictingOptions(
                "--keep-comments cannot be used with -b/--block".to_string(),
            ));
        }
        if nested {
            return Err(ParseError::ConflictingOptions(
                "--keep-comments cannot be used with --nested".to_string(),
            ));
        }
    }

    if let Some(ref delim) = delimiter {
        if delim.is_empty() {
            return Err(ParseError::EmptyDelimiter);
        }
        if delim.contains(&b'\n') || delim.contains(&b'\r') {
            return Err(ParseError::InvalidDelimiter(
                "comment delimiter cannot contain newline characters".to_string(),
            ));
        }
    }

    let block = match block_pair {
        None => {
            if nested {
                return Err(ParseError::InvalidDelimiter(
                    "--nested requires -b/--block".to_string(),
                ));
            }
            None
        }
        Some((open, close)) => {
            if open.is_empty() || close.is_empty() {
                return Err(ParseError::EmptyDelimiter);
            }
            if open.contains(&b'\n')
                || open.contains(&b'\r')
                || close.contains(&b'\n')
                || close.contains(&b'\r')
            {
                return Err(ParseError::InvalidDelimiter(
                    "block comment delimiter cannot contain newline characters".to_string(),
                ));
            }
            if nested && open == close {
                return Err(ParseError::InvalidDelimiter(
                    "nested block comments require distinct opening and closing delimiters"
                        .to_string(),
                ));
            }
            if delimiter.as_deref() == Some(open.as_slice()) {
                return Err(ParseError::InvalidDelimiter(
                    "line comment delimiter and block opening delimiter cannot be identical"
                        .to_string(),
                ));
            }
            Some(BlockComment {
                open,
                close,
                nested,
            })
        }
    };

    Ok(Config {
        delimiter,
        block,
        empty_mode,
    })
}

#[cfg_attr(unix, allow(clippy::unnecessary_wraps))]
fn os_to_bytes(os: OsString) -> Result<Vec<u8>, ParseError> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStringExt;
        Ok(os.into_vec())
    }
    #[cfg(not(unix))]
    {
        os.into_string()
            .map(String::into_bytes)
            .map_err(|_| ParseError::NonUtf8Argument)
    }
}

fn write_stdout(bytes: &[u8]) {
    let mut stdout = std::io::stdout().lock();
    if let Err(err) = stdout.write_all(bytes)
        && err.kind() != std::io::ErrorKind::BrokenPipe
    {
        let _ = writeln!(std::io::stderr(), "Error: {err}");
        process::exit(1);
    }
}

pub fn print_help() {
    write_stdout(HELP_TEXT.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_args() {
        let config = parse_args_from(Vec::<OsString>::new());
        assert_eq!(config.delimiter.as_deref(), Some(b"#".as_slice()));
        assert_eq!(config.block, None);
        assert_eq!(config.empty_mode, EmptyLineMode::Remove);
    }

    #[test]
    fn test_positional_delimiter() {
        let config = parse_args_from(vec![OsString::from("//")]);
        assert_eq!(config.delimiter.as_deref(), Some(b"//".as_slice()));
        assert_eq!(config.block, None);
        assert_eq!(config.empty_mode, EmptyLineMode::Remove);
    }

    #[test]
    fn test_flag_delimiter() {
        let config = parse_args_from(vec![OsString::from("-c"), OsString::from("--")]);
        assert_eq!(config.delimiter.as_deref(), Some(b"--".as_slice()));
    }

    #[test]
    fn test_flag_delimiter_equals() {
        let config = parse_args_from(vec![OsString::from("--comment=//")]);
        assert_eq!(config.delimiter.as_deref(), Some(b"//".as_slice()));

        let config2 = parse_args_from(vec![OsString::from("-c=--")]);
        assert_eq!(config2.delimiter.as_deref(), Some(b"--".as_slice()));
    }

    #[test]
    fn test_keep_empty() {
        let config = parse_args_from(vec![OsString::from("-k")]);
        assert_eq!(config.empty_mode, EmptyLineMode::Keep);
    }

    #[test]
    fn test_remove_empty_flag() {
        let config = parse_args_from(vec![OsString::from("-k"), OsString::from("-r")]);
        assert_eq!(config.empty_mode, EmptyLineMode::Remove);
    }

    #[test]
    fn test_squeeze_empty() {
        let config = parse_args_from(vec![OsString::from("-s")]);
        assert_eq!(config.empty_mode, EmptyLineMode::Squeeze);
    }

    #[test]
    fn test_double_dash_separator() {
        let config = parse_args_from(vec![OsString::from("--"), OsString::from("-not-a-flag")]);
        assert_eq!(config.delimiter.as_deref(), Some(b"-not-a-flag".as_slice()));
    }

    #[test]
    fn test_empty_delimiter() {
        let res = try_parse_args_from(vec![OsString::from("-c"), OsString::from("")]);
        assert_eq!(res, Err(ParseError::EmptyDelimiter));
    }

    #[test]
    fn test_delimiter_with_newlines_rejected() {
        let res = try_parse_args_from(vec![OsString::from("-c"), OsString::from("a\nb")]);
        assert!(matches!(res, Err(ParseError::InvalidDelimiter(_))));

        let res2 = try_parse_args_from(vec![OsString::from("a\rb")]);
        assert!(matches!(res2, Err(ParseError::InvalidDelimiter(_))));
    }

    #[test]
    fn test_missing_option_value() {
        let res = try_parse_args_from(vec![OsString::from("-c")]);
        assert_eq!(res, Err(ParseError::MissingOptionValue("-c".to_string())));
    }

    #[test]
    fn test_unrecognized_option() {
        let res = try_parse_args_from(vec![OsString::from("--unknown")]);
        assert_eq!(
            res,
            Err(ParseError::UnrecognizedOption("--unknown".to_string()))
        );
    }

    #[test]
    fn test_unexpected_positional_argument() {
        let res = try_parse_args_from(vec![OsString::from("//"), OsString::from("extra_arg.txt")]);
        assert_eq!(
            res,
            Err(ParseError::UnexpectedArgument("extra_arg.txt".to_string()))
        );

        let res2 = try_parse_args_from(vec![
            OsString::from("-c"),
            OsString::from("//"),
            OsString::from("file.txt"),
        ]);
        assert_eq!(
            res2,
            Err(ParseError::UnexpectedArgument("file.txt".to_string()))
        );
    }

    #[test]
    fn test_help_and_version() {
        assert_eq!(
            try_parse_args_from(vec![OsString::from("-h")]),
            Err(ParseError::HelpRequested)
        );
        assert_eq!(
            try_parse_args_from(vec![OsString::from("--version")]),
            Err(ParseError::VersionRequested)
        );
    }

    #[cfg(unix)]
    #[test]
    fn test_unix_non_utf8_options_and_delimiters() {
        use std::os::unix::ffi::OsStringExt;

        let raw_eq_long = OsString::from_vec(b"--comment=\xFF\xFE".to_vec());
        let cfg = try_parse_args_from([raw_eq_long]).unwrap();
        assert_eq!(cfg.delimiter.as_deref(), Some(b"\xFF\xFE".as_slice()));

        let raw_eq_short = OsString::from_vec(b"-c=\x80!".to_vec());
        let cfg = try_parse_args_from([raw_eq_short]).unwrap();
        assert_eq!(cfg.delimiter.as_deref(), Some(b"\x80!".as_slice()));

        let raw_flag_val = OsString::from_vec(b"\xAB\xCD".to_vec());
        let cfg = try_parse_args_from([OsString::from("-c"), raw_flag_val]).unwrap();
        assert_eq!(cfg.delimiter.as_deref(), Some(b"\xAB\xCD".as_slice()));

        let raw_after_dd = OsString::from_vec(b"-\xFF".to_vec());
        let cfg = try_parse_args_from([OsString::from("--"), raw_after_dd]).unwrap();
        assert_eq!(cfg.delimiter.as_deref(), Some(b"-\xFF".as_slice()));

        let raw_open = OsString::from_vec(b"\xF0\x01".to_vec());
        let raw_close = OsString::from_vec(b"\x02\xF1".to_vec());
        let cfg = try_parse_args_from([OsString::from("-b"), raw_open, raw_close]).unwrap();
        assert_eq!(cfg.delimiter, None);
        assert_eq!(
            cfg.block,
            Some(BlockComment {
                open: b"\xF0\x01".to_vec(),
                close: b"\x02\xF1".to_vec(),
                nested: false,
            })
        );

        // Unknown option containing non-UTF-8 bytes must fail as UnrecognizedOption,
        // not silently become a positional delimiter.
        let raw_unknown = OsString::from_vec(b"--bogus=\xFF".to_vec());
        assert!(matches!(
            try_parse_args_from([raw_unknown]),
            Err(ParseError::UnrecognizedOption(_))
        ));
    }

    #[test]
    fn test_block_only_disables_default_line_delimiter() {
        let cfg = parse_args_from(vec![
            OsString::from("-b"),
            OsString::from("/*"),
            OsString::from("*/"),
        ]);
        assert_eq!(cfg.delimiter, None);
        assert_eq!(
            cfg.block,
            Some(BlockComment {
                open: b"/*".to_vec(),
                close: b"*/".to_vec(),
                nested: false,
            })
        );
    }

    #[test]
    fn test_block_dash_prefixed_delimiters() {
        let cfg = parse_args_from(vec![
            OsString::from("--block"),
            OsString::from("<!--"),
            OsString::from("-->"),
        ]);
        assert_eq!(cfg.delimiter, None);
        assert_eq!(
            cfg.block,
            Some(BlockComment {
                open: b"<!--".to_vec(),
                close: b"-->".to_vec(),
                nested: false,
            })
        );
    }

    #[test]
    fn test_block_combined_with_line_delimiter() {
        let cfg1 = parse_args_from(vec![
            OsString::from("-c"),
            OsString::from("//"),
            OsString::from("-b"),
            OsString::from("/*"),
            OsString::from("*/"),
        ]);
        assert_eq!(cfg1.delimiter.as_deref(), Some(b"//".as_slice()));
        assert_eq!(
            cfg1.block,
            Some(BlockComment {
                open: b"/*".to_vec(),
                close: b"*/".to_vec(),
                nested: false,
            })
        );

        let cfg2 = parse_args_from(vec![
            OsString::from("-b"),
            OsString::from("/*"),
            OsString::from("*/"),
            OsString::from("//"),
        ]);
        assert_eq!(cfg1, cfg2);
    }

    #[test]
    fn test_block_nested_and_identical_delimiters() {
        let cfg = parse_args_from(vec![
            OsString::from("-b"),
            OsString::from("/*"),
            OsString::from("*/"),
            OsString::from("--nested"),
        ]);
        assert!(cfg.block.unwrap().nested);

        // Non-nested allows open == close (e.g. Python triple quotes).
        let cfg_same = parse_args_from(vec![
            OsString::from("-b"),
            OsString::from("\"\"\""),
            OsString::from("\"\"\""),
        ]);
        assert_eq!(cfg_same.block.as_ref().unwrap().open, b"\"\"\"");
        assert_eq!(cfg_same.block.as_ref().unwrap().close, b"\"\"\"");
    }

    #[test]
    fn test_block_validation_errors() {
        // Missing open or close.
        assert_eq!(
            try_parse_args_from(vec![OsString::from("-b")]),
            Err(ParseError::MissingOptionValue("-b".to_string()))
        );
        assert_eq!(
            try_parse_args_from(vec![OsString::from("--block"), OsString::from("/*")]),
            Err(ParseError::MissingOptionValue("--block".to_string()))
        );
        // Empty open or close.
        assert_eq!(
            try_parse_args_from(vec![
                OsString::from("-b"),
                OsString::from(""),
                OsString::from("*/"),
            ]),
            Err(ParseError::EmptyDelimiter)
        );
        assert_eq!(
            try_parse_args_from(vec![
                OsString::from("-b"),
                OsString::from("/*"),
                OsString::from(""),
            ]),
            Err(ParseError::EmptyDelimiter)
        );
        // Newlines in open or close.
        assert!(matches!(
            try_parse_args_from(vec![
                OsString::from("-b"),
                OsString::from("/\n*"),
                OsString::from("*/"),
            ]),
            Err(ParseError::InvalidDelimiter(_))
        ));
        assert!(matches!(
            try_parse_args_from(vec![
                OsString::from("-b"),
                OsString::from("/*"),
                OsString::from("*\r/"),
            ]),
            Err(ParseError::InvalidDelimiter(_))
        ));
        // --nested without -b.
        assert!(matches!(
            try_parse_args_from(vec![OsString::from("--nested")]),
            Err(ParseError::InvalidDelimiter(_))
        ));
        // --nested with open == close.
        assert!(matches!(
            try_parse_args_from(vec![
                OsString::from("-b"),
                OsString::from("\"\"\""),
                OsString::from("\"\"\""),
                OsString::from("--nested"),
            ]),
            Err(ParseError::InvalidDelimiter(_))
        ));
        // line delimiter == block open.
        assert!(matches!(
            try_parse_args_from(vec![
                OsString::from("-c"),
                OsString::from("/*"),
                OsString::from("-b"),
                OsString::from("/*"),
                OsString::from("*/"),
            ]),
            Err(ParseError::InvalidDelimiter(_))
        ));
    }

    #[test]
    fn test_keep_comments_flag_and_modes() {
        let cfg = parse_args_from(vec![OsString::from("--keep-comments")]);
        assert_eq!(cfg.delimiter, None);
        assert_eq!(cfg.block, None);
        assert_eq!(cfg.empty_mode, EmptyLineMode::Remove);
        assert!(cfg.keeps_comments());

        let cfg_squeeze = parse_args_from(vec![
            OsString::from("--keep-comments"),
            OsString::from("-s"),
        ]);
        assert!(cfg_squeeze.keeps_comments());
        assert_eq!(cfg_squeeze.empty_mode, EmptyLineMode::Squeeze);

        let cfg_remove = parse_args_from(vec![
            OsString::from("-r"),
            OsString::from("--keep-comments"),
        ]);
        assert!(cfg_remove.keeps_comments());
        assert_eq!(cfg_remove.empty_mode, EmptyLineMode::Remove);

        let cfg_keep = parse_args_from(vec![
            OsString::from("--keep-comments"),
            OsString::from("-k"),
        ]);
        assert!(cfg_keep.keeps_comments());
        assert_eq!(cfg_keep.empty_mode, EmptyLineMode::Keep);
    }

    #[test]
    fn test_keep_comments_conflicts() {
        for args in [
            vec![
                OsString::from("--keep-comments"),
                OsString::from("-c"),
                OsString::from("//"),
            ],
            vec![OsString::from("--keep-comments"), OsString::from("-c=")],
            vec![OsString::from("--keep-comments"), OsString::from("//")],
            vec![
                OsString::from("--keep-comments"),
                OsString::from("--"),
                OsString::from("//"),
            ],
            vec![
                OsString::from("--keep-comments"),
                OsString::from("-b"),
                OsString::from("/*"),
                OsString::from("*/"),
            ],
            vec![
                OsString::from("--keep-comments"),
                OsString::from("--nested"),
            ],
        ] {
            assert!(
                matches!(
                    try_parse_args_from(args.clone()),
                    Err(ParseError::ConflictingOptions(_))
                ),
                "expected ConflictingOptions for {args:?}"
            );
        }

        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            let raw = OsString::from_vec(b"\xFF\xFE".to_vec());
            assert!(matches!(
                try_parse_args_from([OsString::from("--keep-comments"), raw]),
                Err(ParseError::ConflictingOptions(_))
            ));
        }
    }
}
