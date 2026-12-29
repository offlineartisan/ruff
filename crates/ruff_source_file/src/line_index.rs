#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m128i, __m256i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_or_si128,
    _mm_set1_epi8, _mm_setzero_si128, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8,
    _mm256_or_si256, _mm256_set1_epi8, _mm256_setzero_si256,
};
use std::cell::Cell;
use std::fmt;
use std::fmt::{Debug, Formatter};
use std::num::{NonZeroUsize, ParseIntError};
use std::ops::Deref;
use std::str::FromStr;
use std::sync::Arc;

use crate::{LineColumn, SourceLocation};
use ruff_text_size::{TextLen, TextRange, TextSize};
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Index for fast [byte offset](TextSize) to [`LineColumn`] conversions.
///
/// Cloning a [`LineIndex`] is cheap because it only requires bumping a reference count.
#[derive(Clone, Eq, PartialEq)]
#[cfg_attr(feature = "get-size", derive(get_size2::GetSize))]
pub struct LineIndex {
    inner: Arc<LineIndexInner>,
}

#[derive(Eq, PartialEq)]
#[cfg_attr(feature = "get-size", derive(get_size2::GetSize))]
struct LineIndexInner {
    line_starts: Vec<TextSize>,
    kind: IndexKind,
}

impl LineIndex {
    /// Builds the [`LineIndex`] from the source text of a file.
    pub fn from_source_text(text: &str) -> Self {
        let mut line_starts: Vec<TextSize> = Vec::with_capacity(text.len() / 88);
        line_starts.push(TextSize::default());

        let bytes = text.as_bytes();

        assert!(u32::try_from(bytes.len()).is_ok());

        let has_non_ascii = scan_lines_and_ascii(bytes, &mut line_starts);

        let kind = if has_non_ascii {
            IndexKind::Utf8
        } else {
            IndexKind::Ascii
        };

        Self {
            inner: Arc::new(LineIndexInner { line_starts, kind }),
        }
    }

    fn kind(&self) -> IndexKind {
        self.inner.kind
    }

    /// Returns the line and column number for an UTF-8 byte offset.
    ///
    /// The `column` number is the nth-character of the line, except for the first line
    /// where it doesn't include the UTF-8 BOM marker at the start of the file.
    ///
    /// ### BOM handling
    ///
    /// For files starting with a UTF-8 BOM marker, the byte offsets
    /// in the range `0...3` are all mapped to line 0 and column 0.
    /// Because of this, the conversion isn't lossless.
    ///
    /// ## Examples
    ///
    /// ```
    /// # use ruff_text_size::TextSize;
    /// # use ruff_source_file::{LineIndex, OneIndexed, LineColumn};
    /// let source = format!("\u{FEFF}{}", "def a():\n    pass");
    /// let index = LineIndex::from_source_text(&source);
    ///
    /// // Before BOM, maps to after BOM
    /// assert_eq!(
    ///     index.line_column(TextSize::from(0), &source),
    ///     LineColumn { line: OneIndexed::from_zero_indexed(0), column: OneIndexed::from_zero_indexed(0) }
    /// );
    ///
    /// // After BOM, maps to after BOM
    /// assert_eq!(
    ///     index.line_column(TextSize::from(3), &source),
    ///     LineColumn { line: OneIndexed::from_zero_indexed(0), column: OneIndexed::from_zero_indexed(0) }
    /// );
    ///
    /// assert_eq!(
    ///     index.line_column(TextSize::from(7), &source),
    ///     LineColumn { line: OneIndexed::from_zero_indexed(0), column: OneIndexed::from_zero_indexed(4) }
    /// );
    /// assert_eq!(
    ///     index.line_column(TextSize::from(16), &source),
    ///     LineColumn { line: OneIndexed::from_zero_indexed(1), column: OneIndexed::from_zero_indexed(4) }
    /// );
    /// ```
    ///
    /// ## Panics
    ///
    /// If the byte offset isn't within the bounds of `content`.
    pub fn line_column(&self, offset: TextSize, content: &str) -> LineColumn {
        let location = self.source_location(offset, content, PositionEncoding::Utf32);

        // Don't count the BOM character as a column, but only on the first line.
        let column = if location.line.to_zero_indexed() == 0 && content.starts_with('\u{feff}') {
            location.character_offset.saturating_sub(1)
        } else {
            location.character_offset
        };

        LineColumn {
            line: location.line,
            column,
        }
    }

    /// Given a UTF-8 byte offset, returns the line and character offset according to the given encoding.
    ///
    /// ### BOM handling
    ///
    /// Unlike [`Self::line_column`], this method does not skip the BOM character at the start of the file.
    /// This allows for bidirectional mapping between [`SourceLocation`] and [`TextSize`] (see [`Self::offset`]).
    ///
    /// ## Examples
    ///
    /// ```
    /// # use ruff_text_size::TextSize;
    /// # use ruff_source_file::{LineIndex, OneIndexed, LineColumn, SourceLocation, PositionEncoding, Line};
    /// let source = format!("\u{FEFF}{}", "def a():\n    pass");
    /// let index = LineIndex::from_source_text(&source);
    ///
    /// // Before BOM, maps to character 0
    /// assert_eq!(
    ///     index.source_location(TextSize::from(0), &source, PositionEncoding::Utf32),
    ///     SourceLocation { line: OneIndexed::from_zero_indexed(0), character_offset: OneIndexed::from_zero_indexed(0) }
    /// );
    ///
    /// // After BOM, maps to after BOM
    /// assert_eq!(
    ///     index.source_location(TextSize::from(3), &source, PositionEncoding::Utf32),
    ///     SourceLocation { line: OneIndexed::from_zero_indexed(0), character_offset: OneIndexed::from_zero_indexed(1) }
    /// );
    ///
    /// assert_eq!(
    ///     index.source_location(TextSize::from(7), &source, PositionEncoding::Utf32),
    ///     SourceLocation { line: OneIndexed::from_zero_indexed(0), character_offset: OneIndexed::from_zero_indexed(5) }
    /// );
    /// assert_eq!(
    ///     index.source_location(TextSize::from(16), &source, PositionEncoding::Utf32),
    ///     SourceLocation { line: OneIndexed::from_zero_indexed(1), character_offset: OneIndexed::from_zero_indexed(4) }
    /// );
    /// ```
    ///
    /// ## Panics
    ///
    /// If the UTF-8 byte offset is out of bounds of `text`.
    pub fn source_location(
        &self,
        offset: TextSize,
        text: &str,
        encoding: PositionEncoding,
    ) -> SourceLocation {
        let line = self.line_index(offset);
        let line_start = self.line_start(line, text);

        let character_offset =
            self.characters_between(TextRange::new(line_start, offset), text, encoding);

        SourceLocation {
            line,
            character_offset: OneIndexed::from_zero_indexed(character_offset),
        }
    }

    fn characters_between(
        &self,
        range: TextRange,
        text: &str,
        encoding: PositionEncoding,
    ) -> usize {
        if self.is_ascii() {
            return (range.end() - range.start()).to_usize();
        }

        match encoding {
            PositionEncoding::Utf8 => (range.end() - range.start()).to_usize(),
            PositionEncoding::Utf16 => {
                let up_to_character = &text[range];
                up_to_character.encode_utf16().count()
            }
            PositionEncoding::Utf32 => {
                let up_to_character = &text[range];
                up_to_character.chars().count()
            }
        }
    }

    /// Return the number of lines in the source code.
    pub fn line_count(&self) -> usize {
        self.line_starts().len()
    }

    /// Returns `true` if the text only consists of ASCII characters
    fn is_ascii(&self) -> bool {
        self.kind().is_ascii()
    }

    /// Returns the row number for a given offset.
    ///
    /// ## Examples
    ///
    /// ```
    /// # use ruff_text_size::TextSize;
    /// # use ruff_source_file::{LineIndex, OneIndexed, LineColumn};
    /// let source = "def a():\n    pass";
    /// let index = LineIndex::from_source_text(source);
    ///
    /// assert_eq!(index.line_index(TextSize::from(0)), OneIndexed::from_zero_indexed(0));
    /// assert_eq!(index.line_index(TextSize::from(4)), OneIndexed::from_zero_indexed(0));
    /// assert_eq!(index.line_index(TextSize::from(13)), OneIndexed::from_zero_indexed(1));
    /// ```
    ///
    /// ## Panics
    ///
    /// If the offset is out of bounds.
    pub fn line_index(&self, offset: TextSize) -> OneIndexed {
        match self.line_starts().binary_search(&offset) {
            // Offset is at the start of a line
            Ok(row) => OneIndexed::from_zero_indexed(row),
            Err(row) => {
                // SAFETY: Safe because the index always contains an entry for the offset 0
                OneIndexed::from_zero_indexed(row - 1)
            }
        }
    }

    /// Returns the [byte offset](TextSize) for the `line` with the given index.
    pub fn line_start(&self, line: OneIndexed, contents: &str) -> TextSize {
        let row_index = line.to_zero_indexed();
        let starts = self.line_starts();

        // If start-of-line position after last line
        if row_index == starts.len() {
            contents.text_len()
        } else {
            starts[row_index]
        }
    }

    fn next_line_start(&self, line: OneIndexed) -> Option<TextSize> {
        self.line_starts().get(line.get()).copied()
    }

    /// Returns the [byte offset](TextSize) of the `line`'s end.
    /// The offset is the end of the line, up to and including the newline character ending the line (if any).
    pub fn line_end(&self, line: OneIndexed, contents: &str) -> TextSize {
        self.next_line_start(line)
            .unwrap_or_else(|| contents.text_len())
    }

    /// Returns the [byte offset](TextSize) of the `line`'s end.
    /// The offset is the end of the line, excluding the newline character ending the line (if any).
    pub(crate) fn line_end_exclusive(&self, line: OneIndexed, contents: &str) -> TextSize {
        let Some(next_line) = self.next_line_start(line) else {
            return contents.text_len();
        };
        let line_ending_len = if contents.as_bytes()[..next_line.to_usize()].ends_with(b"\r\n") {
            2
        } else {
            1
        };
        next_line - TextSize::new(line_ending_len)
    }

    /// Returns the [`TextRange`] of the `line` with the given index.
    /// The start points to the first character's [byte offset](TextSize), the end up to, and including
    /// the newline character ending the line (if any).
    pub fn line_range(&self, line: OneIndexed, contents: &str) -> TextRange {
        let starts = self.line_starts();

        if starts.len() == line.to_zero_indexed() {
            TextRange::empty(contents.text_len())
        } else {
            TextRange::new(
                self.line_start(line, contents),
                self.line_start(line.saturating_add(1), contents),
            )
        }
    }

    /// Returns the [UTF-8 byte offset](TextSize) at `line` and `character` where character is counted using the given encoding.
    ///
    /// ## Examples
    ///
    /// ### ASCII only source text
    ///
    /// ```
    /// # use ruff_source_file::{SourceLocation, LineIndex, OneIndexed, PositionEncoding};
    /// # use ruff_text_size::TextSize;
    /// let source = r#"a = 4
    /// c = "some string"
    /// x = b"#;
    ///
    /// let index = LineIndex::from_source_text(source);
    ///
    /// // First line, first character
    /// assert_eq!(
    ///     index.offset(
    ///         SourceLocation {
    ///             line: OneIndexed::from_zero_indexed(0),
    ///             character_offset: OneIndexed::from_zero_indexed(0)
    ///         },
    ///         source,
    ///         PositionEncoding::Utf32,
    ///     ),
    ///     TextSize::new(0)
    ///  );
    ///
    /// assert_eq!(
    ///     index.offset(
    ///         SourceLocation {
    ///             line: OneIndexed::from_zero_indexed(1),
    ///             character_offset: OneIndexed::from_zero_indexed(4)
    ///         },
    ///         source,
    ///         PositionEncoding::Utf32,
    ///     ),
    ///     TextSize::new(10)
    ///  );
    ///
    /// // Offset past the end of the first line
    /// assert_eq!(
    ///     index.offset(
    ///         SourceLocation {
    ///             line: OneIndexed::from_zero_indexed(0),
    ///             character_offset: OneIndexed::from_zero_indexed(10)
    ///         },
    ///         source,
    ///         PositionEncoding::Utf32,
    ///     ),
    ///     TextSize::new(6)
    ///  );
    ///
    /// // Offset past the end of the file
    /// assert_eq!(
    ///     index.offset(
    ///         SourceLocation {
    ///             line: OneIndexed::from_zero_indexed(3),
    ///             character_offset: OneIndexed::from_zero_indexed(0)
    ///         },
    ///         source,
    ///         PositionEncoding::Utf32,
    ///     ),
    ///     TextSize::new(29)
    ///  );
    /// ```
    ///
    /// ### Non-ASCII source text
    ///
    /// ```
    /// use ruff_source_file::{LineIndex, OneIndexed, SourceLocation, PositionEncoding};
    /// use ruff_text_size::TextSize;
    /// let source = format!("\u{FEFF}{}", r#"a = 4
    /// c = "❤️"
    /// x = b"#);
    ///
    /// let index = LineIndex::from_source_text(&source);
    ///
    /// // First line, first character, points at the BOM
    /// assert_eq!(
    ///     index.offset(
    ///         SourceLocation {
    ///             line: OneIndexed::from_zero_indexed(0),
    ///             character_offset: OneIndexed::from_zero_indexed(0)
    ///         },
    ///         &source,
    ///         PositionEncoding::Utf32,
    ///     ),
    ///     TextSize::new(0)
    ///  );
    ///
    /// // First line, after the BOM
    /// assert_eq!(
    ///     index.offset(
    ///         SourceLocation {
    ///             line: OneIndexed::from_zero_indexed(0),
    ///             character_offset: OneIndexed::from_zero_indexed(1)
    ///         },
    ///         &source,
    ///         PositionEncoding::Utf32,
    ///     ),
    ///     TextSize::new(3)
    ///  );
    ///
    /// // second line, 7th character, after emoji, UTF32
    /// assert_eq!(
    ///     index.offset(
    ///         SourceLocation {
    ///             line: OneIndexed::from_zero_indexed(1),
    ///             character_offset: OneIndexed::from_zero_indexed(7)
    ///         },
    ///         &source,
    ///         PositionEncoding::Utf32,
    ///     ),
    ///     TextSize::new(20)
    ///  );
    ///
    /// // Second line, 7th character, after emoji, UTF 16
    /// assert_eq!(
    ///     index.offset(
    ///         SourceLocation {
    ///             line: OneIndexed::from_zero_indexed(1),
    ///             character_offset: OneIndexed::from_zero_indexed(7)
    ///         },
    ///         &source,
    ///         PositionEncoding::Utf16,
    ///     ),
    ///     TextSize::new(20)
    ///  );
    ///
    ///
    /// // Offset past the end of the second line
    /// assert_eq!(
    ///     index.offset(
    ///         SourceLocation {
    ///             line: OneIndexed::from_zero_indexed(1),
    ///             character_offset: OneIndexed::from_zero_indexed(10)
    ///         },
    ///         &source,
    ///         PositionEncoding::Utf32,
    ///     ),
    ///     TextSize::new(22)
    ///  );
    ///
    /// // Offset past the end of the file
    /// assert_eq!(
    ///     index.offset(
    ///         SourceLocation {
    ///             line: OneIndexed::from_zero_indexed(3),
    ///             character_offset: OneIndexed::from_zero_indexed(0)
    ///         },
    ///         &source,
    ///         PositionEncoding::Utf32,
    ///     ),
    ///     TextSize::new(27)
    ///  );
    /// ```
    pub fn offset(
        &self,
        position: SourceLocation,
        text: &str,
        position_encoding: PositionEncoding,
    ) -> TextSize {
        // If start-of-line position after last line
        if position.line.to_zero_indexed() > self.line_starts().len() {
            return text.text_len();
        }

        let line_range = self.line_range(position.line, text);

        let character_offset = position.character_offset.to_zero_indexed();
        let character_byte_offset = if self.is_ascii() {
            TextSize::try_from(character_offset).unwrap()
        } else {
            let line = &text[line_range];

            match position_encoding {
                PositionEncoding::Utf8 => {
                    TextSize::try_from(position.character_offset.to_zero_indexed()).unwrap()
                }
                PositionEncoding::Utf16 => {
                    let mut byte_offset = TextSize::new(0);
                    let mut utf16_code_unit_offset = 0;

                    for c in line.chars() {
                        if utf16_code_unit_offset >= character_offset {
                            break;
                        }

                        // Count characters encoded as two 16 bit words as 2 characters.
                        byte_offset += c.text_len();
                        utf16_code_unit_offset += c.len_utf16();
                    }

                    byte_offset
                }
                PositionEncoding::Utf32 => line
                    .chars()
                    .take(position.character_offset.to_zero_indexed())
                    .map(ruff_text_size::TextLen::text_len)
                    .sum(),
            }
        };

        line_range.start() + character_byte_offset.clamp(TextSize::new(0), line_range.len())
    }

    /// Returns the [byte offsets](TextSize) for every line
    pub fn line_starts(&self) -> &[TextSize] {
        &self.inner.line_starts
    }
}

impl Deref for LineIndex {
    type Target = [TextSize];

    fn deref(&self) -> &Self::Target {
        self.line_starts()
    }
}

impl Debug for LineIndex {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.line_starts()).finish()
    }
}

/// Maps byte offsets in one source to locations in a fixed encoding.
///
/// Offsets can arrive in any order. For increasing offsets on the same line,
/// remembering the last column lets us count each UTF-16 or UTF-32 unit only once.
#[derive(Debug)]
pub struct SourceLocations<T> {
    source: T,
    index: LineIndex,
    encoding: PositionEncoding,
    previous: Cell<(TextSize, SourceLocation)>,
}

impl<T: Deref<Target = str>> SourceLocations<T> {
    /// The index must have been built from `source`, and the text must stay unchanged.
    pub fn new(source: T, index: LineIndex, encoding: PositionEncoding) -> Self {
        Self {
            source,
            index,
            encoding,
            previous: Cell::new((TextSize::ZERO, SourceLocation::default())),
        }
    }

    pub fn source(&self) -> &T {
        &self.source
    }

    /// The length of the line, including its line ending, in the selected encoding.
    pub fn line_len(&self, line: OneIndexed) -> usize {
        let range = self.index.line_range(line, &self.source);
        self.index
            .characters_between(range, &self.source, self.encoding)
    }

    /// Returns the same location as [`LineIndex::source_location`].
    pub fn at(&self, offset: TextSize) -> SourceLocation {
        let (previous_offset, previous) = self.previous.get();
        let location = if previous_offset <= offset
            && self
                .index
                .next_line_start(previous.line)
                .is_none_or(|start| offset < start)
        {
            let width = self.index.characters_between(
                TextRange::new(previous_offset, offset),
                &self.source,
                self.encoding,
            );
            SourceLocation {
                line: previous.line,
                character_offset: previous.character_offset.saturating_add(width),
            }
        } else {
            self.index
                .source_location(offset, &self.source, self.encoding)
        };
        self.previous.set((offset, location));
        location
    }
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
#[cfg_attr(feature = "get-size", derive(get_size2::GetSize))]
enum IndexKind {
    /// Optimized index for an ASCII only document
    Ascii,

    /// Index for UTF8 documents
    Utf8,
}

/// Scans `bytes` to append every line-start offset (after `\n`, `\r\n`, or bare `\r`) to
/// `line_starts` and returns whether `bytes` contains any non-ASCII byte (`>= 0x80`).
///
/// Caller must ensure `bytes.len() <= u32::MAX as usize`.
fn scan_lines_and_ascii(bytes: &[u8], line_starts: &mut Vec<TextSize>) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() < 16 {
            return scan_tail_scalar(bytes, 0, false, line_starts);
        }
        if bytes.len() >= 32 && std::is_x86_feature_detected!("avx2") {
            #[expect(
                unsafe_code,
                reason = "AVX2 availability is checked at runtime via is_x86_feature_detected"
            )]
            // SAFETY: Runtime feature check guarantees AVX2 is supported on this CPU.
            return unsafe { scan_avx2(bytes, line_starts) };
        }
        #[expect(unsafe_code, reason = "SSE2 is guaranteed on all x86_64 targets")]
        // SAFETY: SSE2 is part of the baseline x86_64 target ABI.
        return unsafe { scan_sse2(bytes, line_starts) };
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        scan_lines_and_ascii_fallback(bytes, line_starts)
    }
}

/// Portable two-pass fallback using `memchr` (which dispatches to NEON on `aarch64` and
/// `simd128` on `wasm32`) plus an LLVM auto-vectorized ASCII scan.
#[cfg(any(not(target_arch = "x86_64"), test))]
fn scan_lines_and_ascii_fallback(bytes: &[u8], line_starts: &mut Vec<TextSize>) -> bool {
    for i in memchr::memchr2_iter(b'\n', b'\r', bytes) {
        // Skip `\r` in `\r\n` sequences (only count the `\n`).
        if bytes[i] == b'\r' && bytes.get(i + 1) == Some(&b'\n') {
            continue;
        }
        // Caller guarantees `bytes.len() <= u32::MAX`, so `i < u32::MAX`.
        #[expect(clippy::cast_possible_truncation)]
        line_starts.push(TextSize::from(i as u32) + TextSize::from(1));
    }

    // Determine whether the source text is ASCII.
    //
    // Empirically, this simple loop is auto-vectorized by LLVM and benchmarks faster than
    // `str::is_ascii()`.
    let mut has_non_ascii = false;
    for byte in bytes {
        has_non_ascii |= !byte.is_ascii();
    }
    has_non_ascii
}

/// Pushes `base + bit_index` for every set bit in `emit`, reserving capacity once per chunk.
#[cfg(target_arch = "x86_64")]
#[inline]
#[expect(
    unsafe_code,
    reason = "batch-writes verified popcount elements into reserved Vec spare capacity"
)]
fn push_mask(line_starts: &mut Vec<TextSize>, base: u32, mut emit: u64) {
    let count = emit.count_ones() as usize;
    if line_starts.capacity() - line_starts.len() < count {
        line_starts.reserve(count);
    }
    let mut len = line_starts.len();
    let dst = line_starts.as_mut_ptr();
    while emit != 0 {
        let tz = emit.trailing_zeros();
        // SAFETY: `capacity - old_len >= count` and this loop runs exactly `count` times,
        // so `dst.add(len)` is always within the allocated capacity.
        unsafe {
            dst.add(len).write(TextSize::from(base + tz));
        }
        len += 1;
        emit &= emit - 1;
    }
    // SAFETY: Exactly `count` elements at `old_len..len` were initialized and `len <= capacity`.
    unsafe {
        line_starts.set_len(len);
    }
}

/// Finishes scanning a short tail (`< 16` bytes) while resolving any pending `\r` carried from
/// the preceding SIMD chunk.
#[cfg(target_arch = "x86_64")]
#[inline]
fn scan_tail_scalar(
    tail: &[u8],
    mut offset: u32,
    mut pending_cr: bool,
    line_starts: &mut Vec<TextSize>,
) -> bool {
    let mut non_ascii: u8 = 0;
    for &b in tail {
        non_ascii |= b;
        if pending_cr {
            if b != b'\n' {
                line_starts.push(TextSize::from(offset));
            }
            pending_cr = false;
        }
        if b == b'\n' {
            line_starts.push(TextSize::from(offset + 1));
        } else if b == b'\r' {
            pending_cr = true;
        }
        offset += 1;
    }
    if pending_cr {
        line_starts.push(TextSize::from(offset));
    }
    (non_ascii & 0x80) != 0
}

/// Single-pass AVX2 scanner processing 128 bytes per iteration (4 x 32B) with 32B/16B/scalar tails.
///
/// Accumulates all input bytes via bitwise OR into a vector register (`non_ascii_vec`) to detect
/// any high bit (`>= 0x80`) in the same memory sweep as `\n`/`\r` line-break detection.
/// Carry state `pending_cr` holds a trailing `\r` at the last byte of the previous chunk so that
/// `\r\n` pairs straddling chunk boundaries emit only the `\n` offset without rereading memory.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[expect(
    unsafe_code,
    reason = "uses x86_64 AVX2 intrinsics guarded by runtime CPU feature detection"
)]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm256_loadu_si256 and _mm_loadu_si128 perform unaligned loads"
)]
unsafe fn scan_avx2(bytes: &[u8], line_starts: &mut Vec<TextSize>) -> bool {
    const LF: i8 = b'\n'.cast_signed();
    const CR: i8 = b'\r'.cast_signed();
    const CLEAR_TOP_BIT_U64: u64 = !(1u64 << 63);

    let lf_splat = _mm256_set1_epi8(LF);
    let cr_splat = _mm256_set1_epi8(CR);
    let mut non_ascii_vec = _mm256_setzero_si256();
    let mut pending_cr: u64 = 0;
    let mut offset: u32 = 0;

    let (chunks128, mut rem) = bytes.as_chunks::<128>();
    for chunk in chunks128 {
        let ptr = chunk.as_ptr();
        // SAFETY: `chunk` is `[u8; 128]`, so unaligned 32-byte loads at offsets 0, 32, 64, 96
        // are within bounds.
        let (v0, v1, v2, v3) = unsafe {
            (
                _mm256_loadu_si256(ptr.cast::<__m256i>()),
                _mm256_loadu_si256(ptr.add(32).cast::<__m256i>()),
                _mm256_loadu_si256(ptr.add(64).cast::<__m256i>()),
                _mm256_loadu_si256(ptr.add(96).cast::<__m256i>()),
            )
        };
        let or01 = _mm256_or_si256(v0, v1);
        let or23 = _mm256_or_si256(v2, v3);
        non_ascii_vec = _mm256_or_si256(non_ascii_vec, _mm256_or_si256(or01, or23));

        let lf0 = _mm256_cmpeq_epi8(v0, lf_splat);
        let lf1 = _mm256_cmpeq_epi8(v1, lf_splat);
        let lf2 = _mm256_cmpeq_epi8(v2, lf_splat);
        let lf3 = _mm256_cmpeq_epi8(v3, lf_splat);

        let cr0 = _mm256_cmpeq_epi8(v0, cr_splat);
        let cr1 = _mm256_cmpeq_epi8(v1, cr_splat);
        let cr2 = _mm256_cmpeq_epi8(v2, cr_splat);
        let cr3 = _mm256_cmpeq_epi8(v3, cr_splat);

        let any_lf = _mm256_or_si256(_mm256_or_si256(lf0, lf1), _mm256_or_si256(lf2, lf3));
        let any_cr = _mm256_or_si256(_mm256_or_si256(cr0, cr1), _mm256_or_si256(cr2, cr3));
        let any_nl = _mm256_or_si256(any_lf, any_cr);

        if _mm256_movemask_epi8(any_nl) != 0 {
            let lf_lo = u64::from(_mm256_movemask_epi8(lf0).cast_unsigned())
                | (u64::from(_mm256_movemask_epi8(lf1).cast_unsigned()) << 32);
            let lf_hi = u64::from(_mm256_movemask_epi8(lf2).cast_unsigned())
                | (u64::from(_mm256_movemask_epi8(lf3).cast_unsigned()) << 32);

            if _mm256_movemask_epi8(any_cr) == 0 {
                // Fast path for LF-only chunks (no `\r` anywhere in these 128 bytes).
                if pending_cr != 0 {
                    if (lf_lo & 1) == 0 {
                        line_starts.push(TextSize::from(offset));
                    }
                    pending_cr = 0;
                }
                if lf_lo != 0 {
                    push_mask(line_starts, offset + 1, lf_lo);
                }
                if lf_hi != 0 {
                    push_mask(line_starts, offset + 65, lf_hi);
                }
            } else {
                let cr_lo = u64::from(_mm256_movemask_epi8(cr0).cast_unsigned())
                    | (u64::from(_mm256_movemask_epi8(cr1).cast_unsigned()) << 32);
                let cr_hi = u64::from(_mm256_movemask_epi8(cr2).cast_unsigned())
                    | (u64::from(_mm256_movemask_epi8(cr3).cast_unsigned()) << 32);

                if (pending_cr & !lf_lo) != 0 {
                    line_starts.push(TextSize::from(offset));
                }
                // Within a 64-byte half, a `\r` at bit k < 63 is part of `\r\n` iff bit k+1 of
                // `lf` is set. Bit 63 of `cr` is deferred to `pending_cr` for the next half/chunk.
                let emit_lo = lf_lo | ((cr_lo & CLEAR_TOP_BIT_U64) & !(lf_lo >> 1));
                pending_cr = cr_lo >> 63;
                if emit_lo != 0 {
                    push_mask(line_starts, offset + 1, emit_lo);
                }

                if (pending_cr & !lf_hi) != 0 {
                    line_starts.push(TextSize::from(offset + 64));
                }
                let emit_hi = lf_hi | ((cr_hi & CLEAR_TOP_BIT_U64) & !(lf_hi >> 1));
                pending_cr = cr_hi >> 63;
                if emit_hi != 0 {
                    push_mask(line_starts, offset + 65, emit_hi);
                }
            }
        } else if pending_cr != 0 {
            line_starts.push(TextSize::from(offset));
            pending_cr = 0;
        }
        offset += 128;
    }

    let (chunks32, tail32) = rem.as_chunks::<32>();
    for chunk in chunks32 {
        // SAFETY: `chunk` is `[u8; 32]`, so an unaligned 32-byte load is within bounds.
        let v = unsafe { _mm256_loadu_si256(chunk.as_ptr().cast::<__m256i>()) };
        non_ascii_vec = _mm256_or_si256(non_ascii_vec, v);
        let lf_mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, lf_splat)).cast_unsigned();
        let cr_mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, cr_splat)).cast_unsigned();
        if (pending_cr != 0) && ((lf_mask & 1) == 0) {
            line_starts.push(TextSize::from(offset));
        }
        let emit = lf_mask | ((cr_mask & 0x7FFF_FFFF) & !(lf_mask >> 1));
        pending_cr = u64::from(cr_mask >> 31);
        if emit != 0 {
            push_mask(line_starts, offset + 1, u64::from(emit));
        }
        offset += 32;
    }
    rem = tail32;

    let mut has_non_ascii = _mm256_movemask_epi8(non_ascii_vec) != 0;
    if let Some((chunk16, tail16)) = rem.split_first_chunk::<16>() {
        let lf16 = _mm_set1_epi8(LF);
        let cr16 = _mm_set1_epi8(CR);
        // SAFETY: `chunk16` is `[u8; 16]`, so an unaligned 16-byte load is within bounds.
        let v = unsafe { _mm_loadu_si128(chunk16.as_ptr().cast::<__m128i>()) };
        has_non_ascii |= _mm_movemask_epi8(v) != 0;
        let lf_mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, lf16)).cast_unsigned();
        let cr_mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, cr16)).cast_unsigned();
        if (pending_cr != 0) && ((lf_mask & 1) == 0) {
            line_starts.push(TextSize::from(offset));
        }
        let emit = lf_mask | ((cr_mask & 0x7FFF) & !(lf_mask >> 1));
        pending_cr = u64::from(cr_mask >> 15);
        if emit != 0 {
            push_mask(line_starts, offset + 1, u64::from(emit));
        }
        offset += 16;
        rem = tail16;
    }

    let tail_non_ascii = scan_tail_scalar(rem, offset, pending_cr != 0, line_starts);
    has_non_ascii || tail_non_ascii
}

/// Single-pass SSE2 scanner processing 64 bytes per iteration (4 x 16B) with 16B/scalar tails.
/// Used on `x86_64` CPUs without AVX2 and for short inputs (`16..32` bytes).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[expect(unsafe_code, reason = "uses baseline x86_64 SSE2 intrinsics")]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "_mm_loadu_si128 performs an unaligned load"
)]
unsafe fn scan_sse2(bytes: &[u8], line_starts: &mut Vec<TextSize>) -> bool {
    const LF: i8 = b'\n'.cast_signed();
    const CR: i8 = b'\r'.cast_signed();
    const CLEAR_TOP_BIT_U64: u64 = !(1u64 << 63);

    let lf_splat = _mm_set1_epi8(LF);
    let cr_splat = _mm_set1_epi8(CR);
    let mut non_ascii_vec = _mm_setzero_si128();
    let mut pending_cr: u64 = 0;
    let mut offset: u32 = 0;

    let (chunks64, rem64) = bytes.as_chunks::<64>();
    for chunk in chunks64 {
        let ptr = chunk.as_ptr();
        // SAFETY: `chunk` is `[u8; 64]`, so unaligned 16-byte loads at offsets 0, 16, 32, 48
        // are within bounds.
        let (v0, v1, v2, v3) = unsafe {
            (
                _mm_loadu_si128(ptr.cast::<__m128i>()),
                _mm_loadu_si128(ptr.add(16).cast::<__m128i>()),
                _mm_loadu_si128(ptr.add(32).cast::<__m128i>()),
                _mm_loadu_si128(ptr.add(48).cast::<__m128i>()),
            )
        };
        let or01 = _mm_or_si128(v0, v1);
        let or23 = _mm_or_si128(v2, v3);
        non_ascii_vec = _mm_or_si128(non_ascii_vec, _mm_or_si128(or01, or23));

        let lf0 = _mm_cmpeq_epi8(v0, lf_splat);
        let lf1 = _mm_cmpeq_epi8(v1, lf_splat);
        let lf2 = _mm_cmpeq_epi8(v2, lf_splat);
        let lf3 = _mm_cmpeq_epi8(v3, lf_splat);

        let cr0 = _mm_cmpeq_epi8(v0, cr_splat);
        let cr1 = _mm_cmpeq_epi8(v1, cr_splat);
        let cr2 = _mm_cmpeq_epi8(v2, cr_splat);
        let cr3 = _mm_cmpeq_epi8(v3, cr_splat);

        let any_lf = _mm_or_si128(_mm_or_si128(lf0, lf1), _mm_or_si128(lf2, lf3));
        let any_cr = _mm_or_si128(_mm_or_si128(cr0, cr1), _mm_or_si128(cr2, cr3));
        let any_nl = _mm_or_si128(any_lf, any_cr);

        if _mm_movemask_epi8(any_nl) != 0 {
            let lf_mask = u64::from(_mm_movemask_epi8(lf0).cast_unsigned())
                | (u64::from(_mm_movemask_epi8(lf1).cast_unsigned()) << 16)
                | (u64::from(_mm_movemask_epi8(lf2).cast_unsigned()) << 32)
                | (u64::from(_mm_movemask_epi8(lf3).cast_unsigned()) << 48);

            if _mm_movemask_epi8(any_cr) == 0 {
                if pending_cr != 0 {
                    if (lf_mask & 1) == 0 {
                        line_starts.push(TextSize::from(offset));
                    }
                    pending_cr = 0;
                }
                if lf_mask != 0 {
                    push_mask(line_starts, offset + 1, lf_mask);
                }
            } else {
                let cr_mask = u64::from(_mm_movemask_epi8(cr0).cast_unsigned())
                    | (u64::from(_mm_movemask_epi8(cr1).cast_unsigned()) << 16)
                    | (u64::from(_mm_movemask_epi8(cr2).cast_unsigned()) << 32)
                    | (u64::from(_mm_movemask_epi8(cr3).cast_unsigned()) << 48);

                if (pending_cr & !lf_mask) != 0 {
                    line_starts.push(TextSize::from(offset));
                }
                let emit = lf_mask | ((cr_mask & CLEAR_TOP_BIT_U64) & !(lf_mask >> 1));
                pending_cr = cr_mask >> 63;
                if emit != 0 {
                    push_mask(line_starts, offset + 1, emit);
                }
            }
        } else if pending_cr != 0 {
            line_starts.push(TextSize::from(offset));
            pending_cr = 0;
        }
        offset += 64;
    }

    let (chunks16, tail16) = rem64.as_chunks::<16>();
    for chunk in chunks16 {
        // SAFETY: `chunk` is `[u8; 16]`, so an unaligned 16-byte load is within bounds.
        let v = unsafe { _mm_loadu_si128(chunk.as_ptr().cast::<__m128i>()) };
        non_ascii_vec = _mm_or_si128(non_ascii_vec, v);
        let lf_mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, lf_splat)).cast_unsigned();
        let cr_mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, cr_splat)).cast_unsigned();
        if (pending_cr != 0) && ((lf_mask & 1) == 0) {
            line_starts.push(TextSize::from(offset));
        }
        let emit = lf_mask | ((cr_mask & 0x7FFF) & !(lf_mask >> 1));
        pending_cr = u64::from(cr_mask >> 15);
        if emit != 0 {
            push_mask(line_starts, offset + 1, u64::from(emit));
        }
        offset += 16;
    }

    let tail_non_ascii = scan_tail_scalar(tail16, offset, pending_cr != 0, line_starts);
    (_mm_movemask_epi8(non_ascii_vec) != 0) || tail_non_ascii
}

impl IndexKind {
    const fn is_ascii(self) -> bool {
        matches!(self, IndexKind::Ascii)
    }
}

/// Type-safe wrapper for a value whose logical range starts at `1`, for
/// instance the line or column numbers in a file
///
/// Internally this is represented as a [`NonZeroUsize`], this enables some
/// memory optimizations
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct OneIndexed(NonZeroUsize);

impl OneIndexed {
    /// The largest value that can be represented by this integer type
    pub const MAX: Self = Self::new(usize::MAX).unwrap();
    // SAFETY: These constants are being initialized with non-zero values
    /// The smallest value that can be represented by this integer type.
    pub const MIN: Self = Self::new(1).unwrap();
    const ONE: NonZeroUsize = NonZeroUsize::new(1).unwrap();

    /// Creates a non-zero if the given value is not zero.
    pub const fn new(value: usize) -> Option<Self> {
        match NonZeroUsize::new(value) {
            Some(value) => Some(Self(value)),
            None => None,
        }
    }

    /// Construct a new [`OneIndexed`] from a zero-indexed value
    pub const fn from_zero_indexed(value: usize) -> Self {
        Self(Self::ONE.saturating_add(value))
    }

    /// Returns the value as a primitive type.
    pub const fn get(self) -> usize {
        self.0.get()
    }

    /// Return the zero-indexed primitive value for this [`OneIndexed`]
    pub const fn to_zero_indexed(self) -> usize {
        self.0.get() - 1
    }

    /// Saturating integer addition. Computes `self + rhs`, saturating at
    /// the numeric bounds instead of overflowing.
    #[must_use]
    pub const fn saturating_add(self, rhs: usize) -> Self {
        match NonZeroUsize::new(self.0.get().saturating_add(rhs)) {
            Some(value) => Self(value),
            None => Self::MAX,
        }
    }

    /// Saturating integer subtraction. Computes `self - rhs`, saturating
    /// at the numeric bounds instead of overflowing.
    #[must_use]
    pub const fn saturating_sub(self, rhs: usize) -> Self {
        match NonZeroUsize::new(self.0.get().saturating_sub(rhs)) {
            Some(value) => Self(value),
            None => Self::MIN,
        }
    }

    /// Checked addition. Returns `None` if overflow occurred.
    #[must_use]
    pub fn checked_add(self, rhs: Self) -> Option<Self> {
        self.0.checked_add(rhs.0.get()).map(Self)
    }

    /// Checked subtraction. Returns `None` if overflow occurred.
    #[must_use]
    pub fn checked_sub(self, rhs: Self) -> Option<Self> {
        self.0.get().checked_sub(rhs.get()).and_then(Self::new)
    }

    /// Calculate the number of digits in `self`.
    ///
    /// This is primarily intended for computing the length of the string representation for
    /// formatted printing.
    ///
    /// # Examples
    ///
    /// ```
    /// use ruff_source_file::OneIndexed;
    ///
    /// let one = OneIndexed::new(1).unwrap();
    /// assert_eq!(one.digits().get(), 1);
    ///
    /// let hundred = OneIndexed::new(100).unwrap();
    /// assert_eq!(hundred.digits().get(), 3);
    ///
    /// let thousand = OneIndexed::new(1000).unwrap();
    /// assert_eq!(thousand.digits().get(), 4);
    /// ```
    pub const fn digits(self) -> NonZeroUsize {
        // Safety: the 1+ ensures this is always non-zero, and
        // `usize::MAX.ilog10()` << `usize::MAX`, so the result is always safe
        // to cast to a usize, even though it's returned as a u32
        // (u64::MAX.ilog10() is 19).
        NonZeroUsize::new(1 + self.0.ilog10() as usize).unwrap()
    }
}

impl Default for OneIndexed {
    fn default() -> Self {
        Self::MIN
    }
}

impl fmt::Display for OneIndexed {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        std::fmt::Debug::fmt(&self.0.get(), f)
    }
}

impl FromStr for OneIndexed {
    type Err = ParseIntError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(OneIndexed(NonZeroUsize::from_str(s)?))
    }
}

#[derive(Copy, Clone, Debug)]
pub enum PositionEncoding {
    /// Character offsets count the number of bytes from the start of the line.
    Utf8,

    /// Character offsets count the number of UTF-16 code units from the start of the line.
    Utf16,

    /// Character offsets count the number of UTF-32 code points units (the same as number of characters in Rust)
    /// from the start of the line.
    Utf32,
}

#[cfg(test)]
mod tests {
    use ruff_text_size::TextSize;

    use crate::line_index::LineIndex;
    use crate::{LineColumn, OneIndexed};

    #[test]
    fn ascii_index() {
        let index = LineIndex::from_source_text("");
        assert_eq!(index.line_starts(), &[TextSize::from(0)]);

        let index = LineIndex::from_source_text("x = 1");
        assert_eq!(index.line_starts(), &[TextSize::from(0)]);

        let index = LineIndex::from_source_text("x = 1\n");
        assert_eq!(index.line_starts(), &[TextSize::from(0), TextSize::from(6)]);

        let index = LineIndex::from_source_text("x = 1\ny = 2\nz = x + y\n");
        assert_eq!(
            index.line_starts(),
            &[
                TextSize::from(0),
                TextSize::from(6),
                TextSize::from(12),
                TextSize::from(22)
            ]
        );
    }

    #[test]
    fn ascii_source_location() {
        let contents = "x = 1\ny = 2";
        let index = LineIndex::from_source_text(contents);

        // First row.
        let loc = index.line_column(TextSize::from(2), contents);
        assert_eq!(
            loc,
            LineColumn {
                line: OneIndexed::from_zero_indexed(0),
                column: OneIndexed::from_zero_indexed(2)
            }
        );

        // Second row.
        let loc = index.line_column(TextSize::from(6), contents);
        assert_eq!(
            loc,
            LineColumn {
                line: OneIndexed::from_zero_indexed(1),
                column: OneIndexed::from_zero_indexed(0)
            }
        );

        let loc = index.line_column(TextSize::from(11), contents);
        assert_eq!(
            loc,
            LineColumn {
                line: OneIndexed::from_zero_indexed(1),
                column: OneIndexed::from_zero_indexed(5)
            }
        );
    }

    #[test]
    fn ascii_carriage_return() {
        let contents = "x = 4\ry = 3";
        let index = LineIndex::from_source_text(contents);
        assert_eq!(index.line_starts(), &[TextSize::from(0), TextSize::from(6)]);

        assert_eq!(
            index.line_column(TextSize::from(4), contents),
            LineColumn {
                line: OneIndexed::from_zero_indexed(0),
                column: OneIndexed::from_zero_indexed(4)
            }
        );
        assert_eq!(
            index.line_column(TextSize::from(6), contents),
            LineColumn {
                line: OneIndexed::from_zero_indexed(1),
                column: OneIndexed::from_zero_indexed(0)
            }
        );
        assert_eq!(
            index.line_column(TextSize::from(7), contents),
            LineColumn {
                line: OneIndexed::from_zero_indexed(1),
                column: OneIndexed::from_zero_indexed(1)
            }
        );
    }

    #[test]
    fn ascii_carriage_return_newline() {
        let contents = "x = 4\r\ny = 3";
        let index = LineIndex::from_source_text(contents);
        assert_eq!(index.line_starts(), &[TextSize::from(0), TextSize::from(7)]);

        assert_eq!(
            index.line_column(TextSize::from(4), contents),
            LineColumn {
                line: OneIndexed::from_zero_indexed(0),
                column: OneIndexed::from_zero_indexed(4)
            }
        );
        assert_eq!(
            index.line_column(TextSize::from(7), contents),
            LineColumn {
                line: OneIndexed::from_zero_indexed(1),
                column: OneIndexed::from_zero_indexed(0)
            }
        );
        assert_eq!(
            index.line_column(TextSize::from(8), contents),
            LineColumn {
                line: OneIndexed::from_zero_indexed(1),
                column: OneIndexed::from_zero_indexed(1)
            }
        );
    }

    #[test]
    fn line_end_exclusive_handles_different_line_endings() {
        let lf_contents = "a\nb";
        let lf_index = LineIndex::from_source_text(lf_contents);
        assert_eq!(
            lf_index.line_end_exclusive(OneIndexed::from_zero_indexed(0), lf_contents),
            TextSize::from(1)
        );
        assert_eq!(
            lf_index.line_end_exclusive(OneIndexed::from_zero_indexed(1), lf_contents),
            TextSize::from(3)
        );

        let crlf_contents = "a\r\nb";
        let crlf_index = LineIndex::from_source_text(crlf_contents);
        assert_eq!(
            crlf_index.line_end_exclusive(OneIndexed::from_zero_indexed(0), crlf_contents),
            TextSize::from(1)
        );
        assert_eq!(
            crlf_index.line_end_exclusive(OneIndexed::from_zero_indexed(1), crlf_contents),
            TextSize::from(4)
        );

        let cr_contents = "a\rb";
        let cr_index = LineIndex::from_source_text(cr_contents);
        assert_eq!(
            cr_index.line_end_exclusive(OneIndexed::from_zero_indexed(0), cr_contents),
            TextSize::from(1)
        );
        assert_eq!(
            cr_index.line_end_exclusive(OneIndexed::from_zero_indexed(1), cr_contents),
            TextSize::from(3)
        );
    }

    #[test]
    fn utf8_index() {
        let index = LineIndex::from_source_text("x = '🫣'");
        assert_eq!(index.line_count(), 1);
        assert_eq!(index.line_starts(), &[TextSize::from(0)]);

        let index = LineIndex::from_source_text("x = '🫣'\n");
        assert_eq!(index.line_count(), 2);
        assert_eq!(
            index.line_starts(),
            &[TextSize::from(0), TextSize::from(11)]
        );

        let index = LineIndex::from_source_text("x = '🫣'\ny = 2\nz = x + y\n");
        assert_eq!(index.line_count(), 4);
        assert_eq!(
            index.line_starts(),
            &[
                TextSize::from(0),
                TextSize::from(11),
                TextSize::from(17),
                TextSize::from(27)
            ]
        );

        let index = LineIndex::from_source_text("# 🫣\nclass Foo:\n    \"\"\".\"\"\"");
        assert_eq!(index.line_count(), 3);
        assert_eq!(
            index.line_starts(),
            &[TextSize::from(0), TextSize::from(7), TextSize::from(18)]
        );
    }

    #[test]
    fn utf8_carriage_return() {
        let contents = "x = '🫣'\ry = 3";
        let index = LineIndex::from_source_text(contents);
        assert_eq!(index.line_count(), 2);
        assert_eq!(
            index.line_starts(),
            &[TextSize::from(0), TextSize::from(11)]
        );

        // Second '
        assert_eq!(
            index.line_column(TextSize::from(9), contents),
            LineColumn {
                line: OneIndexed::from_zero_indexed(0),
                column: OneIndexed::from_zero_indexed(6)
            }
        );
        assert_eq!(
            index.line_column(TextSize::from(11), contents),
            LineColumn {
                line: OneIndexed::from_zero_indexed(1),
                column: OneIndexed::from_zero_indexed(0)
            }
        );
        assert_eq!(
            index.line_column(TextSize::from(12), contents),
            LineColumn {
                line: OneIndexed::from_zero_indexed(1),
                column: OneIndexed::from_zero_indexed(1)
            }
        );
    }

    #[test]
    fn utf8_carriage_return_newline() {
        let contents = "x = '🫣'\r\ny = 3";
        let index = LineIndex::from_source_text(contents);
        assert_eq!(index.line_count(), 2);
        assert_eq!(
            index.line_starts(),
            &[TextSize::from(0), TextSize::from(12)]
        );

        // Second '
        assert_eq!(
            index.line_column(TextSize::from(9), contents),
            LineColumn {
                line: OneIndexed::from_zero_indexed(0),
                column: OneIndexed::from_zero_indexed(6)
            }
        );
        assert_eq!(
            index.line_column(TextSize::from(12), contents),
            LineColumn {
                line: OneIndexed::from_zero_indexed(1),
                column: OneIndexed::from_zero_indexed(0)
            }
        );
        assert_eq!(
            index.line_column(TextSize::from(13), contents),
            LineColumn {
                line: OneIndexed::from_zero_indexed(1),
                column: OneIndexed::from_zero_indexed(1)
            }
        );
    }

    #[test]
    fn utf8_byte_offset() {
        let contents = "x = '☃'\ny = 2";
        let index = LineIndex::from_source_text(contents);
        assert_eq!(
            index.line_starts(),
            &[TextSize::from(0), TextSize::from(10)]
        );

        // First row.
        let loc = index.line_column(TextSize::from(0), contents);
        assert_eq!(
            loc,
            LineColumn {
                line: OneIndexed::from_zero_indexed(0),
                column: OneIndexed::from_zero_indexed(0)
            }
        );

        let loc = index.line_column(TextSize::from(5), contents);
        assert_eq!(
            loc,
            LineColumn {
                line: OneIndexed::from_zero_indexed(0),
                column: OneIndexed::from_zero_indexed(5)
            }
        );

        let loc = index.line_column(TextSize::from(8), contents);
        assert_eq!(
            loc,
            LineColumn {
                line: OneIndexed::from_zero_indexed(0),
                column: OneIndexed::from_zero_indexed(6)
            }
        );

        // Second row.
        let loc = index.line_column(TextSize::from(10), contents);
        assert_eq!(
            loc,
            LineColumn {
                line: OneIndexed::from_zero_indexed(1),
                column: OneIndexed::from_zero_indexed(0)
            }
        );

        // One-past-the-end.
        let loc = index.line_column(TextSize::from(15), contents);
        assert_eq!(
            loc,
            LineColumn {
                line: OneIndexed::from_zero_indexed(1),
                column: OneIndexed::from_zero_indexed(5)
            }
        );
    }

    fn reference_scan(text: &str) -> (Vec<TextSize>, bool) {
        let mut starts = vec![TextSize::default()];
        let bytes = text.as_bytes();
        let mut has_non_ascii = false;
        for (i, &b) in bytes.iter().enumerate() {
            has_non_ascii |= !b.is_ascii();
            if b == b'\n' || (b == b'\r' && bytes.get(i + 1) != Some(&b'\n')) {
                #[expect(clippy::cast_possible_truncation)]
                starts.push(TextSize::from((i as u32) + 1));
            }
        }
        (starts, has_non_ascii)
    }

    fn assert_all_backends_match(text: &str) {
        let (expected_starts, expected_non_ascii) = reference_scan(text);

        let index = LineIndex::from_source_text(text);
        assert_eq!(index.line_starts(), expected_starts.as_slice());
        assert_eq!(!index.is_ascii(), expected_non_ascii);

        let mut fb_starts = vec![TextSize::default()];
        let fb_non_ascii = super::scan_lines_and_ascii_fallback(text.as_bytes(), &mut fb_starts);
        assert_eq!(fb_starts, expected_starts);
        assert_eq!(fb_non_ascii, expected_non_ascii);

        #[cfg(target_arch = "x86_64")]
        {
            let mut sse_starts = vec![TextSize::default()];
            #[expect(unsafe_code, reason = "SSE2 is baseline on x86_64")]
            let sse_non_ascii = unsafe { super::scan_sse2(text.as_bytes(), &mut sse_starts) };
            assert_eq!(sse_starts, expected_starts);
            assert_eq!(sse_non_ascii, expected_non_ascii);

            if std::is_x86_feature_detected!("avx2") {
                let mut avx_starts = vec![TextSize::default()];
                #[expect(unsafe_code, reason = "AVX2 checked at runtime")]
                let avx_non_ascii = unsafe { super::scan_avx2(text.as_bytes(), &mut avx_starts) };
                assert_eq!(avx_starts, expected_starts);
                assert_eq!(avx_non_ascii, expected_non_ascii);
            }
        }
    }

    #[test]
    fn simd_chunk_boundaries_and_line_endings() {
        // Basic, empty, single-byte, dense, and mixed CR/CRLF edge cases.
        for case in [
            "",
            "a",
            "\n",
            "\r",
            "\r\n",
            "\r\r\n",
            "\r\n\r",
            "é",
            "☃",
            "🦀",
            &"\n".repeat(300),
            &"\r".repeat(300),
            &"\r\n".repeat(150),
            &"\r\r\n".repeat(100),
            &"x".repeat(300),
            &format!("{}x", "a".repeat(127)),
        ] {
            assert_all_backends_match(case);
        }

        // Sweep every offset 0..=260 so LF, CR, CRLF, trailing CR, and non-ASCII bytes hit
        // every lane and straddle 16-, 32-, 64-, 128-, 160-, 192-, and 256-byte chunk boundaries.
        for offset in 0..=260 {
            let prefix = "a".repeat(offset);
            assert_all_backends_match(&format!("{prefix}\nbbb"));
            assert_all_backends_match(&format!("{prefix}\rbbb"));
            assert_all_backends_match(&format!("{prefix}\r\nbbb"));
            assert_all_backends_match(&format!("{prefix}\r"));
            assert_all_backends_match(&format!("{prefix}\r\r\nbbb"));
            assert_all_backends_match(&format!("{prefix}é"));
            assert_all_backends_match(&format!("{prefix}é\r\nbbb"));
        }

        // Pending CR into an all-ASCII 128-byte block with no newlines (tests else-if pending_cr
        // fast-skip path in both AVX2 128B and SSE2 64B loops).
        for prefix_len in [63usize, 127, 191, 255] {
            let text = format!("{}\r{}", "a".repeat(prefix_len), "b".repeat(200));
            assert_all_backends_match(&text);
            let text_lf = format!("{}\r\n{}", "a".repeat(prefix_len), "b".repeat(200));
            assert_all_backends_match(&text_lf);
        }

        // Pending CR into an LF-only 128-byte block where byte 0 is `\n` vs non-`\n`.
        for prefix_len in [63usize, 127] {
            let cr_then_lf_at_0 = format!(
                "{}\r\n{}c\n{}",
                "a".repeat(prefix_len),
                "b".repeat(50),
                "d".repeat(90)
            );
            assert_all_backends_match(&cr_then_lf_at_0);
            let cr_then_non_lf_then_lf = format!(
                "{}\rx{}c\n{}",
                "a".repeat(prefix_len),
                "b".repeat(50),
                "d".repeat(90)
            );
            assert_all_backends_match(&cr_then_non_lf_then_lf);
        }
    }
}
