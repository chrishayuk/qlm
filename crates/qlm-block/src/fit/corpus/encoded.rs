//! Splits of text over a vocabulary that is already fixed. They are read line by line and encoded as they are read, so a
//! text far larger than its tokens' ids is never held as strings.
use super::{append, entry, Refusal, Rows, Source, CANCEL_STRIDE, ID_SUFFIX};
use crate::spell::TextLayer;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs::File,
    io::{BufRead, BufReader},
    path::PathBuf,
};

/// Token ids of whole documents, one after another.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct TokenDocuments {
    tokens: Vec<u32>,
    starts: Vec<usize>,
}

impl TokenDocuments {
    pub fn len(&self) -> usize {
        self.starts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.starts.is_empty()
    }

    pub fn tokens(&self) -> usize {
        self.tokens.len()
    }

    pub fn iter(&self) -> impl Iterator<Item = &[u32]> {
        let ends = self.starts.iter().skip(1).copied();
        (self.starts.iter())
            .zip(ends.chain([self.tokens.len()]))
            .map(|(&start, end)| &self.tokens[start..end])
    }
}

/// What one split held, and the digests its payloads were verified against.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SplitText {
    pub role: String,
    pub text_sha256: String,
    pub story_ids_sha256: String,
    pub documents: usize,
    pub sentences: usize,
    /// Words of the text. Sentence ends are not counted.
    pub words: usize,
    /// Words read as the unknown word.
    pub unknown: usize,
}

/// Splits read one after another, in the order given.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Encoded {
    pub documents: TokenDocuments,
    pub splits: Vec<SplitText>,
}

/// A payload read line by line. Its digest is known only once it is read to its end.
struct Payload {
    path: PathBuf,
    expected: String,
    reader: BufReader<File>,
    hash: Sha256,
    line: Vec<u8>,
}

impl Payload {
    fn open(path: PathBuf, expected: &str) -> Result<Self, Refusal> {
        let file = File::open(&path).map_err(|_| Refusal::Io(path.clone()))?;
        Ok(Self {
            path,
            expected: expected.to_owned(),
            reader: BufReader::new(file),
            hash: Sha256::new(),
            line: vec![],
        })
    }

    /// Read the next line whole into `line`, with its end. False at the end of the file.
    fn advance(&mut self) -> Result<bool, Refusal> {
        self.line.clear();
        let read = self.reader.read_until(b'\n', &mut self.line);
        self.hash.update(&self.line);
        Ok(read.map_err(|_| Refusal::Io(self.path.clone()))? > 0)
    }

    /// The next line without its end, as [`str::lines`] gives it.
    fn next(&mut self) -> Result<Option<&str>, Refusal> {
        if !self.advance()? {
            return Ok(None);
        }
        let line = match self.line.strip_suffix(b"\n") {
            Some(line) => line.strip_suffix(b"\r").unwrap_or(line),
            None => &self.line,
        };
        let line = std::str::from_utf8(line).map_err(|_| Refusal::InvalidText(self.path.clone()));
        line.map(Some)
    }

    /// Read what is left and refuse a payload that is not the declared one.
    fn verify(mut self, cancel: &dyn Fn() -> bool) -> Result<(), Refusal> {
        let mut row = 0usize;
        while self.advance()? {
            if row.is_multiple_of(CANCEL_STRIDE) && cancel() {
                return Err(Refusal::Cancelled);
            }
            row += 1;
        }
        if format!("{:x}", self.hash.finalize()) != self.expected {
            return Err(Refusal::Digest(self.path));
        }
        Ok(())
    }
}

/// Append a split's documents to `out`: one END before each document and one after each sentence.
fn append_rows(
    lines: &mut Payload,
    ids: &mut Payload,
    text: &TextLayer,
    mut rows: Rows,
    out: &mut TokenDocuments,
    split: &mut SplitText,
    cancel: &dyn Fn() -> bool,
) -> Result<(), Refusal> {
    let end = text.end();
    loop {
        let row = split.sentences;
        if row.is_multiple_of(CANCEL_STRIDE) && cancel() {
            return Err(Refusal::Cancelled);
        }
        let (line, id) = match (lines.next()?, ids.next()?) {
            (Some(line), Some(id)) => (line, id),
            (None, None) if row == 0 => return Err(Refusal::Empty),
            (None, None) => return Ok(()),
            _ => return Err(Refusal::Alignment),
        };
        if rows.starts(row, line, id)?.is_some() {
            out.starts.push(out.tokens.len());
            out.tokens.push(end);
            split.documents += 1;
        }
        let first = out.tokens.len();
        for word in line.split_whitespace() {
            append(text, word, &mut out.tokens)?;
            split.words += 1;
        }
        let sentence = out.tokens[first..].iter();
        split.unknown += sentence.filter(|&&t| Some(t) == text.unk()).count();
        out.tokens.push(end);
        split.sentences += 1;
    }
}

fn append_split(
    source: &Source,
    text: &TextLayer,
    seen: &mut HashSet<u64>,
    out: &mut TokenDocuments,
    cancel: &dyn Fn() -> bool,
) -> Result<SplitText, Refusal> {
    let entry = entry(source)?;
    let beside = |name: &str| source.0.with_file_name(name);
    let mut lines = Payload::open(beside(&entry.text), &entry.text_sha256)?;
    let ids = beside(&format!("{}{ID_SUFFIX}", entry.text));
    let mut ids = Payload::open(ids, &entry.story_ids_sha256)?;
    let mut split = SplitText {
        role: source.2.clone(),
        text_sha256: entry.text_sha256,
        story_ids_sha256: entry.story_ids_sha256,
        documents: 0,
        sentences: 0,
        words: 0,
        unknown: 0,
    };
    let rows = Rows { last: None, seen };
    let read = append_rows(&mut lines, &mut ids, text, rows, out, &mut split, cancel);
    if read == Err(Refusal::Cancelled) {
        return Err(Refusal::Cancelled);
    }
    // a changed payload is refused as such, whatever its changed rows also break
    lines.verify(cancel)?;
    ids.verify(cancel)?;
    read.map(|()| split)
}

/// Read whole splits in the order given: one END before each document and one after each sentence. `text` is a layer that
/// has an unknown word. `seen` holds the documents of the splits already read, which none of these may repeat.
pub fn read(
    splits: &[Source],
    text: &TextLayer,
    seen: &mut HashSet<u64>,
    cancel: &dyn Fn() -> bool,
) -> Result<Encoded, Refusal> {
    if splits.is_empty() {
        return Err(Refusal::Empty);
    }
    let mut documents = TokenDocuments::default();
    let splits = (splits.iter())
        .map(|s| append_split(s, text, seen, &mut documents, cancel))
        .collect::<Result<_, _>>()?;
    Ok(Encoded { documents, splits })
}

#[cfg(test)]
#[path = "encoded_tests.rs"]
mod tests;
