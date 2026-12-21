//! Acquisition from prepared, whitespace-tokenized text. The source manifest
//! and its two payloads are verified before any document is exposed. A story
//! ID identifies one document across the supplied splits, never a referent.
use crate::spell::TextLayer;
use qlm_format::sha256_hex;
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
};

pub mod encoded;

pub(super) const UNKNOWN: &str = "<unk>";
const ID_SUFFIX: &str = ".story";
const CANCEL_STRIDE: usize = 1024;

#[derive(Debug, PartialEq, Eq)]
pub enum Refusal {
    Io(PathBuf),
    Digest(PathBuf),
    Manifest(String),
    InvalidText(PathBuf),
    Alignment,
    InvalidId(usize),
    OutOfOrder(usize),
    Overlap(u64),
    Empty,
    UnsupportedCharacter(char),
    Limit,
    Cancelled,
}

/// Manifest path, independently declared digest, and population role.
pub type Source = (PathBuf, String, String);
type Stories = Vec<(u64, Vec<String>)>;
pub type Documents = Vec<Vec<Vec<u32>>>;

fn checked(path: &Path, expected: &str) -> Result<Vec<u8>, Refusal> {
    let bytes = std::fs::read(path).map_err(|_| Refusal::Io(path.to_owned()))?;
    if sha256_hex(&bytes) != expected {
        return Err(Refusal::Digest(path.to_owned()));
    }
    Ok(bytes)
}

#[derive(serde::Deserialize)]
struct Entry {
    text: String,
    text_sha256: String,
    story_ids_sha256: String,
}

/// A role's entry in its verified manifest. Its payloads are not verified yet.
fn entry((path, digest, role): &Source) -> Result<Entry, Refusal> {
    let manifest: serde_json::Value = serde_json::from_slice(&checked(path, digest)?)
        .map_err(|_| Refusal::Manifest(role.clone()))?;
    let entry: Entry = serde_json::from_value(manifest[role].clone())
        .map_err(|_| Refusal::Manifest(role.clone()))?;
    if Path::new(&entry.text).file_name() != Some(entry.text.as_ref()) {
        return Err(Refusal::Manifest(role.clone()));
    }
    Ok(entry)
}

fn load(
    source: &Source,
    seen: &mut HashSet<u64>,
    cancel: &dyn Fn() -> bool,
) -> Result<Stories, Refusal> {
    if cancel() {
        return Err(Refusal::Cancelled);
    }
    let entry = entry(source)?;
    let read = |name: &str, hash: &str| {
        let p = source.0.with_file_name(name);
        String::from_utf8(checked(&p, hash)?).map_err(|_| Refusal::InvalidText(p))
    };
    let text = read(&entry.text, &entry.text_sha256)?;
    let ids = read(
        &format!("{}{ID_SUFFIX}", entry.text),
        &entry.story_ids_sha256,
    )?;
    group(&text, &ids, seen, cancel)
}

/// The document each row belongs to. A document is one run of rows, its id above the last one's, in one split only.
struct Rows<'a> {
    last: Option<u64>,
    seen: &'a mut HashSet<u64>,
}

impl Rows<'_> {
    /// The id of the document this row starts, or None when it continues the last one.
    fn starts(&mut self, row: usize, line: &str, id: &str) -> Result<Option<u64>, Refusal> {
        if line.trim().is_empty() {
            return Err(Refusal::Empty);
        }
        if !id.bytes().all(|b| b.is_ascii_digit()) {
            return Err(Refusal::InvalidId(row));
        }
        let id = id.parse().map_err(|_| Refusal::InvalidId(row))?;
        match self.last {
            Some(last) if last > id => return Err(Refusal::OutOfOrder(row)),
            Some(last) if last == id => return Ok(None),
            _ => {}
        }
        if !self.seen.insert(id) {
            return Err(Refusal::Overlap(id));
        }
        self.last = Some(id);
        Ok(Some(id))
    }
}

fn group(
    text: &str,
    ids: &str,
    seen: &mut HashSet<u64>,
    cancel: &dyn Fn() -> bool,
) -> Result<Stories, Refusal> {
    if text.lines().count() != ids.lines().count() {
        return Err(Refusal::Alignment);
    }
    let mut out: Stories = Vec::new();
    let mut rows = Rows { last: None, seen };
    for (row, (line, id)) in text.lines().zip(ids.lines()).enumerate() {
        if row % CANCEL_STRIDE == 0 && cancel() {
            return Err(Refusal::Cancelled);
        }
        if let Some(id) = rows.starts(row, line, id)? {
            out.push((id, vec![]));
        }
        if let Some((_, lines)) = out.last_mut() {
            lines.push(line.to_owned());
        }
    }
    if out.is_empty() {
        return Err(Refusal::Empty);
    }
    Ok(out)
}

/// Words by descending count then spelling. A word seen fewer than `min_count` times gives its count to the
/// unknown row. That row is always reserved, last among equals at count zero, so a corpus needs no literal marker.
fn vocabulary(
    stats: &Stories,
    min_count: usize,
    cancel: &dyn Fn() -> bool,
) -> Result<Vec<String>, Refusal> {
    if min_count == 0 {
        return Err(Refusal::Limit);
    }
    let mut counts = HashMap::<&str, usize>::new();
    for (_, story) in stats {
        if cancel() {
            return Err(Refusal::Cancelled);
        }
        for word in story.iter().flat_map(|s| s.split_whitespace()) {
            *counts.entry(word).or_default() += 1;
        }
    }
    let mut unknown = counts.remove(UNKNOWN).unwrap_or(0);
    counts.retain(|_, n| {
        let kept = *n >= min_count;
        unknown += if kept { 0 } else { *n };
        kept
    });
    if counts.is_empty() {
        return Err(Refusal::Empty);
    }
    counts.insert(UNKNOWN, unknown);
    if counts.len() >= u32::MAX as usize {
        return Err(Refusal::Limit);
    }
    let mut pairs: Vec<_> = counts.into_iter().collect();
    pairs.sort_unstable_by_key(|&(token, count)| (std::cmp::Reverse(count), token));
    Ok(pairs.into_iter().map(|(t, _)| t.to_owned()).collect())
}

// The statistical base has a closed vocabulary. Construct its index once
// for all splits and use the engine text layer for every vocabulary lookup.
fn base_text(
    stats: &Stories,
    min_count: usize,
    cancel: &dyn Fn() -> bool,
) -> Result<TextLayer, Refusal> {
    TextLayer::closed(vocabulary(stats, min_count, cancel)?).map_err(|_| Refusal::Limit)
}

fn append(text: &TextLayer, word: &str, ids: &mut Vec<u32>) -> Result<(), Refusal> {
    text.append_word(word, ids).map_err(|e| match e {
        crate::spell::EncodeError::MissingUnknown(_) => {
            unreachable!("the vocabulary always reserves {UNKNOWN}")
        }
        crate::spell::EncodeError::UnsupportedCharacter(c) => Refusal::UnsupportedCharacter(c),
    })
}

fn encode(
    stories: &Stories,
    text: &TextLayer,
    mut sentences: usize,
    cancel: &dyn Fn() -> bool,
) -> Result<Documents, Refusal> {
    if sentences == 0 {
        return Err(Refusal::Limit);
    }
    let mut out = Vec::new();
    for (_, story) in stories {
        if cancel() {
            return Err(Refusal::Cancelled);
        }
        let n = story.len().min(sentences);
        let mut document = Vec::with_capacity(n);
        for sentence in &story[..n] {
            let mut ids = Vec::new();
            for word in sentence.split_whitespace() {
                append(text, word, &mut ids)?;
            }
            document.push(ids);
        }
        out.push(document);
        sentences -= n;
        if sentences == 0 {
            break;
        }
    }
    Ok(out)
}

/// The documents of one split over a vocabulary already acquired.
pub fn documents(
    source: &Source,
    vocab: &[String],
    cancel: &dyn Fn() -> bool,
) -> Result<Documents, Refusal> {
    let rows = load(source, &mut HashSet::new(), cancel)?;
    let text = TextLayer::closed(vocab.to_vec()).map_err(|_| Refusal::Limit)?;
    encode(&rows, &text, usize::MAX, cancel)
}

/// The vocabulary always uses the complete statistics split. Cost probes
/// may cap the rows used by each fit without changing vocabulary IDs.
pub struct ReadoutCorpus {
    pub vocab: Vec<String>,
    pub statistics: Vec<Vec<u32>>,
    pub readout: Documents,
}

pub fn readout(
    statistics: &Source,
    readout: &Source,
    min_count: usize,
    stats_limit: Option<usize>,
    readout_limit: usize,
    cancel: &dyn Fn() -> bool,
) -> Result<ReadoutCorpus, Refusal> {
    let mut seen = HashSet::new();
    let stats = load(statistics, &mut seen, cancel)?;
    let rows = load(readout, &mut seen, cancel)?;
    let text = base_text(&stats, min_count, cancel)?;
    let statistics = encode(&stats, &text, stats_limit.unwrap_or(usize::MAX), cancel)?
        .into_iter()
        .flatten()
        .collect();
    let readout = encode(&rows, &text, readout_limit, cancel)?;
    Ok(ReadoutCorpus {
        vocab: text.into_vocab(),
        statistics,
        readout,
    })
}

pub struct ExactCorpus {
    pub vocab: Vec<String>,
    pub memory: Vec<Vec<u32>>,
    pub prefix: Vec<u32>,
    pub train: Documents,
    pub check: Documents,
}

// Consume only complete documents. A story exceeding the remaining
// allowance remains first in line for the next slice.
fn take(
    rows: &mut std::iter::Peekable<std::vec::IntoIter<Vec<Vec<u32>>>>,
    mut remaining: usize,
) -> Result<Documents, Refusal> {
    let mut out = Vec::new();
    while let Some(doc) = rows.next_if(|doc| {
        let positions = doc.iter().map(|s| s.len() + 1).sum::<usize>();
        if positions > remaining {
            return false;
        }
        remaining -= positions;
        true
    }) {
        out.push(doc)
    }
    if out.is_empty() {
        return Err(Refusal::Limit);
    }
    Ok(out)
}

/// Read a held-out split and take its whole documents for a mixture's fit, then for its check, each up to `positions`.
pub fn heldout(
    source: &Source,
    text: &TextLayer,
    positions: usize,
    seen: &mut HashSet<u64>,
    cancel: &dyn Fn() -> bool,
) -> Result<[Documents; 2], Refusal> {
    pool(&load(source, seen, cancel)?, text, positions, cancel)
}

fn pool(
    held: &Stories,
    text: &TextLayer,
    positions: usize,
    cancel: &dyn Fn() -> bool,
) -> Result<[Documents; 2], Refusal> {
    let mut held = encode(held, text, usize::MAX, cancel)?
        .into_iter()
        .peekable();
    Ok([take(&mut held, positions)?, take(&mut held, positions)?])
}

/// Count one END prefix per document. The prefix is context only. It is
/// passed unchanged to the composed reader and never becomes a fit target.
pub fn exact(
    statistics: &Source,
    readout: &Source,
    heldout: &Source,
    min_count: usize,
    positions: usize,
    cancel: &dyn Fn() -> bool,
) -> Result<ExactCorpus, Refusal> {
    let mut seen = HashSet::new();
    let mut stats = load(statistics, &mut seen, cancel)?;
    let rows = load(readout, &mut seen, cancel)?;
    let held = load(heldout, &mut seen, cancel)?;
    let text = base_text(&stats, min_count, cancel)?;
    // The model reserves the first ID after the encoded vocabulary for END.
    let end = text.end();
    let prefix = vec![end];
    let [train, check] = pool(&held, &text, positions, cancel)?;
    stats.extend(rows);
    let docs = encode(&stats, &text, usize::MAX, cancel)?;
    let mut memory = Vec::with_capacity(docs.len());
    for doc in docs {
        if cancel() {
            return Err(Refusal::Cancelled);
        }
        let mut tokens = prefix.clone();
        for sentence in doc {
            tokens.extend(sentence);
            tokens.push(end)
        }
        memory.push(tokens);
    }
    Ok(ExactCorpus {
        vocab: text.into_vocab(),
        memory,
        prefix,
        train,
        check,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn alignment_scope_and_order_are_checked_before_sampling() {
        let mut seen = HashSet::new();
        for (ids, err) in [
            ("1", Refusal::Alignment),
            ("1\n2\n3", Refusal::Alignment),
            ("+1\n2", Refusal::InvalidId(0)),
            ("3\n1", Refusal::OutOfOrder(1)),
        ] {
            assert_eq!(group("a\nb", ids, &mut HashSet::new(), &|| false), Err(err));
        }
        assert_eq!(
            group("a\n ", "1\n1", &mut HashSet::new(), &|| false),
            Err(Refusal::Empty)
        );
        let rows = group("a\nb\nc", "0\n0\n9", &mut seen, &|| false).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(
            group("c", "9", &mut seen, &|| false),
            Err(Refusal::Overlap(9))
        );
        assert_eq!(
            vocabulary(&rows, 1, &|| false).unwrap(),
            ["a", "b", "c", UNKNOWN]
        );
        assert_eq!(vocabulary(&rows, 0, &|| false), Err(Refusal::Limit));
        assert_eq!(vocabulary(&rows, 2, &|| false), Err(Refusal::Empty));
        assert_eq!(vocabulary(&rows, 1, &|| true), Err(Refusal::Cancelled));
        // rare words give their counts to the unknown row; a literal marker is never pruned
        let rows = group("a a b\na c <unk>", "1\n1", &mut HashSet::new(), &|| false).unwrap();
        assert_eq!(vocabulary(&rows, 2, &|| false).unwrap(), [UNKNOWN, "a"]);
        assert_eq!(
            vocabulary(&rows, 1, &|| false).unwrap(),
            ["a", UNKNOWN, "b", "c"]
        );
    }

    #[test]
    fn prepared_forms_follow_the_live_spelling_contract_without_resegmentation() {
        use crate::spell::{SpellVocab, SENTENCES_1};
        let vocab = vec!["gave".into(), "<unk>".into(), "a-b".into()];
        let spell =
            SpellVocab::new(4, 1, "abcdefghijklmnopqrstuvwxyz?".chars().collect(), 26).unwrap();
        let text = TextLayer::open(vocab.clone(), spell, SENTENCES_1).unwrap();
        let rows = vec![
            (5, vec!["zorvik gave elmina".into(), "zorvik".into()]),
            (8, vec!["a-b".into()]),
        ];
        let docs = encode(&rows, &text, 3, &|| false).unwrap();
        assert_eq!(docs[0][0], text.encode("zorvik gave elmina").unwrap());
        assert_eq!(docs[0][1], text.encode("zorvik").unwrap());
        assert_eq!(text.decode(&docs[0][0]).unwrap(), "zorvik gave elmina");
        assert_ne!(docs[0][1], text.encode("elmina").unwrap());
        assert_eq!(docs[1], [vec![2]]);
        let invalid = vec![(5, vec!["zorvik".into(), "elminé".into()])];
        assert_eq!(
            encode(&invalid, &text, 2, &|| false),
            Err(Refusal::UnsupportedCharacter('é'))
        );
        let base = TextLayer::closed(vocab).unwrap();
        assert_eq!(
            encode(&rows, &base, 3, &|| false).unwrap()[0],
            [vec![1, 0, 1], vec![1]]
        );
    }

    #[test]
    fn prefix_supplies_one_top_order_start_window_without_a_prior_story() {
        use crate::{ExactConfig, ExactMemory};
        let config = ExactConfig {
            order: 3,
            discount: 0.75,
            floor: 0.01,
        };
        let load = |docs: &[&[u32]]| ExactMemory::build_documents(docs, 4, config).unwrap();
        let old = load(&[&[0, 1, 3], &[0, 2, 3]]);
        let new = load(&[&[3, 0, 1, 3], &[3, 0, 2, 3]]);
        assert_eq!(old.evidence(&[3, 0])[1].total, 0);
        assert_eq!(new.evidence(&[3, 0])[1].total, 2);
        // No predecessor for the initial END. It cannot create a distinct
        // left extension of [END, word] at this lower order.
        assert_eq!(new.evidence(&[3])[0].total, 0);
        assert_eq!(new.evidence(&[1, 3])[1].total, 0);
        assert_ne!(old.dist(&[3, 0]), new.dist(&[3, 0]));
    }

    #[test]
    fn verified_splits_drive_vocabulary_prefix_and_whole_story_limits() {
        let root = std::env::temp_dir().join(format!("qlm-corpus-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let write = |role: &str, text: &str, ids: &str| {
            let path = root.join(format!("{role}.json"));
            let data = serde_json::to_vec(&serde_json::json!({(role):{
                "text":role,"text_sha256":sha256_hex(text.as_bytes()),
                "story_ids_sha256":sha256_hex(ids.as_bytes())}}))
            .unwrap();
            std::fs::write(&path, &data).unwrap();
            std::fs::write(root.join(role), text).unwrap();
            std::fs::write(root.join(format!("{role}.story")), ids).unwrap();
            (path, sha256_hex(&data), role.to_owned())
        };
        let stats = write("stats", "b a é <unk>\na b a", "1\n1");
        let rows = write("rows", "a\nx\nb\na", "2\n2\n3\n3");
        let held = write("held", "unknown\na\nb a", "4\n4\n5");
        let r = readout(&stats, &rows, 1, Some(1), 3, &|| false).unwrap();
        assert_eq!(r.vocab, ["a", "b", "<unk>", "é"]);
        assert_eq!(r.statistics, [vec![1, 0, 3, 2]]);
        assert_eq!(r.readout, [vec![vec![0], vec![2]], vec![vec![1]]]);
        let e = exact(&stats, &rows, &held, 1, 4, &|| false).unwrap();
        assert_eq!(r.vocab, e.vocab);
        assert_eq!(e.prefix, [4]);
        assert_eq!(
            e.memory,
            [
                vec![4, 1, 0, 3, 2, 4, 0, 1, 0, 4],
                vec![4, 0, 4, 2, 4],
                vec![4, 1, 4, 0, 4]
            ]
        );
        assert_eq!(e.train, [vec![vec![2], vec![0]]]);
        assert_eq!(e.check, [vec![vec![1, 0]]]);
        assert!(matches!(
            exact(&stats, &rows, &held, 1, 3, &|| false),
            Err(Refusal::Limit)
        ));
        assert!(matches!(
            exact(&stats, &rows, &rows, 1, 4, &|| false),
            Err(Refusal::Overlap(2))
        ));
        for name in ["held.story", "held", "held.json"] {
            let path = root.join(name);
            std::fs::write(&path, "changed").unwrap();
            assert!(
                matches!(exact(&stats,&rows,&held,1,4,&||false),Err(Refusal::Digest(p)) if p==path)
            );
            write("held", "unknown\na\nb a", "4\n4\n5");
        }
        std::fs::remove_dir_all(root).unwrap();
    }
}
