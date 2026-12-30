use super::super::{exact, heldout, UNKNOWN};
use super::*;
use crate::canonical::sha256_hex;
use std::cell::Cell;
use std::path::Path;

struct Dir(PathBuf);
impl Drop for Dir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

fn dir(tag: &str) -> Dir {
    let path = std::env::temp_dir().join(format!("qlm-encoded-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&path).unwrap();
    Dir(path)
}

fn split(dir: &Path, role: &str, text: &str, ids: &str) -> Source {
    let manifest =
        serde_json::json!({(role): {"text": role, "text_sha256": sha256_hex(text.as_bytes()),
        "story_ids_sha256": sha256_hex(ids.as_bytes())}})
        .to_string();
    let path = dir.join(format!("{role}.json"));
    std::fs::write(&path, &manifest).unwrap();
    std::fs::write(dir.join(role), text).unwrap();
    std::fs::write(dir.join(format!("{role}{ID_SUFFIX}")), ids).unwrap();
    (path, sha256_hex(manifest.as_bytes()), role.into())
}

fn layer() -> TextLayer {
    TextLayer::closed(["a", "b", UNKNOWN].map(String::from).to_vec()).unwrap()
}

fn go() -> bool {
    false
}

#[test]
fn documents_keep_their_order_ends_and_unknown_words() {
    let dir = dir("order");
    let first = split(&dir.0, "first", "b a new\r\na <unk>\nb\n", "7\r\n7\n9\n");
    let second = split(&dir.0, "second", "a", "2");
    let got = read(&[first, second], &layer(), &mut HashSet::new(), &go).unwrap();
    let docs: Vec<&[u32]> = got.documents.iter().collect();
    assert_eq!(
        docs,
        [&[3, 1, 0, 2, 3, 0, 2, 3][..], &[3, 1, 3], &[3, 0, 3]]
    );
    assert_eq!((got.documents.len(), got.documents.tokens()), (3, 14));
    let sizes = |s: &SplitText| (s.documents, s.sentences, s.words, s.unknown);
    let sizes: Vec<_> = got.splits.iter().map(sizes).collect();
    assert_eq!(sizes, [(2, 3, 6, 2), (1, 1, 1, 0)]);
    assert_eq!(got.splits[1].text_sha256, sha256_hex(b"a"));
}

#[test]
fn a_streamed_text_gives_the_documents_of_the_whole_fit() {
    let dir = dir("same");
    let stats = split(&dir.0, "stats", "b a é <unk>\na b a\nb", "1\n1\n4");
    let rows = split(&dir.0, "rows", "a\nx\nb\na", "2\n2\n3\n3");
    let held = split(&dir.0, "held", "unknown\na\nb a", "14\n14\n15");
    let whole = exact(&stats, &rows, &held, 1, 4, &go).unwrap();
    let text = TextLayer::closed(whole.vocab).unwrap();
    let mut seen = HashSet::new();
    let pool = heldout(&held, &text, 4, &mut seen, &go).unwrap();
    assert_eq!(pool, [whole.train, whole.check]);
    let streamed = read(&[stats, rows], &text, &mut seen, &go).unwrap();
    assert!((streamed.documents.iter()).eq(whole.memory.iter().map(Vec::as_slice)));
}

#[test]
fn each_broken_text_is_refused_as_what_it_is() {
    let dir = dir("broken");
    let refusal =
        |sources: &[Source]| read(sources, &layer(), &mut HashSet::from([101]), &go).err();
    let one = |text: &str, ids: &str| refusal(&[split(&dir.0, "text", text, ids)]);
    assert_eq!(one("a\nb", "1\n1"), None);
    assert_eq!(one("a\nb", "1"), Some(Refusal::Alignment));
    assert_eq!(one("a", "1\n2"), Some(Refusal::Alignment));
    assert_eq!(one("a\n ", "1\n1"), Some(Refusal::Empty));
    assert_eq!(one("", ""), Some(Refusal::Empty));
    assert_eq!(one("a\nb", "1\n-2"), Some(Refusal::InvalidId(1)));
    assert_eq!(one("a\nb", "3\n1"), Some(Refusal::OutOfOrder(1)));
    assert_eq!(
        one("a\nb", "1\n101"),
        Some(Refusal::Overlap(101)),
        "a split read before"
    );
    assert_eq!(refusal(&[]), Some(Refusal::Empty));
    let text = split(&dir.0, "text", "a", "1");
    assert_eq!(
        refusal(&[text.clone(), text.clone()]),
        Some(Refusal::Overlap(1))
    );

    let path = |name: &str| dir.0.join(name);
    // the digest is what refuses a changed payload, not the first row it breaks
    std::fs::write(path("text"), b"\xff").unwrap();
    assert_eq!(
        refusal(std::slice::from_ref(&text)),
        Some(Refusal::Digest(path("text")))
    );
    std::fs::write(path("text"), "a").unwrap();
    std::fs::write(path("text.story"), "1\n2").unwrap();
    assert_eq!(
        refusal(std::slice::from_ref(&text)),
        Some(Refusal::Digest(path("text.story")))
    );
    std::fs::remove_file(path("text.story")).unwrap();
    assert_eq!(refusal(&[text]), Some(Refusal::Io(path("text.story"))));
}

#[test]
fn a_question_answered_yes_stops_the_reading() {
    let dir = dir("cancel");
    let lines = vec!["a b"; 3 * CANCEL_STRIDE].join("\n");
    let ids = vec!["1"; 3 * CANCEL_STRIDE].join("\n");
    let text = split(&dir.0, "text", &lines, &ids);
    let asked = Cell::new(0);
    let ask = |stop: usize| {
        asked.set(0);
        let cancel = || {
            asked.set(asked.get() + 1);
            asked.get() == stop
        };
        read(
            std::slice::from_ref(&text),
            &layer(),
            &mut HashSet::new(),
            &cancel,
        )
        .err()
    };
    assert_eq!(ask(0), None);
    let questions = asked.get();
    assert!(questions > 3, "asked within the text");
    for stop in 1..=questions {
        assert_eq!(ask(stop), Some(Refusal::Cancelled));
    }
}
