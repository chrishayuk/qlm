//! Content identity inside immutable stories. Revision binding is
//! checked separately, including when two siblings have the same story.
use super::*;

#[derive(Clone, Serialize, Deserialize, PartialEq, Eq, Debug)]
pub struct Occurrence {
    revision: String,
    block: Id,
    digest: String,
    story: usize,
    line: usize,
    slot: usize,
}
fn locate(g: &Graph, story: usize, line: usize, slot: usize) -> Result<(Occurrence, String)> {
    let index = story;
    let id = *dependencies(g, 1)?.get(index).ok_or("no story")?;
    if id != 1000 + index as u64 {
        return Err("bad observation order".into());
    }
    let observation = text(g, id, "Story")?;
    let token = observation
        .split('\n')
        .nth(line)
        .and_then(|s| s.split_ascii_whitespace().nth(slot))
        .ok_or("bad coordinate")?;
    Ok((
        Occurrence {
            revision: hex(g.commit()),
            block: id,
            digest: hex(pin(observation.as_bytes())),
            story,
            line,
            slot,
        },
        token.into(),
    ))
}
impl Model {
    pub fn locate(&self, story: usize, line: usize, slot: usize) -> Result<Occurrence> {
        let (_, store, _) = repo(&self.path)?;
        let g = Graph::open(&store, self.revision).map_err(err)?;
        Ok(locate(&g, story, line, slot)?.0)
    }
    pub fn read_occurrence(&self, r: &Occurrence) -> Result<String> {
        if self.pin() != r.revision {
            return Err("stale occurrence".into());
        }
        let (_, store, _) = repo(&self.path)?;
        let g = Graph::open(&store, self.revision).map_err(err)?;
        let (v, word) = locate(&g, r.story, r.line, r.slot)?;
        if *r != v {
            return Err("invalid story reference".into());
        }
        Ok(word)
    }
    /// Explicitly prove continuity of the same story across two pins. Does not
    /// imply graph ancestry, event identity across corpora, or current standing.
    pub fn rebind(&self, r: &Occurrence) -> Result<Occurrence> {
        let (_, store, _) = repo(&self.path)?;
        let source = knotrail_learn::replay::reopen(&store, &r.revision).map_err(err)?;
        let (mut v, _) = locate(&source, r.story, r.line, r.slot)?;
        if *r != v {
            return Err("invalid source".into());
        }
        let g = Graph::open(&store, self.revision).map_err(err)?;
        let (now, _) = locate(&g, r.story, r.line, r.slot)?;
        v.revision = self.pin();
        if now != v {
            return Err("observation changed".into());
        }
        Ok(now)
    }
}
