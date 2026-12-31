//! Prepared four-position occurrence windows, indexed by Knotrail.
use super::*;
use knotrail::postings::Postings;
use std::collections::BTreeMap;
mod fit;
use fit::*;
pub const OPS: [u8; 12] = [1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14];
pub const NIL: u16 = u16::MAX;
pub type Row = [u16; 4];
fn address(rows: &[Row], a: u16, op: u8, mut visit: impl FnMut(usize, u16)) {
    let (i, j) = ((op / 4) as usize, (op % 4) as usize);
    assert!(i != j && i < 4 && a != NIL);
    for (r, row) in rows.iter().enumerate() {
        if row[i] == a && row[j] != NIL {
            visit(r, row[j]);
        }
    }
}
// Use the same outcome buckets and smoothing for the first-address null
// and for the empirical background available to the later allocator.
fn marginal(count: usize, total: usize, vocab: usize) -> f64 {
    (count as f64 + 0.1) / (total as f64 + vocab as f64 * 0.1)
}

fn frequencies(lex: &Lex, history: &Scope) -> Vec<usize> {
    let mut counts = vec![0; lex.v];
    for row in &history.rows {
        counts[lex.bucket(row[0])] += 1;
    }
    counts
}
const WEIGHTS: [f64; 5] = [0.0625, 0.25, 0.5, 0.75, 0.9375];

#[derive(Default, Debug, Serialize, Deserialize)]
pub struct Choice {
    pub view: usize,
    pub op: u8,
    pub weight: f64,
    pub gain: f64,
    pub qualification: f64,
    pub approved: bool,
    pub search_n: u64,
    pub private_n: u64,
    pub rows: u64,
    pub trials: u64,
}
#[derive(Clone, Copy, Debug, Serialize)]
struct Source {
    story: usize,
    line: usize,
    slot: usize,
}
#[derive(Default)]
struct Scope {
    rows: Vec<Row>,
    sources: Vec<Source>,
}
impl Scope {
    fn append(&mut self, words: &[u16], story: usize, line: usize) {
        for slot in 0..words.len() {
            let mut r = [NIL; 4];
            let n = 4.min(words.len() - slot);
            r[..n].copy_from_slice(&words[slot..slot + n]);
            self.rows.push(r);
            self.sources.push(Source { story, line, slot });
        }
    }
}
struct Lex {
    words: Vec<String>,
    ids: BTreeMap<String, u16>,
    v: usize,
}
impl Lex {
    fn encode(&mut self, s: &str) -> Vec<u16> {
        s.split_ascii_whitespace()
            .map(|w| {
                if let Some(&id) = self.ids.get(w) {
                    return id;
                }
                let id = self.words.len();
                assert!(id < NIL as usize);
                self.words.push(w.into());
                self.ids.insert(w.into(), id as u16);
                id as u16
            })
            .collect()
    }
    fn bucket(&self, x: u16) -> usize {
        if (x as usize) < self.v {
            x as usize
        } else {
            0
        }
    }
}
fn prepare(stories: &[&[u8]]) -> (Lex, Scope, Vec<Vec<Vec<u16>>>) {
    let mut lex = Lex {
        words: vec!["<UNK>".to_string()],
        ids: BTreeMap::new(),
        v: 0,
    };
    let mut hist = Scope::default();
    let mut seq = vec![];
    for (i, bytes) in stories.iter().enumerate() {
        let s = std::str::from_utf8(bytes).unwrap();
        let lines: Vec<_> = s.split('\n').map(|l| lex.encode(l)).collect();
        for (j, l) in lines.iter().enumerate() {
            hist.append(l, i, j)
        }
        if i == 59 {
            lex.v = lex.words.len()
        }
        seq.push(lines)
    }
    assert!(lex.v > 1);
    (lex, hist, seq)
}
fn training(v: &[&[u8]], stop: &dyn Fn() -> bool) -> Result<Choice> {
    let (mut lex, hist, _) = prepare(&v[..60]);
    let history_counts = frequencies(&lex, &hist);

    {
        let mut gain = [[0.; 5]; 12];
        let mut q = Choice {
            view: 3,
            ..Default::default()
        };
        for (doc, bytes) in v.iter().enumerate().take(80).skip(60) {
            let mut local = Scope::default();
            let mut counts = history_counts.clone();
            for (line, text) in std::str::from_utf8(bytes).unwrap().split('\n').enumerate() {
                let words = lex.encode(text);
                for k in 1..words.len() {
                    check(stop)?;
                    // Only observations already visible to the address enter the null.
                    counts[lex.bucket(words[k - 1])] += 1;
                    if doc < 72 {
                        q.search_n += 1
                    } else {
                        q.private_n += 1
                    }
                    let start = local.rows.len();
                    local.append(&words[..k], doc, line);
                    let y = lex.bucket(words[k]);
                    let null = marginal(counts[y], hist.rows.len() + local.rows.len(), lex.v);
                    let a = words[k - 1];
                    for (i, &op) in OPS.iter().enumerate() {
                        if doc >= 72 && op != q.op {
                            continue;
                        }
                        let (mut total, mut hits) = (0, 0);
                        for s in [&hist, &local] {
                            q.rows += s.rows.len() as u64;
                            address(&s.rows, a, op, |_, x| {
                                total += 1;
                                hits += (lex.bucket(x) == y) as usize
                            })
                        }
                        if total == 0 {
                            continue;
                        }
                        let delta =
                            |w: f64| (1. - w + w * (hits as f64 / total as f64) / null).log2();
                        if doc < 72 {
                            for (j, &w) in WEIGHTS.iter().enumerate() {
                                gain[i][j] += delta(w)
                            }
                        } else {
                            q.qualification += delta(q.weight)
                        }
                    }
                    local.rows.truncate(start);
                    local.sources.truncate(start);
                }
                if let Some(&last) = words.last() {
                    counts[lex.bucket(last)] += 1;
                }
                local.append(&words, doc, line);
            }
            if doc == 71 {
                q.gain = f64::NEG_INFINITY;
                for (i, &op) in OPS.iter().enumerate() {
                    for (j, &weight) in WEIGHTS.iter().enumerate() {
                        q.trials += 1;
                        if gain[i][j] > q.gain {
                            q.gain = gain[i][j];
                            q.op = op;
                            q.weight = weight
                        }
                    }
                }
            }
        }
        q.approved = q.gain > 6. && q.qualification > 0.;
        Ok(q)
    }
}
type Count = Vec<usize>;
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct Use {
    lag: usize,
    op: u8,
}
type Program = Vec<Use>;
struct Prepared {
    lex: Lex,
    h: Scope,
    prior: Vec<f64>,
    postings: Postings<u16, u32>,
}
impl Prepared {
    fn new(train: &[&[u8]]) -> Self {
        let (lex, h, _) = prepare(train);

        Self::from_scope(lex, h)
    }
    fn from_scope(lex: Lex, h: Scope) -> Self {
        let mut postings = Postings::new();
        for (i, r) in h.rows.iter().enumerate() {
            postings.insert(r[0], i as u32);
            if lex.bucket(r[0]) == 0 {
                postings.insert(0, i as u32);
            }
        }
        let prior = frequencies(&lex, &h)
            .into_iter()
            .map(|c| marginal(c, h.rows.len(), lex.v))
            .collect();
        Self {
            lex,
            h,
            prior,
            postings,
        }
    }
}
struct Query<'a> {
    p: &'a Prepared,
    l: &'a Scope,
    prefix: &'a [u16],
}
#[derive(Default)]
struct Work {
    trace: bool,
    stages: Vec<Value>,
    inspected: u64,
    queries: u64,
    page: Page,
}
fn key(lex: &Lex, x: u16, pool: bool) -> u16 {
    if pool {
        lex.bucket(x) as u16
    } else {
        x
    }
}
// The candidate must be the very same occurrence, not merely the same spelling.
// Match the input and output of each use inside its four-slot source window.
fn terminal(rows: &[Row], source: usize, op: u8) -> Option<usize> {
    let i = (op / 4) as usize;
    let j = (op % 4) as usize;
    let start = source.checked_sub(i)?;
    (rows[start][i] != NIL && rows[start][j] != NIL).then_some(start + j)
}
fn matches(rows: &[Row], dest: usize, r: Use, anchor: u16, lex: &Lex, pool: bool) -> bool {
    let Some(start) = dest.checked_sub((r.op % 4) as usize) else {
        return false;
    };
    let row = rows[start];
    let x = row[(r.op / 4) as usize];
    row[(r.op % 4) as usize] != NIL && x != NIL && key(lex, x, pool) == anchor
}
impl Query<'_> {
    fn votes(&self, prog: &[Use], pool: bool, work: &mut Work, linear: bool) -> (Count, Count) {
        let mut h = vec![0; self.p.lex.v];
        let mut l = h.clone();
        let n = self.prefix.len();
        if prog.is_empty() || prog.iter().any(|r| r.lag > n) {
            return (h, l);
        }
        let lex = &self.p.lex;
        let a = |r: Use| key(lex, self.prefix[n - r.lag], pool);
        let first = *prog
            .iter()
            .min_by_key(|r| self.p.postings.get(&a(**r)).map_or(0, |b| b.owners().len()))
            .unwrap();
        let mut check = |rows: &[Row], out: &mut Count, d: usize| {
            if prog
                .iter()
                .all(|&r| r == first || matches(rows, d, r, a(r), lex, pool))
            {
                out[lex.bucket(rows[d][0])] += 1;
                work.page.hit(true, d, lex.bucket(rows[d][0]), prog, self)
            }
        };
        let scan = |rows: &[Row], out: &mut Count, work: &mut Work, hist: bool| {
            for d in 0..rows.len() {
                if prog.iter().all(|&r| matches(rows, d, r, a(r), lex, pool)) {
                    out[lex.bucket(rows[d][0])] += 1;
                    work.page.hit(hist, d, lex.bucket(rows[d][0]), prog, self)
                }
            }
        };
        if linear {
            scan(&self.p.h.rows, &mut h, work, true);
            work.inspected += self.p.h.rows.len() as u64
        } else if let Some(b) = self.p.postings.get(&a(first)) {
            let rows = &self.p.h.rows;
            work.inspected += b.owners().len() as u64;
            for i in b.owners() {
                if let Some(d) = terminal(rows, i as usize, first.op) {
                    check(rows, &mut h, d)
                }
            }
        }
        scan(&self.l.rows, &mut l, work, false);
        work.inspected += self.l.rows.len() as u64;
        work.queries += 1;
        (h, l)
    }
}
// Allocate only distinct unfamiliar input forms, and only for one story.
// Output bucketing remains fixed. NIL is reserved for an absent slot.
fn temporary_line<'a>(
    lex: &Lex,
    unseen: &mut BTreeMap<&'a str, u16>,
    line: &'a str,
) -> Result<Vec<u16>> {
    line.split_ascii_whitespace()
        .map(|word| {
            if let Some(&id) = lex.ids.get(word).or_else(|| unseen.get(word)) {
                return Ok(id);
            }
            let next = lex.words.len() + unseen.len();
            if next >= NIL as usize {
                return Err("identity budget exceeded".into());
            }
            unseen.insert(word, next as u16);
            Ok(next as u16)
        })
        .collect()
}
fn visit(
    p: &Prepared,
    docs: &[&[u8]],
    stop: &dyn Fn() -> bool,
    mut f: impl FnMut(Query<'_>, [usize; 4]),
) -> Result<()> {
    for (story, d) in docs.iter().enumerate() {
        let mut l = Scope::default();
        let mut unseen = BTreeMap::new();
        for (line, s) in std::str::from_utf8(d).unwrap().split('\n').enumerate() {
            check(stop)?;
            let w = temporary_line(&p.lex, &mut unseen, s)?;
            for k in 1..w.len() {
                check(stop)?;
                let start = l.rows.len();
                l.append(&w[..k], story, line);
                f(
                    Query {
                        p,
                        l: &l,
                        prefix: &w[..k],
                    },
                    [story, line, k, p.lex.bucket(w[k])],
                );
                l.rows.truncate(start);
                l.sources.truncate(start);
            }
            l.append(&w, story, line)
        }
    }
    Ok(())
}
// Prompt identities are scoped to this request. Only the final line supplies
// address operands. Earlier lines retain their own occurrence windows.
fn prompt_scope(p: &Prepared, text: &str) -> (Scope, Vec<u16>) {
    let mut unseen = BTreeMap::new();
    let mut local = Scope::default();
    let mut prefix = Vec::new();
    for (line, words) in text.split('\n').enumerate() {
        // predict limits the prompt to 4096 tokens above at most 60001 identities.
        prefix = temporary_line(&p.lex, &mut unseen, words).expect("bounded prompt");
        local.append(&prefix, 0, line);
    }
    (local, prefix)
}

#[derive(Default)]
struct Page {
    offset: usize,
    limit: usize,
    total: usize,
    items: Vec<Value>,
    admitted: usize,
    local: bool,
}
impl Page {
    fn hit(&mut self, hist: bool, d: usize, y: usize, prog: &[Use], q: &Query) {
        let i = self.total;
        self.total += 1;
        let admitted = hist || self.local;
        self.admitted += usize::from(admitted);
        if i < self.offset || self.items.len() >= self.limit {
            return;
        }
        let scope = if hist { &q.p.h } else { q.l };
        let source = scope.sources[d];
        let uses = prog
            .iter()
            .map(|u| {
                let pos = d - (u.op % 4) as usize + (u.op / 4) as usize;
                json!({"lag":u.lag, "direction":u.op, "source":scope.sources[pos],
                   "prompt_slot":q.l.rows.len()-u.lag})
            })
            .collect::<Vec<_>>();
        self.items.push(json!({"index":i,"admitted":admitted,"definition":100+prog.len(),"scope":if hist{"historical"}else{"prompt"},
 "target":source,"outcome":y,"uses":uses}));
    }
}
pub(crate) struct Engine {
    p: Prepared,
    fit: Policy,
    enabled: bool,
}
pub(crate) fn acquire(
    docs: &[String],
    stop: &dyn Fn() -> bool,
    emit: &dyn Fn(Event),
) -> Result<Vec<u8>> {
    let d = docs.iter().map(String::as_bytes).collect::<Vec<_>>();
    let a = training(&d[..80], stop)?;
    if !a.approved {
        return Err("no qualified first address".into());
    }
    check(stop)?;
    emit(json!({"stage":"direction","choice":a}));
    let split = if d.len() >= 200 {
        d.len() - 100
    } else {
        d.len() - 20
    };
    let p = Prepared::new(&d[..split]);
    let mut work = Work::default();
    check(stop)?;
    let f = fit::learn(&p, &d[split..], a.op, &mut work, stop)?;
    check(stop)?;
    emit(
        json!({"stage":"discovery","inspected":work.inspected,"queries":work.queries,"partition":split}),
    );
    serde_json::to_vec(&(a, f)).map_err(|e| e.to_string())
}
pub(crate) fn sequence(data: &[u8]) -> Result<Vec<(u8, u8, bool)>> {
    let (a, f): (Choice, Policy) = serde_json::from_slice(data).map_err(|e| e.to_string())?;
    if f.first.lag != 1
        || f.first.op != a.op
        || !a.approved
        || !OPS.contains(&a.op)
        || !(1..=2).contains(&f.rules.len())
        || ![0., 0.5, 1.].contains(&f.allocation.bg)
        || f.allocation.weight >= 1.
    {
        return Err("invalid direction or allocation".into());
    }
    let mut v = vec![(1, a.op, true)];
    let mut prefix = vec![f.first];
    for r in &f.rules {
        if r.prog.len() != prefix.len() + 1 || !r.prog.starts_with(&prefix) || r.weight >= 1. {
            return Err("invalid extension".into());
        }
        let u = r.prog[prefix.len()];
        if !OPS.contains(&u.op)
            || !(1..=3).contains(&u.lag)
            || prefix.iter().any(|x| x.lag == u.lag)
        {
            return Err("invalid address".into());
        }
        v.push((u.lag as u8, u.op, r.active));
        prefix.push(u);
    }
    Ok(v)
}
impl Engine {
    pub(crate) fn new(docs: &[String], payload: &[u8], enabled: bool) -> Result<Self> {
        let (_, fit): (Choice, Policy) =
            serde_json::from_slice(payload).map_err(|e| e.to_string())?;
        let p = Prepared::new(&docs.iter().map(String::as_bytes).collect::<Vec<_>>());
        Ok(Self { p, fit, enabled })
    }
    pub(crate) fn forms(&self) -> &[String] {
        &self.p.lex.words[..self.p.lex.v]
    }
    pub(crate) fn info(&self) -> Value {
        json!({"outcomes":self.p.lex.v,"policy":self.fit,"unknown":0})
    }
    pub(crate) fn prompt(
        &self,
        text: &str,
        offset: usize,
        limit: usize,
        linear: bool,
    ) -> (Vec<f64>, Value) {
        let (local, prefix) = prompt_scope(&self.p, text);
        let q = Query {
            p: &self.p,
            l: &local,
            prefix: &prefix,
        };
        let mut work = Work {
            trace: true,
            page: Page {
                offset,
                limit,
                ..Page::default()
            },
            ..Work::default()
        };
        let mass = distribution(&q, &self.fit, self.enabled, &mut work, linear);
        let p = work.page;
        (
            mass,
            json!({"stages":work.stages,"offset":offset,"total":p.total,"matched":p.total,"admitted":p.admitted,"excluded":p.total-p.admitted,"items":p.items,"inspected":work.inspected,"enabled":self.enabled,"policy":self.fit}),
        )
    }
    pub(crate) fn evaluate(
        &self,
        docs: &[String],
        stop: &dyn Fn() -> bool,
        emit: &dyn Fn(Event),
    ) -> Result<Value> {
        let mut w = Work::default();
        let (mut n, mut unknown) = (0, 0);
        let mut per_story = vec![];
        let mut partials = Vec::with_capacity(docs.len());
        for (i, d) in docs.iter().enumerate() {
            let mut totals = [0.0_f64; 4];
            let mut scores = vec![];
            visit(&self.p, &[d.as_bytes()], stop, |q, [_, line, pos, y]| {
                let row = distribution(&q, &self.fit, self.enabled, &mut w, false);
                let ahead = row.iter().filter(|&&v| v > row[y]).count();
                let same = row.iter().filter(|&&v| v == row[y]).count();
                let credit = |k: usize| {
                    if y == 0 {
                        0.
                    } else {
                        k.saturating_sub(ahead).min(same) as f64 / same as f64
                    }
                };
                let status = [-row[y].log2(), credit(1), credit(5), credit(10)];
                for (a, b) in totals.iter_mut().zip(status) {
                    *a += b
                }
                scores.push(json!([line, pos, y, status]));
                n += 1;
                unknown += usize::from(y == 0);
            })?;
            partials.push(totals);
            per_story.push(scores);
            emit(json!({"stage":"scored","stories":i+1,"targets":n,"inspected":w.inspected}));
        }
        check(stop)?;
        if n == 0 {
            return Err("no eligible targets".into());
        }
        // Canonical reduction avoids input-order rounding differences. Positions
        // and progress remain in caller order.
        let mut totals = [0.0; 4];
        for (j, total) in totals.iter_mut().enumerate() {
            partials.sort_unstable_by(|a, b| a[j].total_cmp(&b[j]));
            *total = partials.iter().map(|t| t[j]).sum::<f64>();
        }
        let bits = totals[0] / n as f64;
        Ok(
            json!({"targets":n,"unknown":unknown,"bits":bits,"perplexity":bits.exp2(),"top1":totals[1]/n as f64,"top5":totals[2]/n as f64,"top10":totals[3]/n as f64,"positions":per_story,"inspected":w.inspected}),
        )
    }
}
fn distribution(q: &Query, f: &Policy, enabled: bool, w: &mut Work, linear: bool) -> Vec<f64> {
    let a = f.allocation;
    w.page.local = a.local;
    let direct = q.votes(&[f.first], a.pool, w, linear);
    let mut d = row(&q.p.prior, &direct, a);
    if w.trace {
        w.stages.push(stage(1, &direct, &d, a.local));
    }
    if enabled {
        let include_local = true;
        w.page.local = include_local;
        for r in &f.rules {
            if !r.active {
                break;
            }
            let v = q.votes(&r.prog, a.pool, w, linear);
            d = mix(&d, &merged(&v, include_local), r.weight);
            if w.trace {
                w.stages.push(stage(r.prog.len(), &v, &d, include_local));
            }
        }
    }
    d
}

fn stage(i: usize, v: &(Count, Count), mass: &[f64], include_local: bool) -> Value {
    let top = (0..mass.len())
        .reduce(|a, b| if mass[b] > mass[a] { b } else { a })
        .unwrap_or(0);
    let historical = v.0.iter().sum::<usize>();
    let local = v.1.iter().sum::<usize>();
    let matched = historical + local;
    let excluded = if include_local { 0 } else { local };
    json!({"definition":100+i,"qualification":200+i,"active":true,"historical":historical,"local":local,"matched":matched,"admitted":matched-excluded,"excluded":excluded,"top":top,"probability":mass[top]})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_new_forms_consume_the_remaining_identity_budget() {
        let lex = Lex {
            words: vec![String::new(); NIL as usize - 1],
            ids: BTreeMap::from([("known".to_owned(), 1)]),
            v: 2,
        };
        let mut unseen = BTreeMap::new();
        assert_eq!(
            temporary_line(&lex, &mut unseen, "X X known").unwrap(),
            [NIL - 1, NIL - 1, 1]
        );
        assert_eq!(
            temporary_line(&lex, &mut unseen, "known X").unwrap(),
            [1, NIL - 1]
        );
        assert_eq!(
            temporary_line(&lex, &mut unseen, "Y").unwrap_err(),
            "identity budget exceeded"
        );
        assert_eq!(unseen.len(), 1);
    }

    #[test]
    fn frequency_alone_does_not_qualify_a_relationship() {
        // Eight deterministic IID fixtures per marginal. Sorting a Zipf sample
        // introduces repeat structure without changing any story's token counts.
        for seed in 1..=8 {
            for skew in [true, false] {
                let mut state = seed as u64;
                let weights = (1..=16)
                    .map(|i| if skew { 720720 / i } else { 1 })
                    .collect::<Vec<u32>>();
                let total = weights.iter().sum::<u32>();
                let draws = (0..80)
                    .map(|_| {
                        (0..64)
                            .map(|_| {
                                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                                let mut ticket = ((state >> 32) as u32) % total;
                                weights
                                    .iter()
                                    .position(|&n| {
                                        if ticket < n {
                                            return true;
                                        }
                                        ticket -= n;
                                        false
                                    })
                                    .unwrap()
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                for sorted in [false, true] {
                    if sorted && !skew {
                        continue;
                    }
                    let text = draws
                        .iter()
                        .cloned()
                        .map(|mut ids| {
                            if sorted {
                                ids.sort_unstable();
                            }
                            ids.iter()
                                .map(usize::to_string)
                                .collect::<Vec<_>>()
                                .join(" ")
                        })
                        .collect::<Vec<_>>();
                    let first = training(
                        &text.iter().map(String::as_bytes).collect::<Vec<_>>(),
                        &|| false,
                    )
                    .unwrap();
                    assert_eq!(
                        first.approved, sorted,
                        "seed {seed}, skew {skew}: {first:?}"
                    );
                }
            }
        }
    }
}
