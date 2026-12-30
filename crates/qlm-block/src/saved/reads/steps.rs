//! Distribution steps: where each stands in the order, what it reads and writes, and its operator's learned numbers.
use crate::saved::{
    content::settings,
    content::table::{self, Shape, Words},
    draft::Draft,
    meaning,
    revision::{field, text, uint, Revision},
    schema::{axis, label, name, role},
    Result,
};
use crate::{
    copy_read::CopyParams,
    evidence_read::{EvidenceParams, Trust},
    sections::{CompositionStage, StepPlace, StepRead, StepSection},
    state::Mode,
    state_read::{Projection, StateSpec},
};
use knotrail::{ordered2::Value, Id};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

const BASE: &str = "base";
const LAST: &str = "end";
const EVIDENCE: &str = "evidence_read";
const COPY: &str = "copy_read";
const AFTER: &str = "after";
const FROM: &str = "from";
const TO: &str = "to";
const NAMES: [&str; 5] = [name::KIND, name::TEXT, AFTER, FROM, TO];
/// An earlier distribution that the step also reads.
const ALSO: &str = "also_reads";
/// The word that ends a sentence, those that never get evidence, and the one that stands for an unknown word.
const END: &str = "ends_sentence";
const CLEARED: &str = "cleared";
const UNKNOWN: &str = "unknown_word";
const GROUP_MEAN: &str = "group_mean";
const GROUP_MATRIX: &str = "group_matrix";
/// A learned table whose rows are the operator's own: buckets, fades or features.
const OWN: Shape = Shape {
    row_is: "own",
    place_is: axis::FEATURES,
};
const EVIDENCE_TABLES: [&str; 17] = [
    "vectors",
    "bias",
    "word_free",
    "rec",
    "rec_word",
    "count",
    "gate",
    "state_word",
    "match1",
    "match1_word",
    "match2",
    "context",
    "topic",
    "topic_scale",
    "state_scale",
    "trust",
    "group_scale",
];
const BY_WORD: [&str; 3] = ["vectors", "bias", "word_free"];
const COPY_TABLES: [&str; 6] = [
    "mean",
    "projection",
    "address",
    "feature_mean",
    "feature_scale",
    "gate",
];

fn place_name(p: &StepPlace) -> &'static str {
    match p {
        StepPlace::Base => BASE,
        StepPlace::Stage(s) => s.name(),
        StepPlace::End => LAST,
    }
}
fn place(s: &str) -> Result<StepPlace> {
    Ok(match s {
        BASE => StepPlace::Base,
        LAST => StepPlace::End,
        stage => StepPlace::Stage(CompositionStage::parse(stage)?),
    })
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EvidenceSet {
    words: usize,
    d: usize,
    fades: Vec<f64>,
    scale: f64,
    floor: Option<f64>,
    edges: Vec<i64>,
    window: usize,
    origins: Vec<String>,
    leading: String,
    single: bool,
    groups: Vec<Group>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Group {
    row: String,
    columns: Option<Vec<usize>>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CopySet {
    words: usize,
    sources: Vec<String>,
    state: usize,
    k: usize,
    a: usize,
    logit_clip: f64,
    threshold: f64,
    rates: Vec<f64>,
    delta_clip: f64,
    copy_floor: f64,
    entropy_floor: f64,
    tiny: f64,
    max_words: usize,
    state_row: String,
    evidence_row: String,
    label: String,
    fitted_under: String,
}
fn origin(s: &String) -> Result<Mode> {
    Mode::from_name(s).ok_or_else(|| format!("{s} is no origin").into())
}

pub fn write(draft: &mut Draft, words: Words<'_>, s: &StepSection) -> Result<Id> {
    let kind = match &s.read {
        StepRead::Evidence(_) => EVIDENCE,
        StepRead::Copy(_) => COPY,
    };
    let says = [kind, &s.name, place_name(&s.after), &s.from, &s.to].map(Value::Text);
    let means = meaning::now(meaning::STEP)?;
    let mut says: Vec<_> = NAMES.into_iter().zip(says).collect();
    says.push((name::MEANING, Value::Text(&means)));
    let node = draft.node(label::STEP, &says)?;
    for (after, under) in &s.reads {
        let also = [
            (AFTER, Value::Text(place_name(after))),
            (name::TEXT, Value::Text(under)),
        ];
        let also = draft.node(label::STEP_INPUT, &also)?;
        draft.link(node, ALSO, also)?;
    }
    let by_word = |rows: usize| match rows {
        n if n == words.words.len() + 1 => Ok(Shape {
            row_is: axis::OUTCOMES,
            place_is: axis::FEATURES,
        }),
        n if n == words.words.len() => Ok(Shape {
            row_is: axis::WORDS,
            place_is: axis::FEATURES,
        }),
        n => Err(format!("a step over {n} words")),
    };
    let mut put = |role: &str, shape: Shape, width: usize, values: &[f64]| -> Result<()> {
        let table = table::write(draft, shape, words, width, values)?;
        Ok(draft.link(node, role, table)?)
    };
    let set = match &s.read {
        StepRead::Evidence(p) => {
            let trust: Vec<f64> = p
                .trust
                .iter()
                .flat_map(|(_, t)| [&t.recency, &t.count, &t.match1, &t.match2, &t.context])
                .flatten()
                .copied()
                .collect();
            let all = [
                &p.vectors,
                &p.bias,
                &p.word_free,
                &p.rec,
                &p.rec_word,
                &p.count,
                &p.gate,
                &p.state_word,
                &p.match1,
                &p.match1_word,
                &p.match2,
                &p.context,
                &p.topic,
                &p.topic_scale,
                &p.state_scale,
                &trust,
                &p.state.scale,
            ];
            for (role, values) in EVIDENCE_TABLES.into_iter().zip(all) {
                let shape = if BY_WORD.contains(&role) {
                    by_word(p.words)?
                } else {
                    OWN
                };
                put(
                    role,
                    shape,
                    if role == BY_WORD[0] { p.d } else { 1 },
                    values,
                )?;
            }
            for g in &p.state.groups {
                put(GROUP_MEAN, OWN, 1, &g.mean)?;
                put(GROUP_MATRIX, OWN, 1, &g.matrix)?;
            }
            draft.link(node, END, words.node(p.end)?)?;
            for &w in &p.cleared {
                draft.link(node, CLEARED, words.node(w)?)?;
            }
            settings::write(
                draft,
                &EvidenceSet {
                    words: p.words,
                    d: p.d,
                    fades: p.fades.clone(),
                    scale: p.scale,
                    floor: p.floor,
                    edges: p.edges.clone(),
                    window: p.window,
                    origins: p.trust.iter().map(|(m, _)| m.name().into()).collect(),
                    leading: p.state.leading.clone(),
                    single: p.state.single,
                    groups: p
                        .state
                        .groups
                        .iter()
                        .map(|g| Group {
                            row: g.row.clone(),
                            columns: g.columns.clone(),
                        })
                        .collect(),
                },
            )?
        }
        StepRead::Copy(p) => {
            let all = [
                &p.mean,
                &p.projection,
                &p.address,
                &p.feature_mean,
                &p.feature_scale,
                &p.gate,
            ];
            for (role, values) in COPY_TABLES.into_iter().zip(all) {
                put(role, OWN, 1, values)?;
            }
            draft.link(node, UNKNOWN, words.node(p.unknown)?)?;
            settings::write(
                draft,
                &CopySet {
                    words: p.words,
                    sources: p.sources.iter().map(|m| m.name().into()).collect(),
                    state: p.state,
                    k: p.k,
                    a: p.a,
                    logit_clip: p.logit_clip,
                    threshold: p.threshold,
                    rates: p.rates.clone(),
                    delta_clip: p.delta_clip,
                    copy_floor: p.copy_floor,
                    entropy_floor: p.entropy_floor,
                    tiny: p.tiny,
                    max_words: p.max_words,
                    state_row: p.state_row.clone(),
                    evidence_row: p.evidence_row.clone(),
                    label: p.label.clone(),
                    fitted_under: p.fitted_under.clone(),
                },
            )?
        }
    };
    draft.link(node, role::SETTINGS, set)?;
    Ok(node)
}

pub fn read(saved: &Revision<'_>, id: Id, words: Words<'_>) -> Result<StepSection> {
    let kind = field(&saved.0.get(id)?, name::KIND, text)?;
    let (tables, more): (&[&str], &[&str]) = match kind {
        EVIDENCE => (&EVIDENCE_TABLES, &[GROUP_MEAN, GROUP_MATRIX, END, CLEARED]),
        COPY => (&COPY_TABLES, &[UNKNOWN]),
        other => return Err(format!("no step does {other}").into()),
    };
    let roles = [tables, more, &[ALSO, role::SETTINGS]].concat();
    let node = saved.node(
        id,
        label::STEP,
        &[&NAMES[..], &[name::MEANING]].concat(),
        &roles,
    )?;
    meaning::check(&node, &meaning::now(meaning::STEP)?)?;
    let say = |n| field(&node, n, text);
    let input = |i: Id| -> Result<(StepPlace, String)> {
        let node = saved.node(i, label::STEP_INPUT, &[AFTER, name::TEXT], &[])?;
        Ok((
            place(field(&node, AFTER, text)?)?,
            field(&node, name::TEXT, text)?.into(),
        ))
    };
    let own = |table: Id| table::read::<f64>(saved, table, OWN, words, 1);
    let get = |role| own(saved.one(id, role)?);
    let read = if kind == EVIDENCE {
        let set: EvidenceSet = settings::of(saved, id)?;
        let by_word = |role, width| {
            let table = saved.one(id, role)?;
            let rows = field(&saved.0.get(table)?, name::ROWS, uint)?;
            let row_is = if rows == words.words.len() {
                axis::WORDS
            } else {
                axis::OUTCOMES
            };
            match rows == set.words {
                true => table::read(
                    saved,
                    table,
                    Shape {
                        row_is,
                        place_is: axis::FEATURES,
                    },
                    words,
                    width,
                ),
                false => Err(format!("{role} has {rows} rows for {} words", set.words).into()),
            }
        };
        let trust = get("trust")?;
        let buckets = set.edges.len() + 1;
        let mut parts = trust.chunks(buckets).map(<[f64]>::to_vec);
        let mut next = || parts.next().ok_or("an origin without its weights");
        let mut trusted = vec![];
        for o in &set.origins {
            trusted.push((
                origin(o)?,
                Trust {
                    recency: next()?,
                    count: next()?,
                    match1: next()?,
                    match2: next()?,
                    context: next()?,
                },
            ));
        }
        let (means, matrices) = (saved.uses(id, GROUP_MEAN)?, saved.uses(id, GROUP_MATRIX)?);
        if means.len() != set.groups.len()
            || matrices.len() != set.groups.len()
            || parts.next().is_some()
        {
            return Err(format!("step {id} has other parts than it says").into());
        }
        let group = |(g, (mean, matrix)): (Group, (Id, Id))| -> Result<Projection> {
            Ok(Projection {
                row: g.row,
                columns: g.columns,
                mean: own(mean)?,
                matrix: own(matrix)?,
            })
        };
        let p = EvidenceParams {
            vectors: by_word("vectors", set.d)?,
            bias: by_word("bias", 1)?,
            word_free: by_word("word_free", 1)?,
            rec: get("rec")?,
            rec_word: get("rec_word")?,
            count: get("count")?,
            gate: get("gate")?,
            state_word: get("state_word")?,
            match1: get("match1")?,
            match1_word: get("match1_word")?,
            match2: get("match2")?,
            context: get("context")?,
            topic: get("topic")?,
            topic_scale: get("topic_scale")?,
            state_scale: get("state_scale")?,
            words: set.words,
            d: set.d,
            fades: set.fades,
            scale: set.scale,
            floor: set.floor,
            edges: set.edges,
            window: set.window,
            end: words.row(saved.one(id, END)?)?,
            cleared: saved
                .uses(id, CLEARED)?
                .into_iter()
                .map(|w| words.row(w))
                .collect::<Result<_>>()?,
            trust: trusted,
            state: StateSpec {
                leading: set.leading,
                groups: set
                    .groups
                    .into_iter()
                    .zip(means.into_iter().zip(matrices))
                    .map(group)
                    .collect::<Result<_>>()?,
                scale: get("group_scale")?,
                single: set.single,
            },
        };
        p.check()?;
        StepRead::Evidence(Arc::new(p))
    } else {
        let set: CopySet = settings::of(saved, id)?;
        let p = CopyParams {
            words: set.words,
            unknown: words.row(saved.one(id, UNKNOWN)?)?,
            sources: set.sources.iter().map(origin).collect::<Result<_>>()?,
            state: set.state,
            mean: get("mean")?,
            projection: get("projection")?,
            k: set.k,
            address: get("address")?,
            a: set.a,
            feature_mean: get("feature_mean")?,
            feature_scale: get("feature_scale")?,
            gate: get("gate")?,
            logit_clip: set.logit_clip,
            threshold: set.threshold,
            rates: set.rates,
            delta_clip: set.delta_clip,
            copy_floor: set.copy_floor,
            entropy_floor: set.entropy_floor,
            tiny: set.tiny,
            max_words: set.max_words,
            state_row: set.state_row,
            evidence_row: set.evidence_row,
            label: set.label,
            fitted_under: set.fitted_under,
        };
        p.check()?;
        StepRead::Copy(Arc::new(p))
    };
    Ok(StepSection {
        name: say(name::TEXT)?.into(),
        after: place(say(AFTER)?)?,
        reads: saved
            .uses(id, ALSO)?
            .into_iter()
            .map(input)
            .collect::<Result<_>>()?,
        from: say(FROM)?.into(),
        to: say(TO)?.into(),
        read,
    })
}
