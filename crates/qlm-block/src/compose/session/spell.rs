//! Spelling with either a composed base or caller-supplied base rows.
//! Both enter the same word region, read the same Token rows and settle
//! the word through the document writer.
use super::{Document, SpellStep, Spelling};
use crate::compose::{steps, SPELL_KEY};
use crate::cycle::{apply_writes, AppliedWrites, GraphWrite, Operator, Place, Settlement};
use crate::spell::{CharNgram, SpellParams, SpellVocab};
use qlm_wgraph::{Graph, Mode, NodeKind, Provenance, Region, StateBudgets};
use std::sync::Arc;

impl SpellStep {
    /// Check the mode before any transition. A completed word advances the base.
    pub(super) fn accept_id(
        &self,
        g: &Graph,
        open: Option<&Spelling>,
        tok: u32,
    ) -> Result<Option<u32>, String> {
        let v = self.vocab();
        if let Some(open) = open {
            if g.open_regions() != open.depth {
                return Err("an id of a spelled word while a region is open inside it".into());
            }
            if tok == v.eow_id() && !self.prefix(g, open.goal).0.is_empty() {
                open.room.clone()?;
                return Ok(Some(v.unk));
            }
            if v.char_symbol(tok).is_none() {
                return Err(format!(
                    "token {tok} is not a character or EOW inside a spelled word"
                ));
            }
        } else if (tok as usize) < v.base {
            return Ok(Some(tok));
        } else if tok == v.spell_id() {
            self.room(g)?;
        } else {
            return Err(format!("token {tok} outside a spelled word"));
        }
        Ok(None)
    }

    /// Advance an admitted id. At SPELL the base supplies the key and its
    /// admission decision for the unknown token, needed only at EOW.
    pub(super) fn take_id(
        &self,
        g: &mut Graph,
        open: &mut Option<Spelling>,
        tok: u32,
        origin: Option<Mode>,
        left: usize,
        start: Option<(Vec<f64>, Result<(), String>)>,
    ) -> Result<(Option<u32>, Option<AppliedWrites>), String> {
        if let Some(word) = open {
            if tok == self.vocab().eow_id() {
                return Ok((Some(self.vocab().unk), None));
            }
            return Ok((None, Some(self.push_symbol(g, word.goal, tok, origin)?)));
        }
        if tok != self.vocab().spell_id() {
            return Ok((Some(tok), None));
        }
        let (key, room) = start.ok_or("SPELL needs the base log-probabilities here")?;
        let (region, goal, applied) = self.begin_key(g, key, origin, left)?;
        *open = Some(Spelling {
            region,
            goal,
            room,
            depth: g.open_regions(),
        });
        Ok((None, Some(applied)))
    }
}

impl Spelling {
    fn rows(&self, step: &SpellStep, g: &Graph) -> Result<Settlement, String> {
        step.settle(g, self.goal, step.vocab().unk)?
            .ok_or_else(|| "missing spelling settlement".into())
    }

    pub(super) fn finish(&self, step: &SpellStep, g: &mut Graph) -> Result<Settlement, String> {
        let rows = self.rows(step, g)?;
        g.discard_region(&self.region)
            .map_err(|e| format!("{e:?}"))?;
        Ok(rows)
    }
}

/// Open vocabulary over caller-supplied base log probabilities. The caller
/// advances its base by the id returned by push. All spelling evidence is
/// on the document. The handles below only delimit temporary graph regions.
pub struct SpellSession {
    step: SpellStep,
    doc: std::cell::OnceCell<Document>,
    remaining: usize,
    position: Option<Region>,
    open: Option<Spelling>,
}

impl SpellSession {
    /// The document limit counts extended ids, including SPELL and EOW.
    pub fn new(
        vocab: SpellVocab,
        ngram: CharNgram,
        params: SpellParams,
        max_tokens: usize,
    ) -> Result<Self, String> {
        Self::shared(vocab, Arc::new(ngram), params, max_tokens, None)
    }

    /// Use shared model data and the checkpoint's optional limit on spelled occurrences.
    pub fn shared(
        vocab: SpellVocab,
        ngram: Arc<CharNgram>,
        params: SpellParams,
        max_tokens: usize,
        max_words: Option<usize>,
    ) -> Result<Self, String> {
        let step = SpellStep::new(vocab, ngram, params, max_words)?;
        if max_tokens
            .checked_mul(3)
            .and_then(|n| n.checked_add(step.vocab().base + 1))
            .is_none()
        {
            return Err("spelling region limit overflow".into());
        }
        Ok(Self {
            step,
            doc: std::cell::OnceCell::new(),
            remaining: max_tokens,
            position: None,
            open: None,
        })
    }

    // Serialization needs the frozen spelling data only. Initialise
    // the document on first use, while the full id budget remains.
    fn document(&self) -> &Document {
        self.doc.get_or_init(|| {
            Document::new(StateBudgets {
                max_nodes: 0,
                max_edges: 1,
                max_dense_values: self.step.document_room(self.remaining),
            })
        })
    }

    pub fn vocab(&self) -> &SpellVocab {
        self.step.vocab()
    }
    pub fn ngram(&self) -> &CharNgram {
        self.step.ngram()
    }
    pub fn params(&self) -> SpellParams {
        self.step.params()
    }
    pub fn spelling(&self) -> bool {
        self.step.open(&self.document().graph()).is_some()
    }
    pub fn remembered(&self) -> Vec<(String, usize)> {
        self.step
            .remembered(&self.document().graph())
            .expect("only SpellStep writes the document's spelling rows")
    }

    /// At a word start, retain the last successful caller query in a
    /// position region. Inside a word, SpellStep reads the Goal instead.
    pub fn next_log_probs(&mut self, base_lp: Option<&[f64]>) -> Result<Vec<f64>, String> {
        let mut g = self.document().graph_mut();
        if self.step.open(&g).is_some() {
            return self.step.read(&g, &[]).map(|r| r.0);
        }
        let lp = base_lp.ok_or("word mode needs the base log-probabilities")?;
        let (out, _) = self.step.read(&g, lp)?;
        let values = self.step.key(lp)?;
        let mut writes = vec![];
        let at = if let Some(r) = &self.position {
            Place::Node(r.start())
        } else {
            writes.push(GraphWrite::Node {
                kind: NodeKind::Result,
                provenance: Provenance {
                    mode: Mode::Observed,
                    by: None,
                    op: "position".into(),
                },
            });
            Place::New(0)
        };
        writes.push(GraphWrite::Row {
            at,
            name: SPELL_KEY.into(),
            values,
        });
        let pending = if self.position.is_none() {
            Some(
                g.open_region(StateBudgets {
                    max_nodes: 1,
                    max_edges: 0,
                    max_dense_values: lp.len(),
                })
                .map_err(|e| format!("{e:?}"))?,
            )
        } else {
            None
        };
        if let Err(e) = apply_writes(&mut g, None, &writes) {
            if let Some(r) = pending {
                g.discard_region(&r).map_err(|e| format!("{e:?}"))?;
            }
            return Err(e.to_string());
        }
        drop(g);
        if pending.is_some() {
            self.position = pending;
        }
        Ok(out)
    }

    /// An ordinary id advances the base immediately. A spelled word
    /// advances it once, by the unknown id at EOW.
    pub fn push(&mut self, tok: u32, base_lp: Option<&[f64]>) -> Result<Option<u32>, String> {
        if self.remaining == 0 {
            return Err("spelling document id limit reached".into());
        }
        self.document();
        let doc = self.doc.get_mut().expect("initialised document");
        let mut g = doc.graph_mut();
        self.step.accept_id(&g, self.open.as_ref(), tok)?;
        let start = if tok == self.step.vocab().spell_id() {
            let key = if let Some(pos) = &self.position {
                g.types
                    .get(SPELL_KEY)
                    .and_then(|t| g.dense(pos.start(), t))
                    .ok_or("missing spelling position key")?
                    .to_vec()
            } else {
                self.step
                    .key(base_lp.ok_or("SPELL needs the base log-probabilities here")?)?
            };
            Some((key, Ok(())))
        } else {
            None
        };
        let (base, _) =
            self.step
                .take_id(&mut g, &mut self.open, tok, None, self.remaining, start)?;
        if let Some(id) = base {
            let settled = self
                .open
                .as_ref()
                .map(|w| w.rows(&self.step, &g))
                .transpose()?;
            let dense = if let Some(rows) = &settled {
                if !rows.writes.is_empty() {
                    return Err("expected spelling rows only".into());
                }
                crate::cycle::token_row_size(&g, &rows.rows).map_err(|e| e.to_string())?
            } else {
                0
            };
            drop(g);
            let closing: Vec<_> = self
                .open
                .iter()
                .map(|w| &w.region)
                .chain(self.position.iter())
                .collect();
            doc.push_closing(id, &closing, dense)?;
            self.open = None;
            self.position = None;
            if let Some(rows) = settled {
                let mut g = doc.graph_mut();
                // The append committed the new Token and reserved exactly
                // these rows. No caller refusal is possible after that point.
                let token = *g
                    .token_nodes()
                    .last()
                    .expect("just appended spelling token");
                steps::write(&mut g, token, &[rows]).expect("preflight admitted spelling rows");
            }
        }
        self.remaining -= 1;
        Ok(base)
    }
}

#[test]
fn standalone_spelling_reads_the_completed_token_at_the_next_query() {
    use crate::compose::spell_word;
    let v = SpellVocab::new(2, 1, vec!['a', 'b'], 0).unwrap();
    let ng = CharNgram::count(&[], 1, v.n_sym()).unwrap();
    let p = SpellParams {
        lam: 0.9,
        half: 5.,
        beta: 1.,
        max_len: 3,
    };
    let mut s = SpellSession::new(v.clone(), ng, p, 12).unwrap();
    assert_eq!(s.vocab(), &v);
    assert_eq!(s.params(), p);
    assert!(s.doc.get().is_none());
    let lp = [0., f64::NEG_INFINITY];
    for t in v.spell("a").unwrap() {
        s.push(t, Some(&lp)).unwrap();
    }
    let edit = |s: &SpellSession, symbol| {
        let mut g = s.document().graph_mut();
        assert_eq!(g.open_regions(), 0);
        let token = g.token_nodes()[0];
        apply_writes(
            &mut g,
            Some(token),
            &[GraphWrite::Row {
                at: Place::Token,
                name: spell_word(1),
                values: vec![symbol],
            }],
        )
        .unwrap();
        s.step.read(&g, &lp).unwrap().0
    };
    let probe = |s: &SpellSession| {
        let mut g = s.document().graph_mut();
        let (region, _, _) = s.step.begin(&mut g, &lp, None, 2).unwrap();
        let row = s.step.read(&g, &[]).unwrap().0;
        g.discard_region(&region).unwrap();
        row
    };
    let before = probe(&s);
    let base = edit(&s, 1.);
    assert_eq!(s.remembered(), [("b".into(), 1)]);
    let changed = probe(&s);
    assert!(changed[5] > before[5] && changed[4] < before[4]);
    assert_eq!(edit(&s, 0.), base);
    s.push(v.spell_id(), Some(&lp)).unwrap();
    assert_eq!(s.next_log_probs(None).unwrap(), before);
}

#[test]
fn standalone_eow_refusal_preserves_the_word_and_retries_exactly() {
    let v = SpellVocab::new(2, 1, vec!['a', 'b'], 0).unwrap();
    let lp = [0., f64::NEG_INFINITY];
    let prepare = |with_query| {
        let ng = CharNgram::count(&[], 1, v.n_sym()).unwrap();
        let p = SpellParams {
            lam: 0.9,
            half: 5.,
            beta: 1.,
            max_len: 3,
        };
        let mut s = SpellSession::new(v.clone(), ng, p, 12).unwrap();
        s.push(0, Some(&lp)).unwrap();
        if with_query {
            s.next_log_probs(Some(&lp)).unwrap();
        }
        for t in v.spell("a").unwrap() {
            if t != v.eow_id() {
                s.push(t, Some(&lp)).unwrap();
            }
        }
        s
    };
    for with_query in [false, true] {
        for edge in [false, true] {
            let mut s = prepare(with_query);
            let mut twin = prepare(with_query);
            // Internal fault injection. A standalone caller cannot
            // change root budgets in the middle of a word.
            // The previous Token needs one successor. The new Token
            // stores one symbol, one length and the two-element query.
            let limits = StateBudgets {
                max_edges: 1,
                max_dense_values: 1 + 1 + lp.len(),
                ..s.document().graph().state_budgets().unwrap()
            };
            let short = if edge {
                StateBudgets {
                    max_edges: limits.max_edges - 1,
                    ..limits
                }
            } else {
                StateBudgets {
                    max_dense_values: limits.max_dense_values - 1,
                    ..limits
                }
            };
            s.document().graph_mut().set_state_budgets(short);
            let before = s.document().graph().clone();
            let left = s.remaining;
            for _ in 0..2 {
                let e = s.push(v.eow_id(), None).unwrap_err();
                assert!(
                    e.contains(if edge {
                        "max_edges"
                    } else {
                        "max_dense_values"
                    }),
                    "{e}"
                );
                let g = s.document().graph();
                assert_eq!(before.first_difference(&g, &|_| false), None);
                assert_eq!(g.mutation_revision(), before.mutation_revision());
                assert_eq!(s.remaining, left);
                assert_eq!(s.position.is_some(), with_query);
                assert!(s.open.is_some());
            }
            s.document().graph_mut().set_state_budgets(limits);
            twin.document().graph_mut().set_state_budgets(limits);
            let expected = twin.push(v.eow_id(), None).unwrap();
            assert_eq!(s.push(v.eow_id(), None).unwrap(), expected);
            {
                use qlm_wgraph::StateError::Budget;
                let g = s.document().graph();
                assert_eq!(g.open_regions(), 0);
                assert_eq!(g.room_for_dense(0), Ok(()));
                assert_eq!(g.room_for_dense(1), Err(Budget("max_dense_values")));
                let previous = g.token_nodes()[0];
                assert_eq!(g.room_for(0, &[(previous, 0)]), Ok(()));
                assert_eq!(g.room_for(0, &[(previous, 1)]), Err(Budget("max_edges")));
            }
            assert_eq!(s.remaining, twin.remaining);
            assert_eq!(s.remembered(), twin.remembered());
            assert_eq!(
                s.document()
                    .graph()
                    .first_difference(&twin.document().graph(), &|_| false),
                None
            );
            assert_eq!(
                s.next_log_probs(Some(&lp)).unwrap(),
                twin.next_log_probs(Some(&lp)).unwrap()
            );
        }
    }
}
