//! The session's pushes: an id checked, then taken by the computation reads, the open vocabulary and the steps, and
//! committed as one transition.

use super::ComposedSession;
use super::Spelling;
use crate::compose::numeric_step::Pending;
use crate::compose::reconstruct::Transition;
use crate::compose::steps::PlacedStep;
use crate::model::Model;
use qlm_wgraph::Mode;
use std::ops::Deref;

impl<M: Deref<Target = Model> + Clone> ComposedSession<M> {
    /// Push an id and return its log-probability (nats).
    /// A refused id changes nothing (as [`ComposedSession::push_unscored`]): it is checked before
    /// the distribution is computed.
    pub fn push(&mut self, tok: u32) -> Result<f64, String> {
        self.scored(tok, None)
    }

    /// [`ComposedSession::push`] of an id `origin` produced.
    pub fn push_from(&mut self, tok: u32, origin: Mode) -> Result<f64, String> {
        self.scored(tok, Some(origin))
    }

    /// A scored push: the read of the distribution and the push, one request (a failure of the push takes the read
    /// with it).
    pub(super) fn scored(&mut self, tok: u32, origin: Option<Mode>) -> Result<f64, String> {
        self.admissible(tok, origin)?;
        self.transition(|s| {
            let lp = s.next_log_probs()?;
            let x = *lp
                .get(tok as usize)
                .ok_or_else(|| format!("token {tok} outside the vocabulary 0..{}", lp.len()))?;
            s.append(tok, origin)?;
            Ok(x)
        })
    }

    /// Whether `tok` may be pushed now (in range, valid in the open vocabulary's mode, and, when
    /// it reaches the base story session, accepted there: within its limit and with room in its
    /// token graph, so an open region or a spent shared budget refuses it before anything
    /// changes).
    pub(super) fn admissible(&self, tok: u32, origin: Option<Mode>) -> Result<(), String> {
        self.usable()?;
        crate::readout::rows::token_origin(origin)?;
        crate::compose::steps::accepts(&self.order, origin)?;
        if origin.is_none() && self.base.needs_origin() {
            return Err("an id without its origin under an admission policy".into());
        }
        if self.pushed >= self.max_tokens {
            return Err(format!("the session is limited to {} ids", self.max_tokens));
        }
        if tok as usize >= self.n_vocab() {
            return Err(format!(
                "token {tok} outside the vocabulary 0..{}",
                self.n_vocab()
            ));
        }
        let base_tok = match &self.spell {
            None => Some(tok),
            Some(s) => {
                let v = s.vocab();
                // a spelled word is written on the graph as it is spelled, in its own region: no id of one is
                // taken while the caller holds a region open (it would be written inside that region)
                let regions = self.doc.graph().open_regions();
                if let Some(open) = &self.spelling {
                    if regions != open.depth {
                        return Err(
                            "an id of a spelled word while a region is open inside it".into()
                        );
                    }
                    let empty = s.prefix(&self.doc.graph(), open.goal).0.is_empty();
                    if tok == v.eow_id() && !empty {
                        // the base story session cannot be asked while the word's region is open: it was
                        // asked at SPELL, and nothing outside the region has changed since
                        return open.room.clone();
                    } else if v.char_symbol(tok).is_some() {
                        None
                    } else {
                        return Err(format!(
                            "token {tok} is not a character or EOW inside a spelled word"
                        ));
                    }
                } else if (tok as usize) < v.base {
                    Some(tok)
                } else if tok == v.spell_id() {
                    if regions > 0 {
                        return Err(
                            "SPELL while a region is open: a spelled word has its own".into()
                        );
                    }
                    s.room(&self.doc.graph())?;
                    None
                } else {
                    return Err(format!("token {tok} outside a spelled word"));
                }
            }
        };
        match base_tok {
            Some(b) => (self.base.check_push(b as usize)).map_err(|e| e.to_string()),
            None => Ok(()),
        }
    }

    /// Push an id without scoring it (a prompt). A refused id (outside the vocabulary, past the
    /// limit, not valid in the current mode, or refused by the base story session: its limit, an
    /// open region on the document graph, a spent budget) changes nothing. A failure after those
    /// checks ends the session ([`ComposedSession::broken`]).
    ///
    /// **Spelled words and regions.** A word being spelled is state on the document's working graph, in a
    /// region of its own from SPELL to its end. So every id of a spelled word (SPELL, a character, the end of
    /// the word) is refused while the caller holds a region open on that graph: the cause named is the open
    /// region. SPELL is also refused, by name, when the checkpoint's declared budget of spelled words is spent
    /// ([`crate::compose::SpellStep::room`]).
    pub fn push_unscored(&mut self, tok: u32) -> Result<(), String> {
        self.append(tok, None)
    }

    /// [`ComposedSession::push_unscored`] of an id `origin` produced. A spelled word is one base
    /// token: its origin is the last of its ids' that was not observed, and observed only if
    /// all were.
    pub fn push_unscored_from(&mut self, tok: u32, origin: Mode) -> Result<(), String> {
        self.append(tok, Some(origin))
    }

    pub(super) fn append(&mut self, tok: u32, origin: Option<Mode>) -> Result<(), String> {
        self.admissible(tok, origin)?;
        self.transition(|s| s.append_admitted(tok, origin))
    }

    /// [`Self::append`] once its checks passed.
    pub(super) fn append_admitted(&mut self, tok: u32, origin: Option<Mode>) -> Result<(), String> {
        let start = self.transition_start();
        let pending = self.numeric_push(tok, origin)?;
        self.extended = None;
        let base_tok = match self.spell.is_some() {
            false => Some(tok),
            true => self.push_spell(tok, origin)?,
        };
        // a spelled value begins: the read's posterior weight is kept on the word's Goal
        if let (Some(w), Some(open)) = (pending.as_ref().and_then(|p| p.posterior), &self.spelling)
        {
            let mut g = self.doc.graph_mut();
            let e = |e: qlm_wgraph::StateError| format!("the numeric read's state: {e:?}");
            let t = (g.types.get(crate::compose::numeric_step::NUMERIC_POSTERIOR))
                .ok_or("the numeric read's posterior type is not declared")?;
            g.set_dense(open.goal, t, &[w]).map_err(e)?;
        }
        self.incomplete = true;
        self.pushed += 1;
        self.word_stated |= !origin.is_some_and(crate::compose::numeric_step::author::produced);
        self.word_any_origin |= origin.is_some();
        self.word_origin = match (self.word_origin, origin) {
            (Some(w), None | Some(Mode::Observed)) => Some(w),
            (_, o) => o,
        };
        if let Some(b) = base_tok {
            let origin = self.word_origin.take();
            let author = crate::compose::numeric_step::author::word(
                std::mem::take(&mut self.word_stated),
                std::mem::take(&mut self.word_any_origin),
                origin.filter(|&m| crate::compose::numeric_step::author::produced(m)),
            );
            // A spelled word ends: its rows for its Token are taken and its region goes, before any other step
            // settles. The other steps write rows on the newest Token as they settle, and nothing outside a
            // region can be written while it is open.
            let mut spelled = Vec::new();
            if let (Some(s), Some(open)) = (&self.spell, self.spelling.take()) {
                let mut g = self.doc.graph_mut();
                spelled.extend(crate::cycle::Operator::settle(&**s, &g, open.goal, b)?);
                g.discard_region(&open.region)
                    .map_err(|e| format!("{e:?}"))?;
            }
            // what the steps write on this word's Token, from the graph before the word is on it
            self.written = Default::default();
            // (the steps that read the position's rows first, in order; then those that read the graph alone)
            let with_rows = |s: &&PlacedStep| s.rows;
            let settled =
                match (self.order.iter().filter(with_rows)).any(crate::compose::steps::settles) {
                    true => {
                        self.stack_log_probs()?;
                        let rows = self.pending_rows();
                        let steps: Vec<&PlacedStep> = self.order.iter().filter(with_rows).collect();
                        let g = &mut self.doc.graph_mut();
                        crate::compose::steps::settle(g, &self.order, &steps, &rows, b)?
                    }
                    false => Vec::new(),
                };
            let mut settled = settled;
            for step in self.order[..self.below].iter().filter(|s| !s.rows) {
                if crate::compose::steps::settles(step) {
                    let g = &mut self.doc.graph_mut();
                    settled.extend(crate::compose::steps::settle(
                        g,
                        &self.order,
                        &[step],
                        &[],
                        b,
                    )?);
                }
            }
            settled.extend(spelled);
            match origin {
                None => self.base.push_unscored(b as usize),
                Some(m) => self.base.push_unscored_from(b as usize, m),
            }
            .map_err(|e| e.to_string())?;
            self.doc.push(b)?;
            if !settled.is_empty() {
                let mut g = self.doc.graph_mut();
                let token = *g
                    .token_nodes()
                    .last()
                    .ok_or("a pushed word has no Token node")?;
                self.written = crate::compose::steps::write(&mut g, token, &settled)?;
            }
            if let (Some(_), Some(a)) = (&self.numeric, author) {
                // who wrote the word, on its Token: a later saying over it is produced only if every word was
                let mut g = self.doc.graph_mut();
                let token = *g
                    .token_nodes()
                    .last()
                    .ok_or("a pushed word has no Token node")?;
                let t = g.types.id(crate::compose::numeric_step::WORD_AUTHOR);
                g.set_attr(token, t, crate::compose::numeric_step::author::encode(a))
                    .map_err(|e| format!("the word's author: {e:?}"))?;
            }
            if let (Some(n), Some(p)) = (&self.numeric, pending) {
                n.settle(&mut self.doc.graph_mut(), p)?;
            }
            self.forget_position();
        }
        self.incomplete = false;
        // the Token this id made from a word (not a spelled word's): reconstruction pushes that Token's current word
        let token = (base_tok == Some(tok)).then(|| self.doc.graph().token_nodes().len() - 1);
        self.commit(
            Transition::Push {
                id: tok,
                origin,
                token,
            },
            start,
        );
        Ok(())
    }

    /// The computation reads take `tok`: the read of this word start is made if it was not (so a document
    /// pushed without reading holds the same reads as one that was read), then the read advances with the
    /// distribution below it here, where the id reads it.
    pub(super) fn numeric_push(
        &mut self,
        tok: u32,
        origin: Option<Mode>,
    ) -> Result<Option<Pending>, String> {
        let Some(n) = self.numeric.clone() else {
            return Ok(None);
        };
        // refused before anything changes: the read's state must fit, whatever the id turns out to end
        n.room(&self.doc.graph())?;
        if self.word_start_read()? {
            // the read took room on the graph: the id is checked again, so it is refused whole (the read of the
            // word start stays made, as if it had been asked for) rather than part-way
            self.admissible(tok, origin)?;
        }
        let needs = n.needs_below(&self.doc.graph(), tok);
        let below = match needs {
            true => self.below_top()?,
            // not read for this id: any row of the right width
            false => vec![0.0; self.n_vocab()],
        };
        self.incomplete = true;
        let p = n.advance(&mut self.doc.graph_mut(), tok, &below, &mut self.traces)?;
        Ok(Some(p))
    }

    /// The open vocabulary's push: the base token to push next, if any. SPELL opens the word's region on the
    /// document graph; a character adds its node there.
    pub(super) fn push_spell(
        &mut self,
        tok: u32,
        origin: Option<Mode>,
    ) -> Result<Option<u32>, String> {
        let s = self.spell.clone().expect("spell");
        let v = s.vocab();
        if let Some(open) = &self.spelling {
            if tok == v.eow_id() {
                return Ok(Some(v.unk));
            }
            self.incomplete = true;
            s.push_symbol(&mut self.doc.graph_mut(), open.goal, tok, origin)?;
            return Ok(None);
        }
        if tok != v.spell_id() {
            return Ok(Some(tok));
        }
        let lp = self.stack_log_probs()?;
        let room = (self.base.check_push(v.unk as usize)).map_err(|e| e.to_string());
        self.incomplete = true;
        let left = self.max_tokens - self.pushed;
        let (region, goal) = s.begin(&mut self.doc.graph_mut(), &lp, origin, left)?;
        let depth = self.doc.graph().open_regions();
        self.spelling = Some(Spelling {
            region,
            goal,
            room,
            depth,
        });
        Ok(None)
    }
}
