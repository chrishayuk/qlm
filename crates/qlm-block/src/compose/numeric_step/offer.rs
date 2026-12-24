//! The value read at a word start: its gate, the read itself (made once per word start, on the graph), and the offer
//! it leaves in force.

use super::*;

struct Estimate {
    lam: f64,
    address: Option<(Option<f64>, Vec<f64>)>,
    frame: Option<FrameState>,
}

impl NumericStep {
    /// Reuse the frame that supplied the graph address for derivation.
    fn estimate(&self, g: &Graph, words: &Stream) -> Result<Estimate, String> {
        match &self.bound.value {
            ValueSource::Words(gate) => Ok(Estimate {
                lam: gate.lam(&gate_key(words, &self.cfg.question, self.cfg.value_key))?,
                address: None,
                frame: None,
            }),
            ValueSource::Graph(a) => {
                let frame = self.frame_state(g, words, &words.nodes)?;
                let (lam, b, row) = self.address_lams_of(a, g, words, &frame)?;
                Ok(Estimate {
                    lam,
                    address: Some((b, row)),
                    frame: Some(frame),
                })
            }
        }
    }

    /// Check before upstream reads populate any caches, and again at the
    /// write boundary where earlier steps may have consumed room.
    pub(in crate::compose) fn read_target(&self, g: &Graph) -> Result<Option<NodeId>, String> {
        let newest = g
            .fold_tokens(None, |last, n| *last = Some(n))
            .map_err(|e| format!("numeric Token order: {e:?}"))?;
        self.target(g, newest)
    }
    fn target(&self, g: &Graph, newest: Option<NodeId>) -> Result<Option<NodeId>, String> {
        let e = |e: qlm_wgraph::StateError| format!("the numeric read's state: {e:?}");
        if self.spell.open(g).is_some() {
            return Ok(None);
        }
        let Some(newest) = newest else {
            return Ok(None);
        };
        if flag(g, newest, NUMERIC_CONTINUES) {
            return Ok(None);
        }
        if one(g, newest, NUMERIC_READ).is_some() || self.offer_goal(g, newest).is_some() {
            recorded_weight(g, newest, NUMERIC_READ)?;
            if self
                .bound
                .boolean
                .as_ref()
                .is_some_and(|b| b.words.is_none())
            {
                recorded_weight(g, newest, NUMERIC_READ_BOOLEAN)?;
            }
            return Ok(None);
        }
        // the read is written on the document's Token nodes: not while the caller holds a region open
        if g.open_regions() > 0 {
            return Err("the numeric read while a region is open on the document graph".into());
        }
        // room for the read's mark and its offer edge, before anything is derived or written
        dense_room(g, 1)?;
        g.room_for(0, &[(newest, 1)]).map_err(e)?;
        Ok(Some(newest))
    }

    /// The said values a Goal offers, read from its `candidate` edges.
    pub(super) fn values(&self, g: &Graph, goal: NodeId) -> Vec<(String, f64)> {
        match QuantityTypes::lookup(g) {
            Some(t) => self
                .cfg
                .expression
                .distribution(&answer_values(g, goal, &t)),
            None => Vec::new(),
        }
    }

    pub(super) fn offer_goal(&self, g: &Graph, token: NodeId) -> Option<NodeId> {
        let t = g.types.get(NUMERIC_OFFER)?;
        g.edges(token, t).first().map(|e| e.dst)
    }

    pub(super) fn offer(&self, g: &Graph, newest: Option<NodeId>) -> Result<Option<Offer>, String> {
        let Some(newest) = newest else {
            // before the first word: no frame, so no value; nothing to keep
            let lam = self.estimate(g, &Stream::default())?.lam;
            return Ok(Some(Offer {
                given: ValueRead {
                    lam,
                    values: Vec::new(),
                },
                cont: None,
                goal: None,
            }));
        };
        let goal = self.offer_goal(g, newest);
        if let Some(w) = continues(g, newest) {
            let all = ValueRead {
                lam: 1.0,
                values: goal.map_or(Vec::new(), |n| self.values(g, n)),
            };
            let (_, values, _) = self.kernel.magnitudes(&all)?;
            return Ok(Some(Offer {
                given: ValueRead::default(),
                cont: Some(ValueRead { lam: w, values }),
                goal,
            }));
        }
        Ok(one(g, newest, NUMERIC_READ).map(|lam| Offer {
            given: ValueRead {
                lam,
                values: goal.map_or(Vec::new(), |n| self.values(g, n)),
            },
            cont: None,
            goal,
        }))
    }

    /// Room for what one pushed id can make the read write on a node that exists: a saying's edges on the newest
    /// Token (when the value follows its sign word). Checked before the push changes anything, so a refusal
    /// leaves the graph and the session as they were. The rest of a settlement cannot be refused: attributes
    /// and removals take no budget, it writes no dense value, and the pushed word's own Token takes at most
    /// [`NumericStep::token_room`] edges, inside the per-node budget the composition sizes.
    pub fn room(&self, g: &Graph) -> Result<(), String> {
        let b = g.state_budgets().ok_or(NO_ROOM)?;
        match sequence(g)?.last() {
            Some(&n) if g.out_edges(n).len() + self.token_room().1 > b.max_edges => {
                Err(format!("{NO_ROOM} (edges on the newest Token)"))
            }
            _ => Ok(()),
        }
    }

    /// Makes the read of the current word start, if it has not been made: the gate, and where it opens, the
    /// frame's derivations on the graph ([`offer_in_region`]). Writes [`NUMERIC_READ`] and, with an offer,
    /// [`NUMERIC_OFFER`] on the newest Token. Nothing inside a spelled word, after the read's sign word, or
    /// before the first word. Returns whether derivations were run. A refusal writes nothing of the read; the frame's
    /// quantity mentions it wrote first (T3) are document state, made from the text, and stay: a later read addresses
    /// them as it would have.
    /// Made only by the step chain's read phase (`Operator::read`, at the order's read place): there is no other way
    /// to make it. With
    /// `every`, the frame's derivations run whatever the gate's weight (for rows: a read below `min_lam` still enters
    /// no mixture, so the distribution is unchanged).
    /// What the read wrote through [`crate::cycle::apply_writes`] (the selector's choice and the offer edge) is
    /// added to `written`.
    pub(crate) fn read_with(
        &self,
        g: &mut Graph,
        policy: &mut dyn ReadPolicy,
        every: bool,
        written: &mut crate::cycle::AppliedWrites,
    ) -> Result<bool, String> {
        let e = |e: qlm_wgraph::StateError| format!("the numeric read's state: {e:?}");
        let nodes = sequence(g)?;
        let Some(newest) = self.target(g, nodes.last().copied())? else {
            return Ok(false);
        };
        let read = g.declare_dense(NUMERIC_READ, 1).map_err(e)?;
        let words = self.read_nodes(g, nodes)?;
        let Estimate {
            lam,
            address,
            frame,
        } = self.estimate(g, &words)?;
        if let Some((b, row)) = &address {
            dense_room(g, 1 + row.len() + usize::from(b.is_some()))?;
        }
        let mut ran = false;
        let mut goal = None;
        if every || (self.kernel.selection().opens(lam)).map_err(|e| e.to_string())? {
            let mut f = match frame {
                Some(f) => f,
                None => self.frame_state(g, &words, &words.nodes)?,
            };
            if !f.state.records.is_empty() {
                // the quantities the read needs, written once (the document's state, kept whatever the read offers)
                self.write_mentions(g, &words.nodes, &mut f)?;
                policy.begin(&f.text)?;
                ran = true;
                goal = offer_in_region(g, &f, policy, &self.cfg, &self.alu)?;
            }
        }
        g.set_dense(newest, read, &[lam]).map_err(e)?;
        if let Some((b, row)) = address {
            let k = g.declare_dense(NUMERIC_READ_KEY, row.len()).map_err(e)?;
            g.set_dense(newest, k, &row).map_err(e)?;
            if let Some(b) = b {
                let t = g.declare_dense(NUMERIC_READ_BOOLEAN, 1).map_err(e)?;
                g.set_dense(newest, t, &[b]).map_err(e)?;
            }
        }
        if let Some(goal) = goal {
            let held = [crate::cycle::GraphWrite::Edge {
                from: crate::cycle::Place::Node(newest),
                relation: NUMERIC_OFFER.into(),
                to: crate::cycle::Place::Node(goal),
                weight: 1.0,
            }];
            written.extend(crate::cycle::apply_writes(g, None, &held).map_err(|e| e.to_string())?);
        }
        Ok(ran)
    }
}
