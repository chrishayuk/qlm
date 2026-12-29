//! The value read at a word start: its gate, the read itself (made once per word start, on the graph), and the offer
//! it leaves in force.

use super::*;

enum Observation {
    Start {
        lam: f64,
        boolean: Option<f64>,
        goal: Option<NodeId>,
    },
    Transfer {
        weight: f64,
        goal: NodeId,
    },
}

impl NumericStep {
    /// Check before upstream reads populate any caches, and again at the
    /// write boundary where earlier steps may have consumed room.
    pub(in crate::compose) fn read_target(&self, g: &Graph) -> Result<Option<NodeId>, String> {
        let newest = g
            .fold_tokens(None, |last, n| *last = Some(n))
            .map_err(|e| format!("numeric Token order: {e:?}"))?;
        self.target(g, newest)
    }
    fn target(&self, g: &Graph, newest: Option<NodeId>) -> Result<Option<NodeId>, String> {
        let e = |e: crate::state::StateError| format!("the numeric read's state: {e:?}");
        if self.spell.open(g).is_some() {
            return Ok(None);
        }
        let Some(newest) = newest else {
            return Ok(None);
        };
        if self.observed(g, newest)?.is_some() {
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

    /// Check the read as one observation. A partial record must not
    /// trigger another estimation or silently become a different read.
    fn observed(&self, g: &Graph, n: NodeId) -> Result<Option<Observation>, String> {
        let mut links = g
            .types
            .get(NUMERIC_OFFER)
            .into_iter()
            .flat_map(|t| g.outgoing(n).of(t));
        let link = links.next();
        if links.next().is_some()
            || link.is_some_and(|e| {
                e.qualifier.is_some() || g.kind(e.dst) != Some(crate::state::NodeKind::Goal)
            })
        {
            return Err("numeric offer requires a unique Goal".into());
        }
        let read = one(g, n, NUMERIC_READ);
        let boolean = one(g, n, NUMERIC_READ_BOOLEAN);
        let key = one(g, n, NUMERIC_READ_KEY);
        if let Some(marker) = g.types.get(NUMERIC_CONTINUES).and_then(|t| g.attr(n, t)) {
            if marker != &Value::Bool(true) {
                return Err("invalid numeric continuation marker".into());
            }
            let Some(e) = link else {
                return Err("numeric transfer needs its offer".into());
            };
            if read.is_some()
                || boolean.is_some()
                || key.is_some()
                || !(0.0..=1.0).contains(&e.weight)
            {
                return Err("invalid numeric transfer".into());
            }
            return Ok(Some(Observation::Transfer {
                weight: e.weight,
                goal: e.dst,
            }));
        }
        if read.is_none() && boolean.is_none() && key.is_none() && link.is_none() {
            return Ok(None);
        }
        if link.is_some_and(|e| e.weight != 1.) {
            return Err("numeric start needs a unit Goal edge".into());
        }
        let lam = recorded_weight(g, n, NUMERIC_READ)?;
        if let Some(columns) = &self.bound.value.columns {
            columns.read_key(g, n)?;
        } else if key.is_some() {
            return Err("unexpected numeric address key".into());
        }
        let boolean = if self.bound.value.has_second() {
            Some(recorded_weight(g, n, NUMERIC_READ_BOOLEAN)?)
        } else if boolean.is_some() {
            return Err("unexpected numeric Boolean weight".into());
        } else {
            None
        };
        Ok(Some(Observation::Start {
            lam,
            boolean,
            goal: link.map(|e| e.dst),
        }))
    }

    pub(super) fn offer(&self, g: &Graph, newest: Option<NodeId>) -> Result<Option<Offer>, String> {
        let Some(newest) = newest else {
            // before the first word: no frame, so no value; nothing to keep
            let estimate = self.query(g, &Stream::default(), &self.bound.value)?;
            return Ok(Some(Offer {
                boolean: estimate.address.and_then(|(weight, _)| weight),
                given: ValueRead {
                    lam: estimate.lam,
                    values: Vec::new(),
                },
                cont: None,
                goal: None,
            }));
        };
        match self.observed(g, newest)? {
            None => Ok(None),
            Some(Observation::Transfer { weight, goal }) => {
                let all = ValueRead {
                    lam: 1.,
                    values: self.values(g, goal),
                };
                let (_, values, _) = self.kernel.magnitudes(&all)?;
                Ok(Some(Offer {
                    given: ValueRead::default(),
                    boolean: None,
                    cont: Some(ValueRead {
                        lam: weight,
                        values,
                    }),
                    goal: Some(goal),
                }))
            }
            Some(Observation::Start { lam, boolean, goal }) => Ok(Some(Offer {
                boolean,
                given: ValueRead {
                    lam,
                    values: goal.map_or(Vec::new(), |n| self.values(g, n)),
                },
                cont: None,
                goal,
            })),
        }
    }

    /// Room for what one pushed id can make the read write on a node that exists: a saying's edges on the newest
    /// Token (when the value follows its sign word). Checked before the push changes anything, so a refusal
    /// leaves the graph and the session as they were. The rest of a settlement cannot be refused: attributes
    /// and removals take no budget, it writes no dense value, and the pushed word's own Token takes at most
    /// [`NumericStep::token_room`] edges, inside the per-node budget the composition sizes.
    pub fn room(&self, g: &Graph) -> Result<(), String> {
        let b = g.state_budgets().ok_or(NO_ROOM)?;
        match sequence(g)?.last() {
            Some(&n) if g.outgoing(n).as_slice().len() + self.token_room().1 > b.max_edges => {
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
        let e = |e: crate::state::StateError| format!("the numeric read's state: {e:?}");
        let nodes = sequence(g)?;
        let Some(newest) = self.target(g, nodes.last().copied())? else {
            return Ok(false);
        };
        let read = g.declare_dense(NUMERIC_READ, 1).map_err(e)?;
        let words = self.read_nodes(g, nodes)?;
        let key::Estimate {
            lam,
            address,
            frame,
        } = self.query(g, &words, &self.bound.value)?;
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
