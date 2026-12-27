//! Planning a slot transition: the writes of one tick of the clock (see [`SlotView::transition`]).

use super::*;

impl SlotView<'_> {
    /// The graph writes of one transition at clock tick `t` (see [`SlotView::transition`]), in the order written:
    /// for each (key, slot class, value), the two Entity nodes are ensured and, for the last value of each slot, a
    /// new version written, keeping at most `max_versions` live versions per slot.
    pub fn transition(
        &self,
        subject: u32,
        span: &[u32],
        cfg: &SlotConfig,
        t: u64,
        (max_versions, identity): (u32, &IdentityPolicy),
    ) -> Result<Vec<GraphWrite>, SlotWriteError> {
        self.plan_transition(
            subject,
            span,
            cfg,
            t,
            (max_versions, &Pins::default(), identity),
            None,
            &mut |_, _| Ok(()),
        )
    }

    /// As [`SlotView::transition`], with the dependencies of the observation being planned (`limit.1`, which the
    /// budget never retires) and the observation: its Token and the mentions of the span (`observed`: None outside a
    /// push). Each key and value mention gets its identity set in the same list.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_transition(
        &self,
        subject: u32,
        span: &[u32],
        cfg: &SlotConfig,
        t: u64,
        limit: (u32, &Pins, &IdentityPolicy),
        observed: Option<(Place, &Mentions<'_>)>,
        charge: &mut Visit<'_>,
    ) -> Result<Vec<GraphWrite>, SlotWriteError> {
        let observed_at = observed.as_ref().map(|o| o.0.clone());
        let mentions = observed.as_ref().map(|o| o.1);
        if let Some(m) = mentions {
            if m.span.len() != span.len() {
                return Err("slot transition: a mention per span word"
                    .to_string()
                    .into());
            }
        }
        let n = cfg.slot_of.len();
        if subject as usize >= n {
            return Err(format!("subject {subject} outside the vocabulary 0..{n}").into());
        }
        // (key, slot class, value), in the order written, with the span position of each word's mention (None: the
        // subject's)
        let mut writes = Vec::new();
        let mut linked = Vec::new();
        for (j, &w) in span.iter().enumerate() {
            if w == subject || !cfg.is(&cfg.value, w) {
                continue;
            }
            writes.push(((subject, None), cfg.slot_of[w as usize], (w, Some(j))));
            if cfg.is(&cfg.addressable, w) {
                linked.push((w, Some(j)));
            }
        }
        let back = cfg.slot_of[subject as usize];
        writes.extend(linked.into_iter().map(|o| (o, back, (subject, None))));
        let mention = |at: Option<usize>| -> Option<Place> {
            let m = mentions?;
            Some(Place::Node(match at {
                Some(j) => m.span[j],
                None => m.subject,
            }))
        };
        let observed_prov = Provenance {
            mode: Mode::Observed,
            by: None,
            op: TRANSITION.into(),
        };
        let (max, pins, identity) = limit;
        let mut referents = referents::Referents::new(self.g, identity);
        let mut list = Vec::with_capacity(3 * writes.len());
        let mut waiting: Vec<NodeId> = Vec::new();
        let mut resolved = Vec::new();
        let mut last = BTreeMap::new();
        // Multiple assignments to the same slot of the *same occurrence*
        // settle to the final value in this span. Never equate two holder
        // mentions by label. Each has independent reverse dependencies.
        let mut final_use = BTreeMap::new();
        let mut before = BTreeMap::new();
        for (i, &(holder, class, _)) in writes.iter().enumerate() {
            final_use.insert((holder, class), i);
        }
        for (i, ((key, key_at), class, (value, value_at))) in writes.into_iter().enumerate() {
            // Entities in allocation order, even for non-final values: each mention's referent from its identity set
            let holder = referents.of(&mut list, key, mention(key_at), &observed_prov)?;
            let target = referents.of(&mut list, value, mention(value_at), &observed_prov)?;
            let said = ((key, key_at), class);
            if final_use[&said] != i {
                // Superseded in this span, unless what follows turns out to bind nothing.
                if let (Referred::One(h), Referred::One(t)) = (holder, target) {
                    if h != t {
                        before.insert(said, (i, h, t, mention(value_at)));
                    }
                }
                continue;
            }
            let (holder, target) = match (holder, target) {
                (Referred::One(h), Referred::One(t)) => (h, t),
                // a binding never takes a share: it waits on each of its unresolved mentions (holder's, target's or
                // both), each in its own Sentence, so resolving any of them wakes it
                (holder, target) => {
                    let (Some(h), Some(v), Some(at)) =
                        (mention(key_at), mention(value_at), observed_at.clone())
                    else {
                        return Err(SlotWriteError::Unscoped {
                            word: if holder == Referred::Several {
                                key
                            } else {
                                value
                            },
                        });
                    };
                    deferred::request(&mut list, h, v, at, class, t);
                    let unresolved = [(holder, key, key_at), (target, value, value_at)];
                    for (r, word, at) in unresolved {
                        if r != Referred::Several {
                            continue;
                        }
                        let Some(Place::Node(m)) = mention(at) else {
                            return Err(SlotWriteError::Unscoped { word });
                        };
                        if !waiting.contains(&m) && !self.waits(m, PendingRole::Binding)? {
                            let scope =
                                (self.sentence_of(m)).ok_or(SlotWriteError::Unscoped { word })?;
                            list.push(GraphWrite::Pending {
                                at: Place::Node(m),
                                scope: Place::Node(scope),
                                role: PendingRole::Binding,
                            });
                            waiting.push(m);
                        }
                    }
                    continue;
                }
            };
            // An Entity never holds itself (LI-15). Keep what was said, so an edit of either mention
            // can still bind it, and leave the slot to what the span said before it.
            if holder == target {
                let (Some(h), Some(v), Some(at)) =
                    (mention(key_at), mention(value_at), observed_at.clone())
                else {
                    return Err(SlotWriteError::Unscoped { word: value });
                };
                let request = deferred::request(&mut list, h, v, at, class, t);
                list.push(deferred::refused_self(request.clone(), holder));
                let Some((i, holder, target, v)) = before.remove(&said) else {
                    continue;
                };
                let alternative = Some(request);
                // Only the subject's mention can be given two values of one class, and another holder that
                // means the subject's Entity is given the subject, so nothing competes here today.
                let at = last.entry((holder.clone(), class)).or_insert(i);
                *at = i.max(*at);
                resolved.push((i, holder, class, target, [mention(key_at), v], alternative));
                continue;
            }
            // A word is not a holder. Keep every unresolved occurrence
            // above and settle only the final write per actual entity.
            last.insert((holder.clone(), class), i);
            let mentions = [mention(key_at), mention(value_at)];
            resolved.push((i, holder, class, target, mentions, None));
        }
        for (i, holder, class, target, [h, v], alternative) in resolved {
            // The last observation wins the slot, but every directed
            // occurrence must remain independently addressable. A later
            // repoint can separate two holders that share an Entity now.
            let request = match (h, v, observed_at.clone()) {
                (Some(h), Some(v), Some(at)) => Some((
                    deferred::request(&mut list, h.clone(), v.clone(), at, class, t),
                    [h, v],
                )),
                _ => None,
            };
            if let (Some((op, _)), Some(other)) = (&request, alternative) {
                list.extend(deferred::alternatives([other, op.clone()]));
            }
            if last[&(holder.clone(), class)] == i {
                let new = versions::nodes_added(&list);
                let existing = match holder {
                    Place::Node(n) => Some(n),
                    _ => None,
                };
                list.extend(self.plan_binding(
                    holder,
                    existing,
                    class,
                    target,
                    versions::Retain::Span {
                        max: max as usize,
                        pins,
                        restate: &[],
                        again: false,
                        charge: &mut *charge,
                    },
                    versions::BindingWrite {
                        revision: t,
                        new,
                        observed_at: observed_at.clone(),
                        provenance: Provenance {
                            mode: Mode::Observed,
                            by: None,
                            op: TRANSITION.into(),
                        },
                    },
                )?);
                if let Some((op, roles)) = request {
                    deferred::effect(&mut list, op, new, roles);
                }
            }
        }
        Ok(list)
    }

    /// Whether `node` already waits for `role`.
    fn waits(&self, node: NodeId, role: PendingRole) -> Result<bool, SlotWriteError> {
        Ok((crate::cycle::identity::pending(self.g, node)
            .map_err(|e| SlotWriteError::from(e.to_string()))?)
        .iter()
        .any(|p| p.0 == role))
    }

    /// The Sentence a Token belongs to: the newest Sentence node before it (a sentence's node is written before its
    /// first Token). None on a graph without sentences (the pure memory).
    fn sentence_of(&self, token: NodeId) -> Option<NodeId> {
        (0..token)
            .rev()
            .find(|&n| self.g.kind(n) == Some(NodeKind::Sentence))
    }
}
