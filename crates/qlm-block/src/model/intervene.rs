//! Interventions on a recorded provenance: recompute only what they invalidate.

use super::Model;
use crate::memory::Memory;
use crate::provenance::{Counterfactual, Intervention, Provenance, Stage};
use crate::readout::Readout;
use crate::token_graph::{Table, TokenGraph};

impl Intervention {
    /// Check route edits independently of a run, before scoring a base for replay.
    pub fn validate_route(&self, len: usize) -> Result<(), String> {
        match self {
            Self::SetRoute { pos, route } if *pos < len => {
                crate::route::validate_route(*pos, route)
            }
            Self::SetSlotWeight { pos, weight, .. }
                if *pos < len && weight.is_finite() && *weight >= 0.0 =>
            {
                Ok(())
            }
            Self::ReplaceSlot { pos, node, .. } if *pos < len && *node < pos.saturating_sub(1) => {
                Ok(())
            }
            Self::SetRoute { .. } | Self::SetSlotWeight { .. } | Self::ReplaceSlot { .. } => {
                Err("invalid route edit position, weight or earlier node".into())
            }
            _ => Ok(()),
        }
    }
}

impl Provenance {
    /// Check each slot against the route in force at that edit, including
    /// rows shortened or extended by earlier SetRoute interventions.
    pub fn validate_route_edits(&self, edits: &[Intervention]) -> Result<(), String> {
        let mut counts: Vec<_> = self.routes.iter().map(Vec::len).collect();
        for edit in edits {
            edit.validate_route(counts.len())?;
            match edit {
                Intervention::SetRoute { pos, route } => counts[*pos] = route.len(),
                Intervention::ReplaceSlot { pos, slot, .. }
                | Intervention::SetSlotWeight { pos, slot, .. }
                    if *slot >= counts[*pos] =>
                {
                    return Err(format!("no slot {slot} at position {pos}"))
                }
                _ => {}
            }
        }
        Ok(())
    }
}

impl Model {
    /// Apply interventions to a recorded run and recompute only what they invalidate.
    pub fn intervene(&self, tr: &Provenance, ivs: &[Intervention]) -> Counterfactual {
        assert!(
            tr.intervenable(),
            "intervention needs a Full-mode provenance (with logits)"
        );
        let l = tr.seq.len();
        tr.validate_route_edits(ivs).expect("invalid intervention");
        let mut routes = tr.routes.clone();
        let mut from: Vec<Option<Stage>> = vec![None; l];
        let mut mem = None::<Memory>;
        let mut readout = None::<Readout>;
        let mark = |from: &mut Vec<Option<Stage>>, t: usize, s: Stage| {
            from[t] = Some(from[t].map_or(s, |o| o.min(s)))
        };
        for iv in ivs {
            match iv {
                Intervention::ReplaceSlot { pos, slot, node } => {
                    routes[*pos][*slot].node = *node;
                    mark(&mut from, *pos, Stage::Read);
                }
                Intervention::SetSlotWeight { pos, slot, weight } => {
                    routes[*pos][*slot].weight = *weight;
                    mark(&mut from, *pos, Stage::Read);
                }
                Intervention::SetRoute { pos, route } => {
                    routes[*pos] = route.clone();
                    mark(&mut from, *pos, Stage::Read);
                }
                Intervention::MemoryValue { key, value } => {
                    mem.get_or_insert_with(|| {
                        self.memory.clone().expect("the model has no memory")
                    })
                    .set_value(*key, value);
                    for (t, a) in tr.act.iter().enumerate() {
                        if a.as_ref().is_some_and(|a| a.keys.contains(key)) {
                            mark(&mut from, t, Stage::Transform);
                        }
                    }
                }
                Intervention::MemoryKey { key, value } => {
                    mem.get_or_insert_with(|| {
                        self.memory.clone().expect("the model has no memory")
                    })
                    .set_key(*key, value);
                    (0..l).for_each(|t| mark(&mut from, t, Stage::Transform));
                }
                Intervention::DecoderColumn { class, column } => {
                    readout
                        .get_or_insert_with(|| self.readout.clone())
                        .set_column(*class, column);
                    (0..l).for_each(|t| mark(&mut from, t, Stage::Decode));
                }
            }
        }
        let mem = mem.as_ref().or(self.memory.as_ref());
        let changed_readout = readout.is_some();
        let readout = readout.as_ref().unwrap_or(&self.readout);
        let mut out = Counterfactual {
            logp: tr.logp.clone(),
            recomputed: [0; 5],
            positions: Vec::new(),
        };
        let mut prefix = from
            .iter()
            .rposition(|s| s.is_some_and(|stage| stage <= Stage::Read))
            .map(|t| TokenGraph::new(self, t).expect("recorded prefix budget"));
        for t in 0..l {
            let Some(s) = from[t] else { continue };
            out.positions.push(t);
            let ce = &tr.x[t * self.width()..t * self.width() + self.d()];
            let rt = if s <= Stage::Read {
                out.recomputed[Stage::Read as usize] += 1;
                {
                    let tg = prefix.as_mut().expect("changed read");
                    tg.extend_prefix(self, &tr.seq[..t])
                        .expect("recorded prefix");
                    let g = tg.graph_ref();
                    tg.read(&g, Table::Values, &routes[t])
                        .expect("checked route")
                }
            } else {
                tr.r[t].clone()
            };
            let ft = if mem.is_some() && s <= Stage::Transform {
                out.recomputed[Stage::Transform as usize] += 1;
                self.transform(mem, ce, &rt).1
            } else {
                tr.f[t].clone()
            };
            out.recomputed[Stage::Decode as usize] += 1;
            out.logp[t] = if changed_readout {
                readout.log_prob(&self.state(ce, &rt, &ft), tr.seq[t])
            } else {
                let mut dx: Vec<f64> = rt.iter().zip(&tr.r[t]).map(|(a, b)| a - b).collect();
                if self.arm.memory {
                    dx.extend(ft.iter().zip(&tr.f[t]).map(|(a, b)| a - b));
                }
                let v1 = self.v1();
                self.readout.log_probs_delta(
                    &tr.z[t * v1..(t + 1) * v1],
                    &dx,
                    1,
                    self.d(),
                    tr.seq[t],
                )[0]
            };
        }
        out
    }
}
