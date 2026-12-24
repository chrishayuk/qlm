//! Whole-sentence consumers visit the same bounded graph prefix as generation.
use super::{Model, Policy, Route, Session, TokenGraph};
use crate::memory::Activation;

pub(crate) struct Position {
    pub x: Vec<f64>,
    pub first: Vec<f64>,
    pub read: Vec<f64>,
    pub activation: Option<Activation>,
    pub output: Vec<f64>,
}

impl Session<&Model> {
    /// Collect the routes actually used by the heads. Context maps share
    /// their head's route and do not contribute a second set of slots.
    pub(crate) fn fit_routes(&self, route: &Route) -> (Vec<Route>, Position) {
        let mut parts = crate::ReadParts::default();
        let p = self.position(route, true, Some(&mut parts));
        let rs = parts
            .parts
            .into_iter()
            .filter(|part| {
                matches!(
                    part.source,
                    crate::ReadSource::Primary | crate::ReadSource::Head(_)
                )
            })
            .map(|part| part.route)
            .collect();
        (rs, p)
    }
}

impl Model {
    /// Visit row t before appending token t. A supplied route is an input to
    /// the ordinary graph read. It cannot address the suffix. The callback
    /// may return the first-pass row it computed, to avoid a second read.
    pub(crate) fn walk_prefix(
        &self,
        seq: &[usize],
        positions: usize,
        policy: &Policy,
        embedding: bool,
        mut visit: impl FnMut(usize, &Session<&Model>, &Route) -> Result<Option<Vec<f64>>, String>,
    ) -> Result<(), String> {
        policy.validate_positions(positions)?;
        if positions > seq.len().saturating_add(1) {
            return Err("prefix past sentence".into());
        }
        let n = positions.saturating_sub(1);
        if seq.iter().take(positions).any(|&tok| tok > self.v) {
            return Err("token out of range".into());
        }
        let graph = if embedding {
            TokenGraph::for_features(self, n)
        } else {
            TokenGraph::new(self, n)
        }
        .map_err(|e| format!("sentence graph: {e:?}"))?;
        // Borrow the caller's policy (a matched table can be large). The session
        // owns the graph. Only incremental sessions need to own a routing rule.
        let mut s = Session::on_tokens(self, Policy::Threshold, graph)?;
        for t in 0..positions {
            let tg = s.token_graph().expect("graph session");
            let route = match policy {
                Policy::Explicit(rows) if self.arm.attention => rows[t].clone(),
                _ => self
                    .route_on_graph(tg, policy)
                    .map_err(|e| format!("route {t}: {e:?}"))?,
            };
            let first = visit(t, &s, &route)?;
            if t < n {
                let tok = seq[t];
                s.check_token(tok)
                    .map_err(|e| format!("token {t}: {e:?}"))?;
                if self.second_pass() {
                    if let Some(row) = first {
                        tg.set_first(&row)
                            .map_err(|e| format!("first pass {t}: {e:?}"))?;
                    } else {
                        s.keep_first_pass(&route);
                    }
                }
                s.take(tok).expect("graph append").without_text();
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::{bench_data, Intervention, Mode, Policy, Slot, START_NODE};

    #[test]
    fn supplied_routes_are_checked_before_visiting_any_position() {
        let m = bench_data::model(bench_data::Sizes::SMALL, true, 21);
        let seq = [1, 2, 3, 4];
        for (node, weight) in [
            (2, 1.),
            (3, 0.),
            (99, 0.5),
            (1, f64::NAN),
            (1, f64::INFINITY),
            (1, -0.1),
        ] {
            let mut routes = vec![vec![]; seq.len()];
            routes[2] = vec![Slot { node, weight }];
            assert!(Intervention::SetRoute {
                pos: 2,
                route: routes[2].clone()
            }
            .validate_route(seq.len())
            .is_err());
            let policy = Policy::Explicit(routes);
            let refused = m.walk_prefix(&seq, seq.len(), &policy, false, |_, _, _| {
                panic!("scored before validation")
            });
            assert!(refused.unwrap_err().contains("position 2"));
            for mode in [Mode::Fast, Mode::Inspect, Mode::Full] {
                assert!(m.try_execute(&seq, &policy, mode).is_err());
            }
            assert!(m.try_run(&seq, &policy).is_err());
            assert!(m.try_evaluate(&[seq.to_vec()], &policy).is_err());
        }
        for n in [0, 3, 5] {
            assert!(m.try_run(&seq, &Policy::Explicit(vec![vec![]; n])).is_err());
        }
        assert!(m
            .try_evaluate(
                &[seq.to_vec(), seq[..3].to_vec()],
                &Policy::Explicit(vec![vec![]; 4])
            )
            .is_err());
        assert!(m
            .try_run(&[], &Policy::Explicit(vec![]))
            .unwrap()
            .logp
            .is_empty());
    }

    #[test]
    fn visible_value_reads_validate_indices_weights_and_start() {
        let m = bench_data::model(bench_data::Sizes::SMALL, false, 21);
        let read =
            |tokens: &[usize], node, weight| m.read_values(tokens, &vec![Slot { node, weight }]);
        assert_eq!(
            read(&[], START_NODE, 1.).unwrap(),
            read(&[m.start()], 0, 1.).unwrap()
        );
        assert_eq!(read(&[1], 0, 1.).unwrap(), m.value_table().row(1));
        assert!(read(&[1], 1, 1.).is_err());
        assert!(read(&[1], 0, f64::NAN).is_err());
        assert!(read(&[1], 0, -1.).is_err());
        assert!(read(&[m.start() + 1], 0, 1.).is_err());
    }

    #[test]
    fn equal_words_are_distinct_graph_witnesses_and_no_suffix_is_materialised() {
        let m = bench_data::model(bench_data::Sizes::SMALL, false, 21);
        let seq = [1, 1, 2, 3];
        let route = |node| vec![Slot { node, weight: 0.75 }];
        let policy = Policy::Explicit(vec![route(START_NODE), route(0), route(1), route(0)]);
        m.walk_prefix(&seq, seq.len(), &policy, false, |t, s, r| {
            let tg = s.token_graph().unwrap();
            assert_eq!(tg.len(), t);
            assert_eq!(tg.max_tokens(), seq.len() - 1);
            assert!(tg.node_at(&tg.graph_ref(), t).is_err());
            if t == 2 {
                let a = tg.node_at(&tg.graph_ref(), 0).unwrap();
                let b = tg.node_at(&tg.graph_ref(), 1).unwrap();
                assert_ne!(a, b);
                let before = s.position(r, false, None).read;
                assert_eq!(s.position(&route(0), false, None).read, before);
                let replace =
                    |n, v: &[f64]| tg.graph().borrow_mut().set_dense(n, tg.value(), v).unwrap();
                replace(a, &vec![12.; m.d()]);
                assert_eq!(s.position(r, false, None).read, before);
                replace(b, &vec![10.; m.d()]);
                assert_eq!(s.position(r, false, None).read, vec![7.5; m.d()]);
                replace(b, &m.value_table().row(1));
                assert_eq!(s.position(r, false, None).read, before);
            }
            Ok(None)
        })
        .unwrap();
    }
}
