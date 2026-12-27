//! Transpose native behaviour rows once. Discard the index without losing a program.
use super::*;
use qlm_block::capability_address::{all_families, fit_capability_address, CapabilityRecord};
use qlm_program::graph::Next;
use qlm_synth::rows::{Domain, RowPlan, Rows};
use std::collections::BTreeMap;
pub(super) const N: usize = 33;
pub(super) fn reverse_frame(op: &Operation) -> Operation {
    let mut new = op.clone();
    let map = |r: Reg| {
        if r.0 < op.data {
            Reg(op.data - 1 - r.0)
        } else {
            r
        }
    };
    new.graph.nodes = qlm_program::compose::relabel(&op.graph, &map, 0, Some(Next::Halt));
    new.inputs = op.inputs.iter().copied().map(map).collect();
    new.outputs = op.outputs.iter().copied().map(map).collect();
    new
}
pub(super) type Memo = BTreeMap<(Vec<usize>, Vec<usize>), usize>;
pub(super) struct Index {
    pub values: Vec<[Option<i64>; N]>,
    postings: BTreeMap<(usize, i64), Vec<usize>>,
}
impl Index {
    pub fn build(ops: &[Operation], meter: &mut Meter) -> R<Self> {
        let mut rows = Rows::new(
            ops,
            RowPlan {
                domain: Domain { lo: -16, hi: 16 },
                executions_per_expansion: 1,
                max_rows: ops.len(),
            },
        )
        .map_err(|e| format!("{e:?}"))?;
        let mut values = vec![[None; N]; ops.len()];
        let mut postings = BTreeMap::<(usize, i64), Vec<usize>>::new();
        for (i, line) in values.iter_mut().enumerate() {
            let row = rows
                .row(Operator::Call(i), 0, &[], (0, &[]), meter)
                .map_err(|e| format!("{e:?}"))?;
            for (y, inputs) in row.outputs() {
                for &x in inputs {
                    let q = (x + 16) as usize;
                    line[q] = Some(y);
                    postings.entry((q, y)).or_default().push(i);
                }
            }
        }
        Ok(Self { values, postings })
    }
    pub fn stats(&self) -> Value {
        json!({"cells":self.values.len()*N,"postings":self.postings.len(),"memberships":self.postings.values().map(Vec::len).sum::<usize>(),"response_bytes":std::mem::size_of_val(self.values.as_slice())})
    }
    pub fn consistent(&self, feedback: &[i64], probes: &[usize], checks: &mut usize) -> Vec<usize> {
        let mut lists = probes
            .iter()
            .map(|&q| {
                self.postings
                    .get(&(q, feedback[q]))
                    .map_or(&[][..], Vec::as_slice)
            })
            .collect::<Vec<_>>();
        lists.sort_by_key(|v| v.len());
        lists[0]
            .iter()
            .copied()
            .filter(|i| {
                lists[1..].iter().all(|p| {
                    *checks += 1;
                    p.binary_search(i).is_ok()
                })
            })
            .collect()
    }
    fn split(&self, viable: &[usize], remaining: &[usize], cells: &mut usize) -> usize {
        if viable.len() < 2 {
            return 0;
        }
        let mut best = (u64::MAX, 0);
        for (j, &q) in remaining.iter().enumerate() {
            let mut counts = BTreeMap::new();
            let mut sum = 0;
            for &i in viable {
                *cells += 1;
                let c = counts.entry(self.values[i][q]).or_insert(0u64);
                sum += 1 + 2 * *c;
                *c += 1;
            }
            if sum < best.0 {
                best = (sum, j);
            }
        }
        best.1
    }
    // The only feedback access during question selection is via the chosen index.
    pub fn interview(
        &self,
        reveal: impl Fn(usize) -> i64,
        order: &[usize],
        limit: usize,
        memo: Option<&mut Memo>,
    ) -> (Vec<usize>, Vec<Vec<usize>>, usize) {
        self.policy(reveal, order, limit, memo, 0)
    }
    pub fn policy(
        &self,
        reveal: impl Fn(usize) -> i64,
        order: &[usize],
        limit: usize,
        mut memo: Option<&mut Memo>,
        defer: usize,
    ) -> (Vec<usize>, Vec<Vec<usize>>, usize) {
        let mut remaining = order.to_vec();
        let mut probes = vec![];
        let mut cells = 0;
        let mut viable: Vec<_> = (0..self.values.len()).collect();
        let mut stages = vec![];
        for _ in 0..limit {
            let known = viable.partition_point(|&i| i < defer);
            let pool = if known > 1 {
                &viable[..known]
            } else {
                &viable[..]
            };
            let j = match memo.as_deref_mut() {
                Some(cache) if pool.len() > 1 => *cache
                    .entry((pool.to_vec(), remaining.clone()))
                    .or_insert_with(|| self.split(pool, &remaining, &mut cells)),
                _ => self.split(pool, &remaining, &mut cells),
            };
            let q = remaining.remove(j);
            let answer = reveal(q);
            probes.push(q);
            cells += viable.len();
            viable.retain(|&i| self.values[i][q] == Some(answer));
            stages.push(viable.clone());
        }
        (probes, stages, cells)
    }
    pub fn opaque(&self, feedback: &[i64], probes: &[usize]) -> Vec<usize> {
        // With no cross-population output dictionary only equality is identifiable.
        self.values
            .iter()
            .enumerate()
            .filter_map(|(i, line)| {
                probes
                    .iter()
                    .all(|&j| {
                        line[j].is_some()
                            && probes
                                .iter()
                                .all(|&k| (line[j] == line[k]) == (feedback[j] == feedback[k]))
                    })
                    .then_some(i)
            })
            .collect()
    }
}
pub(super) fn popularity(lib: &Library, r: &mut Rng) -> R<(Vec<usize>, Value)> {
    let ids = lib.entries().map(|(id, _)| id).collect::<Vec<_>>();
    let mut order = (0..ids.len()).collect::<Vec<_>>();
    r.permute(&mut order);
    let records = order
        .iter()
        .take(16)
        .enumerate()
        .flat_map(|(j, &i)| std::iter::repeat_n(i, 16 - j))
        .map(|i| CapabilityRecord {
            capability: ids[i],
            features: vec![],
        })
        .collect::<Vec<_>>();
    let fitted = fit_capability_address(&records, 1., &all_families())?;
    let scores = fitted.log_scores(&[], &ids);
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    Ok((order, fitted.to_json()))
}

impl Index {
    // Amortised, label-free control. Choose a common sequence of columns that
    // separates the most pairs, recomputing the current partition each round.
    pub fn fixed(&self, order: &[usize], limit: usize) -> (Vec<usize>, usize) {
        let mut group = vec![0usize; self.values.len()];
        let mut todo = order.to_vec();
        let mut chosen = vec![];
        let mut scans = 0;
        for _ in 0..limit {
            let mut best = (u64::MAX, 0);
            for (j, &q) in todo.iter().enumerate() {
                let mut counts = BTreeMap::new();
                let mut sum = 0;
                for (i, line) in self.values.iter().enumerate() {
                    scans += 1;
                    let n = counts.entry((group[i], line[q])).or_insert(0u64);
                    sum += 2 * *n + 1;
                    *n += 1;
                }
                best = best.min((sum, j));
            }
            let q = todo.remove(best.1);
            let mut ids = BTreeMap::new();
            for (i, line) in self.values.iter().enumerate() {
                let id = ids.len();
                group[i] = *ids.entry((group[i], line[q])).or_insert(id);
                scans += 1;
            }
            chosen.push(q);
        }
        (chosen, scans)
    }
    pub fn remapped(&self) -> Self {
        // Supply only a common symbol dictionary at the boundary. A collision-free
        // permutation on i64 preserves equality while destroying magnitude and order.
        let values = self
            .values
            .iter()
            .map(|r| r.map(|v| v.map(rename)))
            .collect::<Vec<_>>();
        let postings = self
            .postings
            .iter()
            .map(|(&(q, v), ids)| ((q, rename(v)), ids.clone()))
            .collect();
        Self { values, postings }
    }
}
pub(super) fn rename(x: i64) -> i64 {
    x.rotate_left(31) ^ 0x1d281c2a6d5921
}
impl Index {
    pub fn from_predictions(values: Vec<[Option<i64>; N]>) -> Self {
        Self {
            values,
            postings: BTreeMap::new(),
        }
    }
}
