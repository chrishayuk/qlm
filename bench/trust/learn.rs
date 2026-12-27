use qlm_block::{mix, select::backoff};
type Weights = [W; 8];
struct Estimate {
    alpha: Weights,
    novelty: [f64; 8],
    coupled: bool,
}
fn refine(data: &[Event], prior: W, count: f64, ctx: Option<usize>, coupled: bool) -> W {
    let mut w = prior;
    for _ in 0..25 {
        let mut hits = [0.; DIM];
        let mut n = 0.;
        for e in data
            .iter()
            .filter(|e| (coupled || !e.new) && ctx.is_none_or(|g| e.group == g))
        {
            let mut p = e.p;
            if !coupled {
                p[0] /= 1. - e.unseen;
            }
            let z: f64 = w.iter().zip(p).map(|(x, q)| x * q).sum();
            for i in 0..DIM {
                hits[i] += w[i] * p[i] / z;
            }
            n += 1.;
        }
        for j in 0..DIM {
            w[j] = backoff(hits[j], n, count, prior[j]);
        }
    }
    w
}
fn estimate(data: &[Event], arms: usize, coupled: bool) -> Estimate {
    let mut w = [0.; DIM];
    w[..arms].fill(1. / arms as f64);
    let base = refine(data, w, 2., None, coupled);
    let alpha = std::array::from_fn(|i| refine(data, base, 48., Some(i), coupled));
    let freq = qlm_block::select::rate(
        data.iter().filter(|x| x.new).count() as f64,
        data.len() as f64,
        1.,
        1.,
    );
    let novelty = std::array::from_fn(|g| {
        let mut total = 0.;
        let mut hit = 0.;
        for r in data.iter().filter(|r| r.group == g) {
            total += 1.;
            hit += f64::from(r.new)
        }
        backoff(hit, total, 48., freq)
    });
    Estimate {
        alpha,
        novelty,
        coupled,
    }
}
fn prob(e: &Event, model: &Estimate, mask: u8, weak: bool) -> (f64, f64) {
    let w = &model.alpha[e.group];
    let z = model.novelty[e.group];
    let (sp, outside) = if weak {
        (e.weak[0], e.weak[1])
    } else {
        (e.p[0], e.unseen)
    };
    if !model.coupled && e.new {
        return (z * sp / outside, z);
    }
    let mut q = if model.coupled {
        w[0] * sp
    } else {
        w[0] * e.p[0] / (1. - e.unseen)
    };
    for (i, weight) in w.iter().enumerate().skip(1) {
        let j = if i >= 7 && mask & (1 << (i - 7)) == 0 {
            3
        } else {
            i
        };
        q += weight * e.p[j];
    }
    if model.coupled {
        (q, w[0] * outside)
    } else {
        ((1. - z) * q, z)
    }
}
// Independently marginalize every normal held prediction with QLM's shared linear rule.
fn check(e: &Event, m: &Estimate) {
    let (q, z) = prob(e, m, 255, false);
    let mut p = e.p;
    if !m.coupled {
        if e.new {
            assert!((q - z * p[0] / e.unseen).abs() < 1e-12);
            return;
        }
        p[0] /= 1. - e.unseen;
    }
    let w = &m.alpha[e.group];
    let mut lp = vec![p[0].ln(), (-p[0]).ln_1p()];
    let mut total = w[0];
    for i in 1..DIM {
        if w[i] > 0. {
            total += w[i];
            lp = mix::linear(&lp, &[p[i], 1. - p[i]], w[i] / total, f64::MIN_POSITIVE).unwrap();
        }
    }
    if !m.coupled {
        lp = mix::linear(&lp, &[0., 1.], z, f64::MIN_POSITIVE).unwrap();
    }
    assert!((lp[0].exp() / q - 1.).abs() < 1e-9 && (lp[0].exp() + lp[1].exp() - 1.).abs() < 1e-10);
}
#[derive(Default)]
struct Trust {
    joint: [[f64; 4]; 8],
    single: [[f64; 5]; 8],
}
fn state(e: &Event) -> usize {
    let n = e.tag.iter().filter(|&&v| v != 0).count();
    if e.tag.iter().any(|&v| v >= 3) {
        3
    } else {
        n.min(2)
    }
}
fn screen(data: &[Event], model: &Estimate) -> Trust {
    let mut s = Trust::default();
    for e in data {
        let all = prob(e, model, 255, false).0;
        let base = prob(e, model, 0, false).0;
        s.joint[e.group][state(e)] += (all / base).log2();
        for i in 0..8 {
            let drop = prob(e, model, 255 ^ (1 << i), false).0;
            s.single[i][e.tag[i]] += (all / drop).log2();
        }
    }
    s
}
impl Trust {
    fn masks(&self, e: &Event) -> (u8, u8) {
        let group = if self.joint[e.group][state(e)] >= 0. {
            255
        } else {
            0
        };
        let mut per = 0;
        for i in 0..8 {
            if self.single[i][e.tag[i]] >= 0. {
                per |= 1 << i;
            }
        }
        (group, per)
    }
}
struct Panel {
    graph: Estimate,
    mem: Estimate,
    coupled: Estimate,
    coupled_mem: Estimate,
    policy: Trust,
    smaller: Vec<(Estimate, Estimate)>,
}
impl Panel {
    fn receipt(&self) -> Value {
        json!({"graph":self.graph.alpha,"memory":self.mem.alpha,"novelty":self.graph.novelty,"coupled":self.coupled.alpha,"coupled_memory":self.coupled_mem.alpha,"group_gain":self.policy.joint,"read_gain":self.policy.single,"early":self.smaller.iter().map(|(m,g)|json!([m.alpha,g.alpha,g.novelty])).collect::<Vec<_>>()})
    }
}
fn learn_models(data: &[Event], screening: &[Event], final_size: bool) -> Panel {
    let graph = estimate(data, DIM, false);
    let policy = screen(screening, &graph);
    let mut smaller = vec![];
    if final_size {
        for n in [16, 64, 256] {
            let d = &data[..n * 48];
            smaller.push((estimate(d, 7, false), estimate(d, DIM, false)));
        }
    }
    Panel {
        graph,
        policy,
        mem: estimate(data, 7, false),
        coupled: estimate(data, DIM, true),
        coupled_mem: estimate(data, 7, true),
        smaller,
    }
}
const LABELS: [&str; 11] = [
    "memory",
    "graph",
    "cut",
    "group",
    "individual",
    "inverted",
    "combined",
    "coupled_mem",
    "coupled",
    "weak_new",
    "weak_coupled",
];
fn losses(e: &Event, m: &Panel) -> Vec<[f64; 2]> {
    let (a, b) = m.policy.masks(e);
    let mut values = vec![];
    let mut add = |model: &Estimate, mask, weak| {
        let (q, z) = prob(e, model, mask, weak);
        assert!(q > 0. && q <= 1. + 1e-10 && z > 0. && z < 1.);
        values.push([-q.log2(), z]);
    };
    add(&m.mem, 255, false);
    for mask in [255, 0, a, b, !b, a & b] {
        add(&m.graph, mask, false)
    }
    add(&m.coupled_mem, 255, false);
    add(&m.coupled, 255, false);
    add(&m.graph, 255, true);
    add(&m.coupled, 255, true);
    for (small, large) in &m.smaller {
        add(small, 255, false);
        add(large, 255, false);
    }
    values
}
fn metrics(events: &[Event], p: &Panel) -> Value {
    let mut labels = LABELS.to_vec();
    if !p.smaller.is_empty() {
        labels.extend([
            "memory16",
            "graph16",
            "memory64",
            "graph64",
            "memory256",
            "graph256",
        ]);
    }
    let mut sums = vec![[0.; 6]; labels.len()];
    let mut n = 0;
    let mut active = 0;
    let mut kept = [0; 2];
    for e in events {
        check(e, &p.graph);
        check(e, &p.mem);
        check(e, &p.coupled);
        n += usize::from(e.new);
        let (a, b) = p.policy.masks(e);
        for i in 0..8 {
            if e.tag[i] > 0 {
                active += 1;
                kept[0] += usize::from(a & (1 << i) > 0);
                kept[1] += usize::from(b & (1 << i) > 0);
            }
        }
        for (v, [l, z]) in sums.iter_mut().zip(losses(e, p)) {
            v[0] += l;
            v[1] += z;
            v[2] -= if e.new { z } else { 1. - z }.log2();
            v[3] += (f64::from(e.new) - z).powi(2);
            v[4 + usize::from(e.new)] += l;
        }
    }
    let mut result = json!({"events":events.len(),"new":n,"active":active,"kept":kept});
    for (k, mut row) in labels.into_iter().zip(sums) {
        for x in &mut row[..4] {
            *x /= events.len() as f64
        }
        result[k] = json!(row);
    }
    result
}
