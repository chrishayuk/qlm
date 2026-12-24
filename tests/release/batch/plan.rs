#[test]
fn capture_plan() {
    use sha2::{Digest, Sha256};
    for (i, base) in bases().into_iter().enumerate() {
        let seqs = seqs(base.v);
        let separate = base.clone().with_values(Embeddings::dense(
            base.d(),
            rand(base.embed.rows() * base.d(), 0.5, 64),
        ));
        for (j, m) in [base.clone(), separate, rich(&base)]
            .into_iter()
            .enumerate()
        {
            let plan = m.read_plan(&seqs).unwrap();
            for (k, mm) in [m.clone(), refitted(&m, 100), refitted(&m, 200)]
                .into_iter()
                .enumerate()
            {
                let mut h = Sha256::new();
                let mut record = |xs: &[f64]| {
                    h.update(xs.len().to_le_bytes());
                    for x in xs {
                        h.update(x.to_bits().to_le_bytes());
                    }
                };
                let states = plan.states(&mm).unwrap();
                assert_eq!(states, executed(&mm, &seqs));
                record(&states);
                record(&mm.first_pass_states(&seqs).unwrap());
                let g = rand(plan.positions() * mm.d(), 1.0, 9);
                let credit = plan.grads(&mm, &g).unwrap();
                assert_eq!(credit, mm.read_grads(&seqs, &g).unwrap());
                record(&credit.values);
                if let Some(xs) = credit.context {
                    record(&xs);
                }
                for (values, context) in credit.heads {
                    record(&values);
                    if let Some(xs) = context {
                        record(&xs);
                    }
                }
                eprintln!("PLAN {i}/{j}/{k} {} {:x}", plan.positions(), h.finalize());
            }
        }
    }
}
