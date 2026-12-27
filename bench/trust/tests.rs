#[cfg(test)]
mod contracts {
    use super::*;
    fn data(new: bool) -> Event {
        let mut p = [0.0; DIM];
        p[0] = 0.01;
        if !new {
            p[1..].fill(0.2);
            p[7] = 0.8;
            p[8] = 0.025;
        }
        Event {
            p,
            new,
            group: 3,
            tag: [1, 1, 0, 0, 0, 0, 0, 0],
            unseen: 0.3,
            weak: [0.02, 0.9],
        }
    }
    #[test]
    fn normalization_and_exchange() {
        let mut a = data(false);
        let mut b = data(false);
        let mut c = data(true);
        a.p[0] = 0.4;
        b.p[0] = 0.3;
        c.p[0] = 0.3;
        for i in 1..DIM {
            b.p[i] = 1. - a.p[i]
        }
        let events = [a, b, c];
        let gate = estimate(&events, DIM, false);
        for mask in 0..=255 {
            let total: f64 = events.iter().map(|r| prob(r, &gate, mask, false).0).sum();
            assert!((total - 1.).abs() < 1e-10);
            for e in &events {
                let q = prob(e, &gate, mask, false);
                let swap = prob(e, &gate, mask, true);
                assert_eq!(q.1, swap.1);
                if !e.new {
                    assert_eq!(q.0, swap.0)
                }
            }
        }
    }
    #[test]
    fn screen_reads() {
        let a = data(false);
        let gate = estimate(&[], DIM, false);
        let (_, m) = screen(std::slice::from_ref(&a), &gate).masks(&a);
        assert_eq!(m & 3, 1);
        assert!(prob(&a, &gate, m, false).0 > prob(&a, &gate, 255, false).0);
    }
    #[test]
    fn permutations() {
        for s in [1061, 2039, 4093] {
            let mut a = shuffled(16384, s);
            assert_eq!(a, shuffled(16384, s));
            a.sort();
            assert_eq!(a, shuffled(16384, 0));
        }
    }
    #[test]
    fn empty_evidence_is_finite() {
        let gate = estimate(&[], DIM, false);
        let e = data(true);
        assert_eq!(gate.novelty, [0.5; 8]);
        assert_eq!(prob(&e, &gate, 0, false), prob(&e, &gate, 255, false));
    }
}
