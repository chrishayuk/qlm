use qlm_wgraph::basics::{NodeId, TypeId};
type Incoming = knotrail::incident::Incoming<TypeId, NodeId>;
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_incidence_matches_ordered_edges_through_edits() {
        let mut reverse = Incoming::default();
        let mut flat = Vec::<(TypeId, NodeId)>::new();
        let mut seed = 17u64;
        for _ in 0..1024 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let source = (seed >> 32) as usize % 7;
            let relation = ((seed >> 48) % 5) as TypeId;
            let pair = (relation, source);
            if seed & 3 == 0 || flat.len() < 10 {
                reverse.push(pair);
                flat.push(pair);
            } else {
                let replace = (seed & 3 == 1).then_some(((seed >> 16) % 5) as TypeId);
                let found = flat.iter().position(|&edge| edge == pair);
                assert_eq!(reverse.change(relation, source, replace), found.is_some());
                if let Some(i) = found {
                    if let Some(r) = replace {
                        flat[i].0 = r;
                    } else {
                        flat.remove(i);
                    }
                }
            }
            assert_eq!(reverse.is_empty(), flat.is_empty());
            for r in 0..=5 {
                let expected = flat.iter().filter(|e| e.0 == r).map(|e| e.1);
                assert!(reverse.sources(r).eq(expected));
                let requested = [None, Some(r), Some(relation), Some(r)];
                let actual = reverse.visits(requested);
                assert_eq!(actual.len(), flat.len());
                assert!(actual.eq(flat
                    .iter()
                    .map(|&(ty, src)| requested.contains(&Some(ty)).then_some(src))));
            }
            assert!(reverse.visits([]).eq(flat.iter().map(|_| None)));
        }
    }
}
