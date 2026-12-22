// Diagnostic fragment inserted in the existing reference_handoff test.
// A committed descendant may retain a snapshot. Test separately whether a
// future invocation can see the old product after its payload is stale.
{
    use qlm_block::cycle::{apply_writes, selection::commit};
    let mut observed = [0; 2];
    let expect_gap = std::env::var_os("QLM_TEST_EXPECT_RAW_GAP").is_some();
    for i in 0..2 {
        for commit_product in [false, true] {
            for value in [3, 5] {
                let mut b = g.clone();
                let payload = b.edges(first[i], t.derived_from)[0].dst;
                if commit_product {
                    let writes = commit(&b, goal, first[i]);
                    apply_writes(&mut b, None, &writes).unwrap();
                }
                assert!(is_eligible(&b, first[i]).unwrap());
                b.set_attr(tokens[i], t.value, Value::int(value)).unwrap();
                assert_eq!(target(&b, uses[i]), Ok(tokens[i]));
                assert!(!is_eligible(&b, payload).unwrap());
                assert!(is_eligible(&b, first[1 - i]).unwrap());
                let eligible = is_eligible(&b, first[i]).unwrap();
                let available = operands(&b, &t, &|_| vec![]).unwrap()
                    .iter().any(|o| o.node == first[i]);
                println!("DELIVERY owner={i} committed={commit_product} revision_value={value} old_eligible={eligible} old_operand={available}");
                let expected = commit_product && expect_gap;
                assert_eq!((eligible, available), (expected, expected),
                    "unexpected stale product visibility for owner {i}, committed={commit_product}, value={value}");
                observed[usize::from(commit_product)] += 1;
            }
        }
    }
    assert_eq!(observed, [4, 4]);
}
