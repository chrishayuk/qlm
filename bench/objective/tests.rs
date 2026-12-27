use super::*;
use index::{rename, Index, Memo, N};
#[test]
fn split_then_challenge() {
    let a = [Some(4); N];
    let mut b = a;
    b[5] = Some(0);
    let mut c = a;
    c[9] = Some(2);
    let idx = Index::from_predictions(vec![a, b, c]);
    let order = (0..N).collect::<Vec<_>>();
    let mut memo = Memo::new();
    let ask = |m: &mut Memo| idx.policy(|_| 4, &order, 2, Some(m), 2);
    let (qs, v, k) = ask(&mut memo);
    assert_eq!(qs, [5, 9]);
    assert_eq!(v, [vec![0, 2], vec![0]]);
    let (more, w, n) = ask(&mut memo);
    assert_eq!((qs.clone(), v.clone()), (more, w));
    assert!(n < k);
    let (new, t, _) = idx.remapped().interview(|_| rename(4), &order, 2, None);
    assert_eq!((new, t), (qs, v));
}
#[test]
fn indistinguishable_is_not_same() {
    let mut a = [Some(2); N];
    a[0] = None;
    let idx = Index::from_predictions(vec![a, a]);
    let (_, v, _) = idx.interview(|_| 2, &[1, 0], 2, None);
    assert_eq!(v[0], [0, 1]);
    assert!(v[1].is_empty());
    assert_eq!(idx.opaque(&[7, 7, 7], &[1, 2]), [0, 1]);
    assert!(idx.opaque(&[7, 7, 9], &[1, 2]).is_empty());
}
#[test]
fn row_budget_and_permutation() -> R<()> {
    let mut rng = Rng(42);
    let op = teacher(&task(), &mut rng)?;
    let mut m = Meter::new(33, 5000);
    let rows = Index::build(std::slice::from_ref(&op), &mut m)?;
    assert_eq!(m.expansions, 33);
    assert!(Index::build(std::slice::from_ref(&op), &mut Meter::new(32, 5000)).is_err());
    let r = Index::build(
        &[index::reverse_frame(&op)],
        &mut Meter::new(33, m.work.used + 1),
    )?;
    assert_eq!(r.values, rows.values);
    assert!(Index::build(&[op], &mut Meter::new(33, m.work.used)).is_err());
    Ok(())
}
