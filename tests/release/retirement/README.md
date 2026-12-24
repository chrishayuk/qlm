# Checking policy removals

Delivery owns these regression checks. Engine owns production deletions.
Guardian independently decides which policies remain separately counted.
The [retirement map](../../../docs/release/retirement.md) covers the whole inventory.

From a checkout containing the review revision, run the following with the
locked Cargo dependencies available locally. Use a new directory for each
revision. The output includes a complete source export and its build.

```sh
perl -e 'alarm 900; exec @ARGV' bash tests/release/retirement/check.sh \
  HEAD /tmp/qlm-policy-before
```

Run from the matching checkout on each side of the numeric address API change.
For example, use the harness on `6f612b76` for that parent. For
`59249f7e` use this corrected harness with `59249f7e` as the revision.
The key decoder now returns a Result. A decoding error fails the test
before checking the key and the gate. The frozen hashes are unchanged.

Repeat with the candidate commit and a different destination. The runner only
appends test code in the exported tree. It checks the Engine lexical edit test once, invokes seven Rust tests twice,
compares the ordered records across processes and checks each family against
the pinned baseline. Inspect the two directories with e.g.
`diff -u /tmp/qlm-policy-before/B28.rows /tmp/qlm-policy-after/B28.rows`.
Use the same toolchain and machine for both runs. Full evidence includes
debug formatting and fixture node numbers. Investigate a difference before
claiming a semantic change. Never refresh the baseline from the candidate
to clear a failed check.

| File | Rows | What the check observes |
|---|---:|---|
| B2 | 192 | Fixed mass and supplied odds over all 16 subsets of four outcomes with a protected fifth. Includes empty and full sets. |
| B26 | 480 | Reuse evidence and final bits across the same subset sizes, five odds, three slopes and a ruled-out word control. Unknown and END retain their bits. |
| B28 | 84 | Selected witnesses, eligibility, redistribution, resolved strength and final bits. Seven selection arrangements include missing links and a rival weighted at 1e-12. Each has three word weights and four contribution settings. |
| B3 | 16 | Two followers at equal depth, same or different forms, four limits and two orders. Captures the individual graph witnesses and the projected winners. |
| RULES | 24 | Redirect the active successor and a separate irrelevant link on identical graphs. Require changed Rules probabilities and witness, unchanged Reuse evidence and bits, and exact restoration. |
| B4 | 75 | Fixed-position reuse probability, target log probability, gate and word losses and local derivatives for five target kinds. No optimiser runs. |
| B5 | 33 | Three 11-token streams through a numeric composition with a K-only address table. Checks the actual graph key, gate weight, complete next row and session replay. Uses the existing synthetic flat derivation fixture. |

These are open regression fixtures. B2.6 and B2.8 can have different mass
constraints after sharing execution. B3 records the current loss of alternative
winners after projection. B5 records how the current input is classified.
Matching output alone cannot demonstrate which state supplied a decision.
A replacement needs a source audit and causal tests on its ordinary graph
path. Keep previously held checkpoints and qualification populations separate.

The RULES comparison is a synthetic graph test. It constructs distance-one
links and uses the rule reader’s checked edit entry. The session-level
`OccurrenceLinks` edit in `crates/qlm-block/tests/native_write.rs` covers
logged edits separately. The baseline intentionally fails if Reuse starts
following the Rules link. A unified implementation must retain both
configured behaviours, or present the semantic change for separate review.
The 24 cases do not qualify WRRU at document length.

The 904 original rows matched across the single-word parser removal. They
cannot prove which code supplied the lexical key. The separate exact-name
test requires a legal post-question Token edit to change the key, a Form-only
edit to preserve it and a refused edit to leave the session intact. Check
the source diff independently for deletion of the per-position parser.

B3 asserts the winning occurrence, including the later equal-length witness.
B28 checks every eligible word and its mass against the two supplied source
weights, including the two separate observations of HAS. B4 checks gate
probabilities, word and gate losses and both derivatives against a two-choice
closed form. These assertions supplement the unchanged bit fingerprints.
