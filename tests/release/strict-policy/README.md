# Policy retirement assessment on the merged engine

The controls rule out replacing one policy with another by matching only class totals, native odds or stored spans. Retain eight B2 and five B3 entries in the strict count. The existing shared reducers and occurrence relation are useful, but none of the tested substitutions preserves every observable. Guardian retains the independent count decision.

## What ran

Fixed Rust inputs on main `ae652cc8`, the #338 stack at `a98aa8cc` and the separate DB-72 candidate `dd453e33`. Each was exported independently. Only test modules in the exports were extended. The tests call the engine code for each arm. The runner compares two fresh processes at each revision. No adaptation of checkpoints, training, sealed examples, timing or release qualification. The graph interventions below are direct fixture manipulations. They establish behaviour at a reader boundary. Session edit legality and reconstruction require separate evidence.

## B2 decision boundaries

| Entry | What remains | Removal condition |
|---|---|---|
| 1. Exact | Floors probability before log evidence. There is also a linear variant. | Match scaling, floors and empty cases with the same admission as other offers. |
| 2. Mask | Before END a closed offer bypasses the row. An open empty offer normalises. | Remove separate eligibility choice without changing seen-word updates or gate timing. |
| 3. Spelling | Alternative spellings can collide on one outcome and continuations can be masked. | Preserve log-add of alternative masses and continuation admission, including unknown surfaces. |
| 4. Story classes | Class totals remain fixed. Shifted arithmetic is observable. | Match each class and every output bit under the replacement, including empty and singleton classes. |
| 5. Evidence | Clear selected terms and fold in running order. | Preserve cleared entries, log floors and ordered accumulation through the same admission. |
| 6. Reuse | Admits an ordered set with a complement and allocates its unprotected mass. | Retire independent odds choice after matching empty and protected cases, member orders and fitted likelihood. |
| 7. Clause | Chooses graph links over clauses. The live row is unchanged here. | Keep the graph decision and consumer evidence when removing the redundant distribution pass. |
| 8. Selected | Preserves the mass of members, then may offer global additive evidence. | Match the local row, total mass, subsequent contribution and downstream edited links. |

### Direct comparisons

* **B2.6 vs B2.8.** For the same ordered support and original log odds, 19 of 42 nonempty proper partitions differed bitwise. Nine changed bits outside the member set. The protected fifth outcome was exact. There are 16 masks over four candidate outcomes and three score patterns. The empty and full masks account for the six cases without competing branches. Increasing the gate by one raised total member mass in all 42 cases. With no competing outcome, the gated policy returned its original input even for nonzero evidence. The fixed policy changed the row. The first test incorrectly expected equal output on that arm. The failed substitution is preserved as a negative assertion in `masses.rs` for both nonzero signs. Reversed order, out-of-row and singleton infinite evidence also distinguish the admission contracts.
* **B2.4 vs B2.8.** All 512 binary assignments of nine words with a third empty class, each at four scales. Repeating fixed redistribution on each class and applying the original class correction both retained class mass within 1e-14. They differed in 1,040 of 2,048 rows, by up to 8.881784197001252e-16 in log probability. The counts of rows with different bits were 392, 242, 186 and 220 of 512 at scales −2, 0, 0.25 and 1 respectively. `cycle/selection/two_step.rs` shares the reduction but preserves the placement of additions in `Order::Shift` and `Order::Share`.
* **B2.7 vs B2.8.** Five supplied clause link weights in both insertion orders. Every clause application returned the exact base row. The downstream member log odds moved monotonically by half the log link odds in all ten cases. Removing both links returned the exact base row. The word-mixing comparison in `clause_read/mod.rs` is test-only. Deleting it cannot retire the live clause choice.
* B2.1/2/3/5 are source assessments. This panel did not requalify their historical checkpoints.

## B3 decision boundaries

**B3.1 vs B3.4.** The same graph supplied one stored depth-two relation to R28 and Reuse. R28 used a zero address at every Token, giving all eligible places the same weight. Reuse used the copy run feature with unit weight and the original branch odds. The two prefix matches ended just before positions 2 and 6. We crossed two follower orders, equal or distinct follower words and two graph allocation layouts. R28 admitted both places and added their mass for coincident followers. Reuse chose the latest tied occurrence per form. END was a copy follower and was excluded as a Reuse word.

| Change | R28 prediction | Reuse prediction | Additional observation |
|---|---|---|---|
| Change one follower from observed to statistical | 16/16 changed | 0/16 changed | Only that candidate place was removed. The position-node sham was inert and all restorations exact. |
| Detach one match-prefix Form | 16/16 changed | 0/16 changed | 12/16 Reuse winner lists changed despite identical output. |
| Detach one follower Form | 0/16 changed | 8/16 changed | 12/16 Reuse winner lists changed. Copy places, weights and raw masses were stable. |
| Omit follower origin | 8/8 refused | 8/8 unchanged after origin restoration | Read-only revision preserved. |
| Supply extended follower ID | 8/8 accepted at copy inspection | 8/8 outside-vocabulary refusal | Copy inspection retained its weight. No extended distribution claim. |

**B3.3 vs B3.4.** The checked-in retirement panel on main reproduced all 904 baseline records twice. Its 24 Rules interventions redirect one ordered relation while holding text constant. Rules follows the new endpoint. Reuse keeps its lexical evidence and row. A replacement must consume those edited relations and preserve Rule veto and provenance. The existing v1 search and its short-document bound remain. Preserve Workbench Rules, Reuse v3 and historical copy support separately.

**B3.2 and B3.5.** Sentence membership, origin and repetition determine story eligibility. Clause membership, shared-word exclusion and source competition determine selected evidence. The clause link comparison above tests one consumption boundary. No full story-versus-clause equivalence is established.

## Recommended deletion order

1. For B3.3 and DB-41, first make the ordinary graph read reproduce the directed WRRU intervention at document length. Remove the v1-specific search and interpreter together only after that proof. A suffix-only replacement already fails at four tokens. Preserve the historical codec. Check every destination and veto, including repeated endpoints, limits, cancellation and replay.
2. For B2.7, the removable cost is the unchanged row clone in `ClauseRead::apply`. Its consumer in `cycle/distribution.rs` still expects an owned output, accounting and a dense effect. Only remove that pass if the existing graph cycle preserves the effect, work, refusal priority and subsequent selection links. This deletion alone earns zero strict count credit.
3. Keep DB-65/68 and DB-67 open. A fixed/gated flag, a common normaliser or choosing only the latest span cannot justify closing them. The registration of score units and order must remain externally testable.

## Reproduction

Run the following from the repository root with the Rust dependencies already cached. Each destination must be new. Only the current checkout supplies the test scripts. The runner exports the named revision, records its full commit ID and extends its Rust test modules. Each arm calls the engine's existing readers or selection operations. It never trains a model or writes the checkout.

```sh
for rev in ae652cc810930f244a88cd74b2fa47757c9ede2e \
           a98aa8ccc22f59179c878ca12b07e6c45a944c8d \
           dd453e33d917fc09fa9790ae07b161fb9ebc6b3f
do
    bash tests/release/strict-policy/check.sh "$rev" "${TMPDIR:-/tmp}/strict-$rev"
done
bash tests/release/retirement/check.sh ae652cc8 "${TMPDIR:-/tmp}/retirement-ae652cc8"
```

The last command is the separate [904-record panel](../retirement/check.sh). Its seven per-family digests are checked by that runner. The combined first and repeat streams both hashed to `805aaddefdd049488b81a60b83c6e7f06d1f0b83b1e2081d7def87a41ef1eabe` on main.

The three original comparison streams were identical across all three revisions on aarch64-apple-darwin with rustc 1.98.0. Numerical bits, debug rendering and the Rust test name on the first line of each case are part of those digests. A different toolchain or host needs a separate comparison before drawing a semantic conclusion. The runner checks counts, repeat equality and the original [SHA-256 digests](baseline.sha256). Counts include check summaries.

| Stream | Lines | Contents |
|---|---:|---|
| primary | 69 | 48 mass comparisons, three admission errors, 16 origin changes and two summaries |
| boundary | 49 | 32 detached forms, eight missing origins, eight extended IDs and one summary |
| classes | 2,060 | 2,048 class comparisons, ten directed link rows and two summaries |

A failed hash leaves the log and per-stream files in the destination for inspection. Keep the original baselines when reviewing a changed decision. New outputs alone cannot establish that a path was deleted.
