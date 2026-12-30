# Delivery evidence • 22 December 2026

Development checks only. [Intake and outstanding gates](consolidation.md). [Commands](../../tests/release/README.md). No sealed population, new acquisition or model promotion.

## Frozen main

Delivery used main 42a37bc8433e3009d3fd6e8c053c3624831fa14e with an isolated target directory. The release CLI SHA-256 was 7e50773288bb450b732037a0faceb0cc87dc3faa004aabf003320c1a02784761. The response headers reported that exact commit. The comparison omits only engine_revision field values across builds. Raw output including the header must match on the second run of each build.

| Check | Main observation |
|---|---|
| Native 1 d551bac5 | 20 arrays and vocabulary verified. 200/200 greedy responses matched 3964c6f4. Exact fresh-process replay. |
| Native 1 observed-prefix scoring | 320 stories, 55,336 words, perplexity 29.917537739019565. Byte-identical scores, SHA-256 46dc34d6d97e6373fa8707e5fad791dd2019986c980ba879de0911187b076bf2. |
| COMPOSE-005 regulated 6148019a | 23 arrays and vocabulary verified. 600 factual distributions with evidence and 200 story responses matched 138059bf. Exact fresh-process replay. |
| COMPOSE-005 causal controls | 512/512 distributions changed after removal, 1080.3087081596966 bits lost. 512 exact irrelevant edits, restorations and replays. Output SHA-256 f4f42485256b83b0d925e8af34a901de32ef6141b15cd7a83b307b4354c94ea9. |
| Historical B2Y 08a5777f | 133/133 package entries verified. Historical engine fcfcf2c reproduced its documented greedy opening in its own package. |
| Gym custody | 5,974 distinct exposed prompts, including four and eight additional exclusions. Keep their derivatives excluded. |
| Workbench 0.2.0 | NativeChecks, ServerChecks and FaultChecks passed against main. All four bundled fixture requests and header matched ae6a160a except revision. Fresh CLI processes matched exactly. Isolated test resources only. Shipping pin unchanged. |
| Fit provenance | Nine original requests and stored reference records checked with parent arrays and vocabulary. Both frozen copy-run fits reproduced on main, including the shifted control. Candidate refits pending. |
| Main CI replay | Release workspace 1,528 passed, zero failed, seven ignored. Formatting, Clippy with warnings denied, invariant checks, review and Python boundary tests passed. Graph dependence results SHA-256 0b6e3e407f22d2035b2a61ada621a29b1d8e500a22f0aa6a63e6f921c530dd2a. |

Delivery also checked the response comparator against archived 3964c6f4. Native 1 and COMPOSE-005 produced the same normalised digests on both runs. The conditional evidence on 005 includes multiple engine_revision fields in one response.

## Occurrence review

[Guardian's final assessment of e35cecbd](https://github.com/chrishayuk/qlm/pull/324#issuecomment-7956642325) reproduces all nine frozen fits. Before merging, resolve both the original DB-67 and LI-10 wording and compatibility with extended input IDs on the copy read.

Delivery repeated the five focused commands in [the follow-up recount](https://github.com/chrishayuk/qlm/blob/29cf333c7b52a6f74e100337e9d6732b2be92724/docs/architecture/recount-322.md) against a clean archive of 29cf333c. All 37 tests passed. This revision restores the DB-67 exit. Addressable graph storage remains outstanding. C1 preserves winner features while the group mass changes. C2 and C7 compare odds under a common normaliser. C9 tests within-clause repetition separately from a shared form. Guardian should review those distinctions. The shifted control now follows first active occurrence order, which changes some edited rows. Preserve the earlier controls for comparison.

The 168 composed manifest configurations in Delivery's local qualification archive contain no copy_read step. The two copy-run fits exercise reuse. For the real copy step, Delivery located a separate immutable DEL4 migration fixture df079e6c in the historical experiment archive. The original B2Y package stayed on its own revision.

The [spelling and copy test](https://github.com/chrishayuk/qlm/blob/0979580a/tests/release/open_vocab.py) verified 127 arrays and vocabulary. One familiar and four unfamiliar prompts produced identical complete responses across main, e35cecbd and 29cf333c after excluding only engine revision values. Each CLI repeated byte for byte in a second process. Normalised SHA-256 was 3a2791c64cc339b7235053c27d10f2477c65e0622bd9582f6a8cbe15c47bb5bd. All rows contained copy place evidence. Four prompts used input IDs at or above 8526. The session maps a completed spelling to the base unknown ID in compose/session/push.rs. Directly storing an extended ID on a Token therefore needs its own test. See extended_tokens_do_not_change_the_original_boundary on 29cf333c.

Main CLI e3484c1a10373a0a1d29ce4b17974f61483311e193e8c581b1445c91039952ae ran the two copy refits and this comparison. The earlier main CLI 7e507732 used for Workbench and the baseline panels also repeated the five prompts exactly. The other CLIs were 776ac9d7b922ee8afbf2fcece568f8b37766e32d42b89bc67bbdcb74f14256df and 26c62f35d5753150b8e69c61c777cd2703cf83f4ba87381bfa76a6f933329a4c respectively.

## Independent increments

Maths recorded source manifests before isolated verification. Delivery compared them against the committed archives. All 986 D4 files at b81b73a9 and 988 reference files at 2ebe10ae matched. This compares contents and names only.

On D4, 13 lifecycle traces matched in two fresh processes and replayed individually, SHA-256 4aca4b0fb0d402d2068d64d468badac3f217361928b9237d4fca3e4eb491ca95. Moving the holder away and back restored both targets. All four earlier effects became historical and ineligible. Both replacements were current and eligible. Maths separately reproduced 33 branch records and 15 early/late comparisons. Check traversal admission separately, including ended requests.

On ADDRESS-001, Maths observed 12/12 logged mention replay checks. The four accepted explicit reference binds all diverged on node count during replay. The fifth bind refused without changing replay. The supplied operation is missing from the session history. This is a negative control for automatic reference production.

## Combined source preflight

Without changing any branch, merge tree 2ebe10ae with e4a1ddd5 and then b81b73a9 using base e35cecbd. Add 2b7704b9 and b0e0c447 using base 42a37bc8. Git produced cc12c54d187eee7f8eac0de550785dd1f62be28f with no conflict. The tree includes the original draft of 324. No claim about subsequent fixes. The scratch build ran 15 slot identity tests, three invocation reference tests, one region test, 34 quantity and identity tests, one duplicate notification test and four architecture structure tests. These passes coexist with the finding below.

### Committed dependency finding

A raw attribute assignment on a Token makes its materialised operand stale. With explicit selection commitment, the acquired double product remained eligible and visible as a future operand in 4/4 branches, versus 0/4 without commitment. This diagnostic bypasses session mutation controls.

A separate test used the public MentionRepoint edit after fixture-supplied earlier Results, explicit reference binding, payload materialisation and a supplied downstream Result. Reasserting the same target, switching to another equal target and switching to a different value all succeeded. The old reference correctly failed resolution in each case. Yet both old payload and product were still offered in 3/3 committed branches versus 0/3 uncommitted branches. The existing MentionValue refusal covers a different edit. The fixture does not demonstrate that an ordinary model currently makes the commitment.

The [commitment contract](../architecture/deferred-commitment.md) preserves an authoritative dependency closure. Require typed atomic refusal of protected changes, including fresh revisions of the same identity. Keep unrelated and uncommitted controls admissible. Do not change global eligibility to hide stale dependencies. The original diagnostic only printed the regression. The corrected verifier rejects this tree. Require the strict independent committed control on the fixed revision.

A successful scratch build cannot substitute for ordinary session demand, reference-bearing reconstruction, the [combined experiment](combined.md), the nine frozen refits or Guardian's final review.

## Repeat with protected edits and charged traversal

Delivery verified #330 dd07aabd9a8fe6e2027b5974d08e31631af68fe3 and #331 1be27eb7411823c88589809886338ab5e02911c5. These are follow-ups to b81b73a9 and 2ebe10ae. Reproduce from the repository with the objects present and a fresh target path.

```sh
set -eu
# Historical fixture from Delivery revision 4572dc83
perl -e 'alarm 1200; exec @ARGV' bash tests/release/lifecycle.sh dd07aabd target/d4-admission
# In a checkout of #329 at 85ed6f7b with the same Git objects
perl -e 'alarm 1200; exec @ARGV' bash tests/release/maths/verify.sh committed 1be27eb7
```

The 13 lifecycle cases reproduced the earlier 4aca4b0f digest in both processes. Both runs of the independent Maths test yielded 3e900b8adcab85ced1231e55ea8de821a078cb872564512cf9f90761eb78e809. Each of the three protected changes refused before mutation. All six uncommitted or independently committed controls accepted the edit and excluded stale operands.

Delivery also generated a disposable source tree including both fixes, the revised occurrence code, membership, shared reductions, constitutional changes and relationship contracts. The loss register contains both the corrected LI-10 and LI-11. The tree excludes later review changes. The clean workspace and the instrumented tests use separate archives.

Historical preview bd02f14f used the manual conflict resolver in #332 at 1692c9b7. Its results below predate strict assertions. Use the conflict-free recipe at the end for the reviewed preview.

The instrumented archive passed three invocation cases, 16 slot identity cases, one region case, 21 numeric graph edit cases including Delivery's regression, and one deferred unit test. The 17 ended requests reached a bound of 88 for reads and peak held items. All four insufficient allowance cases refused without accumulating cost. Duplicate notification caused no new work. Protected repoints returned MentionEditError::Committed, including reassertion of the same endpoint. Direct graph mutation can still bypass session protections. These tests supply the earlier commitment.

The [restart auditor](../../tests/release/resume/audit.py) checks the occurrence, field and payload revision when the consumer reads, independently of the captured identity revision. It rejects early effects and a stale read on both paths even if the output is unchanged. Only synthetic verifier records have been exercised. Ordinary logged reference production, automatic consumer demand and cold resumption remain outstanding.

### Uninstrumented combined source

Delivery built the untouched Git archive of bd02f14f in a separate target. The development workspace suite passed 1,567 tests with zero failures and seven ignored. Workspace formatting, the shipping build and Clippy in both development and release profiles passed. The release CLI SHA-256 was 4cfc63b64d7ad68674e891415a74537edb4d3b0066c8fe5df3ea45ae384d184d before and after the checks. Its revision header correctly reported unknown because a Git archive lacks checkout metadata. This preflight cannot qualify a release binary.

| Comparison with the baselines above | Result |
|---|---|
| Native 1 | 200/200 responses matched, second process exact |
| COMPOSE-005 | 800/800 responses matched, second process exact |
| Story likelihood | 320/320 score records matched byte for byte |
| Open vocabulary copy | 5/5 full responses matched, second process exact |

### Guardian-reviewed preview under hold

The [combined assessment](https://github.com/chrishayuk/qlm/issues/322#issuecomment-7960854355) applies to this pre-remediation tree. The fixture code used for assertions comes from the verifier checkout. Pin that revision separately.

```sh
set -eu
tree=29cf333c
for head in 2362ab05 e4a1ddd5 be239ec4 1be27eb7 2b7704b9 b0e0c447 85ed6f7b 1692c9b7
do
  case "$head" in
    1be27eb7) base=addb91ff ;;
    2b7704b9|b0e0c447|85ed6f7b|1692c9b7) base=42a37bc8 ;;
    *) base=e35cecbd ;;
  esac
  tree=$(perl -e 'alarm 60; exec @ARGV' git merge-tree --write-tree --merge-base="$base" "$tree" "$head")
done
test "$tree" = 1db62eb18df1b6a46a00e67d1ada9282c04009d6
```

The historical preview passed 1,567 tests in each workspace profile with seven ignored, nine exact refits, 320 story comparisons and 1,000 frozen predictions. Four explicit reference bindings failed replay. None of these results transfer to corrected heads or merged main.

### Verifier correction after review

The corrected test on cc12c54d failed at the first protected reassertion, as required. On 1db62eb1 all three protected edits returned typed atomic refusals. All six peer-only or uncommitted controls remained editable. In the separate raw mutation probe, four committed products remained available and four uncommitted products were excluded. Strict mode rejected the first stale committed product. Historical mode checked those exact eight outcomes alongside nine legal cases, 16 slot tests and one region test. This leaves the ordinary reference gate open.

Five spelling and copy responses on both 42a37bc8 and the 1db62eb1 preview matched the pinned SHA-256 `3a2791c64cc339b7235053c27d10f2477c65e0622bd9582f6a8cbe15c47bb5bd` after revision normalisation, with exact raw repeats per binary.

### Reproduction limits

The release scripts are manual checks outside CI. Frozen model, corpus, story and Workbench panels depend on custodian artifacts under the original ignored $Q paths. Missing inputs block release. The Git archive probes require source objects and Cargo dependencies but no private checkpoint. They instrument copies using existing fixture helpers. Archive results must remain separate from untouched workspace tests. The raw overwrite control bypasses session authority. Reproducing the expected failure cannot qualify a candidate.

### Deferred binding correction on 4eccf927

The original Delivery probe assumed every binding event belonged to the second span. It stopped when the immediate writer started retaining events too. The revised probe checks both first-span requests and their directed revision dependencies, then checks the two later requests independently. For older heads use the verifier at 4572dc83.

All 13 prediction hashes matched dd07aabd by arm. Two fresh runs of the corrected lifecycle panel reproduced trace SHA-256 `35b0b0fb6c7925b4c596633e69c8f77c36947d5665ac72ed79e63f4503b12750`. This evidence covers supplied edits on a single isolated revision. Live eligibility traversal accounting and cancellation under DB-23 still need verification.

The sole delta in 856d5679 over 4eccf927 was compose_parity.rs. Delivery reran that target with the revised test file. All six tests passed, including explicit checks of 18 atomic refusals under the original 64-node budget. Success with more capacity is separate from refusal safety at the original limit.

### Reference correction on 272bd004

Run the current committed.py against the tree of 272bd004bf88e6bd8a85854fd44d116e1e38638b. Seven exact test names ran on the untouched source archive, then the separate instrumented fixture verified three protected refusals and six editable controls. Both owners pointed at the same endpoint. The common writer recorded the pins. No unlogged bind or materialise call was made.

The ordinary numeric fixture replays Next and Push transitions in two child processes per origin. With the supplied statistical token 4, a candidate for the later goal consumes the earlier Result as its first argument. With observed 4 the operand remains the mention. This is an input-controlled test of transport. Neither a winning candidate, autonomous reference production nor suspension across that use is established. The earlier explicit-bind failures remain reproducible at 4572dc83.

### Direction and lifecycle controls on the reviewed correction

Delivery repeated the [release commands](../../tests/release/README.md#independent-lifecycle-and-workbench-checks) for reference and binding on Engine commit `12f372ef0cbddec394643d252998c39e1cd2cc04`, tree `7e0ee331d1d56ac8601dfba2bfaeb981baee6d63`, in response to the [independent review](https://github.com/chrishayuk/qlm/issues/322#issuecomment-7971230004). The archive checks executed eleven individually named tests, including nine protected and peer edit cases within the repoint test. Only the verification fragments change in the archive. Two fresh processes gave the same 13 lifecycle records (SHA-256 `35b0b0fb6c7925b4c596633e69c8f77c36947d5665ac72ed79e63f4503b12750`).

* The supplied owner first addresses the Result valued 3, then the Result valued 5, then the original Result again. The acquired double operation writes 6, 10 and 6. Both historical products are ineligible at the end. The harness supplies the endpoints, identity edits, payload demand and goal. No ordinary session reconstructs those fixture writes.
* Fully bound, partial and no-edit next-row digests agree on the lifecycle prefix. The corresponding late effect counts are two, zero and zero. The Engine structural test checks the immediate and resumed roles separately.
* On a second prefix the Engine matched test changes only the endpoint, fixes the holder and uses two logged edits per arm. Both edit orders produce the same full rows for each endpoint. The two endpoint words reverse their relative order, with both probabilities moving in the expected direction. Each effect uses the holder and target revisions in order. All four sessions replay. This comparison does not isolate an effect from every other consequence of changing its endpoint.

These tests do not establish autonomous addressing, an A-to-B wake, or qualification of a later engine revision.
