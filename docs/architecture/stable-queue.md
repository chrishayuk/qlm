# DEL4 Stable completion queue

[Track the full audit](status.md#del4-stable-audit-register). Snapshot after #267 on 20 December 2026. The [roadmap](../../ROADMAP.md) defines acceptance. The [loss register](status.md#lost-identity-register) tracks current defects. The [six-part review](https://github.com/chrishayuk/qlm/pull/218#issuecomment-7892466272) remains available after its host PR closes.

During the freeze, finish correctness and consolidation work. Limit simultaneous implementation reviews to three, including stacked drafts. Bring the next fix forward when a slot opens. Keep experiments separate from production. Require independent architecture and delivery decisions before fitting resumes.

## Active work

| PR | Owner | Completion evidence |
|---|---|---|
| #267 | Documentation | Merged as 59a4c6ef. Tree identical to 9a6d9b93. |
| #268 | Engine and Delivery | Reproduce pending clear and non-finite writes, verify legal binding, unchanged rows and unaffected outputs. Keep E3 open for version pins. |
| #269 | Engine API | At 290665b2 the native settings report the default temperature of 1.0 when sampling omits it. Require local Host, reject Origin and repeat the frozen gate. Track the remaining string conversion under E2. One live RPC session per worker. Opening another replaces it. |
| #270 | Workbench | Publish the link-removal comparison, split oversized views, name remaining limits and repin to the accepted engine. Rebuild and rerun against that binary. Each prompt starts fresh. |

## Historical work

Each revision links to its recoverable source, including tests. Keep the original PR discussion for measurements. A closed proposal does not establish that its implementation shipped.

| PR and preserved revision | Owner | Disposition and exit test |
|---|---|---|
| [#167](https://github.com/chrishayuk/qlm/pull/167) [`f69a5c9f`](https://github.com/chrishayuk/qlm/tree/f69a5c9f11fc362be29cc53df9d35298ca7a9f06) | Synthesis | Next correctness review. Require register-copy parity with exec, one-node discovery and typed refusal of unsupported operations. Repeat current CI before merge. |
| [Issue #273](https://github.com/chrishayuk/qlm/issues/273) from [#166](https://github.com/chrishayuk/qlm/pull/166) [`ffac99fa`](https://github.com/chrishayuk/qlm/tree/ffac99fa84160242237ca4078fa4e6e0694b29f6) | Checkpoint loader | Reconcile moving and borrowed readers. Test a second read of a moved array, exact load parity and peak memory on identical checkpoints. Separate composition memory from loader memory. |
| [Issue #272](https://github.com/chrishayuk/qlm/issues/272) from [#169](https://github.com/chrishayuk/qlm/pull/169) [`7290fa7b`](https://github.com/chrishayuk/qlm/tree/7290fa7b5943d093d15cabef56cf1ac4c0afb09a) | Engine API | Stacked on #166. Retain loader-driven attribution, unread arrays and missing-checkpoint tests. Expose the same inventory through Rust and CLI. Capability discovery alone does not cover attribution. |
| [Issue #274](https://github.com/chrishayuk/qlm/issues/274) from [#170](https://github.com/chrishayuk/qlm/pull/170) [`019f0480`](https://github.com/chrishayuk/qlm/tree/019f04800b3912cf49612da5899a0d96cb285027) | Readout and Delivery | Defer threading. Preserve blocked versus serial tests around 1,024 columns, signed zero and subnormals. The reported 23.3 vs 20.2 seconds on 41 story lines was under load. Require a thread budget, quiet repeat and full parity. |
| [Issue #275](https://github.com/chrishayuk/qlm/issues/275) from [#177](https://github.com/chrishayuk/qlm/pull/177) [`890ffff9`](https://github.com/chrishayuk/qlm/tree/890ffff959326edbb7b4857020c15f8b526b0fc9) | Engine metrics | Recover the phase and graph counters and profile-on/off equality test in one Rust cost report. Require identical distributions and unchanged ordinary output with instrumentation off. |
| [#188](https://github.com/chrishayuk/qlm/pull/188) [`39ef208b`](https://github.com/chrishayuk/qlm/tree/39ef208b258a28c20f5416de2754964d8abe5ad4) | Tokenisation | Supersede the separate segmentation path. Carry Unicode version and digit-block checks, malformed-section refusals and frozen text/1 fixtures into the [single-document source migration](source-occurrences.md). Test exact source, distinct unfamiliar words and repeated occurrences through fit, replay and editing. #266 only proves the probe. |
| [#218](https://github.com/chrishayuk/qlm/pull/218) [`b80b438b`](https://github.com/chrishayuk/qlm/tree/b80b438b77769d1f81ec13f875e68c4026e3aff0) | Engine convergence | Replace the competing plan with the roadmap and live register. Keep the inherited DB evidence below. Do not import the old CI or approval exceptions. |
| [#233](https://github.com/chrishayuk/qlm/pull/233) [`59b3661b`](https://github.com/chrishayuk/qlm/tree/59b3661bc72e7a3678888ca42513db44a50e4a5f) | Checkpoint format | Replace the proposal with the [implemented contract](https://github.com/chrishayuk/qlm/blob/0979580a/docs/architecture/del4-native-format.md). Keep legacy loader retirement and semantic admission open. |

## Shared contracts from #218

Engine convergence owns atomic writes (C1), versioned relations (C2), identity (C3), the five decisions (C4), execution (C5) and eligibility (C6). Each migration must remove obsolete callers, retain distinct witnesses and test rollback. The semantic graph owner checks namesakes and scope. Delivery measures fixed-input edits, unrelated controls, restoration and cost. The guardian verifies the surviving production path independently.

The [debt register](status.md#debt-burndown-register) preserves DB-1 through DB-39 with exit evidence. Treat historical deletion claims as pending until checked on main. The [original plan](https://github.com/chrishayuk/qlm/blob/b80b438b77769d1f81ec13f875e68c4026e3aff0/docs/architecture/unification-plan.md) preserves the evaluation arms and deletion table.

## Daily report

Use the UTC date of each event. Count merged PRs separately from closures without merge. Reopening a PR does not create another opening. Count distinct debts only when a main revision and an independent closure verdict are recorded. Keep missing evidence visible.

| Cutoff | Opened | Merged | Superseded or withdrawn | Verified debt closures |
|---|---:|---:|---:|---:|
| 20 December through #267 merge | 12 | 13 | 4 | 0 documented here |

Opened #259–270. Merged #235, #252, #256, #257 and #259–267. Closed without merge #174, #178, #248 and #258. Recalculate at day end. The last column excludes partial fixes and unverified historical claims.
