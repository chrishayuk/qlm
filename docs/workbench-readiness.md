# Benchmark readiness · Foundation/2

4 ready · 5 input required · 44 blocked · 3 adapted · 16 measured · 10 reference · 3 frozen · 29 registered · 17 proposal

This worker advertises 9 protocols across 131 entries.

The baseline contains 123 definitions. Only foundation.next.v1 is executable there.
The Wave 1 worker adds three distinct Foundation protocols. No archived ID changes meaning.
The first column sets restoration priority. A task in a wave can still be blocked.
**Ready** entries have a supported path. **Input required** entries run with the exact JSONL
file, whose digest Runtime also checks. Neither status establishes historical score parity.
**Review** means an advertised contract needs validation by Workbench.

**Adapted** indicates a distinct runnable protocol for related material. **Blocked** needs
model operations, an adapter or both. **Registered** has a manifest without a validated
Foundation runner. **Measured** preserves December 21 results from another engine.
**Reference** preserves a protocol or target. **Frozen** requires the archived runtime.
**Proposal** lacks a validated implementation. A data requirement denotes an input the
runner would need, without assuming that the data has been lost. Short hashes are provenance
hints. Use the complete catalogue for identities, sources, manifests and reference metadata.

Synthetic controls, internal samples and transfer scores cannot share a leaderboard.
The [original audit](archive/workbench/workbench-product-audit.md) and the
[updated capability register](workbench-acceptance.md) provide historical context.
Regenerate with `python3 apps/workbench/readiness.py /path/to/qlm` using the reviewed worker.

| Wave | Protocol | State | Data | Measure | Compatibility or missing operation | Validity and reference | Source or size |
|---|---|---|---|---|---|---|---|
| 1 | foundation.arithmetic.v1 | Ready | 1,000 embedded | Exact greedy answer, missing gold counts wrong | One greedy answer | Absent forms miss. Separate from task means |  (1000) |
| 1 | foundation.cap.v1 | Ready | 3 embedded | First generated ID and strict gold rank, absent gold unscored | Greedy ID, strict gold rank | No verdict for missing gold. Two overlap development |  (3) |
| 1 | foundation.lt.v1 | Ready | 82 embedded | First content key in eight words and phrase prefix | First content and phrase only | Exclude 10 interventions and two judged cases |  (82) |
| 1 | foundation.next.v1 | Ready | Ordered input file | bucketed bits, perplexity and fractional top1/5/10 | Bucketed loss, fractional credits | Match all coordinates and vocabulary |  |
| 2 | foundation.arc_easy.prefix.v1 | Input required | arc_easy.jsonl · c6da2c2e21df | Exact greedy answer prefix, absent forms miss | 18 greedy draws maximum | Diagnostic only. No archived equivalence or candidate selection |  (400) |
| 2 | foundation.babi.prefix.v1 | Input required | babi.jsonl · 346a0f2204c8 | Exact greedy answer prefix, absent forms miss | 2 greedy draws maximum | Diagnostic only. No archived equivalence or candidate selection |  (300) |
| 2 | foundation.lambada.prefix.v1 | Input required | lambada.jsonl · 2c9c2717d115 | Exact greedy answer prefix, absent forms miss | 2 greedy draws maximum | Diagnostic only. No archived equivalence or candidate selection |  (600) |
| 2 | foundation.prontoqa.prefix.v1 | Input required | prontoqa.jsonl · f559e73520c1 | Exact greedy answer prefix, absent forms miss | 1 greedy draws maximum | Diagnostic only. No archived equivalence or candidate selection |  (500) |
| 2 | foundation.svamp.prefix.v1 | Input required | svamp.jsonl · c9def7cbfc3b | Exact greedy answer prefix, absent forms miss | 1 greedy draws maximum | Diagnostic only. No archived equivalence or candidate selection |  (300) |
| 1 | apple | Blocked | 22 archived | final answer, casefold, trim .!? and map zero through twelve | Observe, Continue, Question | Four cases share prior context | stories.json (22) |
| 1 | cap.009_clues | Blocked | Archived CAP development | first generated ID and gold rank (1 + strictly greater count) | Restore ID mapping and rank protocol | Slices reuse the same 845 cases | dv3c-ro100k-engine.json (8) |
| 1 | cap.010_binding | Blocked | Archived CAP development | first generated ID and gold rank (1 + strictly greater count) | Restore ID mapping and rank protocol | Slices reuse the same 845 cases | dv3c-ro100k-engine.json (60) |
| 1 | cap.011_move | Blocked | Archived CAP development | first generated ID and gold rank (1 + strictly greater count) | Restore ID mapping and rank protocol | Slices reuse the same 845 cases | dv3c-ro100k-engine.json (60) |
| 1 | cap.011_transfer1 | Blocked | Archived CAP development | first generated ID and gold rank (1 + strictly greater count) | Restore ID mapping and rank protocol | Slices reuse the same 845 cases | dv3c-ro100k-engine.json (60) |
| 1 | cap.011_transfer2 | Blocked | Archived CAP development | first generated ID and gold rank (1 + strictly greater count) | Restore ID mapping and rank protocol | Slices reuse the same 845 cases | dv3c-ro100k-engine.json (60) |
| 1 | cap.011_transfer3 | Blocked | Archived CAP development | first generated ID and gold rank (1 + strictly greater count) | Restore ID mapping and rank protocol | Slices reuse the same 845 cases | dv3c-ro100k-engine.json (60) |
| 1 | cap.012_twohop | Blocked | Archived CAP development | first generated ID and gold rank (1 + strictly greater count) | Restore ID mapping and rank protocol | Slices reuse the same 845 cases | dv3c-ro100k-engine.json (60) |
| 1 | cap.014_longrange | Blocked | Archived CAP development | first generated ID and gold rank (1 + strictly greater count) | Restore ID mapping and rank protocol | Slices reuse the same 845 cases | dv3c-ro100k-engine.json (60) |
| 1 | cap.canonical | Adapted | Canonical fixture recovered | first generated ID and gold rank (1 + strictly greater count) | Original IDs and policy absent | Exclude absent gold from verdicts | dv3c-ro100k-engine.json (3) |
| 1 | cap.compete | Blocked | Archived CAP development | first generated ID and gold rank (1 + strictly greater count) | Restore ID mapping and rank protocol | Slices reuse the same 845 cases | dv3c-ro100k-engine.json (40) |
| 1 | cap.development | Blocked | Archived CAP development | first generated ID and gold rank (1 + strictly greater count) | Restore ID mapping and rank protocol | Slices reuse the same 845 cases | dv3c-ro100k-engine.json (845) |
| 1 | cap.dist0 | Blocked | Archived CAP development | first generated ID and gold rank (1 + strictly greater count) | Restore ID mapping and rank protocol | Slices reuse the same 845 cases | dv3c-ro100k-engine.json (40) |
| 1 | cap.dist12 | Blocked | Archived CAP development | first generated ID and gold rank (1 + strictly greater count) | Restore ID mapping and rank protocol | Slices reuse the same 845 cases | dv3c-ro100k-engine.json (40) |
| 1 | cap.dist24 | Blocked | Archived CAP development | first generated ID and gold rank (1 + strictly greater count) | Restore ID mapping and rank protocol | Slices reuse the same 845 cases | dv3c-ro100k-engine.json (40) |
| 1 | cap.dist4 | Blocked | Archived CAP development | first generated ID and gold rank (1 + strictly greater count) | Restore ID mapping and rank protocol | Slices reuse the same 845 cases | dv3c-ro100k-engine.json (40) |
| 1 | cap.distractor_boy | Blocked | Archived CAP development | first generated ID and gold rank (1 + strictly greater count) | Restore ID mapping and rank protocol | Slices reuse the same 845 cases | dv3c-ro100k-engine.json (40) |
| 1 | cap.distractor_girl | Blocked | Archived CAP development | first generated ID and gold rank (1 + strictly greater count) | Restore ID mapping and rank protocol | Slices reuse the same 845 cases | dv3c-ro100k-engine.json (40) |
| 1 | cap.names | Blocked | Archived CAP development | first generated ID and gold rank (1 + strictly greater count) | Restore ID mapping and rank protocol | Slices reuse the same 845 cases | dv3c-ro100k-engine.json (57) |
| 1 | cap.rare | Blocked | Archived CAP development | first generated ID and gold rank (1 + strictly greater count) | Restore ID mapping and rank protocol | Slices reuse the same 845 cases | dv3c-ro100k-engine.json (40) |
| 1 | cap.rep | Blocked | Archived CAP development | first generated ID and gold rank (1 + strictly greater count) | Restore ID mapping and rank protocol | Slices reuse the same 845 cases | dv3c-ro100k-engine.json (40) |
| 1 | capq.006 | Blocked | Archived CAPQ pairs | unrestricted and choice, paired | Choice and open scorer required | Keep paired 200 × 2 cases and tie policy | capq/CONTRACT.md (400) |
| 1 | capq.007 | Blocked | Archived CAPQ pairs | unrestricted and choice, paired | Choice and open scorer required | Keep paired 200 × 2 cases and tie policy | capq/CONTRACT.md (400) |
| 1 | capq.008 | Blocked | Archived CAPQ pairs | unrestricted and choice, paired | Choice and open scorer required | Keep paired 200 × 2 cases and tie policy | capq/CONTRACT.md (400) |
| 1 | capq.010 | Blocked | Archived CAPQ pairs | unrestricted and choice, paired | Choice and open scorer required | Keep paired 200 × 2 cases and tie policy | capq/CONTRACT.md (400) |
| 1 | capq.010P | Blocked | Archived CAPQ pairs | unrestricted and choice, paired | Choice and open scorer required | Keep paired 200 × 2 cases and tie policy | capq/CONTRACT.md (400) |
| 1 | capq.011 | Blocked | Archived CAPQ pairs | unrestricted and choice, paired | Choice and open scorer required | Keep paired 200 × 2 cases and tie policy | capq/CONTRACT.md (400) |
| 1 | capq.012 | Blocked | Archived CAPQ pairs | unrestricted and choice, paired | Choice and open scorer required | Keep paired 200 × 2 cases and tie policy | capq/CONTRACT.md (400) |
| 1 | capq.014 | Blocked | Archived CAPQ pairs | unrestricted and choice, paired | Choice and open scorer required | Keep paired 200 × 2 cases and tie policy | capq/CONTRACT.md (400) |
| 1 | dec21.arithmetic | Adapted | Recovered ten strata | acc | Different greedy Foundation protocol | Archived B2Y 0.9030 · 1000 items | pinned_arithmetic, 100 per subtask |
| 1 | dec21.tinystories | Measured | Require original split 354607f1b6 | word_perplexity | Original harness and model required | Archived B2Y 22.4112 · 320 items | roneneldan/TinyStories@f54c09fd official validation, hashed sample |
| 1 | lt94 | Adapted | LT fixture recovered | unrestricted, candidate with ties, phrase v1 | END and word mapping absent | Archive choice, phrase and unrestricted separately | LT-BENCH/SPEC.md and scorer-v0.2 (94) |
| 1 | reference.arithmetic.native | Reference | Recover protocol-specific input | first line, 12 tokens | No equivalent public scorer | 12-token first line differs from greedy ID |  |
| 1 | reference.tiny430 | Reference | Recover protocol-specific input | known-word perplexity | No equivalent public scorer | 430 stories with END. Separate from 320 |  |
| 1 | ts001 | Frozen | Original split | Unspecified | Requires archived f776fe74 worker | Do not substitute the current learner |  |
| 1 | ts001.positions | Frozen | Original split | Unspecified | Requires archived f776fe74 worker | Do not substitute the current learner |  |
| 1 | ts001.stories | Frozen | Original split | Unspecified | Requires archived f776fe74 worker | Do not substitute the current learner |  |
| 1 | v0.1-smoke-r1.arithmetic | Registered | Require EleutherAI/a | acc | Restore task scorer and pinned harness | Smoke subset only | v0.1-smoke-r1 |
| 1 | v0.1-smoke-r1.qlm_tinystories | Registered | Require task fixture | word_perplexity | Rolling likelihood and OOV rules | Smoke subset only | v0.1-smoke-r1 |
| 1 | v0.1.pinned_arithmetic | Registered | Require cf5ec4512aaa | acc | Restore task scorer and pinned harness | Keep full population | v0.1 |
| 1 | v0.1.qlm_tinystories | Registered | Require task fixture | word_perplexity | Rolling likelihood and OOV rules | Keep full population | v0.1 |
| 2 | babi25.pinned_arc_easy | Registered | Require 210d026faf99 | acc | Raw and normalised choice | Keep stratification and suite identity | babi25 |
| 2 | babi25.pinned_babi | Registered | Require 1da25875bda0 | exact_match | Restore task scorer and pinned harness | Keep stratification and suite identity | babi25 |
| 2 | babi25.pinned_lambada_openai | Registered | Require 900124bf3b82 | acc | Restore task scorer and pinned harness | Keep stratification and suite identity | babi25 |
| 2 | babi25.qlm_babi_where_1 | Registered | Require task fixture | acc | Six-way choice and controls | Keep stratification and suite identity | babi25 |
| 2 | babi25.qlm_babi_where_2 | Registered | Require task fixture | acc | Six-way choice and controls | Keep stratification and suite identity | babi25 |
| 2 | babi25.qlm_babi_where_3 | Registered | Require task fixture | acc | Six-way choice and controls | Keep stratification and suite identity | babi25 |
| 2 | dec21.arc_easy | Measured | Require original split c6da2c2e21 | acc | Original harness and model required | Archived B2Y 0.2725 · 400 items | pinned_arc_easy |
| 2 | dec21.babi | Measured | Require original split 346a0f2204 | exact_match | Original harness and model required | Archived B2Y 0.3733 · 300 items | pinned_babi, 15 per task |
| 2 | dec21.lambada | Measured | Require original split 2c9c2717d1 | acc | Original harness and model required | Archived B2Y 0.0750 · 600 items | pinned_lambada_openai |
| 2 | dec21.prontoqa | Measured | Require original split f559e73520 | acc | Original harness and model required | Archived B2Y 0.5160 · 500 items | qlm_prontoqa, all |
| 2 | dec21.svamp | Measured | Require original split c9def7cbfc | exact_match | Original harness and model required | Archived B2Y 0.1600 · 300 items | qlm_svamp 1.1, 5-shot, whole test split |
| 2 | reference.babi.slice | Reference | Recover protocol-specific input | every fifth example | No equivalent public scorer | Every fifth example only |  |
| 2 | reference.svamp.native | Reference | Recover protocol-specific input | numeric exact | No equivalent public scorer | Preserve numeric extraction |  |
| 2 | v0.1-smoke-r1.arc_easy | Registered | Require 210d026faf99 | acc | Raw and normalised choice | Smoke subset only | v0.1-smoke-r1 |
| 2 | v0.1-smoke-r1.babi | Registered | Require 1da25875bda0 | exact_match | Restore task scorer and pinned harness | Smoke subset only | v0.1-smoke-r1 |
| 2 | v0.1-smoke-r1.lambada_openai | Registered | Require 900124bf3b82 | acc | Restore task scorer and pinned harness | Smoke subset only | v0.1-smoke-r1 |
| 2 | v0.1-smoke-r1.qlm_prontoqa | Registered | Require task fixture | acc | Label likelihood and fixed order | Smoke subset only | v0.1-smoke-r1 |
| 2 | v0.1-smoke-r1.qlm_svamp | Registered | Require task fixture | exact_match | Restore task scorer and pinned harness | Smoke subset only | v0.1-smoke-r1 |
| 2 | v0.1.pinned_arc_easy | Registered | Require 210d026faf99 | acc | Raw and normalised choice | Keep full population | v0.1 |
| 2 | v0.1.pinned_babi | Registered | Require 1da25875bda0 | exact_match | Restore task scorer and pinned harness | Keep full population | v0.1 |
| 2 | v0.1.pinned_lambada_openai | Registered | Require 900124bf3b82 | acc | Restore task scorer and pinned harness | Keep full population | v0.1 |
| 2 | v0.1.qlm_babi_where_1 | Registered | Require task fixture | acc | Six-way choice and controls | Control rather than open recall | v0.1 |
| 2 | v0.1.qlm_babi_where_2 | Registered | Require task fixture | acc | Six-way choice and controls | Control rather than open recall | v0.1 |
| 2 | v0.1.qlm_babi_where_3 | Registered | Require task fixture | acc | Six-way choice and controls | Control rather than open recall | v0.1 |
| 2 | v0.1.qlm_prontoqa | Registered | Require task fixture | acc | Label likelihood and fixed order | Keep full population | v0.1 |
| 2 | v0.1.qlm_svamp | Registered | Require task fixture | exact_match | Restore task scorer and pinned harness | Keep full population | v0.1 |
| 3 | dec21.mnli_matched | Measured | Require original split fe5bf56313 | acc | Original harness and model required | Archived B2Y 0.3617 · 600 items | nyu-mll/glue@bcdcba79 mnli validation_matched |
| 3 | dec21.mnli_mismatched | Measured | Require original split d32d1d5f66 | acc | Original harness and model required | Archived B2Y 0.3667 · 600 items | nyu-mll/glue@bcdcba79 mnli validation_mismatched |
| 3 | dec21.qnli | Measured | Require original split 757d1c18e3 | acc | Original harness and model required | Archived B2Y 0.5150 · 600 items | nyu-mll/glue@bcdcba79 qnli validation |
| 3 | dec21.race_high | Measured | Require original split cf0bf39980 | acc | Original harness and model required | Archived B2Y 0.2000 · 150 items | ehovy/race@2fec9fd8 high test |
| 3 | dec21.race_middle | Measured | Require original split 41aa841c43 | acc | Original harness and model required | Archived B2Y 0.3067 · 150 items | ehovy/race@2fec9fd8 middle test |
| 3 | dec21.rte | Measured | Require original split 41187389c3 | acc | Original harness and model required | Archived B2Y 0.5271 · 277 items | nyu-mll/glue@bcdcba79 rte validation, all |
| 3 | dec21.snli | Measured | Require original split 703e3c95ff | acc | Original harness and model required | Archived B2Y 0.2900 · 600 items | stanfordnlp/snli@cdb5c3d5 test |
| 3 | dec21.story_cloze | Measured | Require original split fe36e07576 | acc | Original harness and model required | Archived B2Y 0.5267 · 600 items | juletxara/xstory_cloze@c4c2d88a spring2016.val.en split_20_80_eval (80% of the Spring 2016 validation set) |
| 3 | diagnostic.local-tsv.CoLA | Blocked | Supply pinned TSV | MCC | Label likelihood and metric adapter | Development only | Review 15 qlm_bench/diagnostic.py |
| 3 | diagnostic.local-tsv.MNLI | Blocked | Supply pinned TSV | accuracy | Label likelihood and metric adapter | Development only | Review 15 qlm_bench/diagnostic.py |
| 3 | diagnostic.local-tsv.MRPC | Blocked | Supply pinned TSV | F1 | Label likelihood and metric adapter | Development only | Review 15 qlm_bench/diagnostic.py |
| 3 | diagnostic.local-tsv.QNLI | Blocked | Supply pinned TSV | accuracy | Label likelihood and metric adapter | Development only | Review 15 qlm_bench/diagnostic.py |
| 3 | diagnostic.local-tsv.QQP | Blocked | Supply pinned TSV | F1 | Label likelihood and metric adapter | Development only | Review 15 qlm_bench/diagnostic.py |
| 3 | diagnostic.local-tsv.RTE | Blocked | Supply pinned TSV | accuracy | Label likelihood and metric adapter | Development only | Review 15 qlm_bench/diagnostic.py |
| 3 | diagnostic.local-tsv.SST-2 | Blocked | Supply pinned TSV | accuracy | Label likelihood and metric adapter | Development only | Review 15 qlm_bench/diagnostic.py |
| 3 | diagnostic.local-tsv.STS-B | Blocked | Supply pinned TSV | Pearson | Label likelihood and metric adapter | Development only | Review 15 qlm_bench/diagnostic.py |
| 3 | diagnostic.synthetic.CoLA | Blocked | Review 15 controls | MCC | Label likelihood and metric adapter | Synthetic control only | Review 15 qlm_bench/diagnostic.py |
| 3 | diagnostic.synthetic.MNLI | Blocked | Review 15 controls | accuracy | Label likelihood and metric adapter | Synthetic control only | Review 15 qlm_bench/diagnostic.py |
| 3 | diagnostic.synthetic.MRPC | Blocked | Review 15 controls | F1 | Label likelihood and metric adapter | Synthetic control only | Review 15 qlm_bench/diagnostic.py |
| 3 | diagnostic.synthetic.QNLI | Blocked | Review 15 controls | accuracy | Label likelihood and metric adapter | Synthetic control only | Review 15 qlm_bench/diagnostic.py |
| 3 | diagnostic.synthetic.QQP | Blocked | Review 15 controls | F1 | Label likelihood and metric adapter | Synthetic control only | Review 15 qlm_bench/diagnostic.py |
| 3 | diagnostic.synthetic.RTE | Blocked | Review 15 controls | accuracy | Label likelihood and metric adapter | Synthetic control only | Review 15 qlm_bench/diagnostic.py |
| 3 | diagnostic.synthetic.SST-2 | Blocked | Review 15 controls | accuracy | Label likelihood and metric adapter | Synthetic control only | Review 15 qlm_bench/diagnostic.py |
| 3 | diagnostic.synthetic.STS-B | Blocked | Review 15 controls | Pearson | Label likelihood and metric adapter | Synthetic control only | Review 15 qlm_bench/diagnostic.py |
| 3 | reference.table5 | Reference | Recover protocol-specific input | eight tasks with separately qualified transfer | No equivalent public scorer | Needs qualified eight-task transfer |  |
| 4 | dec21.clutrr | Measured | Require original split 25578da6f2 | acc | Original harness and model required | Archived B2Y 0.0722 · 180 items | qlm_clutrr, up to 20 per hop count |
| 4 | dec21.scitail | Measured | Require original split c8f2da5d61 | acc | Original harness and model required | Archived B2Y 0.4067 · 600 items | allenai/scitail@0cc43532 tsv_format test |
| 4 | design.cap.001 | Proposal | held-out word pairs from a lexical-relation list, filtered to vocabulary | forced choice: related vs frequency-matched unrelated (AUC); no embedding access needed (cloze frames) | No validated task runner | Freeze population and controls first | qlm-cap-design-2026-12-10/SPEC.md |
| 4 | design.cap.002 | Proposal | nonce word with k = 1…64 usage sentences of a hidden real word | hidden word's rank among common words, by k (curve); interference on held-out bits | No validated task runner | Freeze population and controls first | qlm-cap-design-2026-12-10/SPEC.md |
| 4 | design.cap.003 | Proposal | the 002 nonce, in unseen frames | Jensen–Shannon distance to the real word's predictions (E7 metric); target-word accuracy | No validated task runner | Freeze population and controls first | qlm-cap-design-2026-12-10/SPEC.md |
| 4 | design.cap.004 | Proposal | ambiguous words × sense-disambiguating contexts, paraphrased | forced choice between sense-specific continuations; must beat the no-context prior | No validated task runner | Freeze population and controls first | qlm-cap-design-2026-12-10/SPEC.md |
| 4 | design.cap.005 | Proposal | entity tokens in identical frames differing only in the entity | does the prediction change with the entity? swap consistency (E3 metric) | No validated task runner | Freeze population and controls first | qlm-cap-design-2026-12-10/SPEC.md |
| 4 | design.cap.006 | Proposal | templates × names × distractor entities × distances | target top-1 and rank; swap test; prior control (rank of the name with no earlier mention) | No validated task runner | Freeze population and controls first | qlm-cap-design-2026-12-10/SPEC.md |
| 4 | design.cap.007 | Proposal | sequences where the target is identified by its predecessor; competing continuations (a x b … c x d … c x → d) | top-1 / rank; competing-continuation accuracy (chance 0.5) | No validated task runner | Freeze population and controls first | qlm-cap-design-2026-12-10/SPEC.md |
| 4 | design.cap.008 | Proposal | random lists of rare or common words; repetition distance 0–64; partial repeats; two interleaved patterns | per-position copy accuracy over the repeat; distance curve | No validated task runner | Freeze population and controls first | qlm-cap-design-2026-12-10/SPEC.md |
| 4 | design.cap.009 | Proposal | attribute triples where each clue alone is ambiguous but jointly unique | accuracy at 1, 2, 3 clues; the joint must beat the best single clue | No validated task runner | Freeze population and controls first | qlm-cap-design-2026-12-10/SPEC.md |
| 4 | design.cap.010 | Proposal | 2–4 entities × attributes, shuffled order | accuracy; swap control | No validated task runner | Freeze population and controls first | qlm-cap-design-2026-12-10/SPEC.md |
| 4 | design.cap.011 | Proposal | transfer chains of length 1–4 | accuracy by chain length | No validated task runner | Freeze population and controls first | qlm-cap-design-2026-12-10/SPEC.md |
| 4 | design.cap.012 | Proposal | relation chains, hops 1–3 | accuracy by hop | No validated task runner | Freeze population and controls first | qlm-cap-design-2026-12-10/SPEC.md |
| 4 | design.cap.013 | Proposal | paired paraphrase structures, held-out structure at confirmation | consistency across paraphrases | No validated task runner | Freeze population and controls first | qlm-cap-design-2026-12-10/SPEC.md |
| 4 | design.cap.014 | Proposal | story-scale facts with distance and distractor sentences | fact recall vs distance | No validated task runner | Freeze population and controls first | qlm-cap-design-2026-12-10/SPEC.md |
| 4 | design.cap.015 | Proposal | TinyStories generation under fixed budgets | the existing blind generation protocol (GEN-CONFIRM rubric) | No validated task runner | Freeze population and controls first | qlm-cap-design-2026-12-10/SPEC.md |
| 4 | design.cap.016 | Proposal | the shared 240 cases + generated verb-frame cases | within-prefix AUC by error class | No validated task runner | Freeze population and controls first | qlm-cap-design-2026-12-10/SPEC.md |
| 4 | design.cap.017 | Proposal | genuine story boundaries; generated stops | within-k AUC; blind ENDING_OK | No validated task runner | Freeze population and controls first | qlm-cap-design-2026-12-10/SPEC.md |
| 4 | reference.b2y | Reference | Recover protocol-specific input | archived CONFIRM-3 | No equivalent public scorer | Use archived CONFIRM-3 only |  |
| 4 | reference.binding | Reference | Recover protocol-specific input | four controls | No equivalent public scorer | Separate four controls |  |
| 4 | reference.compose | Reference | Recover protocol-specific input | research arms | No equivalent public scorer | Keep research arms and exposure fixed |  |
| 4 | reference.generation | Reference | Recover protocol-specific input | blind ratings and guard metrics | No equivalent public scorer | Requires blind ratings and guards |  |
| 4 | reference.growing | Reference | Recover protocol-specific input | raw word probability where defined | No equivalent public scorer | Match raw-word denominator |  |
| 4 | v0.1-smoke-r1.gsm8k | Registered | Require 740312add88f | exact_match,flexible-extract | Strict and flexible extraction | Smoke subset only | v0.1-smoke-r1 |
| 4 | v0.1-smoke-r1.mbpp | Registered | Require task fixture | pass_at_1 | No isolated execution | Smoke subset only | v0.1-smoke-r1 |
| 4 | v0.1-smoke-r1.qlm_clutrr | Registered | Require task fixture | acc | Label likelihood and fixed order | Smoke subset only | v0.1-smoke-r1 |
| 4 | v0.1.mbpp | Registered | Require task fixture | pass_at_1 | No isolated execution | Keep full population | v0.1 |
| 4 | v0.1.pinned_gsm8k | Registered | Require 740312add88f | exact_match,flexible-extract | Strict and flexible extraction | Keep full population | v0.1 |
| 4 | v0.1.qlm_clutrr | Registered | Require task fixture | acc | Label likelihood and fixed order | Keep full population | v0.1 |
