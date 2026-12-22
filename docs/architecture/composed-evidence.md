# Composed graph evidence

This is opt-in engine support. There is no change of default checkpoint. Native 1 and the historical B2Y package remain frozen.

## Stored choices

A format-3 checkpoint may carry a reuse policy in occurrence_read (a different tagged form from occurrence rules), a clause_read writer and a selected_read consumer. The writer runs before the consumer. Its output distribution is the input bit for bit. It records every addressed clause and a directed, weighted edge from the current token. Segment boundaries are supplied. A membership edge points at an occurrence, never at a pooled word. Character spelling extends the resulting word distribution. The base-word chain is not rerun as a character predictor.

The consumer follows relation names in model data with the shared weighted path address. A form repeated in one alternative counts once. A form shared by multiple alternatives stays outside that redistribution. The full graph retains each occurrence and relation. Settlement conserves the eligible words' joint probability unless a further contribution is configured. No semantic roles or answer labels are inference inputs. See [the loss register](status.md) for the remaining identity limitation.

The selections edit replaces the edges for one token. Its expected epoch, targets and finite positive weights are validated before mutation. The log distinguishes an explicit removal from a selection the writer has yet to make. A refused write cannot leave part of a new selection. A budget refusal is marked on the token. The clause writer alone never substitutes a guessed binding. Witnesses and edits are scoped to the session.

## Reproduction

Use a native checkpoint and prepared text manifests. The Rust request structures in qlm_block::fit::reuse, qlm_block::fit::clauses and qlm_block::fit::selected declare the parent ID, splits, settings and limits. Each is given to `qlm fit` with one more field naming its task: `"task": "reuse_read"`, `"clause_read"` or `"selected_read"` (qlm_block::fit::base::composed). Progress goes to the PROGRESS file, one JSON object a line, with the stage named `reuse_read.gate`, `clause_read.word` and so on. The synthetic fixture in crates/qlm-block/tests/clause_fit.rs acquires both reads, persists the writer, follows its edges, and checks spelling and replay.

```sh
cargo test -p qlm-block --test reuse_fit --test clause_fit
cargo test -p qlm-block clause_read
cargo run -p qlm-cli -- fit reuse.json reuse-output reuse-progress.jsonl "$CREATED"
cargo run -p qlm-cli -- fit writer.json writer-output writer-progress.jsonl "$CREATED"
cargo run -p qlm-cli -- run writer-output
```

The writer request must identify the actual input checkpoint. The graph consumer can also be installed by the Rust sections writer. Checkpoints without the optional policies use their existing stage sequence. Rule-based occurrence readers with prompt-specific vocabulary rebinding cannot be combined with fixed writer tables. The session spelling test covers in-memory spelling over the base-word chain. The format-3 allow-list still excludes spelling tables.

## Fitting evidence over a frozen graph writer

The same consumer follows two lists of relation names in model data. Its intermediate node can be a Result as well as a Clause. The test `result_edges_can_supply_the_same_consumer_without_a_clause` redirects a Result witness, then removes it. This is a supplied fixture. It does not establish acquired arithmetic. The native checkpoint chain currently admits the clause writer as the producer. A future producer needs to supply bounded graph edges to lexical witnesses and declare its stage ordering and allowance.

The redistributor preserves the eligible pool's mass. The optional contribution adds strength times graph weight to each eligible log score and uses the shared global LogScore reduction. Equal evidence preserves relative odds. Missing evidence or zero strength leaves the incoming row unchanged. Absence of the optional field preserves the old selected policy encoding. The session records resolved strength with the read. The existing execution contract is unchanged.

The predicates, their thresholds and the strengths are model data, not code: the request supplies them and the section keeps them with `"origin": "supplied"` beside the fitted cell codes (`selected_read::Conditions`). COMPOSE-005 supplied

```json
{"origin":"supplied","strengths":["0.0","0.5","1.0","2.0"],"predicates":[{"eligible_mass":{"at_least":"0.1"}},{"near_best":{"factor":"5.0"}},"strongest_has_peak_weight",{"peak_above":{"weight":"0.5"}},"weights_vary",{"at_most_words":{"count":8}},{"strongest_recent":{"tokens":3}}]}
```

The four strengths are 0, 0.5, 1 and 2. The 128 conditional cells use these seven supplied predicates on the pre-observation graph and redistributed row. In bit order they test whether eligible mass reaches 0.1, the strongest eligible word is within a factor of five of the global best, that word has peak graph weight, peak weight exceeds 0.5, weights vary, at most eight forms qualify, and the strongest eligible form occurs among the last three tokens. The fitted table chooses a strength for each cell. The learner sees population shares and ordinary next-token loss. Inference sees neither populations nor question labels.

### Rust commands

Build the CLI and the diagnostic example. Set CREATED to an RFC 3339 timestamp. Each request names the parent directory and its checkpoint ID. Use the ID printed by the preceding fit. Use fresh output directories.

```sh
cargo build --release -p qlm-cli --bin qlm
cargo build --release -p qlm-block --example compose_measure
target/release/qlm fit mixed.json mixed mixed-progress.jsonl "$CREATED"
target/release/qlm fit additive.json additive additive-progress.jsonl "$CREATED"
target/release/qlm fit regulated.json regulated regulated-progress.jsonl "$CREATED"
target/release/qlm run regulated < prompts.jsonl
measure=target/release/examples/compose_measure
"$measure" parity "$WRITER" prefixes.txt 1 400
"$measure" arms regulated dev.jsonl dev.key.jsonl labels.jsonl
"$measure" arms regulated fresh.jsonl fresh.key.jsonl fresh-labels.jsonl
"$measure" stories regulated "$STORY_MANIFEST" "$STORY_HASH" story-fit 400 800 4096 5
```

The mixed request used the following inputs. Substitute local paths to the matching manifests. Both contribution requests start from mixed. Keep the same texts and limits. Set stage to `{"additive":{"strengths":["0.0","0.5","1.0","2.0"]}}` or `{"conditional":{"protected":1,"budget":0.005,"minimum":32,"charge":2.0,"penalties":[0,1,2,4,8,16,32,64,128,256],"conditions":CONDITIONS}}`, where CONDITIONS is the supplied data below. The protected index is zero-based. The training budget applies to the increase over mixed on the protected fitting population.

```json
{
  "parent": "writer-output",
  "parent_id": "cf8f061faeaa173b1fd1e9d3496fb83d3ed8f78a199f2a3ce3dfe4adb4ac01fd",
  "texts": [
    {
      "share": 0.5,
      "split": {
        "manifest": "relations-fit/population.json",
        "role": "relations-fit",
        "sha256": "a296c2800375aa58ad9c6ed12ea428f50930a4156081fe5f6966ed8313cde935"
      },
      "take": 4000
    },
    {
      "share": 0.5,
      "split": {
        "manifest": "story-fit/population.json",
        "role": "story-fit",
        "sha256": "3eee03ffd89e303189a0cd7ede992d75003e15e52ace71f3335bb7981748dcda"
      },
      "take": 400
    }
  ],
  "max_positions": 250000,
  "max_members": 20000000,
  "threads": 5,
  "stage": {
    "redistribution": {
      "selects": [
        "clause.selects"
      ],
      "members": [
        "clause.member"
      ],
      "upper": 30.0,
      "iterations": 80
    }
  }
}
```

### Reproduction on 22 December 2026

The archived writer was reused unchanged. All three newly fitted selected policies exactly matched their research configurations. Provenance and checkpoint IDs differ. Mixed learned β = 0.6050443082036671, additive learned strength 2, and conditional chose penalty 1. Local fitting used 146,616 relational and 97,766 story positions. The writer alone changed zero of 14,788 distributions across 400 prefixes, with 25,006 selection edges and exact replay.

| Reader | First on development | Preferred to rival |
|---|---:|---:|
| Mixed redistribution | 22/400 | 319/400 |
| Additive | 140/400 | 370/400 |
| Conditional | 129/400 | 360/400 |
| Conditional on new families | 94/400 | 332/400 |

The new families preserved 94/200 value answers and lost all 35 holder successes. Every measured answer probability, rank, strongest competing probability and rival probability matched the archived conditional run across both populations. These are development checks. No sealed acceptance population was opened.

With fixed inputs and parameters, equal weights or removal left six development answers first. Concentrating on the supporting clause yielded 282. Rival edits moved the rival as expected on 400/400 and 396/400 respectively. Concentrating on a clause containing neither candidate raised neither candidate on 354/354 eligible development questions. The new families had no eligible third clause. Both runs replayed 400/400 with zero refused edits. Generation matched all 200 archived conditional sequences, with six loops, 56 prompts with repeated sentences and five missing three end markers. Mixed had eight loops.

Against document reuse, story-fit documents 400–799 cost +0.00918085 bits/token over 73,119 positions. Documents 800–1199 cost +0.00252927 over 144,214 positions. These are sums of observed log losses divided by positions including ends. The largest absolute difference from the archived per-document sum was 1.78 × 10⁻¹⁴ bits. The 200 Native 1 greedy prompts matched the base build on all 5,887 generated IDs.

This run qualifies engine reproduction only. It leaves the holder failure, independent review, sealed quality, and release cost unresolved. Native 1 and B2Y stay frozen. Work on occurrence selection and Maths Gym should use this shared consumer after review. Transfer and mixture comparisons remain research artifacts outside the executable model.

### Review rerun after the graph edit corrections

The diagnostic now adds an unused directed edge, compares every log probability by its bits, then performs the selection interventions and restores the original edges and weights. The unused-edge check is separate from concentrating evidence on a third clause. The same question files, checkpoint and budgets were used.

| Population | Unused edge exact | Selection removal changed row | Original weights restored exactly | Replay exact | Bits lost per answer on removal |
|---|---:|---:|---:|---:|---:|
| Development | 400/400 | 400/400 | 400/400 | 400/400 | +2.17838 |
| New families | 400/400 | 400/400 | 400/400 | 400/400 | +2.43167 |

The loss is the mean log base two of the intact answer probability divided by its probability after removing selection. Each removed row equalled the document reuse parent. All intervention summaries and per-question outputs matched the pre-review run byte for byte. These results measure the selected read as a whole. They cannot isolate the marginal contributions of redistribution and regulation. A sequence-only reconstruction of all active reads remains untested.

See [the reuse decision and remaining producer limit](compose-reuse.md). The conditional recency test changes the directed order at fixed allocation and refuses a disconnected chain.
