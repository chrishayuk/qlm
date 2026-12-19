# DEL4-native-1 pre-training

Preparation only, 19 December 2026. This is a new lineage. Keep B2Y
(08a5777f4afab51d43a1bb564899469847040d88893584e5b70235fb76681229)
frozen for comparison. Never import its parameters, predictions or checkpoint
sections into this model. No score threshold for recording the baseline.

## Reproduce the input audit

From this directory, with the local TinyStories acquisition archives available, run

    perl -e 'alarm 30; exec @ARGV' python3 -B -m unittest
    perl -e 'alarm 60; exec @ARGV' python3 -B preflight.py ~/chris-source ../../.. --position-limit 1175

The example limit covers the longest prepared story, counting one position per
whitespace token and one per sentence boundary. A smaller limit that excludes
a story fails the audit. This is a corpus sizing check only. The production
tokenizer and graph budgets need their own accounting.

| Acquisition file | Positions | Maximum per story | Stories over 512 |
|---|---:|---:|---:|
| train.txt | 4,495,810 | 1,142 | 818 |
| new.txt | 8,904,979 | 1,175 | 1,550 |

## Readiness on 19 December

Hold at engine 59d2008b. Retention PR #215 merged. Shared writes (#213),
identity (#219), D1 (#216) and D2 (#217) remain open. In qlm-block,
compose/numeric.rs still commits one choice and quantity/scorer/document.rs
uses subject strings. The qlm-python write_sections binding still takes a
base checkpoint. The scratch path request is in the shared engine requirements.

## Interpret the result

The second command exits 2 for missing evidence. Exit 0 means all six
declarations are present and both file pairs match. It cannot authorise or
launch training. Review the linked reports and clean build independently.
Supply --evidence FILE with a JSON object keyed by each gate printed on
the first run. Each value needs boolean passed, full engine HEAD in revision
and a report reference. Recheck on any change to the training revision.

Population follows the delivery POPULATIONS.md and MR-009 prep.py.
Ranges are half-open source IDs. Preserve story boundaries and original
order. Use train.txt for statistical estimation and new.txt for readout
fitting. This matches the two source pools. B2Y used component-specific
subsets and reuse, including a 5.95M-row prefix for some counts. Record
that exposure difference. Counts exclude sentence markers. The prepared
files are lowercased and vocabulary-filtered. Unknown spellings cannot be
recovered from them. Do not claim lossless raw-text exposure or equal
compute. Only acquisition data was read. Delivery owns held-out overlap
checks, including the 13-word filter for fresh confirmation.

## Evidence required on the production path

| Gate | Demonstration |
|---|---|
| transactional_writes | Refuse a late write and show unchanged state, indexes and accounting. Replay a successful list. |
| versioned_relations_and_retention | Correct one edge, exclude stale dependents and retain historical provenance and shared live dependencies. |
| weighted_semantic_identity | Keep equal words and values with distinct referents. Change one directed relation and observe local reweighting with fixed tokens and parameters. |
| production_d1_d2 | Observe without choosing. Consume a shared result through both parents without recomputation. Reverse the weaker branch and verify mass and unrelated controls. |
| quantity_entity_links | Swap owners of equal quantities. Trace the changed downstream binding and unchanged unrelated entity. |
| explicit_resource_policy | Record each caller limit and actual spend. Exhaust each limit and inspect the named refusal and absence of alternate execution. |

## Fit contract for the engine owner and delivery

1. Learning and readout use only shared typed graph state. Reset per story.
   At each prefix obtain relationship-sensitive evidence through Address,
   shared qlm_program::exec and weighted selection. Predict before exposing
   the target. Observe through transactional writes. No private token mirror.
2. Proposed first fit uses corpus counts and local penalised log-linear
   readout estimation over frozen graph features. No credit into upstream
   components, task routing, legacy sections or neural inputs. Before fitting,
   pin the engine build, corpus and recipe hashes, feature schema, vocabulary,
   seed, regularisation, stopping rule, thread count and explicit graph,
   time and memory limits. No implicit defaults. Refuse missing contracts.
3. Write and reload a fresh engine checkpoint. Verify deterministic replay,
   cache reconstruction and directed-edge interventions. Freeze the base
   before separately acquiring and merging capabilities. Record both IDs,
   acquisition sources and independent changes in loss, quality and cost.
4. Delivery compares frozen models on arithmetic, SVAMP, PrOntoQA, CLUTRR,
   LAMBADA, TinyStories bits and perplexity (2 ** mean bits on common rows,
   report coverage), blind generation, throughput and peak RSS. Match
   prompts, seeds, hardware and budgets. Include the original Q-systems
   generalisation splits and matched transformer controls. Never tune on
   these results. Publish failures alongside gains in the internal record.

Measure each later change against its immediate frozen parent with the same
population and controls. Native-2 adds learned semantic construction and
addressing, native-3 learned extension, retention and deferred resolution,
and native-4 integrated acquisition and optimisation.
