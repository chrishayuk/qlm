> Historical assessment from the preview programme. See the [current Workbench guide](../../workbench.md) for supported commands.

# Workbench acceptance register

30 December 2026 · Research preview · Runtime 4200cd7c · Foundation f776fe74

The [original audit](workbench-product-audit.md) preserves prior evidence, proposed features and test criteria in this exact order. A partial entry can mean historical evidence only. A registered suite earns no execution credit. Restored means the scoped behaviour was exercised. This register makes no production 1.0 claim.

**Audit**  3 broken · 6 improved · 33 missing · 27 partial · 1 retained · 1 retired · 1 superseded

**Research**  7 improved · 18 missing · 36 partial · 8 restored · 1 retained · 1 retired · 1 superseded

| ID | Capability | Audit | Research | Verification or remaining work |
|---|---|---|---|---|
| 01 | Conversation and composer | Missing | Restored | Native Chat opens by default with a composer and checkpoints. |
| 02 | Multi-turn context | Missing | Restored | Runtime receives ordered prior turns. Tested across model sizes. |
| 03 | Conversation sidebar | Missing | Partial | Search and pinned conversations work. Date groups remain open. |
| 04 | New and switch chat | Missing | Restored | New thread and previously saved selection exercised. |
| 05 | Rename, pin, duplicate, archive | Missing | Partial | Rename, pin and duplicate implemented. Archive is open. |
| 06 | Delete and recovery | Missing | Partial | Trash confirmation implemented. Recovery untested. |
| 07 | Temporary conversation | Missing | Partial | Temporary history and notebook persistence disabled. Verify lifecycle interactively. |
| 08 | Search and commands | Missing | Partial | Search title and transcript. Command palette remains open. |
| 09 | Copy answer or conversation | Missing | Partial | Copy actions implemented. Clipboard parity test pending. |
| 10 | Export one chat or notebook | Missing | Restored | Conversation round trip and Runtime notebook save/open tested. |
| 11 | Read old conversations | Missing | Missing | See original audit. |
| 12 | Conversation replay and fork | Missing | Restored | Replay on original pins with branching and incomplete history refusal. |
| 13 | Checkpoint selection | Improved | Improved | See original audit. |
| 14 | Engine configuration | Missing | Missing | See original audit. |
| 15 | Model switching inside a chat | Missing | Restored | 100 → 10,000 interactive switch. Earlier turns retain their checkpoint. |
| 16 | Menu bar, keyboard and typography | Missing | Partial | New chat shortcut implemented. Typography and tray controls open. |
| 17 | Stop and partial replies | Partial | Partial | Cancel tested. No streamed partial turns. |
| 18 | Settings per reply | Partial | Partial | Seed and word limits. No temperature or top-k for this learner. |
| 19 | Transcript to graph | Missing | Partial | Generated word → Playground → Laboratory tested. Input occurrence inspection remains open. |
| 20 | Unrestricted next word | Retained | Retained | See original audit. |
| 21 | Ranked alternatives and raw mass | Improved | Improved | See original audit. |
| 22 | Correct-answer probability | Partial | Partial | See original audit. |
| 23 | Candidate choice, ties and phrase | Missing | Missing | See original audit. |
| 24 | Generation and seed | Partial | Partial | See original audit. |
| 25 | Single-step generation | Partial | Partial | See original audit. |
| 26 | END, UNK, abstention | Partial | Partial | See original audit. |
| 27 | Independent batch | Partial | Partial | See original audit. |
| 28 | Occurrence and step evidence | Partial | Partial | Verified sampled step by receipt. Full per-occurrence computation trace open. |
| 29 | Prompt-local evidence | Broken | Restored | Nullable story. Prompt-only and mixed origins round-trip. |
| 30 | Failure state | Broken | Restored | Stale model, prefix, row digest and failure checks. |
| 31 | Progressive graph inspection | Improved | Improved | See original audit. |
| 32 | Visual graph, Attention and Decisions | Partial | Partial | See original audit. |
| 33 | Relationship removal and undo | Partial | Partial | Only joint standing on reproduced TS-001. Single-witness control unavailable. |
| 34 | Intervention notebook | Partial | Partial | Saved lineage and exact restored inference check. Independent matched control pending. |
| 35 | Side-by-side predictions | Improved | Improved | See original audit. |
| 36 | Replay and provenance | Partial | Partial | See original audit. |
| 37 | Discovery by private layout | Superseded | Superseded | See original audit. |
| 38 | Legacy engine imports | Retired | Retired | See original audit. |
| 39 | TS-001 TinyStories | Improved | Improved | See original audit. |
| 40 | Perplexity and bits | Partial | Partial | See original audit. |
| 41 | Checkpoint comparison validity | Broken | Improved | Runtime compare and ordered protocol checks. Refuse altered vocabulary, population and scoring. |
| 42 | Suites and test browser | Missing | Partial | Public catalogue, eligibility, unavailable reasons and three TS-001 views. |
| 43 | Lily & Tom LT-94 | Partial | Partial | See original audit. |
| 44 | Lily & Tom Apple stories | Partial | Partial | See original audit. |
| 45 | WRRU | Partial | Partial | See original audit. |
| 46 | CAP canonical | Missing | Missing | See original audit. |
| 47 | CAP development and 18 slices | Missing | Missing | See original audit. |
| 48 | CAP v1 paired families | Missing | Missing | See original audit. |
| 49 | CAP-001 through CAP-015 | Missing | Missing | See original audit. |
| 50 | Arithmetic | Partial | Partial | See original audit. |
| 51 | SVAMP | Partial | Partial | See original audit. |
| 52 | GSM8K | Partial | Partial | See original audit. |
| 53 | bAbI | Partial | Partial | See original audit. |
| 54 | PrOntoQA | Partial | Partial | See original audit. |
| 55 | CLUTRR | Partial | Partial | See original audit. |
| 56 | ARC-Easy | Partial | Partial | See original audit. |
| 57 | LAMBADA | Partial | Partial | See original audit. |
| 58 | Story Cloze | Missing | Missing | See original audit. |
| 59 | RACE Middle and High | Missing | Missing | See original audit. |
| 60 | SciTail and SNLI | Missing | Missing | See original audit. |
| 61 | MNLI matched and mismatched | Missing | Missing | See original audit. |
| 62 | GPT-1 synthetic controls | Missing | Missing | See original audit. |
| 63 | GPT-1 local development | Missing | Missing | See original audit. |
| 64 | GPT-1 qualified transfer and Scores | Missing | Missing | See original audit. |
| 65 | Transfer, Curves, Efficiency, Graph, History | Missing | Missing | See original audit. |
| 66 | COMPOSE and future milestones | Missing | Missing | See original audit. |
| 67 | Training, acquisition and checkpoints | Improved | Improved | See original audit. |
| 68 | Training and validation curves | Missing | Missing | See original audit. |
| 69 | Performance and learning efficiency | Partial | Partial | See original audit. |
| 70 | Regression analysis | Partial | Partial | Paired target inspector with vote counts, loss and top-1 credit. Missing source words and causal attribution. |
| 71 | Historical and scale comparisons | Partial | Partial | 100, 1,000 and 10,000 through public Runtime. Historical 430 replay separately verified. |
| 72 | Learning Inspector | Missing | Missing | See original audit. |
