# Word contexts in the graph

Measured on 1 January 2027 for `lexical-native-v6`, against `ba8e3db8` (v5), with Knotrail 0.11.0. 16 processors, with other work on the machine, so the times are single observations and show no speed difference either way. Storage and peak memory do not depend on load.

Under v5 the word half counted its contexts from the story text each time a model opened. Under v6 each context that a word key can spell and that was seen at least twice is a `WordContext` node with its byte, its following counts and one `Extends` link. Opening rebuilds the word lookup from those nodes and reads no story text to predict. Contexts seen once no longer vote.

**Same answers as the rule applied to the text.** On 100 held-out real stories, the scores, proposals and all 85,585 probability rows of v6 equal, bit for bit, those of the v5 text index with contexts seen once excluded, at 10,000 and at 100,000 training stories. On the synthetic ladder the span half and every count are unchanged.

**What it costs in prediction.** On the same held stories, excluding contexts seen once costs 1.45% in bits per byte at 1,000 stories, 1.14% at 10,000 and 0.55% at 100,000. The cost falls as more text is seen, because more contexts reach two occurrences.

| Real stories | Measure | v5 | v6 |
|---|---|---:|---:|
| 10,000 | Storage | 1.3 GB | 1.7 GB |
| 10,000 | Open peak memory | 0.93 GB | 1.32 GB |
| 10,000 | Fit peak memory | — | 4.8 GB |
| 100,000 | Storage | 11.0 GB | 14 GB |
| 100,000 | Open peak memory | 7.1 GB | 10.2 GB |
| 100,000 | Fit peak memory | 28 GB | 36.4 GB |
| 100,000 | Open time, this session | 56.4 s | 56.0 s |

**Only what a key can spell is stored.** A word key lies inside one line and holds the partial word with at most three whole words before it. A first build that stored every context up to 128 bytes, across newlines and further words, passed the 40 million context bound at 100,000 stories. Restricting the stored contexts to that shape changes no count for any key the predictor forms, and the 100,000-story fit then stays within the bound. A test compares every key formed from every prefix of a small corpus with a scan of its text.

**Story edits.** An edit to a story text now changes no answer at open. `verify` reports that the stated counts no longer describe the stories.

Not measured: a fit or open on one thread, smaller machines, and other systems.
