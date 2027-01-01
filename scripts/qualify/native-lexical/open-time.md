# Opening a lexical model on several threads

Measured on 1 January 2027 against `a176b399`, with Knotrail 0.11.0 and the same repositories for both readers. 16 processors, and other work on the machine. The stored format and every pin are unchanged.

| Real stories | Spans | Before | After | Processor time | Peak memory |
|---|---:|---:|---:|---:|---:|
| 10,000 | 2,546,585 | 14.1, 15.1 s | 3.0, 3.0 s | 14.5 to 11.7 s | 1.09 to 1.05 GB |
| 100,000 | 20,176,305 | 121.8, 121.3 s | 28.2, 28.0, 28.3 s | 122 to 104 s | 8.46 to 8.09 GB |

A profile at 10,000 stories gave 46 percent of the time to building expected declarations for comparison and 34 percent to Core's visit, all on one thread. The reader now compares each declaration field by field, keeps a span in a fixed row beside its counts, and divides the span identities between up to eight threads that share one pinned graph. The inventory is streamed and not held.

**Same answers.** At both sizes the evidence at every span position (99,938,567 and 1,202,450,976), and the scores, sampled proposals and probabilities on 100 held stories are identical.

**Same refusals.** 352 damage cases and 55 cases that keep every count gave the same outcome at open and in `verify`, with the same error text, as the reader before. Those cases are not in this repository. In tests each field comparison is also checked against the declaration that it replaces.

Only the calling thread asks about cancellation. One reader thread, small machines and other systems were not measured.
