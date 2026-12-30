## 5. From surface words to a recursive graph

The controlled generator interleaves events involving several people and asks for a first or last item. New names and objects, voice, lengths, punctuation, rejected items and time reversal can change separately. Names repeat consistently. The question has fixed wording and always ends the context. The supplied adapter makes lexical matches addressable without specifying which word names a person. No algorithm for possession or grammar is provided. A repeated string can be a different occurrence, and the lexical read is only a cue. These are supervised extraction tasks.

### LANG-002 • conditional reads

COVER starts with a default read. It searches for conditional overrides with positive net gain using observed path masks. This is greedy induction of a decision list. On 16 environments with 96 examples each, the mixed-voice latest-answer learner obtained 1,536/1,536 training hits and held-out references. It also got 1,536 when objects repeated and occurrence identity mattered. Removing equality links left zero. Training with order alone gave 180 and with shuffled labels 58. An expected uniform random position gave about 34. Nearest-example, trigram and exact memorization gave zero with the new object vocabulary. Conventional closed-vocabulary predictors are disadvantaged by that split.

Training in the active voice alone yielded **0/1,536** on passive sentences. Replacing the periods with distinct markers reduced the mixed model to 520. Appending a rejected choice reduced it to zero. Adding first as well as last questions gave 1,297/1,536 training hits and 1,126 held-out references. The learner found useful surface relationships but could exploit punctuation and recency instead of roles. [Language design](LANG.md) · [conditional induction](COVER.md) · [scores](tables/lang/scores.csv)

### HINGE • identify an intermediate by the downstream work it supports

The next study explicitly supplies two conditional reads in sequence. Each can use a path-based existence or equality test with two candidate paths. A first stage produces an address. The second starts there. Neither the intermediate nor its intended meaning is supervised. Candidate pairs are filtered by whether a common downstream computation can explain both branches over all training rows, with minimum support requirements. This is a strong factorization prior.

The same procedure solved new controlled first/last stories and randomly generated symbolic programs built from two conditional traversals. Each family had 24 environments, 96 labels per fit and 96 new cases per test. In **each family**, all 2,304 intended intermediate addresses and all 2,304 held-out final references were correct. The flatter COVER comparison got 1,628 language and 1,109 symbolic references. Its 24 symbolic fits all hit a cap. No shuffled-label HINGE problem fitted. The two-stage generator lies within this grammar by construction. In language, 48 consistent intermediate address signatures across 24 problems and 24 at the best cost illustrate the importance of the simplicity bias.

The assessor replaced each inferred intermediate with the known alternative. Original and redirected answers were jointly correct in all 2,304 cases per family. For symbolic data, 2,252 outputs moved, as distinct branches can have the same endpoint. All language outputs moved. Deleting the intermediate moved every output, while a sham outside the queried entry moved none. These interventions use privileged information only during evaluation. Exact rollback and reference equality were checked. The language model survived punctuation changes but achieved **1,134/2,304** with three events per person and **0/2,304** after a rejection. A fixed move can look precisely like a general earlier-state read when every actor has only two events.

[Protocol](HINGE.md) · [fit ambiguity](tables/hinge/models.csv) · [intervention counts](tables/hinge/scores.csv)

### ITERATE • revising a finite shortcut

Each of 20 new fits first saw 96 two-event stories. Separate lessons added 32 stories with three or four events and 32 with one or two adverbs. At each revision it could edit any interval of six paths in the fitted two-stage program. A supplied bounded repeat-until operation could use a selected step, stop test and polarity. The tests include unseen lengths of five to eight events and gaps of five or seven tokens, together in the same story. The learner never saw those combinations at fit.

The initial graph and finite substitutes each got 383/1,440 combined cases. With the length lesson alone the program got 753 and with the phrase lesson alone 739. Both lessons, either order, or two revisions on their pooled evidence yielded **1,440/1,440**. The intended intermediate was correct in all combined cases. Redirection yielded the right switched answer in every case. Fresh two-event stories still scored 1,440. Changing passive width reduced the result to 687 and changing the verb to 753. Replacing all lexical cues reduced it to zero even though 746 intermediate references were still right.

In the [first logged fit](examples/03-iterate.json), a previous-equal step repeated until no previous equal existed, raising the enlarged training fit from 107 to 128 out of 128. A forward traversal until the observed word *chose* then raised it from 142 to 160 out of 160. The two repeat operators are selected configurations of a supplied abstraction. The learner did not invent iteration. [Protocol](ITERATE.md) · [edits](tables/iterate/edits.csv) · [all regimes](tables/iterate/scores.csv)

### EVOLVE • remove the starting program and the required two-stage shape

Begin with an identity read at the root. At any gap or interval of any current sequence, including inside earlier branches, try composing a path, inserting a bounded loop, or retaining the old code on one side of a new condition. Replacing the containing instruction can discard a predicate or a loop. Their internals are indivisible in this grammar. There is no fault label, target location, branch count or supplied answer procedure.

The editor computes the effects of unchanged suffixes once. Each candidate yields a mask of new successes and a mask of destroyed successes. A guard is useful if it selects some gains and no losses. This credits an intermediate edit by the final result it enables. Require positive gain, maximize it, prefer smaller resulting syntax, then less removal and deterministic scan order. Every accepted edit is deployed through Knotrail and checked against its predicted per-example changes. This is a fixed, greedy, bounded proposal strategy. It protects accidental training hits and cannot cross a loss valley. It may skip a better prefix when two prefixes agree on current data.

The language curriculum is five blocks of 24, moving from active latest to mixed voice, time variation, more events and longer phrases. Symbolic data use exchangeable samples. Six calls have exposure counts 24, 48, 72, 96, 120, 120. The joint arm sees all 120 at every call. Experiments use 20 seeds per domain. Each revision can reach up to 1,200 distinct path signatures per prefix, path depth eight, 256 guard masks, probe depth two, 48 lexical loop cues and 300,000 guard checks. The implementation packs at most 128 simultaneous training rows.

| Policy | Longer combined stories / 1,440 | New symbolic scenes / 1,440 |
|---|---:|---:|
| Ordered | **1,418** | 1,014 |
| All examples immediately | 1,428 | 755 |
| Reversed | 1,433 | 1,095 |
| Shuffled order | 1,340 | 1,082 |
| Conditions without loops | 737 | 1,029 |
| Straight sequences | 0 | 204 |
| Permuted labels | 114 | 19 |

Ordered training ended at 2,395/2,400 language and 1,862/2,400 symbolic hits. All 20 language programs contained both loops and branches. Nineteen were perfect on the combined test. The data do not support a special advantage for the supplied curriculum order. On the unrestricted symbolic trials 23 of 120 ordered scans hit the guard-check ceiling. The width limit skipped many actions in both domains. Ordered language acquisition compared 6,321,312 candidate intervals and actions in aggregate. Preparation took 4.10 s, search 6.42 s, full revisions 10.79 s. The 1,440 combined deployments took 107 ms in batches and used 1,017 graph nodes summed across the 20 batch plans. The symbolic arm compared 2,580,740 candidates and used 4.67 s in revisions.

New people, seven people, time reversal and answer-payload changes all gave 1,440/1,440 in the ordered arm. Unique punctuation gave 693, changed passive width 709, rejection 710, long unfamiliar verbs 744, and fully replaced word names zero. The ability to discover conditions and repetition did not imply lexical or structural invariance.

#### Inspect an actual program

The [first ordered trajectory](examples/04-evolve.json) fits 0→24, 38→48, 61→70, 79→93, 108→117 and 117→120 answers on the successive exposures. Its first change writes `0 0 0 2 1 1`. The final [machine listing](examples/04-evolve.txt) is shown below with symbolic column names. L and R are adjacent steps, P is previous equal. Tests are relative to the address at that point. The repeated test in the last branch is present in the actual model.

```text
L L L
if value(R R) = 'last' then stay else P
if value(L) = 'did' then P else repeat P until P is absent
R
if value(here) = '.' then stay else repeat R until value(here) = 'chose'
if value(here) = 'chose'
    then [if value(here) = 'chose' then stay else P] R
    else L L L L L
```

For the first fresh example the query is *what did peter choose first ?* Earlier in the mixed stream appear *mask was chosen by peter* and *peter chose letter*. The recorded target and output are both occurrence 27, *mask*. When the separators change, this same program returns occurrence 35 in the paired test. It can learn to find a previous mention and still rely on a fixed offset and a specific period.

[Protocol](EVOLVE.md) · [programs](tables/evolve/programs.csv) · [work](tables/evolve/models.csv) · [scores](tables/evolve/scores.csv)
