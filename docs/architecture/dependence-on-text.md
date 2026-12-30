# Does a prediction on ordinary text depend on the graph?

**Status: two relations of one model, measured on 30 December 2026 in a trial outside this repository. Guardian repeated
most of it with separate code and positions, and predictions written first ([below](#repeated-by-guardian)).** This part is about the first relation; the second has its own section. The model is the
composed `6148019a`, the engine `bd2a4a1b`, and every request went through `qlm run`. 336 held-out stories. No word and no
weight changes between any two runs that are compared: only links of the working graph do.

**Finding.** The links from a word's occurrences to their shared identity change what the model predicts. They matter
clearly where a word comes back. Over ordinary positions they are worth close to nothing: about a tenth of a bit, with an
interval that nearly touches zero. At most positions they cost a little.

## At random positions inside a sentence, with every word's link cut

| Next word | Stories | Bits lost on the true next word: mean [95%] | Median | Lost / gained |
|---|---|---|---|---|
| Any | 309 | +0.13 [+0.03, +0.24] | -0.13 | 103 / 206 |
| Used before | 141 | +0.59 [+0.40, +0.80] | +0.25 | 99 / 42 |
| New | 168 | -0.25 [-0.29, -0.22] | -0.24 | 4 / 164 |

At 238 of the 309 positions the change is half a bit or less. Without the 5% of positions with the largest losses the mean
is -0.04. The read gives probability to old words, so it costs a little wherever a new word comes next.

## At positions chosen because the next word had been used before

These positions were selected for the effect. The figure does not describe ordinary positions.

| 316 stories | Bits lost: mean [95%] | Median | Median probability of the true word |
|---|---|---|---|
| Uncut | | | 0.042 |
| Its earlier uses lose their link | +3.55 [+3.36, +3.74] | +3.46 | 0.003 |
| Control: the same cut on another word, used as often | -0.02 [-0.04, 0.00] | +0.01 | 0.044 |

- With the links put back, after either cut, the distribution was bit-identical in every story.
- The control does act on its own word, whose probability falls by 4.0 bits [3.78, 4.21].
- Where the true word was the model's first choice (84 stories) the mean loss is 2.4 bits, and elsewhere 4.0. It stays the first
  choice in 26.
- No chosen story shares a sentence of twelve or more words with any of the seven texts that a part of the model was fitted
  on. Many share a shorter stock sentence. Without them, 126 stories give +3.76 [+3.47, +4.07].

## Positions left out, and why

The design counted the first word of a sentence as the next word. The model works sentence by sentence and is due to predict
END there, so that word had a median probability of one in 100,000 before anything was cut. A change of a number so small says
little, and it can be many bits. **These positions were left out after the results were seen**, by where the sentences of the
text end and not by their losses.

| | Left out | Their mean | The mean with them |
|---|---|---|---|
| Random positions | 27 of 336 | +5.11 | +0.53 [+0.28, +0.84] |
| Chosen positions | 20 of 336 | +14.33 | +4.19 [+3.84, +4.58] |

The ten largest losses at random positions were all of this kind.

## Pointing a relation somewhere else

The second relation runs from the last word to each earlier clause, with a weight that was fitted. The design, with what
would refute it, was committed before the run. It uses 336 stories and one random position in each, and sentence starts were left out
beforehand. The words and the model's numbers stay the same.

**The target decides which words gain.** With the relation pointing only at the clause the model weighs most, and then only
at another one drawn at random (330 stories in which each clause has a word of its own):

| Words that stand only in | Median probability, first clause selected | Median, other clause selected | Moved as predicted |
|---|---|---|---|
| The other clause | 0.6% | 3.7% | 325 of 330 |
| The first clause | 7.2% | 1.5% | 325 of 330 |

Putting the relation back restored the distribution bit for bit in all 336.

**At ordinary positions this read is worth nothing that could be measured.** Bits lost on the true next word:

| Instead of the fitted read | Mean [95%] |
|---|---|
| No selected read | +0.002 [-0.013, +0.017] |
| The same weights, dealt to other clauses | +0.009 [-0.008, +0.025] |

- The read is not idle. It moves the true next word by more than 0.01 bits at 85 of the 336 positions (better at 24, worse at
  61), and by more than 0.1 bits at 30 (15 and 15).
- Selecting one clause alone costs about 0.2 bits, whichever clause it is.
- The dealt weights are the test of *which* clause to select. What was learned about that does not show here.
- Ordinary positions seldom ask who did what. What the read is worth where that is asked is [below](#the-same-relation-where-a-question-asks-who-or-what).

**A correction.** This page first said that the fitted weights do no better than equal ones. Guardian found that this
comparison is empty: the read acts only when its weights differ, so equal weights switch it off. We confirmed it: at all 336
positions, equal weights give what the model gives without the selected read, to rounding. Guardian's own run, on 767 stories of which we had
not used 431, gives +0.0016 bits [-0.010, +0.015] for the read against no read.

So this graph relation has authority over the prediction, and that authority is worth nothing measurable on ordinary text.

### The same relation where a question asks who or what

512 made-up questions of the kind this read was built for ("the plane was brown . the bike was red . the color of the plane
was"), not ordinary text. The relation is `clause.selects`, from the last word to the earlier clauses. The arms are fitted
weights, the same weights dealt to other clauses in eight random orders other than the fitted one, and no relation. The
design and its prediction were committed at 04:42:33 UTC on 30 December, as `ff6f305` of the trial's own repository
(outside this one). The run wrote its answers between 04:43:34 and 04:43:41, and the result was committed at 04:43:50.

**The prediction:** the fitted weights beat the dealt ones by more than 0.5 bits in both halves, refuted in a half whose
interval reaches 0. **It held** in both halves (first row of the table).

| | Question straight after the facts (256, two clauses) | After four filler sentences (256, six clauses) |
|---|---|---|
| Bits on the answer: fitted weights over the same ones dealt to other clauses | +3.27 [+3.11, +3.43] | +1.15 [+1.08, +1.23] |
| Bits on the answer: fitted weights over no relation | +2.77 [+2.70, +2.83] | +1.45 [+1.38, +1.53] |
| Right first choice: fitted, dealt (mean over the eight orders), none | 156, 4, 0 | 22, 3.4, 0 |
| Questions in which the clause that states the fact weighs most | 256 | 192 |

- **Here the fitted weights choose.** Removing the relation shows only that the answer depends on it. The dealt weights show
  that another choice of clause does worse.
- With two clauses every other order puts the larger weight on the wrong one, so dealing is a hard test in the first half.
- After filler the answer is seldom the first choice, even with the fitted weights.
- Nobody else has repeated the dealt weights. The removals, 512 of 512, equal those recorded on 22 December byte for byte.

## Repeated by Guardian

On the same model, at positions of Guardian's own choice. The record is `qualify/guardian-dependence-2026-12-30` on the
machine that ran it.

| | This page | Guardian, stories not used here (220) | Guardian, stories also used here |
|---|---|---|---|
| Earlier uses lose their link | +3.55 [+3.36, +3.74] | +3.28 [+3.04, +3.51] | +3.26 [+2.89, +3.62] (80) |
| Random positions, every link cut | +0.13 [+0.03, +0.24] | +0.09 [-0.03, +0.23] | all 280 together: +0.13 [+0.02, +0.26] |

- The control costs nothing on the true word, and acts on its own word. Every cut that was undone restored the distribution
  bit for bit.
- At sentence starts the true word had a median probability of eight in a million or less before any cut. So leaving them
  out is right, though it was decided here after seeing results.
- The clause read against no read, on 767 stories: +0.0016 bits [-0.010, +0.015].
- All 220 stories share a sentence of twelve or more words with a text that a part of the model was fitted on, which is why
  they were left out here. The others do not.
- **Not repeated:** the dealt weights, and pointing the clause relation at another clause.

## What this does not show

- **That an identity link says which word is meant.** That needs the link moved to another word's identity, and no edit of
  the engine does that. The clause relation was moved, the identity link only cut.
- **That the use of identity links was learned.** A fixed rule that copies old words would pass too.
- **Anything about other relations or models.** The selected clause also reads these links, and the loss is not divided
  between the reads. The base model and the exact memory read words and not links, and still predict after the cut.
