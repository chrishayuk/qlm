# Does a prediction on ordinary text depend on the graph?

**Status: one relation of one model, measured on 30 December 2026 in a trial outside this repository.** The model is the
composed `6148019a`, the engine `bd2a4a1b`, and every request went through `qlm run`. 336 held-out stories. No word and no
weight changes between any two runs that are compared: only links of the working graph do.

**Finding.** The links from a word's occurrences to their shared identity change what the model predicts. They matter
clearly where a word comes back. Over ordinary positions they are worth about a tenth of a bit, and at most positions they
cost a little.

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

## What this does not show

- **That the link says which word is meant.** That needs a link moved to another word's identity, and probability moving with
  it. `qlm run` cannot make that edit, so it is untested.
- **That the use was learned.** A fixed rule that copies old words would pass too. Unfitted weights were not compared.
- **Anything about other relations or models.** The selected clause also reads these links, and the loss is not divided
  between the reads. The base model and the exact memory read words and not links, and still predict after the cut.
