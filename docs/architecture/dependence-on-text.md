# Does a prediction on ordinary text depend on the graph?

**Status: one relation of one model, measured on 30 December 2026 in a trial outside this repository.** The model is the
composed `6148019a`, the engine `bd2a4a1b`, and every request went through `qlm run`. 336 held-out stories. No word and no
weight changes between any two runs that are compared: only links of the working graph do.

**Finding.** The links from a word's occurrences to their shared identity change what the model predicts. They help on
average and cost a little at most positions. They help most where the next word had been used before.

## At random positions, with every word's link cut

| Next word | Stories | Bits lost on the true next word: mean [95%] | Median | Lost / gained |
|---|---|---|---|---|
| Any | 336 | +0.53 [+0.28, +0.84] | -0.09 | 114 / 222 |
| Used before | 151 | +1.41 [+0.87, +2.02] | +0.30 | 109 / 42 |
| New | 185 | -0.18 [-0.26, -0.06] | -0.22 | 5 / 180 |

The read gives probability to old words, so it costs a little wherever a new word comes next. The design, with what it
expected, was committed before this run.

## At positions chosen because the next word had been used before

These positions were selected for the effect. The figure does not describe ordinary positions.

| | Bits lost: mean [95%] | Median | Median probability of the true word |
|---|---|---|---|
| Uncut | | | 0.036 |
| Its earlier uses lose their link | +4.19 [+3.82, +4.59] | +3.58 | 0.002 |
| Control: the same cut on another word, used as often | -0.02 [-0.04, -0.01] | | 0.037 |
| Links put back, after either cut | 0 | 0 | bit-identical in 336 of 336 |

- The control does act on its own word, whose probability falls by 4.61 bits [4.24, 5.01].
- The mean is raised by words that the model already found nearly impossible. Where the true word was its first choice (84
  stories) the mean loss is 2.4 bits, and elsewhere 4.8.
- No chosen story shares a sentence of twelve or more words with any of the seven texts that a part of the model was fitted
  on. 203 share a shorter stock sentence. Without them, 133 stories give +4.25 [+3.75, +4.83].

## What this does not show

- **That the link says which word is meant.** That needs a link moved to another word's identity, and probability moving with
  it. `qlm run` cannot make that edit, so it is untested.
- **That the use was learned.** A fixed rule that copies old words would pass too. Unfitted weights were not compared.
- **Anything about other relations or models.** The selected clause also reads these links, and the loss is not divided between
  the reads. The base model and the exact memory read words and not links, and still predict after the cut.
