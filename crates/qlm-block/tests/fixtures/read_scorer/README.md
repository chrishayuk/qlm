Expected features of the frozen Python scorer (q-lm-arch `v6/numop.py`, sha256 49ddedab), made before the Rust scorer existed.

- `templates.json`: its feature templates and word lists as data.
- `lexicon.json`: the number words and marks of the same checkpoint.
- `classes.json`: the word classes of that checkpoint, for the words of these texts.
- `expected.json`: per text, each derivation in order: the sum, count and sum of squares of its feature ids, its dense terms and its score.
  The scores only steer the beam. The texts were authored for this purpose or come from the scorer's authored development set; none is a benchmark's.

The full comparison (862 texts, 120,415 derivations, every id, scores and probabilities) is in the research archive.
