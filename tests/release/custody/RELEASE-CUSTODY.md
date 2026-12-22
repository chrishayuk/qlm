# MATH-007 open fixture custody · 22 December 2026

**Acquisition is paused for the release cycle.** A read-only audit verified 5,974 distinct exposed prompts. Seven base sources supplied 6,098 rows and 5,962 unique prompts, including all 32 history controls. The two Engine supplements added four and eight disjoint prompts. The count measures exact exposure after Unicode case folding, whitespace collapse, UTF-8 encoding and SHA-256. It cannot establish structural independence, complete ancestral coverage or model quality.

## Release exclusions

Keep the following open families solely for diagnostic replay. Exclude them and all derivatives from acquisition, tuning and independent qualification.

* Maths 006, 007, peer, completion, field, duplicate-witness, boundary and reuse/history controls.
* Delivery acq2 families, prior exposed probes and design-smoke fixtures.
* Engine DB-67 duplicate-occurrence probes and handoff cases, including intervention branches.

Apply the exclusions to paraphrases, substitutions, order reversals, continuations, scene variants and equivalent tokenisations. Preserve separate reservations for owner examples and unseen relationship compositions. Exact lookup alone cannot enforce these exclusions.

Keep research inputs, individual fingerprints, labels, private keys, raw outputs and checkpoints outside the release bundle. This note and the read-only verifier contain no prompt payloads. Retain the three lookup tables under Gym custody. Future population lock still requires family and ancestry review, disjoint content, token-collision checks and independent blind readings.

## Frozen evidence

| File | SHA-256 |
|---|---|
| exposure.json | 4d693e949ead75676aad0907efd10db137bd8ff2d67e9d17eb3b75b284cd0dc7 |
| exposure.tsv | 3caefcb7b14d16e125acc99eff22b5c838ca16c2759bf08e4fe3463e2c852f5a |
| engine-extra.tsv | 217b3959531c115569d39fea140b17b1d5e27bfd31c5631a138b09d3a21c6d40 |
| handoff-extra.tsv | c45786a13e7b2e95a11e1480e66569aeda1f95d8590dde473cf925ff0f64571d |
| verify_open.py | 25e8e143521e5c5170506af090b8ccd4e3c183389667c6c0a4b203e4c1619910 |

## Replay

Verify the standalone packet in its own directory.

```sh
perl -e 'alarm 10; exec @ARGV' shasum -a 256 -c release.sha256
```

For custodians with the original open archive, run from the QLM repository root with sibling qlm-maths present. The verifier checks pinned source and protocol hashes, rebuilds the lookup in memory and compares every entry. A missing archive blocks verification. Do not regenerate or silently replace it.

```sh
packet=qualify/native2-20261222/gym-007
perl -e 'alarm 20; exec @ARGV' python3 "$packet/verify_open.py"
(cd "$packet" && perl -e 'alarm 10; exec @ARGV' shasum -a 256 -c design.sha256 custody.sha256 exposure-002.sha256 exposure-003.sha256)
```

Expected outcome is a passing union of 5,974 with all custody checks intact. This audit involved no model fitting, sealed access or promotion.
