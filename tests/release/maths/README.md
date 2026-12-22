# Maths replay controls

These test-only Rust fragments use the existing synthetic fixtures in qlm-block.
The runner takes a trusted local Git revision, extracts source into a temporary
directory and appends one test to the corresponding fixture module there. It
does not modify the checkout or store a reference, model or population.
Run from a checkout containing this directory with Git, Bash, tar, shasum,
a Rust toolchain and the locked Cargo dependencies cached. The named commits
must be available locally. Each command builds offline with one job, runs two
separate test processes, checks the record count and compares their records.
The output includes the candidate commit, compiler, script and test digests.

## Logged edits

Run on the D4 review revision or a later integrated candidate.

```sh
bash tests/release/maths/verify.sh d4 b81b73a93121f5c6a7f9e08dda604b75708d43a0
```

The directed binding control compares 15 pairs of resolutions made before
and after closure. It checks missing dependencies, current effects, history
lengths, repeated prediction bits, full next-row digests and replay. Two
repeated repoint branches create new identity revisions. They must preserve
the current heads. This does not test duplicate notification of a single
revision. An unrelated slot write completes the 33 branches. Engine owns
the separate checks for work accounting, rollback and supersession.

```sh
bash tests/release/maths/verify.sh quantity 2ebe10ae4bc7bb3224e256e289837575d5cd0236
```

The quantity control covers two mentions, both a return to the original value
and a same-value rewrite, and three replay points per history. Check that
previous versions remain readable but leave the invocation operand list.
The other mention stays available. This control does not bind a reference.

## Committed dependency protection

Run against the candidate containing the repoint guard. This is a strict
regression check. It fails on 2ebe10ae, where all three protected edits were
accepted and left the previous payload and descendant in the operand list.

```sh
bash tests/release/maths/verify.sh committed HEAD
```

Here HEAD must be the engine candidate when invoked, or replace it with its
commit ID. The fixture supplies earlier Results, explicit demands and indirect
products. Two mentions initially share one endpoint. Reassert the first
mention, switch it to an equal rival or switch it to a different rival. A
committed descendant of that mention must cause typed atomic refusal in
all three cases. Verify graph, mutation revision, costs, logged record and
live operands. Commit only the peer or neither use and all six edits must
succeed, exclude the superseded operands and preserve the peer. These are
legal session edits over supplied graph state. No automatic demand is tested.

## Negative control only

```sh
bash tests/release/maths/verify.sh negative 2ebe10ae4bc7bb3224e256e289837575d5cd0236
```

All five singleton identities arise in ordinary slot transitions. Four direct
calls to bind create the expected live reference and then **fail session
replay** on node counts. The fifth refuses and preserves replay. The runner
returns success only when it reproduces this diagnostic boundary. Review a
changed outcome before updating expectations. Never count this as positive
reference replay or run it as a release acceptance criterion.

## Remaining verification

Two processes rebuilding a fixture do not demonstrate continuation from a
saved prefix. Acceptance needs an ordinary graph transition that produces
the use, then a fresh process rebuilding solely from authoritative session
history. Verify logical occurrence, owner, scope, revisions, costs and actual
downstream consumption. Keep a changed-cue fresh lookup on a sibling branch
and check stale use rejection separately. No fitting or qualification occurs
here. Run component tests again on the combined revision before release.
