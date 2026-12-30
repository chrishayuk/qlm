# Effects: retired on 30 December 2026

An effect was a capability whose result is a change of state: an event such as "Tom gives Ann 3" wrote a new version of
each person's count, and nothing was overwritten. The owner decided on 30 December 2026 to retire both halves, applying
an effect and acquiring one. No saved model used either.

## What it could do

| Half | What it did | Evidence, against the reference experiment MID-SEM-001 |
|---|---|---|
| Apply | Read every role's state in one snapshot. Run the effect's programs. Write an Event and one new version per changed role, or refuse and write nothing | 440 of 440 cases: 194 updates, 55 answers, 191 undefined |
| Acquire | Search for the smallest rule per role (keep, make unknown, or a sum of the number and the roles) that agrees with every example. Which participant had which role was not given | 11 of 11 effects and all 550 orientations |

It did not bind roles from a sentence, and it did not write a state from text. Those steps were planned and not built, so
the evidence is about supplied events and not about reading a story.

## Where it is

The code, its tests and both fixtures are at commit `5a3c626420faf6013f3d8c597c1cd3f1c5f30605`, on the branch
`archive/unreached-capabilities-2026-12-30`. The full design is this page at that commit.

## What stayed

Versions of slots and of identities, their history, provenance, regions and undo have other users and are unchanged. A
version now holds a node only: the exact value and the `unknown` mark had no other writer.

## Requirement for later research

Event-driven change of state, and its acquisition from examples, are a research requirement and not planned work. A new
design has to meet what this one did:

1. An event adds versions and overwrites nothing. A refused event writes nothing.
2. Every update of one event reads the state from before the event.
3. Absent, unknown and false are three different answers.
4. The number of versions is limited by the caller, and passing the limit is a refusal.

It also has to show what this one never did: roles bound from text, in a saved model, with an answer that changes when
the event changes.
