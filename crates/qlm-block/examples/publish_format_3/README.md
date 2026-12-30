# Publishing the frozen format 3 models as Knotrail revisions

This branch is never merged. The engine's `main` neither loads checkpoints nor converts them. This program was used
once, on the revision it is committed on, to publish the frozen models, and it is kept so that anyone can repeat that.

```sh
cargo build --release --locked -p qlm-block --example publish_format_3
T=target/release/examples/publish_format_3
$T publish  CHECKPOINT NEW.qlm                  # DEL4 native 1, and the composed model of COMPOSE-005
$T stand-in 97cd2d6f/weights NEW.qlm            # its learned slots, spelling and numeric read over a stand-in base
```

What was compared, for 97cd2d6f (R is the revision that `stand-in` printed, REQUESTS its 80 recorded requests):

```sh
$T read 97cd2d6f/weights < REQUESTS > a; $T reopened NEW.qlm $R < REQUESTS > b    # only provenance/model_id differs
$T numbers 97cd2d6f/weights NEW.qlm $R                                            # every array above the base, by bits
$T weights NEW.qlm $R > w                                                         # against the archived engine, below
$T without NEW.qlm $R slots|numeric|spelling < REQUESTS                           # what removing each part changes
$T edit NEW.qlm $R SlotRead beta 1000                                             # then `edit ... beta 0.0` on top
```

The slot weights in the checkpoint are counts, and `stand_in.rs` resolves them. To check that, `slot_weights.rs.txt`
was built as an example of `qlm-block` at the archived engine 4e8b2ec7, which prints the weights that it resolves
itself. `w` has to equal its output.

The stand-in base was not fitted. Its answers say nothing about quality and are not the answers recorded for 97cd2d6f,
which only the archived engine reproduces.
