# The built-in test model

`testmodel/` is the small occurrence checkpoint bundled with every Workbench build and release, as the model Chat serves when no other checkpoint has been chosen. It is also the checkpoint the build checks use. It is 32 KB.

- **Checkpoint:** `072b411981d601ba08af107450b2ada727afdb530f9bd4da34a028d6ee5e65cf`, pinned in `preview.json` together with its manifest hash.
- **Source:** the engine acquired it from `testmodel.train.txt`: 64 short synthetic stories (5 KB), such as "Lily gave Ben the cake. Lily gave Max the pie. Ben ate the cake." They are the F0 development population of Delivery's qualification of engine candidate `a4041efd` (the occurrence gate after #265). That run gave them to an isolated `qlm acquire`. The gate's records are kept outside the repository, and no test on `main` uses this text. They are exposed development data, not a benchmark or a held-out set, and who wrote them is not recorded with the text. The command was:

  ```sh
  qlm acquire testmodel.train.txt OUT LEDGER 2026-12-20T00:00:00Z 64 64 4096 500000 31 4160 64 65536
  ```

  It was acquired at engine `a4041efd`. The same command on another engine revision gives the same arrays, but a different checkpoint ID, because the manifest records the engine. Rebuilding it therefore needs a new pin in `preview.json`.

It is a test fixture, not a language model: it predicts within its fixture sentences only.
