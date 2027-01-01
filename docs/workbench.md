# QLM Workbench

Workbench is a native SwiftUI client for the local QLM Runtime. Chat, Playground and Laboratory share the same checkpoint selection. The Foundation build uses the bundled public executable for model operations. It does not embed a Python bridge, open the engine's databases, reconstruct predictions or fall back to an archived worker.

See the [Wave 2 review](workbench-wave2.md) for the nine current protocols, dataset layout, prediction comparisons and learning efficiency.

See the [Wave 1 review](workbench-wave1.md) for Learning Inspector, scale comparisons, benchmark coverage and signed application checks. The three embedded suites ship in this checkout.

## Appearance

Click the gear beside **QLM** or press **⌘,** to open Settings. **System** follows macOS, including automatic changes. Choose **Light** or **Dark** to override it just for Workbench. The app remembers your choice across launches.

## Build and open on macOS

Use a Mac with Xcode command-line tools, a Swift compiler supporting macOS 14 or later, stable Rust and Python 3 for the example checks. From a combined checkout containing Foundation, Runtime, the Workbench sources and `examples/data`, run

```sh
perl -e 'alarm 900; exec @ARGV' cargo build --release --locked -p qlm-cli -j 2
export QLM_NATIVE_CLI="$PWD/target/release/qlm"
perl -e 'alarm 600; exec @ARGV' bash apps/workbench/build-foundation.sh
perl -e 'alarm 240; exec @ARGV' python3 -B apps/workbench/notebooks/check.py
```

The builder prints the path to **QLM Workbench.app** in a new directory under `target`. Open that app in Finder. Keep the neighbouring `Models` directory beside the app if you move it. The builder creates a synthetic 100-story example. The screenshots below use a separate TinyStories checkpoint. To use your own current checkpoint, choose **Models → Open model**. Keep any companion files supplied by Runtime together. This build is signed locally for review. There is no installer or automatic update.

The app remembers approved file locations and pins, chats, saved observations and evaluation reports under `~/Library/Application Support/QLM Workbench Foundation`. The most recent 64 library entries are checked on startup. Exported transcripts can contain prompts and complete probability rows. Keep them private. Reopening a missing or incompatible pin requires the same model and a compatible worker.

## Tokenization lab

Build the macOS app with `bash apps/workbench/build-foundation.sh`. If you have set `QLM_NATIVE_CLI`, supply a worker built from this checkout or unset the variable before building. Use the new app path printed by the builder.

Choose **Laboratory → Tokenization**. Each lesson runs its example when you select it. Start at 100 stories. The model learns from ten repeating lines. Your edits probe a temporary revision and leave the chat model untouched. Choose **Run demo** after editing or **Reset example** to return to the starting text.

1. **Words & bytes**. Why does Café take five bytes? The letter é uses two. Compare the two copies, then change just one é to e. Watch the spelling IDs and byte offsets.
2. **Overlap**. Find `un` and `nh` in `unhappiness`. They share an n. Click a piece to see which next bytes become more or less likely when it loses its vote. Check that restoration reverses the change. Open the checks behind `un`: eight later predictions improve and two get worse, both in `found`. Switch from 100 stories to one and run again. There is too little evidence to keep a span.
3. **Prediction**. Try “In the garden the little” without a final space. The bars show which proposed words are most probable. Several sources can propose one word. Below the bars are the five word and prompt sources with their stated gains. Choose **Switch off** beside one to read the prompt again without it. Workbench withdraws the source in a temporary repository, measures, restores it and requires every number to return. Replace “little” with “happy” and compare.
4. **New words**. Try `flibberwock`, then `happy`, then `girl`. The model sees the chosen word twice in a separate prompt. Can it spell the word? Did it propose it? Did it actually write it? In the 100-story lesson the first experiment ends with “happy bird.”

The [CLI tour](tokenization.md) saves persistent revisions for replay. Workbench removes its temporary repository after each demonstration. The [qualification report](lexical-qualification.md) explains why even random examples can produce retained spans.

## Complete text or chat

**Complete text** sends just the current input. **Chat** includes previous messages as a literal transcript. Choose the mode on an empty thread. Foundation is a text continuation learner without instruction training. A coherent answer is not guaranteed. Greedy generation is the default. Enable **Sample** for seeded generation. Choose 1–32 words and use **Stop** to cancel. Runtime can stop when it draws an unknown token. Workbench shows the reported reason.

Click a starter or type your own prompt. Select a new model for the next reply. Each existing turn retains its original checkpoint. The conversation menu supports renaming, pinning, duplication, copying, export and replay. Temporary threads are excluded from saved history and experiment saves. The local child process uses short-lived request files. Temporary mode makes no secure-erasure guarantee.

![A 10,000-story Foundation completion with generated words expanded](workbench-foundation/native-completion.jpg)

## Inspect and reproduce a prediction

1. Select **Inspect** below a response, then choose a word. Runtime replays the receipt and verifies the exact draw and row pin. The example shows the fifth word, “girl”, with 51.4724% probability.
2. In **Playground**, inspect the prefix and ranked alternatives. Change the prefix to make a fresh prediction. Editing the input or switching models clears stale evidence.
3. Choose **Graph** to follow the directed source and target slots supplied by Runtime. Pages are bounded. Graph shows matched, admitted and excluded counts with an allocation label on each match. The screenshot predates these labels. This worker returns evidence for the row, including other outcomes. A displayed page cannot establish how many observations supported one selected word.
4. In **Experiments**, enter a note and select **Save observation**. Use **History → Replay and inspect** to rerun the pinned request and compare the recorded reply. **Return to Chat** keeps the transcript in place.

![The selected word, original prefix and ranked alternatives](workbench-foundation/native-playground.jpg)

![A bounded page of directed evidence for that row](workbench-foundation/native-graph.jpg)

## Train and evaluate

In **Training**, use the synthetic lesson or select a UTF-8 file with one story per line. The worker enforces budgets of 3,000,000 tokens and 10,000 stories. The app saves each fit locally and reopens the published pin. Append the 20 synthetic examples to a locally trained lesson to create another pin. The parent remains available.

In **Evaluation**, run the lesson checks or choose a file. **Benchmark catalogue** lists executable protocols, registered definitions and reasons for unavailability. Four protocols can run with the checkout alone, including `foundation.next.v1` on the lesson. Five need the matching JSONL files. See the [file layout and extended checks](workbench-wave2.md). The five lesson checks reuse training material. Their 75 targets test reproduction and the interface. Use an independently reserved panel to measure generalisation. Check the population hash, vocabulary, protocol and scoring unit before drawing conclusions across revisions. Historical GPT-1, LT-94, QLM-CAP and maths definitions require their own scoring contracts.

## Three executable experiments

Open these notebooks in their own directory with a Python 3 kernel, or use the command above to run their code cells without Jupyter. Python orchestrates the public CLI and checks returned results. Each example fits a fresh disposable model.

- [Checkpoint progression](../apps/workbench/notebooks/01-learning.ipynb) opens the original and appended revisions and displays Runtime scores for the same population.
- [Withdrawal and restoration](../apps/workbench/notebooks/02-withdrawal.ipynb) changes joint standing and its dependents in a scratch model. The distribution changes for “Jo has a red” while “Jo” remains unchanged. The restored rows, distributions, ranks, evidence and generated outputs match. This intervention cannot isolate a single witness.
- [Computation dependencies](../apps/workbench/notebooks/03-dependencies.ipynb) verifies a saved turn, selects its second draw, reopens its exact prefix and displays the directed observations.

These notebooks are separate from native saved observations. The Foundation target and the earlier TS-001 research preview have different public contracts and replay identities. Keep each package with its own evidence.
