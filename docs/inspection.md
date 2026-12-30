# Inspect a prediction

Run the README shell example first. This sequence reads the current pin, requests the first four occurrence uses, suspends the pair and dependent third computation, and restores authority. Each edit requires the latest parent.

```bash
current() {
  "$bin" info "$db" "${limits[@]}" | python3 -c 'import json,sys; print(json.load(sys.stdin)["result"]["pin"])'
}
inspect() {
  "$bin" run "$db@$1" --prompt 'Jo has a' --steps 0 --offset 0 --limit 4 "${limits[@]}"
}
before=$(current)
inspect "$before"
"$bin" authority "$db@$before" --enabled false "${limits[@]}"
withdrawn=$(current)
inspect "$withdrawn"
"$bin" authority "$db@$withdrawn" --enabled true "${limits[@]}"
inspect "$(current)"
```

Compare `result.row_pin`, `result.mass`, the ordered evidence items and `result.evidence.stages`. The restored revision has its own pin. A vote identifies the program, source scope and target occurrence. The ordered uses link each earlier prompt position to a source in the same observation window. Page offsets apply to this exact prompt and revision. Page size bounds inspection output, while the distribution uses all support.

The direct operation remains available. Authority withdrawal affects an entire computation. It does not remove a specific occurrence, erase history or refit the learner. Inspect individual stage support and top probability separately from causal evidence of improvement.

See [capture levels](telemetry.md) for the limits of the available traces and [serving](serving.md) for cancellation.
