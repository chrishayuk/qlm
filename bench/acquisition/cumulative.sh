#!/bin/sh
# Development control for typed acquisition only. Inputs are synthetic.
# No text labels, test examples or model decisions supplied to inference.
set -eu
qlm=$1
parent=$2
id=$3
out=$4
mkdir "$out"
printf '%s\n' '{"prompt":"the cat sat . the dog","max_tokens":2,"distribution":true}' >"$out/prompt"
run_model() {
    "$qlm" run "$1" "$out/prompt" >"$out/$2.jsonl"
    tail -1 "$out/$2.jsonl" | jq -ce 'if .error or (.distribution.log_probs == null) then error("no prediction") else {ids,log_probs:.distribution.log_probs} end' >"$out/$2.row"
}
run_model "$parent" base
for stage in 1 2; do
    jq -n --arg p "$parent" --arg id "$id" --argjson k "$stage" '
      {task:"capability",parent:$p,parent_id:$id,search:{
        frame:{data:3,constants:[]},ops:(if $k==1 then ["SUB","ADD"] else [] end),
        read:false,output:0,initial:([[2,5],[6,1],[3,8],[4,3]]|map({
          inputs:[[1,.[0]],[2,.[1]]],memory:[],output:(.[0]*$k+.[1]),budget:20,size:1})),
        pool:[],terms:{max_applications:2,keep:"distinct",max_terms:500,max_bytes:100000},
        plan:{max_nodes:3,max_expansions_per_query:10000,max_steps_per_query:100000,
              max_rounds:4,result_bits:128,work_bits:256,order:"reuse_first"}}}' >"$out/$stage.request"
    parent="$out/model-$stage"
    "$qlm" fit "$out/$stage.request" "$parent" "$out/$stage.progress" 2026-12-22T00:00:00Z >"$out/$stage.fit"
    id=$(jq -er '.checkpoint_id' "$out/$stage.fit")
    run_model "$parent" "$stage"
    cmp "$out/base.row" "$out/$stage.row"
done
jq -es '.[0].engine==.[1].engine and .[0].result.after==1 and .[1].result.after==2 and .[1].result.dependencies==[.[0].result.id]' "$out/1.fit" "$out/2.fit"
