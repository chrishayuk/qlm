#!/bin/bash
# The working graph's writable handles stay crate-private outside qlm-block's own test build. Every `pub fn` in qlm-block
# that hands out a writable graph (SharedGraph or RefMut<Graph>) must sit directly under the test feature's cfg; a new
# one without it fails this check. (The "Build as shipped" CI step proves no caller outside the crate uses one; this
# check pins that none is added.) Exit 0: none found.
set -u
cd "$(dirname "$0")/.."
bad=$(grep -rn -B1 -E 'pub fn [a-z_]+\(.*\) -> (SharedGraph|std::cell::RefMut<.*Graph>|RefMut<.*Graph>)' crates/qlm-block/src \
  | grep -E 'pub fn' | while IFS= read -r line; do
      file=${line%%:*}; n=$(echo "$line" | cut -d: -f2)
      prev=$(sed -n "$((n - 1))p" "$file")
      echo "$prev" | grep -q 'cfg(feature = "reconstruct-fault")' || echo "$line"
    done)
# token_graph::model_graph makes a NEW graph (no session holds it yet): allowed
bad=$(echo "$bad" | grep -v 'fn model_graph' | grep -v '^$')
if [ -n "$bad" ]; then
  echo "public writable graph handles outside the test feature:"; echo "$bad"; exit 1
fi
echo "graph handles: ok"
