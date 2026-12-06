"""Attention by hand on a real checkpoint: the next-word prediction after a sentence, one engine step at a time,
then checked against the engine's own account.

    pip install qlm-engine     # imported as qlm; or: make build (from a checkout)
    python python/examples/attention_by_hand.py            # downloads and verifies BC once (about 12 MB)
    python python/examples/attention_by_hand.py PATH       # a checkpoint directory instead
"""
import sys

import numpy as np
import qlm

model = qlm.load(sys.argv[1] if len(sys.argv) > 1 else "bc")
text = "the dog wanted to play with the cat , so the dog ran to the"

# 1. the context: the earlier words attention can read, and the current word
ctx = model.context(text)
print("current word:", ctx.current)

# 2. scores: how relevant each earlier word is, in three parts
q = model.query(ctx.current)          # the current word's addressing vector
K = model.keys(ctx.words)             # the earlier words' addressing vectors
content = model.content_scores(q, K)                         # q M k: what the words are
distance = model.distance_scores(ctx.distances)              # how far back they are
by_query = model.query_distance_scores(q, ctx.distances)     # how far back, as this query prefers
scores = content + distance + by_query

# 3. weights: the checkpoint's rule (softmax over every earlier word)
weights = model.attention_rule(scores)
print("\n  word        content  distance  by query   weight")
for w, c, d, b, a in zip(ctx.words, content, distance, by_query, weights):
    print(f"  {w:<10} {c:+8.3f}  {d:+8.3f}  {b:+8.3f}  {100 * a:6.1f}%")

# 4. the read: a weighted sum of the earlier words' values
read = model.read(ctx.words, weights)
print("\nread is closest to:", ", ".join(f"{w} {c:.2f}" for w, c in model.nearest(read, 5)))

# 5. the prediction: the readout of [current word; read] (FR adds its role blocks: model.role_columns(text))
roles = model.role_columns(text) if model.engine.roles() else None
logits = model.readout(model.state(ctx.current, read, roles=roles))
probs = qlm.softmax(logits)
print("prediction:", ", ".join(f"{w} {100 * p:.2f}%" for w, p in model.top(probs, k=3)))

# the engine's own account agrees, and the read's effect
engine = model.predict(text, top=3)
assert all(a == b and abs(p - r) < 1e-12 for (a, p), (b, r) in zip(model.top(probs, k=3), engine)), engine
print("engine:    ", ", ".join(f"{w} {100 * p:.2f}%" for w, p in engine))
print("no read:   ", ", ".join(f"{w} {100 * p:.2f}%" for w, p in model.predict(text, top=3, read=False)))
park = model.logit_parts(text, ["park"])[0]
print(f"park's logit {park['logit']:+.3f} = current word {park['current']:+.3f} + read {park['read']:+.3f} "
      f"+ roles {sum(park['roles']):+.3f} + bias {park['bias']:+.3f}")
assert np.isclose(park["current"] + park["read"] + sum(park["roles"]) + park["bias"], park["logit"])
