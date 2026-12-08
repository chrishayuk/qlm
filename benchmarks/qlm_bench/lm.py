"""The lm-evaluation-harness model: ``BackendLM`` over any backend (``backend.py``), registered as ``qlm``.

Request semantics follow the harness's Hugging Face implementation so that results are comparable:
- loglikelihood: trailing whitespace of the context moves to the continuation, the whole text is encoded and split
  at the context's length (``HFLM._encode_pair``); an empty context is replaced by the backend's prefix;
- loglikelihood_rolling: the whole text from the start (QLM has no context window to roll);
- a backend with a
  ``max_length`` window is left-truncated as HFLM does; QLM has none and sees the whole prompt;
- generate_until: greedy decoding (lowest id on ties), stop strings matched on the decoded text, the stop string
  removed; for lossy backends (QLM lowercases) stop strings are also matched as token sequences. The returned text is
  what the generation adds to the decoded context (decode(context + generation) minus decode(context)), so it keeps the
  separating space a Hugging Face continuation token carries (" bathroom", as bAbI's target " {{answer}}" expects).

Out-of-vocabulary words: a conditional continuation containing ``<unk>`` scores -inf by default
(``unk_continuation="impossible"``): the model cannot produce a word it does not have, and scoring ``<unk>`` instead
credits it with an easier string (with byte-normalised accuracy that makes an unknown answer word a favourite).
``unk_continuation="score"`` keeps the harness-literal behaviour for comparison. Rolling log-likelihood scores
``<unk>`` (closed-vocabulary perplexity) and the adapter reports the unknown-token fraction alongside it.

Generation options other than greedy decoding are refused rather than ignored.
"""
import time

import numpy as np
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model

from .backend import QLMBackend


class Stats:
    def __init__(self):
        self.prompt_tokens = self.scored_tokens = self.generated_tokens = 0
        self.unk_tokens = self.requests = self.impossible_continuations = 0
        self.seconds = {"loglikelihood": 0.0, "loglikelihood_rolling": 0.0, "generate_until": 0.0}

    def as_dict(self):
        s = sum(self.seconds.values())
        toks = self.prompt_tokens + self.scored_tokens + self.generated_tokens
        return {
            "requests": self.requests, "prompt_tokens": self.prompt_tokens, "scored_tokens": self.scored_tokens,
            "generated_tokens": self.generated_tokens, "unk_tokens": self.unk_tokens,
            "impossible_continuations": self.impossible_continuations,
            "unk_fraction": self.unk_tokens / max(1, self.prompt_tokens + self.scored_tokens),
            "seconds": dict(self.seconds), "tokens_per_second": toks / s if s else None,
            "generated_tokens_per_second": (self.generated_tokens / self.seconds["generate_until"]
                                            if self.seconds["generate_until"] else None),
        }


class BackendLM(LM):
    def __init__(self, backend, max_gen_toks=256, unk_continuation="impossible", share_context=True):
        super().__init__()
        self.share_context = bool(share_context)
        if unk_continuation not in ("impossible", "score"):
            raise ValueError("unk_continuation is 'impossible' or 'score'")
        self.unk_continuation = unk_continuation
        self.backend = backend
        self.max_gen_toks = int(max_gen_toks)
        self.stats = Stats()

    # --- helpers
    def _count_unk(self, ids):
        unk = getattr(self.backend, "unk", None)
        if unk is not None:
            self.stats.unk_tokens += sum(1 for t in ids if t == unk)

    def encode_pair(self, context, continuation):
        n = len(context) - len(context.rstrip())
        if n:
            continuation, context = context[-n:] + continuation, context[:-n]
        whole = self.backend.encode(context + continuation)
        ctx = self.backend.encode(context)
        return ctx, whole[len(ctx):]

    def score(self, ctx, cont):
        """(sum of log-probabilities of ``cont`` after ``ctx``, whether every token was the greedy choice)."""
        window = getattr(self.backend, "max_length", None)
        if window and len(ctx) + len(cont) > window + 1:  # HFLM: keep the last max_length + 1 tokens
            ctx = (ctx + cont)[-(window + 1):][:-len(cont)] if cont else ctx[-window:]
        s = self.backend.session(len(ctx) + len(cont) + 1)
        for t in ctx:
            s.push_unscored(t)
        total, greedy = 0.0, True
        for t in cont:
            lp = s.next_log_probs()
            greedy = greedy and int(np.argmax(lp)) == t
            total += float(lp[t])
            s.push(t)
        self.stats.prompt_tokens += len(ctx)
        self.stats.scored_tokens += len(cont)
        self._count_unk(ctx + cont)
        return total, greedy

    # --- the harness interface
    def loglikelihood(self, requests, disable_tqdm=False):
        """Each request's (log-probability, greedy). Fast path (``share_context``): requests with the same encoded
        context and a one-token continuation are answered from one replay of that context; ``score`` is the exact path
        and the two are tested equal (tests/test_qlm_adapter.py)."""
        t0 = time.perf_counter()
        enc = []
        for r in requests:
            context, continuation = r.args
            if context:
                enc.append(self.encode_pair(context, continuation))
            else:
                enc.append((list(self.backend.empty_context_prefix), self.backend.encode(continuation)))
        unk = getattr(self.backend, "unk", None)
        out = [None] * len(requests)
        shared = {}
        for i, (ctx, cont) in enumerate(enc):
            if self.unk_continuation == "impossible" and unk is not None and unk in cont:
                self.stats.impossible_continuations += 1
                self._count_unk(ctx + cont)
                out[i] = (float("-inf"), False)
            elif self.share_context and len(cont) == 1 and ctx:
                shared.setdefault(tuple(ctx), []).append(i)
            else:
                out[i] = self.score(ctx, cont)
        for ctx, idx in shared.items():
            if len(idx) == 1:
                i = idx[0]
                out[i] = self.score(list(ctx), enc[i][1])
                continue
            s = self.backend.session(len(ctx) + 2)
            for t in ctx:
                s.push_unscored(t)
            lp = s.next_log_probs()
            best = int(np.argmax(lp))
            for i in idx:
                t = enc[i][1][0]
                out[i] = (float(lp[t]), best == t)
                self.stats.scored_tokens += 1
                self._count_unk(enc[i][1])
            self.stats.prompt_tokens += len(ctx)
            self._count_unk(list(ctx))
        for r, o in zip(requests, out):
            self.stats.requests += 1
            self.cache_hook.add_partial("loglikelihood", r.args, o)
        self.stats.seconds["loglikelihood"] += time.perf_counter() - t0
        return out

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        t0, out = time.perf_counter(), []
        for r in requests:
            (text,) = r.args[:1]
            lp, _ = self.score(list(self.backend.empty_context_prefix), self.backend.encode(text))
            out.append(lp)
            self.stats.requests += 1
            self.cache_hook.add_partial("loglikelihood_rolling", (text,), lp)
        self.stats.seconds["loglikelihood_rolling"] += time.perf_counter() - t0
        return out

    def generate_until(self, requests, disable_tqdm=False):
        t0, out = time.perf_counter(), []
        for r in requests:
            context, kwargs = r.args
            out.append(self.generate(context, dict(kwargs)))
            self.stats.requests += 1
            self.cache_hook.add_partial("generate_until", r.args, out[-1])
        self.stats.seconds["generate_until"] += time.perf_counter() - t0
        return out

    def generate(self, context, kwargs):
        until = kwargs.pop("until", None) or []
        until = [until] if isinstance(until, str) else list(until)
        max_gen = int(kwargs.pop("max_gen_toks", self.max_gen_toks))
        if kwargs.pop("do_sample", False):
            raise ValueError("BackendLM decodes greedily only; do_sample=True is not supported")
        if float(kwargs.pop("temperature", 0.0) or 0.0) != 0.0:
            raise ValueError("BackendLM decodes greedily only; temperature must be 0")
        kwargs.pop("top_p", None), kwargs.pop("top_k", None)
        if kwargs:
            raise ValueError(f"unsupported generation options: {sorted(kwargs)}")
        ctx = self.backend.encode(context) if context else list(self.backend.empty_context_prefix)
        window = getattr(self.backend, "max_length", None)
        if window and len(ctx) > window - max_gen:  # HFLM: left truncation to max_length - max_gen_toks
            ctx = ctx[-(window - max_gen):]
        stops = [self.backend.encode(u) for u in until] if getattr(self.backend, "lossy_text", False) else []
        stops = [s for s in stops if s]
        s = self.backend.session(len(ctx) + max_gen + 1)
        for t in ctx:
            s.push_unscored(t)
        self.stats.prompt_tokens += len(ctx)
        self._count_unk(ctx)
        gen = []
        for _ in range(max_gen):
            t = int(np.argmax(s.next_log_probs()))
            gen.append(t)
            s.push_unscored(t)
            self.stats.generated_tokens += 1
            if any(gen[-len(x):] == x for x in stops):
                gen = gen[:-len(next(x for x in stops if gen[-len(x):] == x))]
                break
            if until and any(u in self.backend.decode(gen) for u in until):
                break
        text = self.continuation_text(ctx, gen)
        for u in until:
            text = text.split(u)[0]
        return text

    def continuation_text(self, ctx, gen):
        """The text ``gen`` adds after ``ctx``: decode(ctx + gen) minus decode(ctx) when the latter is its prefix (word
        backends join words with spaces, so the first generated word keeps its separating space), else decode(gen)."""
        if not ctx:
            return self.backend.decode(gen)
        a, b = self.backend.decode(list(ctx)), self.backend.decode(list(ctx) + list(gen))
        return b[len(a):] if b.startswith(a) else self.backend.decode(gen)


@register_model("qlm")
class QLMEval(BackendLM):
    """``--model qlm --model_args checkpoint=bc`` (a published name, cached, or a checkpoint directory)."""

    def __init__(self, checkpoint="bc", max_gen_toks=256, offline=True, unk_continuation="impossible",
                 boundaries="sentences", **_):
        backend = QLMBackend(checkpoint, offline=str(offline).lower() not in ("0", "false"), boundaries=boundaries)
        super().__init__(backend, max_gen_toks, unk_continuation)
