"""A reference backend for validating the adapter only: GPT-2 through Hugging Face transformers, behind the same
interface as ``QLMBackend``. It is an external evaluation tool (AGENTS.md: neural models may exist only as labelled
comparators); nothing here feeds a QLM model.

Run through ``BackendLM`` it must reproduce the harness's own ``HFLM`` results on the same requests; that equality
is what validates ``BackendLM``'s request handling.
"""
import numpy as np


class HFBackend:
    lossy_text = False

    def __init__(self, name="gpt2", revision=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.float32).eval()
        self.empty_context_prefix = [self.tok.eos_token_id]
        self.max_length = self.model.config.n_positions

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)

    def session(self, max_tokens):
        return HFSession(self)


class HFSession:
    def __init__(self, b):
        self.b, self.ids, self.past, self.logits = b, [], None, None

    def _advance(self, tok):
        torch = self.b.torch
        with torch.no_grad():
            o = self.b.model(torch.tensor([[tok]]), past_key_values=self.past, use_cache=True)
        self.past, self.ids = o.past_key_values, self.ids + [tok]
        self.logits = torch.log_softmax(o.logits[0, -1].double(), -1).numpy()

    def next_log_probs(self):
        if self.logits is None:
            raise ValueError("the reference session needs at least one token of context")
        return self.logits

    def push(self, tok):
        lp = float(self.next_log_probs()[tok])
        self._advance(tok)
        return lp

    def push_unscored(self, tok):
        self._advance(tok)


__all__ = ["HFBackend", "np"]
