"""Public QLM API. Rust owns acquisition, prediction, sampling, evidence and scoring."""
import json
from . import _engine


def catalogue():
    return json.loads(_engine.catalogue())


def train(path, stories, *, limits, capture=None):
    params = {"stories": stories}
    if capture is not None:
        params["capture"] = capture
    return json.loads(_engine.train(str(path), json.dumps(limits), json.dumps(params)))


class Model:
    def __init__(self, path, *, limits):
        self._handle = _engine.Handle(str(path), json.dumps(limits))

    def call(self, method, **params):
        return json.loads(self._handle.call(method, json.dumps(params)))

    def predict(self, prompt, *, evidence_offset=0, evidence_limit=0, **options):
        return self.call("model.run", prompt=prompt, steps=0, evidence_offset=evidence_offset,
                         evidence_limit=evidence_limit, **options)

    def generate(self, prompt, *, steps, seed=None, evidence_offset=0, evidence_limit=0, **options):
        return self.call("model.run", prompt=prompt, steps=steps, seed=seed,
                         evidence_offset=evidence_offset, evidence_limit=evidence_limit, **options)

    def chat(self, prompt, *, history, steps, seed=None, limit=0, **options):
        """Literal completion transcript. Calling chat does not train the model."""
        return self.call("experiment.turn", history=history, prompt=prompt, max_tokens=steps,
                         seed=seed, limit=limit, **options)

    def evaluate(self, stories=None, **options):
        if stories is None:
            return self.call("model.evaluate", **options)
        return self.call("model.evaluate", stories=stories, **options)

    def info(self, **options):
        return self.call("model.info", **options)

    def append(self, stories, **options):
        return self.call("model.append", stories=stories, **options)

    def authority(self, enabled, **options):
        return self.call("model.authority", enabled=enabled, **options)


def load(path, *, limits):
    return Model(path, limits=limits)
