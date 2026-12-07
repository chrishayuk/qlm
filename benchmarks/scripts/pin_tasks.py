"""Write pinned copies of the standard harness tasks the suite uses into tasks/pinned/ (task names prefixed
``pinned_``): the harness's own configuration text, unchanged except the task name, removed tags and the dataset
revision (``dataset_kwargs.revision``, or ``@<commit>`` in ``hf://`` data file URLs). The copies are committed, so
the configuration is in git as well as the revision.

    .venv/bin/python scripts/pin_tasks.py
"""
import os
import re
import shutil

import lm_eval

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(os.path.dirname(lm_eval.__file__), "tasks")
OUT = os.path.join(HERE, "tasks", "pinned")
REVISIONS = {
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "Muennighoff/babi": "1da25875bda08552be0dbb0ec4ee1d37c6f31667",
    "allenai/ai2_arc": "210d026faf9955653af8916fad021475a3f00453",
    "EleutherAI/lambada_openai": "900124bf3b8235c6daf21033af9948b3f07346c4",
    "EleutherAI/arithmetic": "cf5ec4512aaa47cdebf02ca032b7af870528c272",
}
FILES = ["gsm8k/gsm8k.yaml", "babi/babi.yaml", "arc/arc_easy.yaml", "lambada/lambada_openai.yaml"] + [
    f"arithmetic/arithmetic_{x}.yaml" for x in ["1dc", "2da", "2dm", "2ds", "3da", "3ds", "4da", "4ds", "5da", "5ds"]]


def pin(text):
    text = re.sub(r"^tag:\n(  - .*\n)+", "", text, flags=re.M)
    text = re.sub(r"^task: (\S+)", r"task: pinned_\1", text, flags=re.M)
    text = re.sub(r"^include: (\S+)", r"include: pinned_\1", text, flags=re.M)
    for repo, sha in REVISIONS.items():
        text = text.replace(f"hf://datasets/{repo}/", f"hf://datasets/{repo}@{sha}/")
    m = re.search(r"^dataset_path: (\S+)", text, flags=re.M)
    if m and m.group(1) in REVISIONS:
        if re.search(r"^dataset_kwargs:", text, flags=re.M):
            raise ValueError("a hub task that already has dataset_kwargs: pin it by hand")
        text = text.replace(m.group(0), m.group(0) + f"\ndataset_kwargs:\n  revision: {REVISIONS[m.group(1)]}", 1)
    return text


def main():
    os.makedirs(OUT, exist_ok=True)
    head = f"# Pinned copy of lm-eval {lm_eval.__version__} tasks/{{}} (scripts/pin_tasks.py); do not edit by hand.\n"
    for f in FILES:
        text = pin(open(os.path.join(SRC, f)).read())
        if "hf://datasets/" in text and "@" not in text.split("hf://datasets/")[1].split("/")[1]:
            raise ValueError(f"{f}: an hf:// URL is not pinned")
        with open(os.path.join(OUT, "pinned_" + os.path.basename(f)), "w") as o:
            o.write(head.format(f) + text)
    shutil.copy(os.path.join(SRC, "arithmetic", "utils.py"), os.path.join(OUT, "utils.py"))
    subs = [f"pinned_arithmetic_{x}" for x in ["1dc", "2da", "2dm", "2ds", "3da", "3ds", "4da", "4ds", "5da", "5ds"]]
    with open(os.path.join(OUT, "pinned_arithmetic.yaml"), "w") as o:
        o.write("# The arithmetic group over the pinned subtasks (scripts/pin_tasks.py).\ngroup: pinned_arithmetic\ntask:\n"
                + "".join(f"  - {s}\n" for s in subs) + "metadata:\n  version: 2.0\n")
    print("wrote", len(FILES) + 2, "files to", os.path.relpath(OUT, HERE))


if __name__ == "__main__":
    main()
