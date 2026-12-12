"""Document functions for the custom QLM benchmark tasks. Scoring only: nothing here is a model."""
import re

CLUTRR_RELATIONS = sorted([
    "aunt", "brother", "daughter", "daughter-in-law", "father", "father-in-law", "granddaughter", "grandfather",
    "grandmother", "grandson", "mother", "mother-in-law", "nephew", "niece", "sister", "son", "son-in-law", "uncle",
])
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
SPACED_MINUS = re.compile(r"\s*-\s+(?=\d)")


def _query(doc):
    a, b = [x.strip().strip("'\"") for x in doc["query"].strip("()").split(",")]
    return a, b


def clutrr_text(doc):
    a, b = _query(doc)
    story = doc["story"].replace("[", "").replace("]", "")
    return f"{story}\nQuestion: How is {b} related to {a}?\nAnswer: {b} is {a}'s"


def clutrr_choices(doc):
    return CLUTRR_RELATIONS


def clutrr_target(doc):
    return CLUTRR_RELATIONS.index(doc["target_text"])


def first_number(text):
    m = NUMBER.search(text or "")
    return None if m is None else float(m.group(0).replace(",", ""))


def svamp_number(text):
    """SVAMP contract 1.1: the first number, where an answer that STARTS with a minus sign is negative even when
    the model writes a space after the sign ("- 23" is -23). A minus anywhere else is read as before."""
    return first_number(SPACED_MINUS.sub("-", text or "", count=1) if SPACED_MINUS.match(text or "") else text)


def svamp_process(doc, results):
    """exact_match follows contract 1.1; exact_match_v1_0 is the original mark, kept so that old scores stay comparable."""
    answer, got, old = float(doc["Answer"]), svamp_number(results[0]), first_number(results[0])
    return {"exact_match": float(got is not None and abs(got - answer) < 1e-6),
            "exact_match_v1_0": float(old is not None and abs(old - answer) < 1e-6),
            "answer_found": float(got is not None)}


def svamp_target(doc):
    return f"{float(doc['Answer']):g}"


BABI_LOCATIONS = ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"]


def _babi_task(n):
    return lambda ds: ds.filter(lambda d: d["task"] == n)


babi_task_1, babi_task_2, babi_task_3 = _babi_task(1), _babi_task(2), _babi_task(3)
