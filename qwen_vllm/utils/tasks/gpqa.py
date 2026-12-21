import re


def parse_answer_gpqa(pred: str):
    match = re.search(r"\b[A-D]\b", pred)
    return match.group() if match else None
