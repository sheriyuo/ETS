import textwrap
import re
from typing import List, Optional


# from lm_eval.tasks.humaneval.utils import 

def gsm8k_extract(solution_str, method="strict"):
    assert method in ["strict", "flexible"]

    # Optimization: Regular expression matching on very long strings can be slow.
    # For math problems, the final answer is usually at the end.
    # We only match on the last 300 characters, which is a safe approximation for 300 tokens.
    # if len(solution_str) > _SOLUTION_CLIP_CHARS:
    #     solution_str = solution_str[-_SOLUTION_CLIP_CHARS:]

    if method == "strict":
        # this also tests the formatting of the model
        solutions = re.findall("#### (\\-?[0-9\\.\\,]+)", solution_str)
        if len(solutions) == 0:
            final_answer = None
        else:
            # take the last solution
            final_answer = solutions[-1].replace(",", "").replace("$", "")
    else:
        numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", solution_str)
        final_answer = numbers[-1].replace(",", "") if numbers else None
    return final_answer

def humaneval_extract(text: str, entry_point: str):
    """
    从 text 中提取被 ``` ``` 包裹的代码块，
    返回包含 `def {entry_point}(...):` 的那个代码块（不含 ```）。
    若不存在则返回 None。
    """
    code_prefix = text.split("```", 1)[0]
    return code_prefix.rstrip()
    # codeblock_re = re.compile(r"```[^\n]*\n(.*?)(?:\n)?```", flags=re.DOTALL)
    # codeblocks = codeblock_re.findall(text)

    # # def entry_point pattern (line-anchored)
    # func_re = re.compile(
    #     rf"(?m)^\s*(?:async\s+)?def\s+{re.escape(entry_point)}\s*\(.*?\)\s*:",
    #     flags=re.DOTALL
    # )

    # # 从后往前找：返回最后一个命中的 fenced block
    # for code in reversed(codeblocks):
    #     if func_re.search(code):
    #         return code

    # # --- step 2: fallback: search in full text from the end ---
    # # 找全文里最后一个 def entry_point 的位置
    # all_matches = list(func_re.finditer(text))
    # if not all_matches:
    #     return None

    # m = all_matches[-1]
    # start = m.start()

    # # 启发式截取：从该 def 行开始，到末尾；并尝试去掉尾部的多余围栏/解释文字
    # tail = text[start:]

    # # 如果 tail 里后面还出现了 ```，通常意味着又开始了新的 fenced 段或分隔符；
    # # 这里取 def 之后到下一个 ``` 之前的内容，避免带入后续非代码说明。
    # fence_pos = tail.find("```")
    # if fence_pos != -1:
    #     tail = tail[:fence_pos]

    # # 去掉可能的结尾多余空白
    # return tail.strip()

    # code_block_pattern = re.compile(
    #     rf"```(?:[Pp]ython\n)?[\s\S]*?def\s+{entry_point}.*?:\n(?:(?!```).)*```",
    #     re.DOTALL
    # )

    # code_block = code_block_pattern.search(text)
    # print(code_block)
    # if code_block is None:
    #     code_block_pattern = re.compile(
    #         rf"def\s+{entry_point}.*?:\n(.*?)(?:\n(?!\n*(?:  |\t))|$)", re.DOTALL
    #     )
    #     code_block = code_block_pattern.search(text)

    # if code_block is None:
    #     code_block_pattern = re.compile(
    #         r"def.*?:\n(.*?)(?:\n(?!\n*(?:  |\t))|$)", re.DOTALL
    #     )
    #     code_block = code_block_pattern.search(text)

    # if code_block is not None:
    #     return code_block.group(1)

    # # if no code block is found, assume the LM is simply filling the code
    # return textwrap.indent(text, " " * 4)

def math_extract(x):
    from lm_eval.tasks.minerva_math.utils import get_unnormalized_answer, normalize_final_answer
    return normalize_final_answer(get_unnormalized_answer(x))

def parse_answer_gpqa(pred: str):
    match = re.search(r"\b[A-D]\b", pred)
    return match.group() if match else None

def pooled_output(path, prompt_length, samples, answers):
    """Optional same-pool voting ablation. Keep the path if every vote is invalid."""
    from collections import Counter
    counts = Counter(a for a in answers if a)
    if not counts:
        return path
    winner = counts.most_common(1)[0][0]
    result = path.clone()
    result[0, prompt_length:] = path.new_tensor(samples[answers.index(winner)])
    return result
