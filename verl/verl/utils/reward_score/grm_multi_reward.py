import asyncio
import json
import logging
import os
import random
import re
import traceback
from typing import Dict, List, Tuple, Any

import openai
from verl.utils.reward_score.utils import verify_format_simple, verify_format_repetition
import time

# Setup logging
logger = logging.getLogger(__name__)

# LLM评估模板
LLM_EVALUATION_PROMPT_TEMPLATE = """
Please determine if the predicted answer is equivalent to the labeled answer. 
Question:  {question} 
Labeled Answer:  {gt_answer} 
Predicted Answer: {pred_answer}  

**Rules**:
If the prediction and answer are semantically equivalent despite the expression order, the description format, and the use of measurement units and the order, then your judgement will be correct.
{{  
"rationale": "your rationale for the judgement, as a text", 
"judgement": "your judgement result, can only be 'correct' or 'incorrect'"
}}
"""

LLM_GROUNDED_EVALUATION_PROMPT_TEMPLATE = """
You are evaluating whether a predicted answer is grounded in the provided observations.

Question:
{question}

Predicted Answer:
{pred_answer}

Observations:
{observations}

Task:
Determine how well the predicted answer is supported by the observations only.

Scoring rubric:
- 1.0 = all important parts of the predicted answer are clearly supported by the observations
- 0.5 = the answer is partially supported, but some important parts are weakly supported, missing, or inferred too strongly
- 0.0 = the answer is mostly unsupported or contains important claims not supported by the observations

Return JSON:
{{
  "rationale": "brief explanation",
  "grounded_score": 0.0
}}
Only allowed grounded_score values: 0.0, 0.5, 1.0
"""

def _read_endpoint_file(path: str) -> str:
    try:
        if os.path.exists(path):
            with open(path, "r") as f:
                return f.read().strip()
    except Exception:
        pass
    return ""

LLM_JUDGE_API_KEY = os.getenv("GRM_API_KEY", "empty")

LLM_JUDGE_BASE_URL = (
    os.getenv("GRM_BASE_URL")
    or os.getenv("QWEN_JUDGE_ENDPOINT")
    or _read_endpoint_file(os.path.expanduser("~/qwen_judge_endpoint.txt"))
    or "http://127.0.0.1:10000/v1"
)

LLM_JUDGE_MODEL_NAME = os.getenv(
    "GRM_MODEL_NAME",
    "Qwen3-30B-A3B-Instruct-2507"
)

client = openai.AsyncOpenAI(
    api_key=LLM_JUDGE_API_KEY,
    base_url=LLM_JUDGE_BASE_URL,
)

client_sync = openai.OpenAI(
    api_key=LLM_JUDGE_API_KEY,
    base_url=LLM_JUDGE_BASE_URL,
)

# TOOL_FAITHFUL_WEIGHT = 0.1
# GROUNDED_WEIGHT = 0.1
TOOL_FAITHFUL_WEIGHT = 0.0
GROUNDED_WEIGHT = 0.0
# FINAL_REWARD_WEIGHT = 1.0 - TOOL_FAITHFUL_WEIGHT - GROUNDED_WEIGHT
FINAL_REWARD_WEIGHT = 1.0

# If a trajectory has no tool calls, what should tool-faithful score be?
NO_TOOL_SCORE = 0.0

# ======================================================================================
# Tool schema
# ======================================================================================

PLAIN_TEXT_TOOLS = {"web_search", "crawl_page"}
JSON_TOOLS = {
    "image_description",
    "ocr",
    "text_to_bbox",
    "count_given_object",
    "region_attribute_description",
}
ALL_TOOLS = PLAIN_TEXT_TOOLS | JSON_TOOLS

REQUIRED_ARGS = {
    "image_description": {"path"},
    "ocr": {"path"},
    "text_to_bbox": {"path", "text"},
    "count_given_object": {"path", "object"},
    "region_attribute_description": {"path", "bbox", "attribute"},
}

OPTIONAL_ARGS = {
    "text_to_bbox": {"top1"},
}

def extract_answer(response: str) -> str:
    """Extract the answer from the solution string."""
    answer_pattern = r'<answer>(.*?)</answer>'
    matches = list(re.finditer(answer_pattern, response, re.DOTALL))
    
    if not matches:
        return ""
    
    # Return the last answer if multiple exist
    return matches[-1].group(1).strip()

async def llm_judge_single(question: str, pred_answer: str, gt_answer: str, max_retries: int = 3) -> float:
    do_print = random.randint(1, 32) == 1

    formatted_prompt = LLM_EVALUATION_PROMPT_TEMPLATE.format(
        question=question,
        pred_answer=pred_answer,
        gt_answer=gt_answer
    )

    for attempt in range(max_retries + 1):
        try:
            response = await client.chat.completions.create(
                model=LLM_JUDGE_MODEL_NAME,
                messages=[
                    {"role": "system", "content": "You are an expert evaluator."},
                    {"role": "user", "content": formatted_prompt},
                ],
            )
            response_text = response.choices[0].message.content

            try:
                response_json = json.loads(response_text)
                judgement = response_json.get("judgement", "").lower()

                if judgement == "correct":
                    score = 1.0
                elif judgement == "incorrect":
                    score = 0.0
                else:
                    raise ValueError(f"Invalid judgement: {judgement}")

                if do_print:
                    print("--- LLM Judge Evaluation ---")
                    print(f"Question: {question}")
                    print(f"Predicted: {pred_answer}")
                    print(f"Ground Truth: {gt_answer}")
                    print(f"Score: {score}")
                    print(f"Rationale: {response_json.get('rationale', '')}")
                    print("---------------------------\n")

                return score

            except (json.JSONDecodeError, ValueError) as e:
                print(f"[WARNING] Could not parse LLM judge response on attempt {attempt + 1}: {response_text}")
                print(f"[WARNING] Got {e}")

        except Exception as e:
            print(f"[WARNING] An error occurred during LLM judge API call on attempt {attempt + 1}: {e}")
            traceback.print_exc()

        if attempt < max_retries:
            print(f"[INFO] LLM Judge fail, Retrying LLM judge in 1 second...")
            await asyncio.sleep(1)

    print(f"[ERROR] All {max_retries + 1} LLM judge attempts failed. Returning default score of 0.")
    return 0.0

async def llm_grounded_single(question: str, pred_answer: str, observations_text: str, max_retries: int = 3) -> float:
    formatted_prompt = LLM_GROUNDED_EVALUATION_PROMPT_TEMPLATE.format(
        question=question,
        pred_answer=pred_answer,
        observations=observations_text,
    )

    for attempt in range(max_retries + 1):
        try:
            response = await client.chat.completions.create(
                model=LLM_JUDGE_MODEL_NAME,
                messages=[
                    {"role": "system", "content": "You are an expert evaluator of answer groundedness."},
                    {"role": "user", "content": formatted_prompt},
                ],
            )
            response_text = response.choices[0].message.content

            try:
                response_json = json.loads(response_text)
                score = float(response_json.get("grounded_score", -1))
                if score in {0.0, 0.5, 1.0}:
                    return score
                raise ValueError(f"Invalid grounded_score: {score}")
            except (json.JSONDecodeError, ValueError) as e:
                print(f"[WARNING] Could not parse grounded judge response on attempt {attempt + 1}: {response_text}")
                print(f"[WARNING] Got {e}")

        except Exception as e:
            print(f"[WARNING] Grounded judge API call failed on attempt {attempt + 1}: {e}")
            traceback.print_exc()

        if attempt < max_retries:
            await asyncio.sleep(1)

    print(f"[ERROR] All grounded judge attempts failed. Returning default score of 0.")
    return 0.0

# def _extract_tool_calls(response: str) -> List[Tuple[str, str]]:
#     tool_pattern = "|".join(sorted(map(re.escape, ALL_TOOLS), key=len, reverse=True))
#     pattern = rf"<({tool_pattern})>(.*?)</\1>"
#     matches = re.finditer(pattern, response, flags=re.DOTALL)
#     return [(m.group(1), m.group(2).strip()) for m in matches]

def _extract_tool_calls(response: str) -> List[Tuple[str, str]]:
    """
    Extract tool calls as (tool_name, inner_content).
    Only extracts known tool tags.
    """
    tool_calls = []
    for tool in ALL_TOOLS:
        pattern = rf"<{tool}>(.*?)</{tool}>"
        matches = re.findall(pattern, response, flags=re.DOTALL)
        for m in matches:
            tool_calls.append((tool, m.strip()))
    return tool_calls

def _is_nonempty_string(x: Any) -> bool:
    return isinstance(x, str) and len(x.strip()) > 0

def _looks_like_url(x: str) -> bool:
    x = x.strip()
    return x.startswith("http://") or x.startswith("https://")

def _validate_plain_text_tool(tool: str, content: str) -> Tuple[int, int]:
    """
    Returns:
        format_score in {0,1}
        args_score in {0,1}
    """
    if not _is_nonempty_string(content):
        return 0, 0

    format_score = 1

    if tool == "web_search":
        args_score = 1 if _is_nonempty_string(content) else 0
        return format_score, args_score

    if tool == "crawl_page":
        parts = [p.strip() for p in content.split("|") if p.strip()]
        args_score = 1 if parts and all(_looks_like_url(p) for p in parts) else 0
        return format_score, args_score

    return 0, 0

def _validate_json_tool(tool: str, content: str) -> Tuple[int, int]:
    """
    Returns:
        format_score in {0,1}
        args_score in {0,1}
    """
    try:
        parsed = json.loads(content)
    except Exception:
        return 0, 0

    if not isinstance(parsed, dict):
        return 1, 0

    format_score = 1

    required = REQUIRED_ARGS.get(tool, set())
    optional = OPTIONAL_ARGS.get(tool, set())

    # Check required keys exist
    if not required.issubset(parsed.keys()):
        return format_score, 0

    # Tool-specific arg validation
    if tool in {"image_description", "ocr"}:
        args_score = 1 if _is_nonempty_string(parsed.get("path")) else 0
        return format_score, args_score

    if tool == "text_to_bbox":
        path_ok = _is_nonempty_string(parsed.get("path"))
        text_ok = _is_nonempty_string(parsed.get("text"))
        top1_ok = ("top1" not in parsed) or isinstance(parsed.get("top1"), bool)
        args_score = 1 if (path_ok and text_ok and top1_ok) else 0
        return format_score, args_score

    if tool == "count_given_object":
        path_ok = _is_nonempty_string(parsed.get("path"))
        object_ok = _is_nonempty_string(parsed.get("object"))
        args_score = 1 if (path_ok and object_ok) else 0
        return format_score, args_score

    if tool == "region_attribute_description":
        path_ok = _is_nonempty_string(parsed.get("path"))
        attr_ok = _is_nonempty_string(parsed.get("attribute"))
        bbox = parsed.get("bbox")
        bbox_ok = (
            isinstance(bbox, list)
            and len(bbox) == 4
            and all(isinstance(v, (int, float)) for v in bbox)
        )
        args_score = 1 if (path_ok and attr_ok and bbox_ok) else 0
        return format_score, args_score

    return format_score, 0

def _score_single_tool_call(tool: str, content: str) -> Dict[str, Any]:
    """
    Per-call score:
        0.5 * format + 0.5 * args
    """
    if tool in PLAIN_TEXT_TOOLS:
        format_score, args_score = _validate_plain_text_tool(tool, content)
    elif tool in JSON_TOOLS:
        format_score, args_score = _validate_json_tool(tool, content)
    else:
        format_score, args_score = 0, 0

    call_score = 0.5 * format_score + 0.5 * args_score
    return {
        "tool": tool,
        "format_score": float(format_score),
        "args_score": float(args_score),
        "call_score": float(call_score),
    }

def compute_tool_faithful_score(response: str) -> Dict[str, Any]:
    """
    Deterministic tool-faithful reward based on:
      - tag/content format
      - required args validity
    """
    tool_calls = _extract_tool_calls(response)
    print("#"*30)
    print("DEBUG:")
    print("Tool Calls : ", tool_calls)
    print("#"*30)

    if len(tool_calls) == 0:
        return {
            "tool_faithful": float(NO_TOOL_SCORE),
            "tool_num_calls": 0,
            "tool_format_avg": 0.0,
            "tool_args_avg": 0.0,
            "tool_call_scores": [],
        }

    scored_calls = [_score_single_tool_call(tool, content) for tool, content in tool_calls]

    format_avg = sum(x["format_score"] for x in scored_calls) / len(scored_calls)
    args_avg = sum(x["args_score"] for x in scored_calls) / len(scored_calls)
    tool_faithful = sum(x["call_score"] for x in scored_calls) / len(scored_calls)

    return {
        "tool_faithful": float(tool_faithful),
        "tool_num_calls": len(scored_calls),
        "tool_format_avg": float(format_avg),
        "tool_args_avg": float(args_avg),
        "tool_call_scores": scored_calls,
    }

def extract_observations(response: str) -> List[str]:
    pattern = r"<observation>(.*?)</observation>"
    matches = re.findall(pattern, response, flags=re.DOTALL)
    return [m.strip() for m in matches if m.strip()]

# def join_observations(observations: List[str], max_chars: int = 12000) -> str:
#     text = "\n\n".join(observations)
#     return text[:max_chars]

# def join_observations(observations: List[str], max_chars: int = 12000) -> str:
#     text = "\n\n".join(observations)
#     return text[-max_chars:]

def join_observations(observations: List[str], max_chars: int = 12000) -> str:
    selected = []
    total_len = 0

    for obs in reversed(observations):  # newest first
        obs_len = len(obs) + 2  # account for "\n\n"
        if total_len + obs_len > max_chars:
            break
        selected.append(obs)
        total_len += obs_len

    return "\n\n".join(reversed(selected))

def compute_score_grm_batch(
    questions: List[str],
    ground_truths: List[Dict],
    responses: List[str],
    prompts: List[str],
    data_sources: List[str],
    extra_infos: List[Dict],
    **kwargs
) -> List[Dict]:
    """
    Multi-reward:
        score = FINAL_REWARD_WEIGHT * R_final + TOOL_FAITHFUL_WEIGHT * R_tool_faithful
    """
    pred_answers = [extract_answer(response) for response in responses]
    gt_answers = [gt["target"] for gt in ground_truths]

    async def _async_batch_llm_judge():
        tasks = [
            llm_judge_single(question, pred_answer, gt_answer)
            for question, pred_answer, gt_answer in zip(questions, pred_answers, gt_answers)
        ]
        return await asyncio.gather(*tasks)

    llm_judge_scores = asyncio.run(_async_batch_llm_judge())
    tool_infos = [compute_tool_faithful_score(response) for response in responses]

    observations_list = [extract_observations(response) for response in responses]
    observations_texts = [join_observations(obs) for obs in observations_list]

    async def _async_batch_grounded_judge():
        tasks = [
            llm_grounded_single(question, pred_answer, observations_text)
            for question, pred_answer, observations_text
            in zip(questions, pred_answers, observations_texts)
        ]
        return await asyncio.gather(*tasks)

    grounded_scores = asyncio.run(_async_batch_grounded_judge())

    results = []
    # for laj, tool_info in zip(llm_judge_scores, tool_infos):
    for laj, tool_info, grounded in zip(llm_judge_scores, tool_infos, grounded_scores):
        final_score = (
            FINAL_REWARD_WEIGHT * laj
            + TOOL_FAITHFUL_WEIGHT * tool_info["tool_faithful"]
            + GROUNDED_WEIGHT * grounded
        )

        print("Tool Faithful Reward : ", tool_info["tool_faithful"])
        print("Grounded Reward : ", grounded)

        results.append({
            "score": float(final_score),
            "llm_judge": float(laj),
        })

    return results

