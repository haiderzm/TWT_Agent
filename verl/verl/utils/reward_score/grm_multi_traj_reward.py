import asyncio
import json
import logging
import os
import random
import re
import traceback
import time
from typing import Dict, List, Tuple, Any, Optional

import openai

logger = logging.getLogger(__name__)

# ======================================================================================
# Debug flags
# ======================================================================================

DEBUG_TOOL_CALLS = True
DEBUG_TOOL_OBS = True
DEBUG_TOKEN_MASK = True
DEBUG_RETURN_METADATA = True

# ======================================================================================
# LLM prompts
# ======================================================================================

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

LLM_TOOL_OBS_MASK_PROMPT_TEMPLATE = """
You are evaluating tool-usage steps from an agent trajectory.

Each step contains:
- a tool call
- the observation returned by that tool

Your task:
For each step, label it as exactly one of:
- helping
- neutral
- harmful

Definitions:
- helping:
  The tool call and its observation help solve the question or move the trajectory in a useful direction.

- neutral:
  The step is unnecessary, redundant, or low-value, but does not mislead the trajectory.

- harmful:
  The step uses an unsuitable tool, retrieves irrelevant information, misleads the trajectory, or pushes solving in the wrong direction.

Important rules:
- Judge only the tool call and its observation.
- Do NOT judge <think>, <plan>, <suggested_answer>, <double_check>, or <answer>.
- Judge based on usefulness for solving the question.
- Do NOT assume the final answer is correct or incorrect.
- Prefer "neutral" over "harmful" unless the step clearly hurts progress.

Question:
{question}

Final Answer:
{final_answer}

Steps:
{steps}

Return ONLY valid JSON in this format:
{{
  "steps": [
    {{"id": 1, "label": "helping"}},
    {{"id": 2, "label": "neutral"}},
    {{"id": 3, "label": "harmful"}}
  ]
}}

Allowed labels: helping, neutral, harmful.
Do not include explanations.
"""

# ======================================================================================
# Judge client config
# ======================================================================================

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

# ======================================================================================
# Reward weights
# ======================================================================================

TOOL_FAITHFUL_WEIGHT = 0.1
GROUNDED_WEIGHT = 0.1
FINAL_REWARD_WEIGHT = 1.0 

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

# ======================================================================================
# Regex patterns
# ======================================================================================

TOOL_PATTERN = re.compile(
    r"<(web_search|crawl_page|image_description|ocr|text_to_bbox|count_given_object|region_attribute_description)>(.*?)</\1>",
    re.DOTALL,
)

OBS_PATTERN = re.compile(r"<observation>(.*?)</observation>", re.DOTALL)

# TOKEN_MASK_MODE = os.getenv("TOKEN_MASK_MODE", "tool_and_obs")
TOKEN_MASK_MODE = "obs_only"
# choices: "tool_and_obs", "tool_only", "obs_only"

# ======================================================================================
# Basic extractors
# ======================================================================================

def extract_answer(response: str) -> str:
    answer_pattern = r"<answer>(.*?)</answer>"
    matches = list(re.finditer(answer_pattern, response, re.DOTALL))
    if not matches:
        return ""
    return matches[-1].group(1).strip()


def extract_observations(response: str) -> List[str]:
    matches = re.findall(r"<observation>(.*?)</observation>", response, flags=re.DOTALL)
    return [m.strip() for m in matches if m.strip()]


def join_observations(observations: List[str], max_chars: int = 12000) -> str:
    selected = []
    total_len = 0

    for obs in reversed(observations):
        obs_len = len(obs) + 2
        if total_len + obs_len > max_chars:
            break
        selected.append(obs)
        total_len += obs_len

    return "\n\n".join(reversed(selected))

# ======================================================================================
# Tool-faithful reward helpers
# ======================================================================================

def _extract_tool_calls(response: str) -> List[Tuple[str, str]]:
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
    try:
        parsed = json.loads(content)
    except Exception:
        return 0, 0

    if not isinstance(parsed, dict):
        return 1, 0

    format_score = 1

    required = REQUIRED_ARGS.get(tool, set())
    if not required.issubset(parsed.keys()):
        return format_score, 0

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
    tool_calls = _extract_tool_calls(response)

    if DEBUG_TOOL_CALLS:
        print("#" * 30)
        print("DEBUG TOOL CALLS")
        print("Tool Calls:", tool_calls)
        print("#" * 30)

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

# ======================================================================================
# Tool-observation step extraction
# ======================================================================================

def extract_tool_observation_steps(response: str) -> List[Dict[str, Any]]:
    tool_matches = list(TOOL_PATTERN.finditer(response))
    obs_matches = list(OBS_PATTERN.finditer(response))

    steps = []
    obs_idx = 0

    for step_id, tool_match in enumerate(tool_matches, start=1):
        tool_name = tool_match.group(1)
        tool_input = tool_match.group(2).strip()
        tool_end = tool_match.end()

        matched_obs = None
        while obs_idx < len(obs_matches):
            obs_match = obs_matches[obs_idx]
            obs_idx += 1
            if obs_match.start() >= tool_end:
                matched_obs = obs_match.group(1).strip()
                break

        steps.append({
            "id": step_id,
            "tool": tool_name,
            "tool_input": tool_input,
            "observation": matched_obs if matched_obs is not None else "",
        })

    return steps


def extract_tool_observation_steps_with_spans(response: str) -> List[Dict[str, Any]]:
    tool_matches = list(TOOL_PATTERN.finditer(response))
    obs_matches = list(OBS_PATTERN.finditer(response))

    steps = []
    obs_idx = 0

    for step_id, tool_match in enumerate(tool_matches, start=1):
        tool_name = tool_match.group(1)
        tool_input = tool_match.group(2).strip()
        tool_char_start = tool_match.start()
        tool_char_end = tool_match.end()

        matched_obs_text = ""
        obs_char_start = None
        obs_char_end = None

        while obs_idx < len(obs_matches):
            obs_match = obs_matches[obs_idx]
            obs_idx += 1
            if obs_match.start() >= tool_char_end:
                matched_obs_text = obs_match.group(1).strip()
                obs_char_start = obs_match.start()
                obs_char_end = obs_match.end()
                break

        steps.append({
            "id": step_id,
            "tool": tool_name,
            "tool_input": tool_input,
            "tool_char_start": tool_char_start,
            "tool_char_end": tool_char_end,
            "observation": matched_obs_text,
            "obs_char_start": obs_char_start,
            "obs_char_end": obs_char_end,
        })

    return steps


def format_tool_observation_steps_for_judge(
    steps: List[Dict[str, Any]],
    max_obs_chars: int = 600,
) -> str:
    formatted = []
    for step in steps:
        obs = step["observation"]
        if len(obs) > max_obs_chars:
            obs = obs[:max_obs_chars] + " ...[truncated]"

        formatted.append(
            f"Step {step['id']}:\n"
            f"Tool: {step['tool']}\n"
            f"Tool Input: {step['tool_input']}\n"
            f"Observation: {obs}"
        )

    return "\n\n".join(formatted)

# ======================================================================================
# Mask helpers
# ======================================================================================

# def label_to_weight(label: str, positive_reward: bool) -> float:
#     # if positive_reward:
#     mapping = {
#         "helping": 1.0,
#         "neutral": 0.9,
#         "harmful": 0.8,
#     }
#     # else:
#     #     mapping = {
#     #         "helping": 0.8,
#     #         "neutral": 0.9,
#     #         "harmful": 1.0,
#     #     }
#     return mapping.get(label, 0.9)

def label_to_weight(label: str, positive_reward: bool) -> float:
    # if positive_reward:
    mapping = {
        "helping": 1.0,
        "neutral": 0.5,
        "harmful": 0.1,
    }
    # else:
    #     mapping = {
    #         "helping": 0.8,
    #         "neutral": 0.9,
    #         "harmful": 1.0,
    #     }
    return mapping.get(label, 0.5)

# def label_to_weight(label: str, positive_reward: bool) -> float:
#     if positive_reward:
#         mapping = {
#             "helping": 1.0,
#             "neutral": 0.5,
#             "harmful": 0.1,
#         }
#     else:
#         mapping = {
#             "helping": 0.1,
#             "neutral": 0.5,
#             "harmful": 1.0,
#         }
#     return mapping.get(label, 1.0)


def get_reward_tokenizer(kwargs: Dict[str, Any]):
    """
    Placeholder helper.
    Wire this later to however verl gives you tokenizer access.
    """
    return kwargs.get("tokenizer", None)


def build_token_mask_from_tool_obs_labels(
    response: str,
    steps_with_spans: List[Dict[str, Any]],
    step_labels: List[Dict[str, str]],
    tokenizer,
    positive_reward: bool,
    normalize: bool = True,
    mask_mode: str = "tool_and_obs",
) -> List[float]:
    if mask_mode not in {"tool_and_obs", "tool_only", "obs_only"}:
        raise ValueError(f"Invalid mask_mode: {mask_mode}")

    enc = tokenizer(
        response,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    offsets = enc["offset_mapping"]

    token_mask = [1.0] * len(offsets)
    id_to_label = {item["id"]: item["label"] for item in step_labels}

    for step in steps_with_spans:
        label = id_to_label.get(step["id"], "neutral")
        weight = label_to_weight(label, positive_reward=positive_reward)

        spans = []

        if mask_mode in {"tool_and_obs", "tool_only"}:
            spans.append((step["tool_char_start"], step["tool_char_end"]))

        if mask_mode in {"tool_and_obs", "obs_only"}:
            if step["obs_char_start"] is not None and step["obs_char_end"] is not None:
                spans.append((step["obs_char_start"], step["obs_char_end"]))

        for char_start, char_end in spans:
            for t, (tok_start, tok_end) in enumerate(offsets):
                if tok_end <= char_start:
                    continue
                if tok_start >= char_end:
                    continue
                token_mask[t] = weight

    if DEBUG_TOKEN_MASK:
        num_changed = sum(1 for x in token_mask if x != 1.0)
        print("mask_mode =", mask_mode)
        print("mask_len =", len(token_mask))
        print("num_changed =", num_changed)
        print("frac_changed =", num_changed / max(len(token_mask), 1))

    return token_mask

# def build_token_mask_from_tool_obs_labels(
#     response: str,
#     steps_with_spans: List[Dict[str, Any]],
#     step_labels: List[Dict[str, str]],
#     tokenizer,
#     positive_reward: bool,
#     normalize: bool = True,
# ) -> List[float]:
#     enc = tokenizer(
#         response,
#         add_special_tokens=False,
#         return_offsets_mapping=True,
#     )
#     offsets = enc["offset_mapping"]

#     token_mask = [1.0] * len(offsets)
#     id_to_label = {item["id"]: item["label"] for item in step_labels}

#     for step in steps_with_spans:
#         label = id_to_label.get(step["id"], "neutral")
#         weight = label_to_weight(label, positive_reward=positive_reward)

#         spans = [(step["tool_char_start"], step["tool_char_end"])]
#         if step["obs_char_start"] is not None and step["obs_char_end"] is not None:
#             spans.append((step["obs_char_start"], step["obs_char_end"]))

#         for char_start, char_end in spans:
#             for t, (tok_start, tok_end) in enumerate(offsets):
#                 if tok_end <= char_start:
#                     continue
#                 if tok_start >= char_end:
#                     continue
#                 token_mask[t] = weight

#     # if normalize and len(token_mask) > 0:
#     #     mean_val = sum(token_mask) / len(token_mask)
#     #     # if mean_val > 1e-6:
#     #     #     token_mask = [x / mean_val for x in token_mask]

#     if DEBUG_TOKEN_MASK:
#         num_changed = sum(1 for x in token_mask if x != 1.0)
#         print("mask_len =", len(token_mask))
#         print("num_changed =", num_changed)
#         print("frac_changed =", num_changed / max(len(token_mask), 1))

#     return token_mask

# ======================================================================================
# LLM judge helpers
# ======================================================================================

async def llm_judge_single(question: str, pred_answer: str, gt_answer: str, max_retries: int = 3) -> float:
    do_print = random.randint(1, 32) == 1

    formatted_prompt = LLM_EVALUATION_PROMPT_TEMPLATE.format(
        question=question,
        pred_answer=pred_answer,
        gt_answer=gt_answer,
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
            print("[INFO] LLM Judge fail, Retrying LLM judge in 1 second...")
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

    print("[ERROR] All grounded judge attempts failed. Returning default score of 0.")
    return 0.0


async def llm_tool_obs_mask_single(
    question: str,
    final_answer: str,
    steps_text: str,
    max_retries: int = 3,
) -> List[Dict[str, str]]:
    formatted_prompt = LLM_TOOL_OBS_MASK_PROMPT_TEMPLATE.format(
        question=question,
        final_answer=final_answer,
        steps=steps_text,
    )

    for attempt in range(max_retries + 1):
        try:
            response = await client.chat.completions.create(
                model=LLM_JUDGE_MODEL_NAME,
                messages=[
                    {"role": "system", "content": "You are an expert evaluator of tool-use trajectory steps."},
                    {"role": "user", "content": formatted_prompt},
                ],
            )
            response_text = response.choices[0].message.content

            try:
                response_json = json.loads(response_text)
                step_labels = response_json.get("steps", [])

                valid_labels = {"helping", "neutral", "harmful"}
                for item in step_labels:
                    if "id" not in item or "label" not in item:
                        raise ValueError(f"Missing keys in item: {item}")
                    if item["label"] not in valid_labels:
                        raise ValueError(f"Invalid label: {item['label']}")

                return step_labels

            except (json.JSONDecodeError, ValueError) as e:
                print(f"[WARNING] Could not parse tool-obs judge response on attempt {attempt + 1}: {response_text}")
                print(f"[WARNING] Got {e}")

        except Exception as e:
            print(f"[WARNING] Tool-obs judge API call failed on attempt {attempt + 1}: {e}")
            traceback.print_exc()

        if attempt < max_retries:
            await asyncio.sleep(1)

    print("[ERROR] All tool-obs judge attempts failed. Returning empty labels.")
    return []


async def _async_batch_tool_obs_judge(
    questions: List[str],
    final_answers: List[str],
    responses: List[str],
) -> List[List[Dict[str, str]]]:
    tasks = []
    empty_indices = []
    task_indices = []

    for i, (question, final_answer, response) in enumerate(zip(questions, final_answers, responses)):
        steps = extract_tool_observation_steps(response)
        if len(steps) == 0:
            empty_indices.append(i)
            continue

        steps_text = format_tool_observation_steps_for_judge(steps)
        tasks.append(llm_tool_obs_mask_single(question, final_answer, steps_text))
        task_indices.append(i)

    task_results = await asyncio.gather(*tasks) if tasks else []

    results = [[] for _ in responses]
    for idx, labels in zip(task_indices, task_results):
        results[idx] = labels

    return results

# ======================================================================================
# Main reward function
# ======================================================================================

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
        score = FINAL_REWARD_WEIGHT * R_final
              + TOOL_FAITHFUL_WEIGHT * R_tool_faithful
              + GROUNDED_WEIGHT * R_grounded

    Also optionally produces:
        - tool_obs_labels
        - token_mask
    """

    pred_answers = [extract_answer(response) for response in responses]
    gt_answers = [gt["target"] for gt in ground_truths]

    # ------------------------------
    # Final-answer judge
    # ------------------------------
    async def _async_batch_llm_judge():
        tasks = [
            llm_judge_single(question, pred_answer, gt_answer)
            for question, pred_answer, gt_answer in zip(questions, pred_answers, gt_answers)
        ]
        return await asyncio.gather(*tasks)

    llm_judge_scores = asyncio.run(_async_batch_llm_judge())

    # ------------------------------
    # Tool-faithful reward
    # ------------------------------
    tool_infos = [compute_tool_faithful_score(response) for response in responses]

    # ------------------------------
    # Grounded reward
    # ------------------------------
    observations_list = [extract_observations(response) for response in responses]
    observations_texts = [join_observations(obs) for obs in observations_list]

    async def _async_batch_grounded_judge():
        tasks = [
            llm_grounded_single(question, pred_answer, observations_text)
            for question, pred_answer, observations_text in zip(questions, pred_answers, observations_texts)
        ]
        return await asyncio.gather(*tasks)

    grounded_scores = asyncio.run(_async_batch_grounded_judge())

    # ------------------------------
    # Tool-observation labels
    # ------------------------------
    tool_obs_labels_batch = asyncio.run(
        _async_batch_tool_obs_judge(
            questions=questions,
            final_answers=pred_answers,
            responses=responses,
        )
    )

    tokenizer = get_reward_tokenizer(kwargs)

    # ------------------------------
    # Build results
    # ------------------------------
    results = []

    for question, response, pred_answer, laj, tool_info, grounded, labels in zip(
        questions,
        responses,
        pred_answers,
        llm_judge_scores,
        tool_infos,
        grounded_scores,
        tool_obs_labels_batch,
    ):
        final_score = (
            FINAL_REWARD_WEIGHT * laj
            + TOOL_FAITHFUL_WEIGHT * tool_info["tool_faithful"]
            + GROUNDED_WEIGHT * grounded
        )

        steps = extract_tool_observation_steps(response)
        steps_with_spans = extract_tool_observation_steps_with_spans(response)

        # Fallback if label count mismatch
        if len(labels) != len(steps_with_spans):
            print(
                "[WARNING] tool-obs label count mismatch:",
                f"steps={len(steps_with_spans)}, labels={len(labels)}"
            )
            labels = [{"id": s["id"], "label": "neutral"} for s in steps_with_spans]

        # Optional token mask
        token_mask = None
        if tokenizer is not None:
            print("Tokenizer : ", tokenizer)
            positive_reward = laj > 0.0
            token_mask = build_token_mask_from_tool_obs_labels(
                response=response,
                steps_with_spans=steps_with_spans,
                step_labels=labels,
                tokenizer=tokenizer,
                positive_reward=positive_reward,
                normalize=True,
                mask_mode=TOKEN_MASK_MODE,
            )
        
        else:
            print("[ATTENTION]")
            print("Tokenizer is None")
            print("[ATTENTION]")

        if DEBUG_TOOL_OBS:
            print("=" * 80)
            print("QUESTION")
            print(question)
            print("PRED ANSWER")
            print(pred_answer)
            print("TOOL-OBS STEPS")
            print(json.dumps(steps, indent=2, ensure_ascii=False))
            print("TOOL-OBS STEPS WITH SPANS")
            print(json.dumps(steps_with_spans, indent=2, ensure_ascii=False))
            print("TOOL-OBS LABELS")
            print(json.dumps(labels, indent=2, ensure_ascii=False))
            print("=" * 80)

        if DEBUG_TOKEN_MASK and token_mask is not None:
            print("TOKEN MASK LENGTH:", len(token_mask))
            # print("TOKEN MASK PREVIEW:", token_mask[:80])

        print("Final Reward:", final_score)
        print("Final-answer Reward:", laj)
        print("Tool Faithful Reward:", tool_info["tool_faithful"])
        print("Grounded Reward:", grounded)

        result = {
            "score": float(final_score),
            "llm_judge": float(laj),
        }

        if DEBUG_RETURN_METADATA:
            result["tool_obs_num_steps"] = len(steps_with_spans)
            result["tool_obs_labels"] = labels
            if token_mask is not None:
                result["token_mask"] = token_mask

        results.append(result)

    return results
