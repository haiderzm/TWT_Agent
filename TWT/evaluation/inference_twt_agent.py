#!/usr/bin/env python
# coding=utf-8
# Copyright 2025 The OPPO Inc. Personal AI team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import re
import string
import time
import random
import os
import argparse
from openai import OpenAI
from queue import Queue, Empty
from transformers import AutoTokenizer
import logging
from threading import Thread, Lock
from concurrent.futures import ThreadPoolExecutor, as_completed

from prompts import llm_evaluation_webthinker, function_2_tool_cqb_reflection_doublecheck_rule
#from prompts_agentx import llm_evaluation_webthinker, function_2_tool_cqb_reflection_doublecheck_rule
# from prompts_gaia import llm_evaluation_webthinker, function_2_tool_cqb_reflection_doublecheck_rule

from web_tools import WebSearchTool, CrawlPageTool
from agentlego_tool import AgentLegoTool
from utils import read_jsonl, write_jsonl, read_json, write_json, count_tokens, truncate_special_tokens, retry_predict


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
)


### Your Own Model
URL = "http://0.0.0.0:10001/v1"
# MODEL="TWT-Agent"

KEY = "empty"
SYSTEM_PROMPT = function_2_tool_cqb_reflection_doublecheck_rule
DATASET_EVAL = "GTA"
#DATASET_EVAL = "AGENTX"
# DATASET_EVAL = "GAIA"

def normalize_tool_query(raw: str) -> str:
    raw = raw.strip()
    # Try JSON parsing first
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            # e.g. {"query": "..."} or {"path": "..."}
            return parsed.get("query") or parsed.get("path") or next(iter(parsed.values()), raw)
        if isinstance(parsed, str):
            # e.g. "AI regulation paper arXiv June 2022"
            return parsed
    except (json.JSONDecodeError, TypeError):
        pass
    # Not valid JSON — strip surrounding quotes manually if present
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ('"', "'"):
        return raw[1:-1]
    return raw

try:
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", trust_remote_code=True)
except Exception as e:
    raise RuntimeError(f"Failed to load tokenizer from 'Qwen/Qwen3-8B': {str(e)}") from e

PATH_PATTERN = re.compile(r"\(path:\s*[^)]+\)", re.IGNORECASE)

FILE_TOOL_TYPES = {
    "image_description",
    "ocr",
    "text_to_bbox",
    "count_given_object",
    "region_attribute_description",
    "document_reader",
    "zip_tool",
    "media_analysis",
    "video_metadata",
    "video_description",
    "video_count_given_object",
    "video_ocr",
}

INFER_KWARGS = {
    "temperature": 1.0,
    "top_p": 0.9,
    "presence_penalty": 0,
    "frequency_penalty": 0,
    "max_tokens": 4096,
    "total_tokens": 32768,
    "web_topk": 10,
    "trajectory_len": 36,
    "parallel": 1,
    "round": 1,
}

def request_service(system, prompt, current_answer, url, key, model, stop_words=None, **kwargs):
    if stop_words is None:
        stop_words = [
            "</web_search>", "</crawl_page>", "</image_description>", "</ocr>",
            "</text_to_bbox>", "</count_given_object>", "</region_attribute_description>",
            "</document_reader>", "</zip_tool>", "</python_interpreter>", "</media_analysis>",
            "</video_metadata>", "</video_description>", "</video_count_given_object>", "</video_ocr>",
            "</answer>",
        ]

    client = OpenAI(base_url=url, api_key=key)
    try:
        system_token_count, prompt_token_count, current_answer_token_count = count_tokens(system, tokenizer), count_tokens(prompt, tokenizer), count_tokens(current_answer, tokenizer)
        max_tokens_for_answer = kwargs.get("total_tokens", 32768) - kwargs.get("max_tokens", 4096) - system_token_count - prompt_token_count - current_answer_token_count - 512
        truncate_current_answer = truncate_special_tokens(current_answer, max_tokens_for_answer, tokenizer)

        model_output_message = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
                {"role": "user", "content": f"user\n\n{system}\n\n{prompt}"},
                {"role": "assistant", "content": truncate_current_answer}
            ],
            stream=False,
            stop=stop_words,
            temperature=kwargs.get("temperature", 1.0), 
            top_p=kwargs.get("top_p", 0.9),        
            presence_penalty=kwargs.get("presence_penalty", 0), 
            frequency_penalty=kwargs.get("frequency_penalty", 0), 
            max_tokens=kwargs.get("max_tokens", 4096), 
            n=1, 
        )
        model_output = model_output_message.choices[0].text
        stop_tag = model_output_message.choices[0].stop_reason

        #Debug
        finish_reason = model_output_message.choices[0].finish_reason  # NEW
        # NEW: usage/token accounting for this call specifically
        usage = getattr(model_output_message, "usage", None)
        completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
        gen_tokens = completion_tokens if completion_tokens is not None else count_tokens(model_output, tokenizer)

        logging.info(
            "step_debug finish_reason=%s stop_tag=%s gen_tokens=%s max_tokens=%s "
            "output_tail=%r",
            finish_reason, stop_tag, gen_tokens, kwargs.get("max_tokens", 4096),
            (model_output or "")[-200:],
        )

        tag = stop_tag.lstrip("</").rstrip(">")

        #Debug
        content = model_output + stop_tag

        think_len = len(content.split("</think>")[0]) if "</think>" in content else len(content)
        think_tokens = count_tokens(content.split("</think>")[0], tokenizer) if "</think>" in content else gen_tokens
        logging.info("think_block_tokens=%s of gen_tokens=%s (never_closed=%s)",
                    think_tokens, gen_tokens, "</think>" not in content)

        return tag, model_output + stop_tag

    except Exception as e:
        error_msg = str(e)
        print("Error Message: ", error_msg)
        return "error", error_msg

def extract_specific_tag(text):
    from collections import deque
    
    ALLOWED_TAGS = {
                'think', 'plan', 'reflection', 'suggested_answer', 'answer',
                'web_search', 'crawl_page',
                'image_description', 'ocr', 'text_to_bbox',
                'count_given_object', 'region_attribute_description',
                'document_reader', 'zip_tool', 'python_interpreter', 'media_analysis',
                'video_metadata', 'video_description','video_count_given_object', 'video_ocr',
                'double_check'
            }


    tag_stack = deque()
    tag_pairs = []
    
    split_pattern = re.compile(r'(<\/?(?:{})>)'.format('|'.join(ALLOWED_TAGS)))
    segments = split_pattern.split(text)
    segments = [s for s in segments if s.strip()]
    content_buffer = []
    
    for seg in segments:
        if seg.startswith('<'):
            is_close_tag = seg.startswith('</')
            tag_name = seg.strip('<>/').lower()
            if tag_name not in ALLOWED_TAGS:
                content_buffer.append(seg)
                continue
            if not is_close_tag:
                tag_stack.append((tag_name, len(content_buffer)))
            else:
                if not tag_stack:
                    continue
                open_tag, content_start_idx = tag_stack.pop()
                if open_tag == tag_name:
                    paired_content = ''.join(content_buffer[content_start_idx:])
                    tag_pairs.append({
                        "tool": f"{open_tag}",
                        "content": paired_content.strip()
                    })
                    content_buffer = content_buffer[:content_start_idx]
                    think_content = ''
                    if "think" in open_tag or "reasoning_content" in open_tag:
                        think_content = paired_content.strip()
        else:
            content_buffer.append(seg)
    if not tag_pairs:
        return "", "", ""
    return think_content, f"</{tag_pairs[-1]['tool']}>", tag_pairs[-1]['content']


def get_search_results_with_format(task, response, history, **kwargs):
    try:
        _, tool, query = extract_specific_tag(response)
        search_results = ""
        wiki_topk = kwargs.get("wiki_topk", 10)
        web_topk = kwargs.get("web_topk", 10)

        if tool == '</web_search>':
            clean_query = normalize_tool_query(query)
            search_results = WebSearchTool(
                f'http://{os.getenv("SERVER_HOST")}:{os.getenv("WEBSEARCH_PORT")}/search',
                api_key=os.getenv("SUMMARY_OPENAI_API_KEY"),
                api_url=os.getenv("SUMMARY_OPENAI_API_BASE_URL"),
                model=os.getenv("SUMMARY_MODEL"),
                task=task,
                query=clean_query,
                history=history,
                topk=wiki_topk
            )
            print(search_results)
        elif tool == "</crawl_page>":
            search_results = CrawlPageTool(
                f'http://{os.getenv("SERVER_HOST")}:{os.getenv("CRAWL_PAGE_PORT")}/crawl_page',
                api_key=os.getenv("SUMMARY_OPENAI_API_KEY"),
                api_url=os.getenv("SUMMARY_OPENAI_API_BASE_URL"),
                model=os.getenv("SUMMARY_MODEL"),
                task=task,
                urls=query,
                history=history,
            )
            print(search_results)
      
        elif tool == "</image_description>":
            search_results = AgentLegoTool("image_description", query, dataset=DATASET_EVAL)
            print(search_results)

        elif tool == "</ocr>":
            search_results = AgentLegoTool("ocr", query, dataset=DATASET_EVAL)
            print(search_results)

        elif tool == "</text_to_bbox>":
            search_results = AgentLegoTool("text_to_bbox", query, dataset=DATASET_EVAL)
            print(search_results)

        elif tool == "</count_given_object>":
            search_results = AgentLegoTool("count_given_object", query, dataset=DATASET_EVAL)
            print(search_results)

        elif tool == "</region_attribute_description>":
            search_results = AgentLegoTool("region_attribute_description", query, dataset=DATASET_EVAL)
            print(search_results)

        elif tool == "</document_reader>":
            search_results = AgentLegoTool("document_reader", query, dataset=DATASET_EVAL)
            print(search_results)

        elif tool == "</zip_tool>":
            search_results = AgentLegoTool("zip_tool", query, dataset=DATASET_EVAL)
            print(search_results)

        elif tool == "</python_interpreter>":
            search_results = AgentLegoTool("python_interpreter", query, dataset=DATASET_EVAL)
            print(search_results)

        elif tool == "</media_analysis>":
            search_results = AgentLegoTool("media_analysis", query, dataset=DATASET_EVAL)
            print(search_results)

        elif tool == "</video_metadata>":
            search_results = AgentLegoTool("video_metadata", query, dataset=DATASET_EVAL)
            print(search_results)

        elif tool == "</video_description>":
            search_results = AgentLegoTool("video_description", query, dataset=DATASET_EVAL)
            print(search_results)

        elif tool == "</video_count_given_object>":
            search_results = AgentLegoTool("video_count_given_object", query, dataset=DATASET_EVAL)
            print(search_results)

        elif tool == "</video_ocr>":
            search_results = AgentLegoTool("video_ocr", query, dataset=DATASET_EVAL)
            print(search_results)

            

        else:
            search_results = ''
        return True, search_results
    except Exception as err:
        return False, err

def process_single_data(query, **kwargs):
    global URL, KEY, MODEL

    system_prompt = SYSTEM_PROMPT.strip()
    current_answer = ""
    trajectory_len = kwargs.get("trajectory_len", 12)
    result_list = []
    attempt = 0
    error_count = 0
    print("Query : ", query)
    while attempt < trajectory_len and error_count < 10:
        step_list = [elem["type"] for elem in result_list]
        time.sleep(random.random() * 0.1)
        current_answer += "<think>"
        
        item_type, content = request_service(system_prompt, query, current_answer, URL, KEY, MODEL, **kwargs)
        content_wo_think = content.split("</think>")[-1].strip()
        print("#" * 20)
        print(content_wo_think)
        print("#" * 20)
        logging.info(f"step {attempt + 1}: {item_type}")

        if item_type == "error" or content is None:
            error_count += 1
            continue

        elif item_type == "answer":
            query_has_path = bool(PATH_PATTERN.search(query))
            has_used_file_tool = any(
                step["type"] in FILE_TOOL_TYPES
                for step in result_list
            )

            # Reject the entire trajectory. The caller will restart the query.
            if query_has_path and not has_used_file_tool:
                logging.warning(
                    "Rejected trajectory: query contains a path, "
                    "but the model answered before calling a file tool."
                )
                return [], "answered_before_file_tool"


            # always terminate on a genuine answer, checked BEFORE duplicate logic
            result_list.append({"type": item_type, "content": content})
            current_answer += content
            attempt += 1
            return result_list, None

        elif len(step_list) >= 5 and len(set(step_list[-5:])) == 1:
            content = f"|<BEGIN_OF_DUPLICATE_FUNCTION>|{content}|<END_OF_DUPLICATE_FUNCTION>|You have previously output the same function. Please try to think differently with no more duplications."
            result_list.append({"type": item_type, "content": content})
            current_answer += content
            attempt += 1

        elif content_wo_think in current_answer:
            content = f"|<BEGIN_OF_DUPLICATE_CONTENT>|{content}|<END_OF_DUPLICATE_CONTENT>|You have previously output the same content. Please try to think differently with no more duplications."
            result_list.append({"type": item_type, "content": content})
            current_answer += content
            attempt += 1

        elif item_type in ["suggested_answer"]:
            historic_suggested_answer_list = [item for item in result_list if item["type"] == "suggested_answer"]
            if len(historic_suggested_answer_list) >= 2:
                result_list.append({
                    "type": "answer",
                    "content": content.replace("<suggested_answer>", "<answer>").replace("</suggested_answer>", "</answer>")
                })
                current_answer += content
                attempt += 1
                return result_list, None
            else:
                result_list.append({"type": item_type, "content": content})
                current_answer += content
                attempt += 1

        elif item_type in ["web_search", "crawl_page", "image_description", "ocr", "text_to_bbox",
                            "count_given_object", "region_attribute_description", "document_reader",
                            "zip_tool", "python_interpreter", "media_analysis", "video_metadata",
                            "video_description", "video_count_given_object", "video_ocr"]:
            current_answer_with_current_content = current_answer + content
            is_success, obs = get_search_results_with_format(query, content, current_answer_with_current_content, **kwargs)
            result_list.append({
                "type": item_type,
                "content": f"\n{content}\n<observation>\n{obs}\n</observation>"
            })
            current_answer += f"\n{content}\n<observation>\n{obs}\n</observation>"
            attempt += 1

    suggested_answer_list = [item for item in result_list if item["type"] == "suggested_answer"]
    if suggested_answer_list:
        result_list.append({
            "type": "answer",
            "content": suggested_answer_list[-1]["content"].replace("<suggested_answer>", "<answer>").replace("</suggested_answer>", "</answer>")
        })
        return result_list, None
    else:
        return result_list, "exceed max_attempts, and no answer/suggested_answer found."


def decode_response(response):
    try:
        if isinstance(response, str):
            return json.loads(response)
        return response
    except:
        return {"judgement": "incorrect"}


def process_queries(infile, outfile, q_key, a_key, **kwargs):
    if infile.endswith(".json"):
        questions_data = read_json(infile)
    elif infile.endswith(".jsonl"):
        questions_data = read_jsonl(infile)
    else:
        raise ValueError(f"Invalid file format: {infile}")

    stats = {"total": len(questions_data), "success": 0, "failed": 0}
    task_queue = Queue()
    result_queue = Queue()
    write_lock = Lock()

    def producer():
        for idx, question_data in enumerate(questions_data):
            task_queue.put((idx, question_data))
        for _ in range(kwargs.get("parallel", 4)):
            task_queue.put(None)

    def consumer():
        nonlocal stats
        while True:
            task = task_queue.get()
            if task is None:
                break
            
            idx, question_data = task
            question = question_data[q_key]
            golden_answer = question_data[a_key]
            level = question_data.get('Level', '-1')

            if DATASET_EVAL == "GAIA":
                file_path = question_data.get("file_name", "")
            elif DATASET_EVAL == "CUSTOM_VAL":
                file_path = ""
            else:
                file_path = question_data.get("file_path", "")
            if isinstance(file_path, str) and file_path.strip() != "":
                question = f"{question} (path: {file_path.strip()})"

            max_retry = 3
            result = 0
            trace = None
            
            for retry in range(max_retry):
                trace = {
                    "question_id": str(idx),
                    "question": question,
                    "Level": level,
                    "golden_answer": golden_answer,
                    "prediction": None,
                    "llm_judge": 0,
                    "steps": [],
                    "status": None,
                    "error": None,
                }

                # process single data
                result_list, failed_reason = process_single_data(question, **kwargs)
                if failed_reason:
                    trace["status"] = "error"
                    trace["error"] = failed_reason
                else:
                    trace["steps"] = result_list
                    if any([result_dict["type"] == "error" for result_dict in result_list]):
                        trace["status"] = "error"
                        trace["error"] = "Error in processing"
                    else:
                        if result_list[-1]["type"] == "answer":
                            try:
                                prediction = re.findall(r'<answer>(.*?)</answer>', 
                                                            result_list[-1]["content"], 
                                                            re.DOTALL)[0].strip()
                                trace["prediction"] = prediction
                                trace["status"] = "completed"
                            except (IndexError, ValueError) as e:
                                trace["status"] = "invalid_format"
                                trace["error"] = f"Answer parsing failed: {str(e)}"
                                logging.warning(f"Parsing error for question {idx}: {str(e)}")
                        else:
                            trace["error"] = f"Last step is not of dtype = answer"
                            trace["status"] = "invalid_format"

                # postprocess result
                if not trace["error"]:
                    llm_evaluation_prompt = llm_evaluation_webthinker.format(
                        question=question, 
                        gt_answer=golden_answer, 
                        pred_answer=trace["prediction"]
                    )
                    output = retry_predict(
                        os.getenv("GRM_API_KEY"),
                        os.getenv("GRM_BASE_URL"),
                        os.getenv("GRM_MODEL_NAME"),
                        llm_evaluation_prompt,
                        developer_prompt="You are an evaluation assistant."
                    )
                    print("$"*100)
                    print("Judge Output : ", output)
                    print("$"*100)

                    judgement = None

                    if isinstance(output, str):
                        m = re.search(r'"judg(e)?ment"\s*:\s*"([^"]+)"', output, re.IGNORECASE)
                        if m:
                            judgement = m.group(2).strip().lower()

                    if judgement == "correct":
                        trace["llm_judge"] = 1
                    else:
                        trace["llm_judge"] = 0

                    logging.info("#" * 50)
                    logging.info(f"-- Level: {trace['Level']}")
                    logging.info(f"-- question: {question}")
                    logging.info(f"-- predicted_answer: {trace['prediction']}")
                    logging.info(f"-- golden_answer: {golden_answer}")
                    logging.info(f"-- llm_judge: {trace['llm_judge']}")
                    logging.info(f"Successfully Processing {idx}, Status: {trace['status']}")
                    logging.info("#" * 50)
                    trace["raw"] = question_data
                    result = 1
                    break
                logging.info(f"Query Processing Error. Index: {idx}, Error: {trace['error']}")
            result_queue.put((result, trace))
            task_queue.task_done()

    def result_writer():
        nonlocal stats
        with write_lock:
            existing_data = []
            if os.path.exists(outfile):
                existing_data = read_jsonl(outfile)
            while True:
                result_item = result_queue.get()
                if result_item is None:
                    break
                result, trace = result_item
                if trace.get("prediction") is not None:
                    if result == 1:
                        stats["success"] += 1
                    else:
                        stats["failed"] += 1
                    existing_data.append(trace)
                    write_jsonl([trace], outfile, "a")
                else:
                    logging.info("Skip writting file: prediction is None")
                result_queue.task_done()

    num_workers = kwargs.get("parallel", 8)
    with ThreadPoolExecutor(max_workers=num_workers + 1) as executor:
        executor.submit(producer)
        consumer_futures = [executor.submit(consumer) for _ in range(num_workers)]
        writer_future = executor.submit(result_writer)
        for future in as_completed(consumer_futures):
            future.result()
        result_queue.put(None)
        writer_future.result()

    logging.info(f"Running Successed: {stats['success']}, Failed: {stats['failed']}, Total: {len(questions_data)}")
    return outfile


def main():
    parser = argparse.ArgumentParser(description='Process queries with multiple rounds.')
    parser.add_argument('--infile', required=True, help='Input file path')
    parser.add_argument('--outfile', required=True, help='Output file path (base name)')
    # parser.add_argument('--q-key', default='Question', help='Key for question field (default: question)')
    # parser.add_argument('--a-key', default='Final answer', help='Key for answer field (default: answer)')
    parser.add_argument('--q-key', default='question', help='Key for question field (default: question)')
    parser.add_argument('--a-key', default='answer', help='Key for answer field (default: answer)')
    args = parser.parse_args()

    out_dir = os.path.dirname(os.path.expanduser(args.outfile))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        
    start_time = time.time()

    round = INFER_KWARGS['round']
    for current_round in range(round):
        if args.outfile.endswith(".jsonl"):
            current_outfile = args.outfile.replace(".jsonl", f".round_{current_round}.jsonl")
        else:
            current_outfile = f"{args.outfile}.round_{current_round}.jsonl" 
        process_queries(
            args.infile, 
            current_outfile, 
            args.q_key, 
            args.a_key, 
            **INFER_KWARGS
        )
    cost_time = time.time() - start_time
    print(f"Time cost: {cost_time:.2f} seconds")

if __name__ == "__main__":
    main()
