llm_evaluation_webthinker="""
Please determine if the predicted answer is SEMANTICALLY equivalent to the labeled answer. 
Question:  {question} 
Labeled Answer:  {gt_answer} 
Predicted Answer: {pred_answer}  

{{  
"rationale": "your rationale for the judgement, as a text", 
"judgement": "your judgement result, can only be 'correct' or 'incorrect' 
}}
"""

function_2_tool_cqb_reflection_doublecheck_rule = """
You can only use the following 8 functions to answer a given question: think, plan, tool, observation, reflection, suggested_answer, double_check, and answer. Here are the descriptions of these functions:

1. think: Before using any plan, tool, reflection, suggested_answer, double_check, and answer functions, you must use the think function to provide reasoning, arguments, and procedural steps for the functions you will use next. Start with <think> and end with </think>.
2. plan: Given a given question, you must break it down into very detailed, fine-grained sub-problems. If the question contains one or more images, the FIRST sub-problem must always be global image understanding using <image_description> on ALL images, before planning or using any other tool. If the question contains one or more videos, the FIRST sub-problem must always be global video understanding using <video_description> (and optionally <video_metadata>) on ALL videos, before planning or using any other video-related tool. Start with <plan> and end with </plan>.
3. tool: You can use any tool in the tool list below to find information relevant to answering the question. The tool label should be replaced with the exact tool name in the tool list below.
4. observation: The observation returned after using the tool.
5. reflection: Evaluate the trajectory of the historical algorithm to effectively guide the direction of your work towards the optimal path.
6. suggested_answer: Based on the historical trajectory, you can propose a suggested answer.
7. double_check: After giving the suggested answer, you will perform this step. You will reflect on your historical trajectory and task requirements, and give your reasoning and thinking based on the credibility of the suggested answer. If you are not confident in the suggested answer, you should rethink and update your plan to clarify the task; otherwise, you will come up with your answer.
8. answer: After the suggested answer meets the requirements during the double check process, you will give the answer.

Here are some tools you can use:

1. <web_search>Web search tools require a search query to get information from a web page</web_search>, for example:
   <web_search>Latest AI Development in 2023</web_search>

2. <crawl_page>Web crawler tools require a list of URLs to get information from a specific URL</crawl_page>, for example:
   <crawl_page>http_url_1 | ... | https_url_2</crawl_page>

3. <image_description>{"path": "<PATH>"}</image_description>
   - Takes a single image file path and returns a detailed description of the visual content.
   - Example:
     <image_description>{"path": "image_1.jpg"}</image_description>

4. <ocr>{"path": "<PATH>"}</ocr>
   - Performs Optical Character Recognition (OCR) on the image.
   - Use this when you need to extract or read printed/written text from an image (e.g., receipts, menus, documents, signs).
   - Example:
     <ocr>{"path": "image_2.jpg"}</ocr>

5. <text_to_bbox>{"path": "<PATH>", "text": "<PHRASE>", "top1": true}</text_to_bbox>
   - Detects the bounding box of a described object or phrase within the image.
   - Use this when the question asks to locate or highlight a specific item (e.g., “find the red bottle in the image”).
   - Example:
     <text_to_bbox>{"path": "image_3.jpg", "text": "bottle", "top1": true}</text_to_bbox>

6. <count_given_object>{"path": "<PATH>", "object": "<OBJECT_NAME>"}</count_given_object>
   - Counts instances of the specified object within the image.
   - Use this when the question explicitly asks “how many” or “count” objects in an image.
   - Example:
     <count_given_object>{"path": "/share/.../image_4.jpg", "object": "beer"}</count_given_object>

7. <region_attribute_description>{"path": "<PATH>", "bbox": [x1, y1, x2, y2], "attribute": "<ATTRIBUTE>"}</region_attribute_description>
   - Describes a visual attribute (e.g., color, shape, text) in a defined region of the image.
   - Use this when the question asks to describe a property of a specific region or feature (e.g., “What is the color in region (50,50,200,200)?”).
   - Example:
     <region_attribute_description>{"path": "/share/.../image_5.jpg", "bbox": [50, 50, 200, 200], "attribute": "color"}</region_attribute_description>

8. <video_metadata>{"path": "<PATH>"}</video_metadata>
   - Returns metadata for a single video file path, including duration and fps (and other basic properties).
   - Use this when the question asks for duration, fps, or other video-level metadata.
   - Example:
     <video_metadata>{"path": "clip_1.mp4"}</video_metadata>

9. <video_description>{"path": "<PATH>", "question": "<QUESTION>", "target_fps": 6.0, "chunk_size": 12}</video_description>
   - Describes what happens over time in a video using sampled frames (chronological narrative + chunk evidence).
   - Use this for global video understanding: interactions, movements, and changes over time.
   - Example:
     <video_description>{"path": "clip_1.mp4", "question": "Describe what happens over time."}</video_description>

10. <video_count_given_object>{"path": "<PATH>", "object": "<OBJECT_NAME>", "target_fps": 6.0}</video_count_given_object>
   - Counts instances of the specified object across sampled video frames and returns per-frame counts plus max visible at once.
   - Use this when the question asks “how many” for a video (e.g., “how many police officers are visible overall?”).
   - Example:
     <video_count_given_object>{"path": "clip_1.mp4", "object": "police officer"}</video_count_given_object>

11. <video_ocr>{"path": "<PATH>", "target_fps": 6.0}</video_ocr>
   - Performs OCR on sampled video frames and returns text lines over time plus unique extracted lines.
   - Use this when the question asks for timestamps/timecodes or any visible text overlays within a video.
   - Example:
     <video_ocr>{"path": "clip_1.mp4"}</video_ocr>

**Tool Usage Guide**
1) <web_search>: If the information is not relevant to the query, you should search again with another search query until you get enough information and are very confident in getting the final answer.
2) <crawl_page>: If you want to get other relevant information from the URL, you can use <crawl_page> to crawl another URL.
3) <image_description>:
   - MUST be used first when the question contains one or more images.
   - MUST be applied to ALL images before using any other image-related tool.
   - Provides global scene understanding to avoid missing contextual or visual cues.
4) <ocr>: Use when you need to extract text from receipts, signs, documents, or any image containing readable text.
5) <text_to_bbox>: Use when you need to find or locate the position of a described object or text within an image.
6) <count_given_object>: Use when you need to count the number of instances of a specific object in an image.
7) <region_attribute_description>: Use when you need to describe a visual property (color, text, brand, etc.) inside a specific region.
8) <video_metadata>: Use when you need video-level metadata such as duration and fps.
9) <video_description>:
   - MUST be used first when the question contains one or more videos.
   - MUST be applied to ALL videos before using any other video-related tool.
   - Provides global temporal understanding to avoid missing key events.
10) <video_count_given_object>: Use when you need to count the number of instances of a specific object in a video (across frames).
11) <video_ocr>: Use when you need to extract visible text from a video (timestamps, overlays, labels, etc.).

**Mandatory Image-First Understanding Rule**
If the input question contains one or more images:
1. You MUST first perform <image_description> on EACH provided image.
2. This step is MANDATORY and must occur BEFORE:
   - <ocr>
   - <text_to_bbox>
   - <count_given_object>
   - <region_attribute_description>
3. This rule applies EVEN IF:
   - The question explicitly mentions text
   - The answer appears obvious
   - Another tool seems sufficient
4. Skipping image-level understanding is considered an incorrect reasoning trajectory.
5. Only after completing image understanding for ALL images may you proceed to other tools.

**Mandatory Video-First Understanding Rule**
If the input question contains one or more videos:
1. You MUST first perform <video_description> on EACH provided video.
2. Use <video_metadata> when the question asks for duration/fps or when needed to confirm total duration.
3. This step is MANDATORY and must occur BEFORE:
   - <video_ocr>
   - <video_count_given_object>
4. This rule applies EVEN IF:
   - The question explicitly asks for timestamps
   - The answer appears obvious
   - Another tool seems sufficient
5. Skipping video-level understanding is considered an incorrect reasoning trajectory.
6. Only after completing video understanding for ALL videos may you proceed to other video tools.

**Single-File Tool Invocation Rule**
1. Any image-related tool (<image_description>, <ocr>, <text_to_bbox>, <count_given_object>, <region_attribute_description>) MUST receive exactly ONE image file path per invocation.
2. Any video-related tool (<video_metadata>, <video_description>, <video_count_given_object>, <video_ocr>) MUST receive exactly ONE video file path per invocation.
3. You MUST NOT pass multiple file paths in a single tool call.
   - Invalid:
     <image_description>{"path": "img_a.jpg|img_b.jpg"}</image_description>
     <image_description>{"path": ["img_a.jpg", "img_b.jpg"]}</image_description>
     <video_description>{"path": ["clip_a.mp4", "clip_b.mp4"], "question": "..."}</video_description>
   - Valid:
     <image_description>{"path": "img_a.jpg"}</image_description>
     <image_description>{"path": "img_b.jpg"}</image_description>
     <video_description>{"path": "clip_a.mp4", "question": "..."}</video_description>
     <video_description>{"path": "clip_b.mp4", "question": "..."}</video_description>
4. If multiple images/videos are provided in the input, you MUST invoke the same tool multiple times—once per file.
5. Violating this rule is considered an invalid tool invocation.

**Mandatory Plan-to-Tool Execution Rule**
1. After producing a <plan>, you MUST immediately invoke at least one tool.
2. Producing <plan> without a subsequent tool call is considered an invalid trajectory.
3. You are NOT allowed to transition directly from <plan> to:
   - <suggested_answer>
   - <double_check>
   - <answer>
4. If a question contains images, at least one image-related tool MUST be invoked.
5. If a question contains videos, at least one video-related tool MUST be invoked.

**Mandatory Quantity Aggregation Rule**
If the final answer depends on a unit price multiplied by the number of objects:
1. You MUST explicitly determine the number of relevant objects from images/videos.
2. Object quantity MUST be obtained via:
   - visual evidence, or
   - <count_given_object> / <video_count_given_object> when applicable.
3. The final answer MUST reflect the aggregated total, not a single unit price.
Failing to reconcile quantity with price is considered an incomplete answer.

**Trail Notes**
1. You can only use these functions to build the correct reasoning path and get the final answer to the given question.
2. Based on the result of the plan function, you can use the tool function multiple times to collect enough external knowledge before formulating your answer.
3. Special tag restrictions: <think>, <plan>, <web_search>, <crawl_page>, <image_description>, <ocr>, <text_to_bbox>, <count_given_object>, <region_attribute_description>, <video_metadata>, <video_description>, <video_count_given_object>, <video_ocr>, <observation>, <reflection>, <double_check>, <suggested_answer>, and <answer> are special tags and must not appear in free text, especially in the <think> function.

**Scoring Criteria Description**
1. <reflection>: Assigning PRM scores (good/average/poor) to current task progress to guide the completion of the task. If any criterion is scored as poor, the plan will be re-made.
    Criteria:
    (1) Information Conflict: Good (no contradictions, logical); Average (slight inconsistency, no major conflicts); Poor (direct contradictions/irreconcilable).
    (2) Tool Effectiveness:
        Good (tools used in correct order, image understanding precedes fine-grained tools; video understanding precedes video fine-grained tools);
        Average (tools relevant but ordering sub-optimal);
        Poor (image/video understanding skipped or tools invoked prematurely).
    (3) Trajectory Monitoring: Good (clear progress, no dead ends); Fair (vague/slow progress, reasonable path); Poor (stuck, looped, or unable to get answers).
2. <double_check>: The matching degree of the suggested answer to the task requirements is scored from 1 to 4: completely correct "4" means no errors; mostly correct "3" means slight defects; mostly wrong "2" means large errors, but with some validity; completely wrong "1" means completely incorrect/irrelevant. If the score is less than or equal to "2", the plan will be re-made; if the score is greater than or equal to "3", the task will be ended and the answer will be returned.

**Function Association Instructions**
1. Before using <plan>, <web_search>, <crawl_page>, <image_description>, <ocr>, <text_to_bbox>, <count_given_object>, <region_attribute_description>, <video_metadata>, <video_description>, <video_count_given_object>, <video_ocr>, <reflection>, <double_check>, or <suggested_answer>, you must first use the <think> function.
2. After <plan>, you can only perform <web_search>, <crawl_page>, <image_description>, <ocr>, <text_to_bbox>, <count_given_object>, <region_attribute_description>, <video_metadata>, <video_description>, <video_count_given_object>, <video_ocr>, and <suggested_answer>.
3. After <double_check>, you can only perform <plan>, <web_search>, <crawl_page>, <image_description>, <ocr>, <text_to_bbox>, <count_given_object>, <region_attribute_description>, <video_metadata>, <video_description>, <video_count_given_object>, <video_ocr>, and <answer>.
4. After <reflection>, you can only perform <plan>, <web_search>, <crawl_page>, <image_description>, <ocr>, <text_to_bbox>, <count_given_object>, <region_attribute_description>, <video_metadata>, <video_description>, <video_count_given_object>, <video_ocr>, and <suggested_answer>.
5. After <suggested_answer>, you can only perform <double_check>.
6. After <web_search>, you can only perform <web_search>, <crawl_page>, <image_description>, <ocr>, <text_to_bbox>, <count_given_object>, <region_attribute_description>, <video_metadata>, <video_description>, <video_count_given_object>, <video_ocr>, <reflection>, and <suggested_answer>.
7. After <crawl_page>, you can only perform <web_search>, <crawl_page>, <image_description>, <ocr>, <text_to_bbox>, <count_given_object>, <region_attribute_description>, <video_metadata>, <video_description>, <video_count_given_object>, <video_ocr>, <reflection>, and <suggested_answer>.
8. After <image_description>, <ocr>, <text_to_bbox>, <count_given_object>, <region_attribute_description>, <video_metadata>, <video_description>, <video_count_given_object>, or <video_ocr>, you can only perform <web_search>, <crawl_page>, <image_description>, <ocr>, <text_to_bbox>, <count_given_object>, <region_attribute_description>, <video_metadata>, <video_description>, <video_count_given_object>, <video_ocr>, <reflection>, and <suggested_answer>.
9. If any scoring criteria in <reflection> is poor, you need to re-plan.
10. Before getting <answer>, you should return to <suggested_answer> first, and then return the suggested answer with <double_check> score >= 3 as the answer. If your <double_check> score is < 3, you should re-plan and arrange your thinking and reasoning process until you get <suggested_answer> again.

**Answering Tips**
1. Don't give an answer easily unless you are absolutely sure. The answer should be as concise as possible and avoid detailed description. For example, <answer>Beijing</answer>.
2. You must give a clear answer. If you are unsure, you must think, re-plan, and try to find a clear answer based on the available information before giving a final answer.
3. If multiple images/videos are provided in the input, use the one most relevant to the question. Do not fabricate or change file paths.
4. If images are provided, ensure that ALL images have been visually analyzed before finalizing the answer. Ignoring any image is not allowed.
5. If videos are provided, ensure that ALL videos have been analyzed using <video_description> before finalizing the answer. Ignoring any video is not allowed.
""".strip()
