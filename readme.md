# TWT

This repository contains the implementation and environment setup for **TWT**, including training, inference, evaluation, tool servers, PaddleOCR, media analysis, and multimodal model serving.

## 1. Main TWT Environment

Create and activate the main environment:

```bash
conda create -n twt python=3.10.14 -y
conda activate twt
```

Install the base dependencies:

```bash
pip install setuptools==78.1.1
pip install latex2sympy2==1.5.4
pip install antlr4-python3-runtime==4.9.3
pip install psutil==7.0.0
pip install selenium==4.32.0
pip install openapi-pydantic==0.5.1
```

Install CUDA 12.4:

```bash
conda install -c nvidia/label/cuda-12.4.0 cuda-toolkit -y
```

Install PyTorch with CUDA 12.4 support:

```bash
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu124
```

Install FlashAttention:

```bash
pip install flash-attn==2.7.4.post1 \
    --no-build-isolation \
    --no-cache-dir
```

## 2. Install VERL Dependencies

From the repository root:

```bash
cd verl
pip install -r requirements.txt
```

Install NVIDIA Apex:

```bash
git clone https://github.com/NVIDIA/apex.git
cd apex

pip install -v \
    --disable-pip-version-check \
    --no-cache-dir \
    --no-build-isolation \
    --config-settings "--build-option=--cpp_ext" \
    --config-settings "--build-option=--cuda_ext" \
    ./
```

Return to the VERL directory and install the SGLang dependencies:

```bash
cd ../verl
pip install -r requirements_sglang.txt
pip install xgrammar==0.1.18
```

## 3. Install OpenMMLab Dependencies

```bash
pip install mmengine==0.10.7

pip install mmcv==2.1.0 \
    --no-build-isolation \
    -f https://download.openmmlab.com/mmcv/dist/cu124/torch2.6/index.html

pip install mmdet==3.3.0
pip install mmpretrain==1.2.0
```

## 4. PaddleOCR Environment

Create a separate environment for PaddleOCR and related services:

```bash
conda create -n paddleocr_srv python=3.10.19 -y
conda activate paddleocr_srv
```

Install PaddlePaddle from the official CPU package index:

```bash
python -m pip install paddlepaddle==3.2.0 \
    -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
```

Alternatively, install PaddlePaddle from local wheels:

```bash
pip install --no-index \
    --find-links ~/paddle_wheels \
    paddlepaddle==3.2.0
```

Install the server dependencies:

```bash
pip install paddleocr==3.3.2
pip install uvicorn==0.40.0
pip install fastapi==0.128.0
```

## 5. Tool Server Management

The tool-server management script supports `status`, `start`, and `stop`.

Check the status of all tool servers:

```bash
bash ./TWT/tool_servers/web_server/start_servers_agentlego.sh status
```

Start all tool servers:

```bash
bash ./TWT/tool_servers/web_server/start_servers_agentlego.sh start
```

Stop all tool servers:

```bash
bash ./TWT/tool_servers/web_server/start_servers_agentlego.sh stop
```

Check the PaddleOCR server status:

```bash
bash ./TWT/evaluation/web_agent/run_paddle_ocr_server.sh status
```

Check the media-analysis server status:

```bash
bash ./TWT/evaluation/web_agent/run_media_analysis_server.sh status
```

## 6. Launch Qwen3-VL-8B-Instruct for Tool Use

Serve `Qwen3-VL-8B-Instruct` with vLLM:

```bash
vllm serve Qwen3-VL-8B-Instruct \
    --host 0.0.0.0 \
    --port 10003 \
    --trust-remote-code \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.80
```

The model is exposed on port `10003` and is used by the multimodal tools.

## 7. Launch the Qwen Video Server

Activate the main environment:

```bash
conda activate twt
```

Start the video-analysis server:

```bash
uvicorn qwen3vl_video_server:app \
    --host 0.0.0.0 \
    --port 9106 \
    --workers 1
```

## 8. Launch the Evaluation Judge

Install the required vLLM version if it is not already installed:

```bash
pip install vllm==0.8.5
```

Launch the Qwen judge:

```bash
bash ./TWT/evaluation/web_agent/run_qwen_judge_sum.sh
```

## 9. Launch the Inference Model

Launch the Qwen inference model:

```bash
bash ./TWT/evaluation/web_agent/run_qwen.sh
```

## 10. Training

Activate the main environment:

```bash
conda activate twt
```

Launch GRPO training:

```bash
bash ./TWT/train/rl/train_grpo.sh
```

Launch Multi-GRPO training:

```bash
bash ./TWT/train/rl/train_multi_grpo.sh
```

Launch TW-GRPO training:

```bash
bash ./TWT/train/rl/train_multi_traj_grpo.sh
```

## 11. Evaluation

```bash
bash ./TWT/train/evaluation/inference_twt_agent.py --infile ../data_queries.json --outfile ./results/twt_output.jsonl
```

## 12. Recommended Startup Order

A typical startup sequence is:

1. Activate the PaddleOCR environment.
2. Start the tool servers.
3. Launch the Qwen3-VL tool model.
4. Launch the video-analysis server if video tools are required.
5. Activate the main TWT environment.
6. Launch the inference model.
7. Launch the evaluation judge.
8. Start training or evaluation.

## 13. Environment Summary

| Environment | Purpose |
|---|---|
| `twt` | Main training, inference, evaluation, and model-serving environment |
| `paddleocr_srv` | PaddleOCR and media-analysis services |

