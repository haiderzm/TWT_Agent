# qwen3vl_video_server.py
import base64
import io
from typing import List, Optional

from fastapi import FastAPI
from pydantic import BaseModel
from PIL import Image
from openai import OpenAI

# =========================
# Config
# =========================
QWEN3_BASE_URL = "http://localhost:10003/v1"
QWEN3_API_KEY = "EMPTY"
QWEN3_MODEL = "Qwen3-VL-8B-Instruct"
PORT = 9106

client = OpenAI(
    base_url=QWEN3_BASE_URL,
    api_key=QWEN3_API_KEY,
    timeout=180,
)

app = FastAPI(title="Qwen3-VL Video Server", version="1.0")


class GenerateRequest(BaseModel):
    prompt: str
    images: List[str]          # base64 encoded frames/images
    max_new_tokens: Optional[int] = 256


class GenerateResponse(BaseModel):
    text: str


def normalize_b64_image(b64: str, max_side: int = 896) -> str:
    raw = base64.b64decode(b64)
    img = Image.open(io.BytesIO(raw)).convert("RGB")

    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        img = img.resize((int(w * scale), int(h * scale)), Image.BICUBIC)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


@app.post("/v1/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    content = [{"type": "text", "text": req.prompt}]

    for b64 in req.images:
        resized_b64 = normalize_b64_image(b64, max_side=896)
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{resized_b64}"
            },
        })

    resp = client.chat.completions.create(
        model=QWEN3_MODEL,
        messages=[
            {
                "role": "user",
                "content": content,
            }
        ],
        max_tokens=req.max_new_tokens or 256,
        temperature=0,
    )

    return GenerateResponse(
        text=resp.choices[0].message.content.strip()
    )