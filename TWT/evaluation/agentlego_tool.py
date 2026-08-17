#!/usr/bin/env python
# coding=utf-8
import os, json, re, logging, requests
from typing import Optional, List, Dict, Any

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s",
)

SERVER_HOST = os.getenv("SERVER_HOST", "10.127.30.114")
AGENTLEGO_TOOL_PORT = os.getenv("AGENTLEGO_TOOL_PORT", "9103")
DEFAULT_URL = f"http://{SERVER_HOST}:{AGENTLEGO_TOOL_PORT}/run"


DATASET_ROOTS = {
    "GTA": "../data/GTA/image",
    "GAIA": "../data/gaia/files",
    "AGENTX": "../data/Agent-X/files",
}

def parse_agentlego_query(tool: str, query: str) -> Dict[str, Any]:
    """
    Extract base filename + tool args from a natural-language query.

    Expected that the agent provides only the filename (e.g., image_1.jpg).
    No path hallucination fixing is performed here.
    """
    cleaned = str(query).strip().replace("\n", " ").replace("\r", " ")
    payload: Dict[str, Any] = {}

    # --- extract a filename (image_1.jpg etc.) ---
    # Matches things like: image_1.jpg, foo-bar.png, abc_123.jpeg
    file_pattern = r"\b([A-Za-z0-9._-]+\.(?:png|jpg|jpeg))\b"
    mfile = re.search(file_pattern, cleaned, flags=re.IGNORECASE)
    filename = mfile.group(1) if mfile else ""

    # Store just the filename for now; AgentLegoTool() will prepend dataset root
    payload["path"] = filename

    # --- tool-specific extractions ---
    if tool == "text_to_bbox":
        m = re.search(r"\b(?:find|detect|locate|where is)\s+([a-zA-Z0-9_ ]+)", cleaned)
        payload["text"] = m.group(1).strip() if m else "object"

    elif tool == "count_given_object":
        m = re.search(r"\b(?:count|how many)\s+([a-zA-Z0-9_ ]+)", cleaned)
        payload["object"] = m.group(1).strip() if m else "object"

    elif tool == "region_attribute_description":
        m = re.search(r"\(?\s*(\d+)[, ]+(\d+)[, ]+(\d+)[, ]+(\d+)\s*\)?", cleaned)
        payload["bbox"] = [int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))] if m else [50, 50, 200, 200]

        m2 = re.search(r"\b(?:attribute|describe|color|shape)\b", cleaned, flags=re.IGNORECASE)
        payload["attribute"] = m2.group(0).lower() if m2 else "color"

    return payload

def AgentLegoTool(
    tool: str,
    query: str,
    task: str = "",
    dataset: str = "GTA",
    api_url: str = DEFAULT_URL,
    timeout: int = 180,
) -> str:
    """
    Client wrapper for AgentLego Tool Server.

    The agent provides only a base filename; we prepend the dataset root:
      - GTA  -> .../GTA/image/<filename>
      - GAIA -> .../gaia/files/<filename>
    """
    try:
        # dataset root lookup
        ds = (dataset or "GTA").upper()
        if ds not in DATASET_ROOTS:
            raise ValueError(f"Unknown dataset '{dataset}'. Use one of: {list(DATASET_ROOTS.keys())}")

        tool_l = (tool or "").strip().lower()
        # ✅ SPECIAL CASE: python_interpreter expects {"code": "..."} (or {"path": "..."} / {"eval": "..."})
        if tool_l == "python_interpreter":
            raw = (query or "").strip()

            # If caller already sent JSON, keep it; else wrap as {"code": raw}
            try:
                payload = json.loads(raw)
                if not isinstance(payload, dict):
                    payload = {"code": raw}
            except Exception:
                payload = {"code": raw}

            body = {"tool": tool_l, "query": json.dumps(payload), "task": task}
            headers = {"Content-Type": "application/json"}

            response = requests.post(api_url, headers=headers, json=body, timeout=timeout)
            if response.status_code != 200:
                return f"[AgentLegoTool Error] HTTP {response.status_code}: {response.text[:200]}"

            result = response.json()
            return result.get("output", "") if result.get("success") else f"[AgentLegoTool Error] {result.get('error_message','Unknown error')}"


        # If query is structured JSON, use it; else parse natural text
        try:
            payload = json.loads(query)
            if not isinstance(payload, dict):
                raise ValueError
        except Exception:
            payload = parse_agentlego_query(tool, query)

        # Expect payload["path"] to be just a filename; prepend dataset root
        img = payload.get("path") or payload.get("img") or payload.get("path") or ""
        img = str(img).strip()

        # If caller already passed an absolute path, keep it; otherwise prepend dataset root
        if img and not os.path.isabs(img):
            payload["path"] = os.path.join(DATASET_ROOTS[ds], img)
        else:
            payload["path"] = img

        body = {"tool": tool, "query": json.dumps(payload), "task": task}
        headers = {"Content-Type": "application/json"}

        logger.info(f"[AgentLegoTool] Sending {tool} request to {api_url} | dataset={ds}")
        response = requests.post(api_url, headers=headers, json=body, timeout=timeout)

        if response.status_code != 200:
            msg = f"[AgentLegoTool Error] HTTP {response.status_code}: {response.text[:200]}"
            logger.warning(msg)
            return msg

        result = response.json()
        if result.get("success"):
            return result.get("output", "")
        else:
            err = result.get("error_message", "Unknown error")
            logger.warning(f"[AgentLegoTool] Server returned error: {err}")
            return f"[AgentLegoTool Error] {err}"

    except Exception as e:
        logger.error(f"[AgentLegoTool Exception] {e}", exc_info=True)
        return f"[AgentLegoTool Exception] {str(e)}"
