import os
from typing import Dict, Any, List, Optional

import requests

class MediaAnalysis:
    AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".mp4"}

    def __init__(
        self,
        endpoint: str = "http://10.127.30.114:9105/analyze",
        timeout: int = 300,
    ):
        self.endpoint = endpoint
        self.timeout = timeout

    def run(self, file_path: str):
        if not os.path.exists(file_path):
            raise FileNotFoundError(file_path)

        ext = os.path.splitext(file_path)[1].lower()
        if ext not in self.AUDIO_EXTS:
            raise ValueError(f"Unsupported media type: {ext}")

        resp = requests.post(
            self.endpoint,
            json={"file_path": file_path},
            timeout=self.timeout,
        )

        if resp.status_code != 200:
            raise RuntimeError(
                f"MediaAnalysis server error {resp.status_code}: {resp.text}"
            )

        return resp.json()
