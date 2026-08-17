from typing import Sequence, Tuple, Union, List
import requests

from agentlego.types import Annotated, ImageIO, Info
from ..base import BaseTool


class OCR(BaseTool):
    """A tool to recognize the optical characters on an image.

    NOTE:
    This implementation delegates OCR to a local PaddleOCR HTTP service.
    """

    default_desc = 'This tool can recognize all text on the input image.'

    def __init__(self,
                 lang: Union[str, Sequence[str]] = 'en',
                 line_group_tolerance: int = -1,
                 device: Union[bool, str] = True,
                 toolmeta=None,
                 **kwargs):
        # lang / device kept ONLY for API compatibility
        super().__init__(toolmeta=toolmeta)
        self.line_group_tolerance = line_group_tolerance

        # PaddleOCR server endpoint
        self.ocr_endpoint = "http://0.0.0.0:9104/ocr"
        self.timeout = 30  # seconds

    def setup(self):
        # No heavy model loading here
        # PaddleOCR lives in a separate service
        pass

    def apply(
        self,
        image: ImageIO,
    ) -> Annotated[str,
                   Info('OCR results, include bbox in x1, y1, x2, y2 format '
                        'and the recognized text.')]:
        # We must send IMAGE PATH (not array) to PaddleOCR service
        # image_path = image
        # if image_path is None:
        #     raise ValueError("OCR requires image path, not in-memory image")

        if hasattr(image, 'to_path'):
            image_path = image.to_path()  # <-- this ensures we get a file path
        else:
            raise ValueError("OCR requires an ImageIO object that can provide a path")


        resp = requests.post(
            self.ocr_endpoint,
            json={"image_path": image_path},
            timeout=self.timeout,
        )

        if resp.status_code != 200:
            raise RuntimeError(
                f"PaddleOCR server error {resp.status_code}: {resp.text}"
            )

        data = resp.json()
        items = data.get("results", [])

        # Convert to [(bbox, text)] format
        results: List[Tuple[Tuple[int, int, int, int], str]] = [
            ((item["bbox"][0], item["bbox"][1],
              item["bbox"][2], item["bbox"][3]),
             item["text"])
            for item in items
        ]

        # --------------------------------------------------
        # Line grouping (same logic as original EasyOCR code)
        # --------------------------------------------------
        if self.line_group_tolerance >= 0:
            results.sort(key=lambda x: x[0][1])  # sort by y1

            groups = []
            group = []

            for item in results:
                if not group:
                    group.append(item)
                    continue

                if abs(item[0][1] - group[-1][0][1]) <= self.line_group_tolerance:
                    group.append(item)
                else:
                    groups.append(group)
                    group = [item]

            groups.append(group)

            merged = []
            for group in groups:
                line = sorted(group, key=lambda x: x[0][0])  # sort by x1
                bboxes = [item[0] for item in line]
                text = ' '.join(item[1] for item in line)
                merged.append((self.extract_bbox(bboxes), text))

            results = merged

        # --------------------------------------------------
        # Format output EXACTLY like original OCR tool
        # --------------------------------------------------
        outputs = [
            f"({x1}, {y1}, {x2}, {y2}) {text}"
            for (x1, y1, x2, y2), text in results
        ]

        return "\n".join(outputs)

    @staticmethod
    def extract_bbox(bboxes) -> Tuple[int, int, int, int]:
        xs = [b[0] for b in bboxes] + [b[2] for b in bboxes]
        ys = [b[1] for b in bboxes] + [b[3] for b in bboxes]
        return min(xs), min(ys), max(xs), max(ys)

