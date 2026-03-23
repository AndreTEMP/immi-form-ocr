########################################################################################
# Point of this file is to hold all the processing logic and dependencies related to OCR
########################################################################################

from __future__ import annotations

import os
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
from typing import Any
import cv2
from paddleocr import PaddleOCR
import numpy as np

# Change language as needed.
OCR_LANG = "en"

# PaddleOCR local instance
ocr = PaddleOCR(
    lang=OCR_LANG,
    device="cpu",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)

def ocr_pipeline(img: np.ndarray) -> dict[str, Any]:
    """
    Run PaddleOCR and normalize output.
    """
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = ocr.predict(input=rgb_img)

    lines = []
    full_text_parts = []

    for page in result:
        page_data = page.json if hasattr(page, "json") else page

        if isinstance(page_data, str):
            page_data = json.loads(page_data)

        # PaddleOCR result is nested under "res"
        if isinstance(page_data, dict) and "res" in page_data:
            page_data = page_data["res"]

        if not isinstance(page_data, dict):
            continue

        rec_texts = page_data.get("rec_texts", [])
        rec_scores = page_data.get("rec_scores", [])
        rec_polys = page_data.get("rec_polys", [])

        for i, text in enumerate(rec_texts):
            score = float(rec_scores[i]) if i < len(rec_scores) else None

            poly = None
            if i < len(rec_polys):
                poly_item = rec_polys[i]
                poly = poly_item.tolist() if hasattr(poly_item, "tolist") else poly_item

            lines.append({
                "text": str(text),
                "score": score,
                "polygon": poly,
            })

            if text:
                full_text_parts.append(str(text))

    return {
        "text": "\n".join(full_text_parts),
        "lines": lines,
    }
