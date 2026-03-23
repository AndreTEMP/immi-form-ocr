from __future__ import annotations

from pathlib import Path
from typing import Any
import traceback
import numpy as np

from loading_pipeline import loading_pipeline
from preprocess_pipeline import preprocess_pipeline
from ocr_pipeline import ocr_pipeline
from classifier_pipeline import classifier_pipeline
from output_pipeline import output_pipeline

INPUT_DIR = Path("input_docs")
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

def process_file(path: Path) -> dict[str, Any]:
    page_images = loading_pipeline(path)

    pages = []
    full_text = []

    for i, img in enumerate(page_images, start=1):
        page_result = process_page(img, f"{path.stem}_page_{i}")
        pages.append(page_result)
        full_text.append(page_result["text"])

    output = {
        "source_file": str(path),
        "page_count": len(pages),
        "text": "\n\n".join(full_text),
        "pages": pages,
    }

    return output

def process_page(img: np.ndarray, page_id: str) -> dict[str, Any]:
    processed = preprocess_pipeline(img)

    # Save preprocessed page for debugging
    # debug_path = OUTPUT_DIR / f"{page_id}_preprocessed.png"
    # cv2.imwrite(str(debug_path), processed)

    paddle_result = ocr_pipeline(processed)

    final_text = paddle_result["text"]

    return {
        "page_id": page_id,
        "text": final_text,
        "lines": paddle_result["lines"],
    }


def main() -> None:
    files = list(INPUT_DIR.glob("*"))
    if not files:
        print(f"No files found in {INPUT_DIR.resolve()}")
        return

    for path in files:
        try:
            print(f"Processing: {path.name}")
            result = process_file(path)
            output_pipeline(result, OUTPUT_DIR, path)
            print(f"Done: {path.name}")
        except Exception as e:
            print(f"Failed: {path.name} -> {e}")
            traceback.print_exc()

if __name__ == "__main__":
    main()
