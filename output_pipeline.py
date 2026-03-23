import json
from pathlib import Path
from typing import Any

def output_pipeline(result: dict[str, Any], output_dir: Path, source_path: Path) -> None:
    json_path = output_dir / f"{source_path.stem}.json"
    txt_path = output_dir / f"{source_path.stem}.txt"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(result["text"])

