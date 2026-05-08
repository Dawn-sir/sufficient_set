from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Union


def to_serializable(payload: Any) -> Any:
    if isinstance(payload, dict):
        return {str(key): to_serializable(value) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [to_serializable(item) for item in payload]
    if isinstance(payload, Path):
        return str(payload)
    if hasattr(payload, "tolist"):
        return payload.tolist()
    if hasattr(payload, "item"):
        return payload.item()
    return payload


def load_json(path: Union[str, Path]) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(payload: Any, path: Union[str, Path]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(to_serializable(payload), handle, ensure_ascii=False, indent=2)
    return target


def write_jsonl(records: Iterable[Mapping[str, Any]], path: Union[str, Path]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(to_serializable(record), ensure_ascii=False))
            handle.write("\n")
    return target


def _csv_value(value: Any) -> Any:
    serializable = to_serializable(value)
    if serializable is None:
        return ""
    if isinstance(serializable, (dict, list)):
        return json.dumps(serializable, ensure_ascii=False)
    return serializable


def write_csv_rows(
    rows: Sequence[Mapping[str, Any]],
    path: Union[str, Path],
    fieldnames: Optional[Sequence[str]] = None,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    resolved_fieldnames: list[str] = list(fieldnames or [])
    if not resolved_fieldnames:
        seen: set[str] = set()
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    seen.add(key)
                    resolved_fieldnames.append(str(key))

    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=resolved_fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in resolved_fieldnames})
    return target


def load_csv_rows(path: Union[str, Path]) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [dict(row) for row in reader]


def iter_case_result_paths(root: Union[str, Path]) -> list[Path]:
    root_path = Path(root)
    return sorted(path for path in root_path.rglob("sobol_result.json") if path.parent.name.startswith("case_"))


def find_nearest_ancestor_with_file(
    start_dir: Union[str, Path],
    filename: str,
    stop_dir: Union[str, Path],
) -> Optional[Path]:
    current = Path(start_dir).resolve()
    stop = Path(stop_dir).resolve()
    for candidate in [current, *current.parents]:
        target = candidate / filename
        if target.is_file():
            return target
        if candidate == stop:
            break
    return None
