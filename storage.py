\
from __future__ import annotations
import json
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

def _safe(obj: Any):
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, (dict, list, str, int, float, bool)) or obj is None:
        return obj
    try:
        return obj.__dict__
    except Exception:
        return str(obj)

def save_decision(root: Path, payload: Dict[str, Any]) -> Path:
    d = root / "decisions"
    d.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    title = (payload.get("title", "decision") or "decision").strip()[:50].replace(" ", "_")
    path = d / f"{ts}__{title}.json"
    normalized = {k: _safe(v) for k, v in payload.items()}
    normalized["_saved_at"] = datetime.now().isoformat(timespec="seconds")
    path.write_text(json.dumps(normalized, ensure_ascii=False, indent=2), encoding="utf-8")
    return path

def list_decisions(root: Path) -> List[Path]:
    d = root / "decisions"
    if not d.exists():
        return []
    return sorted(list(d.glob("*.json")), reverse=True)

def load_decision(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))

def search_decisions(root: Path, query: str) -> List[Path]:
    query = (query or "").strip().lower()
    files = list_decisions(root)
    if not query:
        return files
    out = []
    for p in files:
        try:
            blob = p.read_text(encoding="utf-8").lower()
            if query in blob:
                out.append(p)
        except Exception:
            continue
    return out
