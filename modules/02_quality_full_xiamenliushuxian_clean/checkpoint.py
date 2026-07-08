"""Checkpoint / resume machinery.

Each stage appends its output to a JSONL the moment it finishes.
On restart we pre-load those files into a dict keyed by row id,
so per-row seeding is O(1) and nodes can short-circuit.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional


def iter_jsonl(path: str):
    """Yield dicts from a JSONL file (robust to missing file)."""
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _load_latest_rows_by_id(path: str, id_key: str = "id") -> Dict[str, Dict[str, Any]]:
    """Load the last row per id from a JSONL (append-only; last write wins)."""
    out: Dict[str, Dict[str, Any]] = {}
    for r in iter_jsonl(path):
        rid = r.get(id_key) or r.get("row_id") or r.get("cot_id")
        if rid:
            out[str(rid)] = r
    return out


def ensure_parent_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


class ResumeIndex:
    """Pre-indexed on-disk state so per-row seeding is a dict lookup."""

    def __init__(self, ckpt_paths: Dict[str, str], id_key: str = "id") -> None:
        """Args:
            ckpt_paths:  {stage_key: jsonl_path, ...}
            id_key:      field name used as row identifier.
        """
        self._id_key = id_key
        self._index: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for stage, path in ckpt_paths.items():
            self._index[stage] = _load_latest_rows_by_id(path, id_key)

    # --- public helpers ------------------------------------------------------

    def has(self, stage: str, rid: str) -> bool:
        return rid in self._index.get(stage, {})

    def get(self, stage: str, rid: str) -> Optional[Dict[str, Any]]:
        return self._index.get(stage, {}).get(rid)

    def is_fully_done(self, rid: str, terminal_stage: str) -> bool:
        """True if the row reached terminal_stage in a prior run."""
        if not rid:
            return False
        return self.has(terminal_stage, rid)

    def seed_state(
        self,
        rid: str,
        state: Dict[str, Any],
        stage_keys: list,
        seed_map: Optional[Dict[str, callable]] = None,
    ) -> str:
        """Mutate *state* with prior progress.  Returns last-completed stage.

        Args:
            stage_keys: ordered list of stage names, e.g. ["stage1","stage2",...]
            seed_map:   optional {stage: callable(stored_row, state)} for
                        custom field mapping.  Defaults to copying every key
                        that starts with ``{stage}_`` from the checkpoint row.
        """
        last = "(fresh)"
        for sk in stage_keys:
            stored = self.get(sk, rid)
            if stored is None:
                continue
            if seed_map and sk in seed_map:
                seed_map[sk](stored, state)
            else:
                # Default: copy every {stage}_* field from checkpoint into state
                prefix = f"{sk}_"
                for k, v in stored.items():
                    if k.startswith(prefix):
                        state[k] = v
            last = sk
        return last
