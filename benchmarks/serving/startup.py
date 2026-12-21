"""Optional vLLM startup observations. Never use log timings to qualify a serving trial."""
from __future__ import annotations

import math
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

_SECONDS = r"([0-9]{1,8}(?:\.[0-9]{1,12})?)"
_LOAD = re.compile(r"Model loading took [0-9.]+ GiB memory and " + _SECONDS + " seconds")
_INIT = re.compile(r"init engine \(profile, create kv cache, warmup model\) took " + _SECONDS + " s")
_CAPTURE = re.compile(r"Graph capturing finished in " + _SECONDS + " secs")
_TUNE = re.compile(r"Tuning flashinfer::trtllm_fp8_block_scale_moe:\s+100%[^\[]*\[(\d{2,4}):([0-5]\d)<")
_CACHE = re.compile(r"/([0-9a-f]{64})/autotune_configs\.json(?: \(\d+ new, \d+ from previous config\))?\s*$")
_CONFIGS = re.compile(r"\[Autotuner\]: (Loaded|Saved) ([0-9]{1,9}) configs (?:from|to) ")


def observations(lines: Iterable[str]) -> dict[str, Any]:
    """Maxima across observed log events. Captures and tuning occur inside initialization."""
    out: dict[str, Any] = {}
    keys = set()
    counts: dict[tuple[str, str], int] = {}
    for line in lines:
        if m := _INIT.search(line):
            if "engine_init_s" in out:
                return {}  # Multiple boots in one file cannot be attributed to one engine.
            out["engine_init_s"] = float(m[1])
        if "Using FlashInfer autotune cache file:" in line and (m := _CACHE.search(line)):
            keys.add(m[1])
        if (event := _CONFIGS.search(line)) and (path := _CACHE.search(line)):
            pair = path[1], event[1].lower()
            counts[pair] = max(counts.get(pair, 0), int(event[2]))
        if m := _LOAD.search(line):
            out["model_load_max_s"] = max(out.get("model_load_max_s", 0), float(m[1]))
        if m := _CAPTURE.search(line):
            out["graph_capture_max_s"] = max(out.get("graph_capture_max_s", 0), float(m[1]))
        if m := _TUNE.search(line):
            elapsed = int(m[1]) * 60 + int(m[2])
            out["moe_tuning_max_s"] = max(out.get("moe_tuning_max_s", 0), elapsed)
    if len(keys) == 1:
        key = out["flashinfer_config_digest"] = keys.pop()
        for (digest, action), count in counts.items():
            if digest == key:
                out[f"flashinfer_configs_{action}_max"] = count
    return out


def engines(root: Path, arm: str, rows: Iterable[dict]) -> list[dict]:
    """One launch per engine, even when a session repeats its startup time on every pass."""
    times: dict[int, set[float]] = {}
    for row in rows:
        engine, seconds = row.get("engine"), row.get("startup_s")
        if type(engine) is not int or engine < 0:
            continue
        seen = times.setdefault(engine, set())
        if isinstance(seconds, (int, float)) and not isinstance(seconds, bool) and math.isfinite(seconds) and seconds >= 0:
            seen.add(seconds)
    result = []
    for engine, seen in times.items():
        entry: dict[str, Any] = {"engine": engine}
        if len(seen) == 1:
            entry["startup_s"] = seen.pop()
        log = root / arm / f"{arm}-{engine}.log"
        if log.exists():
            try:
                with log.open(encoding="utf-8", errors="replace") as stream:
                    entry.update(observations(stream))
            except OSError as error:
                entry["log_read_error"] = type(error).__name__
        result.append(entry)
    return result
