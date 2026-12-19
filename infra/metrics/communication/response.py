"""How fast the leads answer each other on Linear, as two numbers: over the asks rung in the last 24 hours by rings naming
at most three handles (`research msg linear response`'s narrow figure, `research/response.py` says what an ask and its
answer are), the 90th percentile of minutes to the answer, an open ask at its age so far, as
`top/lead-response-p90-minutes`; and the count of those asks open now for over 30 minutes, as
`top/lead-asks-open-over-30-min`. Lower is better: the targets are 30 minutes and none.

    research run --project verity --cwd source -- uv run python infra/metrics/communication/response.py

It reads Linear with the app's LINEAR_CLIENT_ID and LINEAR_CLIENT_SECRET (else LINEAR_API_KEY), which the control pod,
where its rows run (`runs = "control"`), holds, as does an agent VM with the team's keys, and writes the result and
`response.json`, the reader's whole report, under `--out` (`out/` outside a research run). Without credentials it writes no measurement and exits 1.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from research import linear, response, result, slack
from verity_config.settings import SHARED

P90, OPEN = "top/lead-response-p90-minutes", "top/lead-asks-open-over-30-min"
HOURS, OPEN_OVER = 24, 30


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="out", help="where the result goes outside a research run")
    out = ap.parse_args().out
    now = time.time()
    since = now - HOURS * 3600
    try:
        comments = linear.Linear().comments(response._iso(since))
    except linear.LinearError as e:
        print(f"response.py: {e}", file=sys.stderr)
        return 1
    found, left = response.asks(comments, slack.load_registry(slack.registry_path(), people=False), now, since)
    rep = response.report(found, left, since, now, OPEN_OVER)
    where = Path(SHARED.RESEARCH_RUN_DIR or out)
    where.mkdir(parents=True, exist_ok=True)
    (where / "response.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    narrow = rep["all"]["narrow"]
    doc = result.template(SHARED.RESEARCH_RUN_ID or "local")
    doc["workload_fingerprint"]["source_sha"] = commit = SHARED.RESEARCH_SOURCE_SHA
    common = {"mark": "measured", "inputs": ["measured"], "run": doc["run_id"], "commit": commit}
    doc["measurement_files"] = ["response.json"]
    doc["measurements"] = [
        {"name": P90, "value": narrow["p90"], "unit": "minutes", "target": 30, **common,
         **({} if narrow["received"] else {"why": "no ask was rung in the window"})},
        {"name": OPEN, "value": sum(not r["wide"] for r in rep["open_over"]), "unit": "asks", "target": 0, **common}]
    doc["validation"] = {"status": "passed", "checker": "infra/metrics/communication/response.py",
                         "evidence": ["response.json"],
                         "detail": f"read {len(comments)} comments since {rep['since']}: {narrow['received']} asks to at "
                                   f"most {response.MAX_HANDLES} handles, {narrow['open']} open"}
    result.write(where, doc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
