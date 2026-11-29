"""The Retention Copilot (Part D, task 5).

Canonical implementation lives in
src/part_d_support_copilot/retention_brief.py; this root module
re-exports build_brief so the copilot is runnable as `copilot.py`
from the repository root, as the brief's file list names it.

Run:
    python copilot.py        # briefs for all 15 priority subscribers
    python copilot.py TP00798  # brief for one subscriber
"""
import sys

from src.part_d_support_copilot.retention_brief import build_brief, run_briefs

__all__ = ["build_brief", "run_briefs"]

if __name__ == "__main__":
    if len(sys.argv) > 1:
        import json

        print(json.dumps(build_brief(sys.argv[1]), indent=2))
    else:
        run_briefs()
