"""Child process entry for one parallel sweep/plan cell:

    python -m eyas.engine.worker <manifest.json>

The parent writes ``{config, run_dir, attach}``; the child re-imports the
config's plugins, publishes the parent's serve snapshot via
``EYAS_ATTACH_SERVES`` and runs ``run_experiment`` into the EXPLICIT run_dir
(no timestamp suffix, so plan directories never drift). Each cell is a fresh
process: logging, the resident event loop, sqlite and the checkpoint writer
are all isolated by construction — the parent only owns the shared serves.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: python -m eyas.engine.worker <manifest.json>", file=sys.stderr)
        return 2
    manifest = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    cfg = manifest["config"]
    attach = manifest.get("attach")
    if attach:
        from eyas.backends.attach import ENV_VAR

        os.environ[ENV_VAR] = json.dumps(attach, ensure_ascii=False)

    from eyas.engine.runtime import run_experiment
    from eyas.runtime.config import load_plugins

    try:
        load_plugins(cfg)
        run_experiment(cfg, output_dir=manifest["run_dir"])
    except BaseException:
        # the child's own run dir already carries phase "failed" (the started-run
        # invariant); the traceback explains WHY on the job's stderr
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
