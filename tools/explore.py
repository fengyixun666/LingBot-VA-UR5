"""Build a standalone trial explorer. Run as python -m tools.explore."""
from dataclasses import asdict
import json
from pathlib import Path

from ur5_eval import load, summarize

ROOT = Path(__file__).resolve().parents[1]


def render() -> str:
    study = load()
    audited = summarize(study)
    # Each row is checked by the same loader used by the terminal report.
    bundle = asdict(study)
    bundle["outcome"] = audited["outcomes"]
    raw = json.dumps(bundle, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf-8")
    if template.count("{{TRIAL_DATA}}") != 1:
        raise ValueError("Invalid report template")
    return template.replace("{{TRIAL_DATA}}", raw)


if __name__ == "__main__":
    output = ROOT / "outputs" / "report.html"
    output.parent.mkdir(exist_ok=True)
    output.write_text(render(), encoding="utf-8")
    print(output.as_uri())
