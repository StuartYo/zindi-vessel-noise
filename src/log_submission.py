"""Record a submission file for reproducibility: SHA-256, config, prediction summary.
Appends one JSON line to reports/submissions.jsonl.

    python -I src/log_submission.py <submission.csv> --cfg v2a --note "what changed"
"""
import argparse, datetime, hashlib, json, pathlib
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file"); ap.add_argument("--cfg", required=True)
    ap.add_argument("--note", required=True, help="what changed and the question it answers")
    a = ap.parse_args()
    raw = pathlib.Path(a.file).read_bytes()
    sub = pd.read_csv(a.file)
    s = sub["share_added_vessel"].to_numpy()
    try:
        commit = (ROOT / ".git" / "HEAD").read_text().strip()
        if commit.startswith("ref:"):
            commit = (ROOT / ".git" / commit.split()[1]).read_text().strip()
    except OSError:
        commit = "?"
    rec = dict(time=datetime.datetime.now().isoformat(timespec="seconds"),
               file=pathlib.Path(a.file).name, sha256=hashlib.sha256(raw).hexdigest(),
               cfg=a.cfg, git_head=commit[:12], rows=len(sub),
               share_mean=round(float(s.mean()), 4),
               share_p10_50_90=[round(float(v), 4) for v in np.percentile(s, [10, 50, 90])],
               note=a.note)
    out = ROOT / "reports" / "submissions.jsonl"
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("logged", rec["file"], rec["sha256"][:12], rec["share_mean"])


if __name__ == "__main__":
    main()
