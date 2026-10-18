import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
"""Read the ten South African station parquet files, keep the 25 common bands
plus provenance, and cache them as one compact parquet file (data never enters git)."""
import glob
import pandas as pd
from common import SA_DIR, CACHE, SA_COLS

CACHE.mkdir(parents=True, exist_ok=True)
parts = []
for f in sorted(glob.glob(str(SA_DIR / "*.parquet"))):
    d = pd.read_parquet(f, columns=["site", "recorder", "t", "dur"] + SA_COLS)
    parts.append(d)
    print(f, len(d))
df = pd.concat(parts, ignore_index=True)
df["site_id"] = df["site"].str.extract(r"^(\d+)").astype(int)
df = df.sort_values(["site_id", "recorder", "t"]).reset_index(drop=True)
df.to_parquet(CACHE / "sa25.parquet", index=False)
print("rows", len(df))
