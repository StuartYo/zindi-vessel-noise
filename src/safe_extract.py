"""Extract a downloaded zip into a dedicated folder: reject absolute paths / '..',
only allow .wav members, verify each WAV against the published per-clip SHA256 list."""
import sys, zipfile, hashlib, pathlib
zpath, outdir, sumfile = map(pathlib.Path, sys.argv[1:4])
sums = {}
for line in sumfile.read_text().splitlines():
    h, name = line.split(None, 1)
    sums[name.strip().lstrip("*")] = h
outdir.mkdir(parents=True, exist_ok=True)
ok = bad = 0
with zipfile.ZipFile(zpath) as z:
    for m in z.infolist():
        n = m.filename
        if m.is_dir():
            continue
        p = pathlib.PurePosixPath(n)
        if p.is_absolute() or ".." in p.parts or p.suffix.lower() != ".wav":
            print("SKIP", n); continue
        target = outdir.joinpath(*p.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        with z.open(m) as src, open(target, "wb") as dst:
            while True:
                b = src.read(1 << 20)
                if not b: break
                h.update(b); dst.write(b)
        key = next((k for k in sums if n.endswith(k) or k.endswith(n)), None)
        if key and sums[key] == h.hexdigest(): ok += 1
        else: bad += 1; print("HASH MISMATCH/UNLISTED", n)
print("verified", ok, "bad", bad)
