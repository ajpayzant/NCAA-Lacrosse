"""Copy ncaa.com raw JSON (data/raw) into the archive as one gzip per file (archive/raw/ncaa/...), logging each in
archive/manifest_ncaa.jsonl. Idempotent: files already packed with the same sha1 are skipped. data/raw stays as the
apps' working cache."""
import gzip, hashlib, json
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
SRC, DST = ROOT / "data" / "raw", ROOT / "archive" / "raw" / "ncaa"
MAN = ROOT / "archive" / "manifest_ncaa.jsonl"
have = {}
if MAN.exists():
    for l in MAN.read_text(encoding="utf-8").splitlines():
        r = json.loads(l); have[r["path"]] = r["sha1"]
n = 0
with MAN.open("a", encoding="utf-8") as log:
    for f in sorted(SRC.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(SRC).as_posix()
        b = f.read_bytes()
        h = hashlib.sha1(b).hexdigest()
        if have.get(rel) == h:
            continue
        out = DST / (rel + ".gz")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(gzip.compress(b, 6))
        log.write(json.dumps(dict(path=rel, sha1=h, bytes=len(b), packed_at=pd.Timestamp.now(tz="UTC").isoformat())) + "\n")
        n += 1
print(n, "files packed")
