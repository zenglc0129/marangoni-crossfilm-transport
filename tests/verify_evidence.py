"""Verify the 42 archived tests and the hashes of the release files."""
from pathlib import Path
import csv
import hashlib

root = Path(__file__).resolve().parents[1]
with (root / "data/upstream_derived/smoke_tests.csv").open() as source:
    checks = list(csv.DictReader(source))
assert len(checks) == 42 and all(row["status"] == "PASS" for row in checks)
with (root / "SHA256SUMS.csv").open(encoding="utf-8") as manifest:
    paths = list(csv.DictReader(manifest))
for row in paths:
    path = root / row["path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"], path
print(f"42 archived benchmark results verified; {len(paths)} files match SHA-256.")
