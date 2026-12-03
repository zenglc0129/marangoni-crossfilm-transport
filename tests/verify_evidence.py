"""Verify release files, the historical campaign inventory and the archived test record."""
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(relative_path):
    with (ROOT / relative_path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    manifest = rows("SHA256SUMS.csv")
    digests = {}
    for entry in manifest:
        relative = entry["path"]
        assert relative not in digests, relative
        path = ROOT / relative
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        assert digest == entry["sha256"], relative
        digests[relative] = digest

    inventory = rows("data/campaign_index.csv")
    assert len({entry["historical_path"] for entry in inventory}) == len(inventory) == 188
    assert len({entry["sha256"] for entry in inventory}) == 187
    for entry in inventory:
        path = entry["packaged_path"]
        assert digests[path] == entry["sha256"], path
        assert (ROOT / path).stat().st_size == int(entry["bytes"]), path

    checks = rows("data/upstream_derived/smoke_tests.csv")
    assert len(checks) == 42 and all(row["status"] == "PASS" for row in checks)
    print(f"{len(digests)} release files match SHA-256. All 188 campaign entries and 42 archived checks verified.")


if __name__ == "__main__":
    main()
