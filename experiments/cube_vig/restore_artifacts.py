"""Restore the published cube-vig experiment inputs into an engine checkout."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tempfile


ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
LOGS = ARTIFACTS.parents[2] / "logs"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def restore_games(archive, folder, expected):
    folder.mkdir(parents=True, exist_ok=True)
    with gzip.open(archive, "rb") as stream:
        for filename, game in zip(sorted(expected), stream, strict=True):
            if hashlib.sha256(game).hexdigest() != expected[filename]:
                raise ValueError(f"Game hash differs for {filename} in {archive}")
            target = folder / filename
            if target.exists():
                if digest(target) != expected[filename]:
                    raise ValueError(f"Existing game differs from the sample source: {target}")
                continue
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as temp:
                temp.write(game)
            Path(temp.name).replace(target)


def restore(folder, games=False):
    entries = json.loads((ARTIFACTS / "manifest.json").read_bytes())
    for entry in entries:
        source = ARTIFACTS / entry["file"]
        if digest(source) != entry["packed_sha256"]:
            raise ValueError(f"Damaged research artifact: {source}")
        if "games" in entry:
            if games:
                split = folder / entry["games"]
                expected = json.loads((split/"manifest.json").read_bytes())["source_games"]
                restore_games(source, split/"games", expected)
            continue
        for name in entry["destinations"]:
            target = folder / name
            if target.exists():
                if digest(target) not in (entry["sha256"], entry.get("original_sha256")):
                    raise ValueError(f"Existing file differs from published artifact: {target}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            opener = gzip.open if entry.get("compression") == "gzip" else open
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                temp = Path(tmp.name)
                try:
                    with opener(source, "rb") as stream:
                        while chunk := stream.read(1024*1024):
                            tmp.write(chunk)
                    tmp.flush()
                    tmp.close()
                    if digest(temp) != entry["sha256"]:
                        raise ValueError(f"Artifact content hash differs: {source}")
                    temp.replace(target)
                finally:
                    temp.unlink(missing_ok=True)
    print(f"Verified {len(entries)} research artifacts in {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=LOGS)
    parser.add_argument("--games", action="store_true", help="Also unpack the 6,400 complete source games")
    args = parser.parse_args()
    restore(args.output, args.games)
