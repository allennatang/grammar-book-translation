import subprocess
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def clone(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"[skip] {dest} exists")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", url, str(dest)], check=True
    )


def main() -> None:
    repo = ROOT / "_repos" / "XLR-MTOB"
    clone(
        "https://github.com/Sethjsa/XLR-MTOB.git",
        repo,
    )
    destination = ROOT / "data" / "splits" / "xlr_mtob"
    if destination.exists():
        print(f"[skip] {destination} exists")
        return
    destination.mkdir(parents=True)
    with zipfile.ZipFile(repo / "splits" / "all_data.zip") as archive:
        archive.extractall(destination)
    print(f"Extracted XLR-MTOB splits to {destination}")


if __name__ == "__main__":
    main()
