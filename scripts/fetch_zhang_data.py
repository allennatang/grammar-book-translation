import subprocess
from pathlib import Path

import pyzipper

# since this is in /scripts, we want the root to be /
ROOT: Path= Path(__file__).resolve().parents[1]

# run shell command
def sh(*cmd, cwd=None) -> None:
    subprocess.run(cmd, cwd=cwd, check=True)

# clone git url without history
def clone(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"[skip] {dest} exists")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    sh("git", "clone", "--depth", "1", url, str(dest))


def main():
    resources_dir = ROOT / 'data' / 'resources'
    cache = ROOT / '_repos'

    # clone (Zhuang, 2024) repo into  _repos/ZhuangRules
    clone("https://github.com/Infinite-set/ZhuangRules.git", cache / "ZhuangRules")

    # extract encrypted data
    if not (resources_dir / "zhuangrules" / "data" / "kalamang").exists():
        with pyzipper.AESZipFile(cache / "ZhuangRules" / "data.zip") as z:
            z.setpassword(b"zhuangrules")
            z.extractall(resources_dir / "zhuangrules")

if __name__ == "__main__":
    main()
