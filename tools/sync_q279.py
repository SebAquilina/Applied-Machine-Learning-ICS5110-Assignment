"""Refresh shared entry points from the published Q279 study."""
import argparse
import json
import posixpath
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "work/muscat/final assignment to submit"


TECHNIQUES = ("linear_svm", "linear_regression", "logistic_regression", "decision_tree", "kmeans")


def shared_notebook(source):
    data = json.loads((STUDY / source).read_text())
    prefix = "../work/muscat/final%20assignment%20to%20submit/"
    for cell in data["cells"]:
        if cell["cell_type"] == "markdown":
            cell["source"] = [
                re.sub(r"(\]\()(?!https?://|#)([^)]+)(\))",
                       lambda match: match[1] + prefix + posixpath.normpath(posixpath.join(source.parent.as_posix(), match[2])) + match[3], line)
                for line in cell["source"]
            ]
    return (json.dumps(data, ensure_ascii=False, indent=1) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Report changed or missing entry points without writing")
    args = parser.parse_args()
    expected = {
        "03_code/dashboard/index.html": (STUDY / "Q279_dashboard.html").read_bytes(),
        "03_code/requirements.txt": (STUDY / "requirements.txt").read_bytes(),
        "03_code/09_comparison.ipynb": shared_notebook(Path("Q279_comparison.ipynb")),
    }
    for method in TECHNIQUES:
        expected[f"03_code/{method}.ipynb"] = shared_notebook(Path("techniques") / f"{method}.ipynb")
    stale = []
    for relative, contents in expected.items():
        path = ROOT / relative
        if path.is_file() and path.read_bytes() == contents:
            continue
        stale.append(relative)
        if not args.check:
            path.write_bytes(contents)
    if args.check and stale:
        raise SystemExit("Refresh the shared Q279 files with python tools/sync_q279.py: " + ", ".join(stale))


if __name__ == "__main__":
    main()
