"""Rebuild all figures in temporary storage and compare the distributed images."""
import io
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parent.parent


def same_pixels(left, right):
    with Image.open(left) as a, Image.open(right) as b:
        assert a.size == b.size, f"Different image size: {left}, {right}"
        diff = ImageChops.difference(a.convert("RGBA"), b.convert("RGBA"))
        assert all(hi == 0 for _, hi in diff.getextrema()), f"Different pixels: {left}, {right}"


def rendered_pages(pdf, prefix):
    subprocess.run(["pdftoppm", "-scale-to", "1000", "-png", str(pdf), str(prefix)], check=True)
    return sorted(prefix.parent.glob(prefix.name + "-*.png"))


def main():
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        shutil.copytree(ROOT / "scripts", tmp / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
        results = tmp / "results"
        results.mkdir()
        for file in (ROOT / "results").iterdir():
            if file.suffix in {".csv", ".json"}:
                shutil.copyfile(file, results / file.name)
        for script in ["report.py", "figures.py"]:
            subprocess.run([sys.executable, str(tmp / "scripts" / script)], check=True)
        charts = sorted((tmp / "report_figures").glob("*.png"))
        assert len(charts) == 4
        with ZipFile(ROOT / "Q279_Employment_Report.docx") as doc:
            for index, fresh in enumerate(charts, start=1):
                same_pixels(fresh, ROOT / "report_figures" / fresh.name)
                same_pixels(fresh, io.BytesIO(doc.read(f"word/media/image{index}.png")))
        extras = sorted(results.glob("*.png"))
        assert len(extras) == 9
        for fresh in extras:
            same_pixels(fresh, ROOT / "results" / fresh.name)
        subprocess.run(["soffice", "-env:UserInstallation=" + (tmp / "profile").as_uri(), "--headless",
                        "--convert-to", "pdf", "--outdir", str(tmp), str(tmp / "Q279_Employment_Report.docx")],
                       check=True, stdout=subprocess.DEVNULL)
        for relative, count in [(Path("Q279_Employment_Report.pdf"), 6), (Path("results/Q279_figures.pdf"), 9)]:
            a = rendered_pages(ROOT / relative, tmp / ("published-" + relative.stem))
            b = rendered_pages(tmp / relative, tmp / ("rebuilt-" + relative.stem))
            assert len(a) == len(b) == count
            for published, rebuilt in zip(a, b):
                same_pixels(published, rebuilt)
    print("Four report figures, nine supplementary plots and every page of both PDFs matched the rebuilt images.")


if __name__ == "__main__":
    main()
