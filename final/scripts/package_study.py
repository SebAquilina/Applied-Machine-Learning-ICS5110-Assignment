"""Build the portable Q279 technical package from the public study files."""
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ("linear_svm", "linear_regression", "logistic_regression", "decision_tree", "kmeans")


def main():
    files = [
        ROOT / name for name in (
            ".gitignore", "00_data_preparation.ipynb", "Data_source.md", "README.md", "Project_configuration.md", "Report_value_audit.md", "Verification.md",
            "Q279_Employment_Report.docx", "Q279_Employment_Report.pdf", "Q279_comparison.ipynb",
            "Q279_dashboard.html", "example_input.csv", "requirements.txt", "models/Q279_predictors.joblib",
        )
    ]
    files.extend(ROOT / "techniques" / f"{name}.ipynb" for name in NOTEBOOKS)
    for pattern in ("scripts/*.py", "report_figures/*.png", "results/*.png", "results/Q279_figures.pdf",
                    "results/selection.json", "results/metrics.json", "results/decision_analysis.json",
                    "results/country_transfer.json", "results/cleaning.json", "results/answer_counts.csv",
                    "results/clusters.csv", "results/missingness.csv", "results/original_answer_errors.csv",
                    "results/permutation.csv", "results/training_age.csv"):
        matches = sorted(ROOT.glob(pattern))
        if not matches:
            raise FileNotFoundError(pattern)
        files.extend(matches)

    archive = ROOT / "final.zip"
    with NamedTemporaryFile(dir=ROOT, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with ZipFile(temporary, "w") as out:
            for file in sorted(files):
                relative = file.relative_to(ROOT).as_posix()
                entry = ZipInfo(f"final/{relative}")
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                out.writestr(entry, file.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=6)
        temporary.replace(archive)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{archive.name}: {len(files)} public files and {len(NOTEBOOKS)} technique notebooks")


if __name__ == "__main__":
    main()
