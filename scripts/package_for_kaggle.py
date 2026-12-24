"""
Bundle `src/`, `scripts/`, and `data/processed/` into a single `kaggle_upload_bundle.zip`
so uploading to Kaggle Datasets takes only 1 file upload!
"""

import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
OUT_ZIP = ROOT_DIR / "kaggle_upload_bundle.zip"


def main() -> None:
    folders_to_include = ["src", "scripts", "data/processed"]
    added = 0
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_folder in folders_to_include:
            folder_path = ROOT_DIR / rel_folder
            if not folder_path.exists():
                print(f"[Warning] Skipping missing folder: {folder_path}")
                continue
            for file_path in folder_path.rglob("*"):
                if file_path.is_file() and "__pycache__" not in file_path.parts:
                    arcname = file_path.relative_to(ROOT_DIR).as_posix()
                    zf.write(file_path, arcname=arcname)
                    added += 1

    size_mb = OUT_ZIP.stat().st_size / (1024 * 1024)
    print(f"Created {OUT_ZIP} with {added} files ({size_mb:.2f} MB).")


if __name__ == "__main__":
    main()
