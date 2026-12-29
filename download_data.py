"""Fetch the Paris 2024 dataset from Kaggle and copy the CSVs the project uses into ./data."""
import shutil
from pathlib import Path

import kagglehub

from common import DATA_DIR, FILES

source = Path(kagglehub.dataset_download("piterfm/paris-2024-olympic-summer-games"))
DATA_DIR.mkdir(exist_ok=True)
for name in FILES:
    matches = list(source.rglob(f"{name}.csv"))
    if not matches:
        raise SystemExit(f"{name}.csv not found in {source}")
    shutil.copy(matches[0], DATA_DIR / f"{name}.csv")
    print("copied", name)
