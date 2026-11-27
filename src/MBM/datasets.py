"""
University of Bari Aldo Moro
@authors: Ivan Diliso, Nicola Fanizzi

Dataset registry (NEW in the journal version).

WHY THIS FILE EXISTS
--------------------
In the conference code every script carried its own hard-coded dictionary
`onto_name_to_filename` and resolved paths relative to the *current working
directory* ("../data/onto"), so scripts only worked when launched from `src/`.
The journal experiments run on a server over 11 JDSet (KG-SaF) datasets, so:

* JDSet datasets are discovered automatically from `data/jdset/*.owl`
  (dataset name = lower-cased file stem, e.g. `ARCO_10.owl` -> `arco_10`);
* the conference ("legacy") datasets are still registered, so the new pipeline
  can be run on them too (they are NOT materialised, hence `reasoner="pellet"`);
* every path is resolved from the repository root (computed from this file),
  so scripts can be launched from any directory.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Repository layout --------------------------------------------------------------
# SPHM_DATA_DIR / SPHM_OUT_DIR allow relocating data and results (e.g. on a
# server scratch disk, or for the smoke tests in tests/).
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("SPHM_DATA_DIR", REPO_ROOT / "data"))
JDSET_DIR = DATA_DIR / "jdset"
LEGACY_ONTO_DIR = DATA_DIR / "onto"
CACHE_DIR = DATA_DIR / "cache"        # parsed + vectorised KGs (gitignored)
TARGETS_DIR = DATA_DIR / "targets"    # NEW target problems (json + npz + ofn)
OUT_DIR = Path(os.environ.get("SPHM_OUT_DIR", REPO_ROOT / "out"))  # experiment results


@dataclass(frozen=True)
class DatasetSpec:
    """Static description of a dataset.

    Attributes:
        name: identifier used on the command line.
        path: OWL file.
        materialized: True if the file already contains all the entailed
            class/property assertions (JDSet). In that case NO reasoner is run:
            memberships are read directly from the asserted triples.
        reasoner: reasoner to run before extraction when `materialized=False`
            ("pellet" reproduces the conference pipeline).
        family: "jdset" or "legacy" (only informative).
    """

    name: str
    path: Path
    materialized: bool
    reasoner: str | None
    family: str


_LEGACY_FILES = {
    "lubm": "lubm.owl",
    "financial": "financial-abbrev.owl",
    "krkzeroone": "KRKZEROONE.owl",
    "ntnames": "NTNames.owl",
    "dbpedia": "dbpedia_parsed.xml",
    "yago": "yago_parsed.xml",
}


def available_datasets() -> dict[str, DatasetSpec]:
    """Return all known datasets (JDSet discovered on disk + legacy ones)."""
    specs: dict[str, DatasetSpec] = {}

    if JDSET_DIR.exists():
        for owl_file in sorted(JDSET_DIR.glob("*.owl")):
            name = owl_file.stem.lower()
            specs[name] = DatasetSpec(
                name=name,
                path=owl_file,
                materialized=True,   # the JDSet files are fully materialised
                reasoner=None,
                family="jdset",
            )

    for name, fname in _LEGACY_FILES.items():
        specs[name] = DatasetSpec(
            name=name,
            path=LEGACY_ONTO_DIR / fname,
            materialized=False,
            reasoner="pellet",
            family="legacy",
        )
    return specs


def get_dataset(name: str) -> DatasetSpec:
    specs = available_datasets()
    key = name.lower()
    if key not in specs:
        raise KeyError(
            f"Unknown dataset '{name}'. Available: {', '.join(sorted(specs))}"
        )
    return specs[key]


def jdset_names() -> list[str]:
    return [n for n, s in available_datasets().items() if s.family == "jdset"]
