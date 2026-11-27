"""
University of Bari Aldo Moro
@authors: Ivan Diliso, Nicola Fanizzi

Print the targets already generated (NEW): definition, positives, negatives,
prevalence and size of each target, without loading the KG or training any
model. It reads data/targets/<dataset>/targets.json.

    python3 src/inspect_targets.py                  # every dataset with targets
    python3 src/inspect_targets.py arco_10 era_95
    python3 src/inspect_targets.py arco_10 --full   # full definitions + generation log
"""

import argparse
import json

from MBM.datasets import TARGETS_DIR
from target_generator import print_summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*")
    ap.add_argument("--full", action="store_true", help="untruncated definitions and generation log")
    args = ap.parse_args()
    names = args.datasets or sorted(p.name for p in TARGETS_DIR.glob("*") if (p / "targets.json").exists())
    if not names:
        print(f"No targets found in {TARGETS_DIR}: run target_generator.py first")
    for name in names:
        with open(TARGETS_DIR / name / "targets.json", encoding="utf-8") as fh:
            doc = json.load(fh)
        print_summary(name, doc)
        if args.full:
            for t in doc["targets"]:
                print(f"{t['name']}  ≡  {t['dl']}")
            for kind in ("simple", "hard"):
                for e in doc["generation_log"].get(kind, []):
                    if not e["success"] or len(e["tries"]) > 1:
                        print(f"[{kind} slot {e['slot']}] success={e['success']} tries={e['tries']}")
            print()


if __name__ == "__main__":
    main()
