"""
University of Bari Aldo Moro
@authors: Ivan Diliso, Nicola Fanizzi

One-off preprocessing (NEW): parse each OWL file and cache its Boolean
encoding in data/cache/<dataset>/ (X.npz + meta.json.gz). Parsing the largest
JDSet files takes a while, so it is worth doing it once, before the targets
and the experiments. Both target_generator.py and train_evaluate.py call the
same loader and reuse the cache automatically.

Usage (from any directory):
    python3 src/preprocess.py --datasets all            # every JDSet dataset
    python3 src/preprocess.py --datasets arco_10 era_95
    python3 src/preprocess.py --list
"""

import argparse
import logging

from MBM.datasets import available_datasets, get_dataset, jdset_names
from MBM.kg_data import ExtractionOptions, load_kg
from MBM.pipeline import setup_logging


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["all"],
                    help="dataset names, or 'all' for every JDSet dataset")
    ap.add_argument("--list", action="store_true", help="list the known datasets and exit")
    ap.add_argument("--inverse-props", action="store_true", help="also extract ∃p⁻.⊤ features")
    ap.add_argument("--data-props", action="store_true", help="also extract ∃d.⊤ features")
    ap.add_argument("--rebuild", action="store_true", help="ignore an existing cache")
    ap.add_argument("--keep-quadstore", action="store_true",
                    help="keep the intermediate SQLite quadstore (debugging)")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()
    setup_logging(args.log_level)

    if args.list:
        for name, s in available_datasets().items():
            print(f"{name:15s} {s.family:7s} materialized={s.materialized!s:5s} {s.path}")
        return

    names = jdset_names() if args.datasets == ["all"] else args.datasets
    opts = ExtractionOptions(object_props=True, inverse_props=args.inverse_props,
                             data_props=args.data_props)
    for name in names:
        kg = load_kg(get_dataset(name), opts, rebuild=args.rebuild,
                     keep_quadstore=args.keep_quadstore)
        logging.info(kg.summary())


if __name__ == "__main__":
    main()
