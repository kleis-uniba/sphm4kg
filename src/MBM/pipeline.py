"""
University of Bari Aldo Moro
@authors: Ivan Diliso, Nicola Fanizzi

Glue shared by preprocess.py, target_generator.py and train_evaluate.py
(NEW module). Having a single function that goes from a dataset name to the
model input guarantees that the target generator and the evaluation always
use the same individuals and the same encoding (in the conference code the
two scripts built them differently, see doc/REFACTORING_NOTES.md). The target
generator uses the full encoding (prepare_kg); the evaluation adds the
variable reduction (prepare).
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass

from .datasets import DatasetSpec, get_dataset
from .features import PRESETS, FeatureSelection, FeatureSelectionConfig, select_features
from .kg_data import ExtractionOptions, KGDataset, load_kg


@dataclass
class PreparedData:
    spec: DatasetSpec
    kg: KGDataset
    selection: FeatureSelection

    @property
    def vocabulary(self):
        return [self.kg.features[j] for j in self.selection.indices]


def prepare_kg(dataset: str, extraction: ExtractionOptions, rebuild_cache: bool = False):
    """Dataset name -> (spec, full Boolean encoding), WITHOUT feature selection
    (used by the target generator, which works on the full set of features)."""
    spec = get_dataset(dataset)
    kg = load_kg(spec, extraction, rebuild=rebuild_cache)
    logging.getLogger(__name__).info(kg.summary())
    return spec, kg


def prepare(dataset: str, extraction: ExtractionOptions, selection: FeatureSelectionConfig,
            rebuild_cache: bool = False) -> PreparedData:
    spec = get_dataset(dataset)
    kg = load_kg(spec, extraction, rebuild=rebuild_cache)
    logging.getLogger(__name__).info(kg.summary())
    sel = select_features(kg, selection)
    return PreparedData(spec=spec, kg=kg, selection=sel)


def selection_config(preset: str, overrides: dict | None = None) -> FeatureSelectionConfig:
    base = PRESETS[preset].to_dict()
    base.update(overrides or {})
    base["kinds"] = tuple(base["kinds"])
    return FeatureSelectionConfig(**base)


def setup_logging(level: str = "INFO", logfile=None) -> None:
    handlers = [logging.StreamHandler(sys.stdout)]
    if logfile:
        handlers.append(logging.FileHandler(logfile, encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )
