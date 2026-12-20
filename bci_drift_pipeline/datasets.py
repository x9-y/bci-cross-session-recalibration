"""Dataset specifications for the BCI drift pipeline."""

from dataclasses import dataclass
from typing import Any

from moabb.datasets import BNCI2014_001, BNCI2014_004, BNCI2015_001, Zhou2016

from .kaya_nemar import Kaya2018NEMAR


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    dataset_cls: Any
    chance: float
    target_sfreq: float = 250.0
    tmin: float = 0.5
    tmax: float = 3.5
    n_components: int = 8
    description: str = ""

    def build(self):
        return self.dataset_cls()


DATASET_SPECS = {
    "BNCI2014_001": DatasetSpec(
        name="BNCI2014_001",
        dataset_cls=BNCI2014_001,
        chance=0.25,
        target_sfreq=250.0,
        description="BCI Competition IV 2a: 9 subjects, 4-class MI, 22 EEG, 2 sessions",
    ),
    "BNCI2015_001": DatasetSpec(
        name="BNCI2015_001",
        dataset_cls=BNCI2015_001,
        chance=0.50,
        target_sfreq=250.0,
        description="BNCI2015-001: 12 subjects, 2-class MI, 13 EEG, 2-3 sessions, 512 Hz",
    ),
    "BNCI2014_004": DatasetSpec(
        name="BNCI2014_004",
        dataset_cls=BNCI2014_004,
        chance=0.50,
        target_sfreq=250.0,
        description="BCI Competition IV 2b: 9 subjects, 2-class MI, 3 EEG, 5 sessions",
    ),
    "Zhou2016": DatasetSpec(
        name="Zhou2016",
        dataset_cls=Zhou2016,
        chance=1.0 / 3.0,
        target_sfreq=250.0,
        description="Zhou2016: 4 subjects, 3-class MI (left/right/feet), 14 EEG, 3 sessions, 250 Hz",
    ),
    "Kaya2018": DatasetSpec(
        name="Kaya2018",
        dataset_cls=Kaya2018NEMAR,
        chance=1.0 / 3.0,
        target_sfreq=250.0,
        tmin=0.0,
        tmax=1.0,
        description="Kaya2018: 7 subjects (5 with >=2 sessions), 3-class left/right/passive, 19 EEG, 1 s trials; NEMAR nm000137",
    ),
}


def list_datasets():
    return sorted(DATASET_SPECS)


def get_spec(name: str) -> DatasetSpec:
    if name not in DATASET_SPECS:
        raise KeyError(
            f"Unknown dataset {name!r}. Available: {', '.join(list_datasets())}"
        )
    return DATASET_SPECS[name]
