"""Kaya2018 CLA adapter using NEMAR BIDS/BrainVision files.

The original Figshare host is unavailable from this environment, so this
adapter reads the NEMAR mirror (dataset nm000137, task-imagery), which contains
the same 17 classical left/right/passive blocks. Subjects 1 and 4 have only
one session and are excluded from the cross-session benchmark; subject 6's
session 0 lacks passive trials and is skipped to keep a common 3-class label
space. Data are not redistributed.
"""

from pathlib import Path
import os

import mne
import numpy as np
import pandas as pd

mne.set_log_level("ERROR")

DEFAULT_ROOT = Path(os.environ.get("KAYA2018_NEMAR_DIR", Path.home() / "mne_data" / "Kaya2018-NEMAR"))
CLASSES = {"left_hand": 1, "right_hand": 2, "passive": 3}


class Kaya2018NEMAR:
    """Minimal MOABB-like dataset object for the NEMAR Kaya2018 mirror."""

    subject_list = [2, 3, 5, 6, 7]
    event_id = dict(CLASSES)

    def __init__(self, data_root=None):
        self.data_root = Path(data_root) if data_root is not None else DEFAULT_ROOT

    def get_data(self, subjects=None):
        if subjects is None:
            subjects = list(self.subject_list)
        out = {}
        for subject in subjects:
            sessions = {}
            for vhdr in sorted(
                self.data_root.glob(f"sub-{subject}/ses-*/eeg/*_task-imagery_run-0_eeg.vhdr")
            ):
                events_path = vhdr.with_name(vhdr.name.replace("_eeg.vhdr", "_events.tsv"))
                if not events_path.exists():
                    continue
                ev = pd.read_csv(events_path, sep="\t")
                if not set(CLASSES).issubset(set(ev["trial_type"])):
                    continue
                raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose=False)
                raw.pick_types(eeg=True)
                annotations = mne.Annotations(
                    onset=ev["onset"].astype(float).to_numpy(),
                    duration=ev["duration"].astype(float).to_numpy(),
                    description=ev["trial_type"].astype(str).to_numpy(),
                )
                raw.set_annotations(annotations)
                session = vhdr.parts[-3]  # e.g. ses-0
                sessions[session] = {"0": raw}
            out[subject] = sessions
        return out
