# Data, licenses, and ethics notes

## Included in this repository

- Our own code (MIT).
- Our own aggregate results and figures (see `results/BNCI2014_004/`).
- No raw EEG, no raw FALCON data, and no participant identifiers.

## External datasets used in the reports

### Public EEG motor-imagery datasets

- BCI Competition IV 2a (`BNCI2014_001`), BNCI2015-001, BCI Competition IV 2b (`BNCI2014_004`), Zhou2016, and Kaya2018.
- Zhou2016: 4 participants, 3-class motor imagery (left hand, right hand, feet), 3 sessions; Zhou et al. (2016), CC-BY-4.0, DOI: 10.1371/journal.pone.0162657; accessed via MOABB/Zenodo.
- Kaya2018: 7 participants, 3-class left/right/passive motor imagery, 19 EEG channels, 1 s trials, CC-BY-4.0, DOI: 10.1038/sdata.2018.211; accessed through the NEMAR mirror (nm000137, task-imagery) because the original Figshare download was unavailable from this environment. Only the five participants with multiple usable sessions enter the cross-session benchmark.
- Accessed through MOABB / NEMAR / original providers.
- Users must follow each dataset's original license and citation requirements.
- MOABB caches are not redistributed here.

### FALCON H1 (DANDI:000954)

- Draft dandiset; data are subject to a Data Use Agreement.
- We do not redistribute raw NWB files, features, or participant-level derivatives.
- Only aggregate statistics are reproduced in reports.
- FALCON H2 (DANDI:000950) was inspected locally but no complete H2 experiment was run; a data/environment feasibility note is in `docs/h2-feasibility.md`. Raw H2 data are not redistributed.

### BrainGate 20-year summary (Hahn et al. 2026)

- The original Dryad raw data require login and are not included.
- We used aggregate CSVs from the authors' public analysis repository, with citation to the paper and repository.

## Ethics and scope

- This is secondary analysis of public/summarized data and computational methods development.
- It is not a clinical study, not a medical device, and not intended for diagnosis or treatment.
- Any prospective study involving human participants, implanted devices, or identifiable data would require IRB/ethics approval and appropriate data-use agreements, led by the collaborating institution.
- We make no claims beyond the evaluated decoding metrics and their stated limitations.

## Reproducibility caveat

The invasive H1 analysis scripts are included under `experiments/h1/`. Exact reproduction requires obtaining the data under the FALCON DUA and recreating the preprocessing/cache pipeline; raw data and feature caches are not redistributed. The EEG benchmark in this repository is self-contained apart from dataset download.
