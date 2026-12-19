# Example full run on BCI IV 2a (9 subjects, 4 classes, 2 sessions).
# Requires the package to be installed (`pip install -e .`) and MOABB data
# to be downloadable/cached. This can take several minutes on CPU.

python -m bci_drift_pipeline `
  --dataset BNCI2014_001 `
  --subjects 1-9 `
  --methods baseline,ea,ra_ts,coral,csp_cal,ra_ts_cal `
  --cal-fracs 0.10 `
  --output-dir bci_drift_runs
