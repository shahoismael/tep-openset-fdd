# Data (not tracked)

## Extended Tennessee Eastman Process (Rieth et al., 2017)

- **Source:** Harvard Dataverse, doi:10.7910/DVN/6C3JR1
- **Format:** convert the four `.RData` files to CSV, then place them in `data/tep_extended/raw/`:
  - `TEP_FaultFree_Training.csv`
  - `TEP_FaultFree_Testing.csv`
  - `TEP_Faulty_Training.csv`
  - `TEP_Faulty_Testing.csv`
- **Next step:** run `python src/step02_preprocess_tep.py`. It writes `data/tep_extended/processed/`.

## PRONTO heterogeneous benchmark (Stief et al., 2019)

- **Source:** Zenodo, doi:10.5281/zenodo.1341583
- **Location:** extract it to `data/pronto_multiphase/raw/`, so that this folder exists:

  `PRONTO benchmark case study/Pre-processed data/Aligned and labelled alarm and process data/`
