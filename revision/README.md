# Revision analyses (paper 58, December 2026)

This folder reproduces every number in the revised paper. The dashboard and
`train_models.py` at the repository root are unchanged and keep working.

| File | Produces |
|---|---|
| `ADMY201m_Group8_Source_Code_revised.ipynb` | Original analysis notebook plus a revision section that runs the scripts below (Colab or local) |
| `c81.py` | Notebook cell 81 (Table 3 pipeline), unchanged |
| `rev_common.py` | Shared data loading, rebuilt inputs (gap G = 0..3), models and bootstrap helpers |
| `s1_table3.py` | Table 3: row-based CV, year-ahead CV 2008-2012, holdout 2013+ |
| `s2_table4.py` | Table 4: Strict-13 and rebuilt inputs, holdout and rolling origins |
| `s3_tune.py` | Final-period tuning (20 random configurations each, year-ahead CV on 2009-2013) |
| `s4_final.py` | Table 5: final period 2014+ with paired bootstrap intervals |
| `s5_group.py` | Table 6: title-grouped split |
| `s6_conformal.py` | Split-conformal prediction intervals |
| `make_tables.py` | LaTeX table bodies from `results/*.json` |
| `results/` | Saved outputs of the scripts above |

Search spaces: `../hyperparameter_search.md`. Feature definitions: `../feature_definitions.md`.

## Run

```bash
pip install -r ../requirements.txt
cd revision
python s1_table3.py && python s2_table4.py && python s3_tune.py \
  && python s4_final.py && python s5_group.py && python s6_conformal.py && python make_tables.py
```

The data file is read from Google Drive when run in Colab, otherwise from
`../ADY201m_enhanced_v2.xlsx`. Seed 42; 2,000 bootstrap resamples.

## Changes to the rebuilt inputs (against `vgsales_core/features.py`)

- `Num_Platforms` and `Is_Multiplatform` are recomputed (releases of the title up to year Y);
  the repository version copied the workbook values.
- `Is_Sequel` is a numeral in the title or an earlier title of the same franchise.
- `Publisher_Tier` keeps the repository rule: top 10 publishers by number of titles = Major,
  ranks 11-50 = Mid, others Small.
