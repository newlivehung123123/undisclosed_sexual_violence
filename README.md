**Do AI Risk Models Miss Women Who Never Told Anyone About Sexual Violence? Evidence From 18 Surveys in Nine Asia-Pacific Countries**

Hypotheses, tests and Python code for the paper of the same title, now in preparation. The hypotheses and the code were made public before the survey files were downloaded. The repository now also holds the aggregate results in `output/`, but no survey data.

The study tests whether a risk model trained only on women who told someone about sexual violence gives a lower risk rank to women who never told anyone. The data are answers of women aged 15 to 49 to the violence questions of 18 Demographic and Health Surveys (DHS) in Afghanistan, Cambodia, India, Myanmar, Nepal, Pakistan, Papua New Guinea, the Philippines and Timor-Leste, collected between 2005 and 2022.

**Data not in the repository**

The DHS Program does not allow users to pass on the survey files, and the repository holds no answers of individual women. A reader who wants to repeat the analysis registers at https://dhsprogram.com, requests the Individual Recode files of the 18 surveys in SPSS format, and places the 18 zip files in `data_raw/`. The names of the 18 files are in `code/config.py`. The zip files have a total size of about 1 GB.

**Contents of the repository**

- `HYPOTHESES.md` holds the research questions, the hypotheses, the six tests, the sensitivity checks and the change made to one test before any data file was opened.
- `code/` holds the scripts, numbered in the order they run, and four shared modules. `config.py` lists the surveys, the variables and the settings. `enet.py` fits the elastic-net logistic regression. `engine.py` trains the four models and calculates every statistic. The word `approved` in the scripts labels the correction described in `HYPOTHESES.md`, and the other labels stand for the corrections in the sensitivity checks. `inference.py` runs the bootstrap and the Holm correction. `supplement.py` writes the supplementary tables.
- `code/population.csv` holds the number of women aged 15 to 49 in each country from the World Bank. `code/published.csv`, `code/published_shares.csv` and `code/published_differences.csv` hold figures from the tables of the DHS Program, or calculated from the tables. The scripts compare the figures with the coded data and use the figures for the simulated files.
- `code/report_sampling.csv` holds the number of women interviewed, primary sampling units and strata in the national report of every survey, with the PDF pages of the report. An empty entry means that no total was found in the report. `step2_code.py` compares the numbers with all women in the data files and prints every difference.
- `code/outlines/` holds the country outlines for the map (Natural Earth, version 5.1.1, public domain).
- `code/tripod_ai_items.csv` holds the items of the TRIPOD+AI reporting checklist (Collins et al., 2024, https://doi.org/10.1136/bmj-2023-078378), and `code/tripod_ai_where.csv` holds the place in the paper where each item is reported.
- `code/tests/` holds the tests described below.
- The scripts write the estimates to `output/tables/`, the tables of the paper and the supplementary materials to `output/tables/final/`, and the figures to `output/figures/` as PDF and PNG files. All three folders are in the repository.

**Software**

The scripts were run with Python 3.13 on macOS, with the package versions in `requirements.txt`. The environment variable `DHS_JOBS` sets the number of parallel jobs (6 by default), and `DHS_ROOT` points the scripts to another folder with its own `data_raw/`, `data/` and `output/`.

**Order of the scripts**

```bash
pip install -r requirements.txt
python3 code/step1_extract.py
python3 code/step2_code.py
python3 code/compare_published.py
python3 code/step3_tune.py
python3 code/step4_main.py estimates
python3 code/step4_main.py gain
python3 code/step4_main.py curve
python3 code/step4_main.py bootstrap 1000
python3 code/step5_checks.py 200
python3 code/step6_trees.py forest
python3 code/step6_trees.py boosting
python3 code/step9_within_folds.py
python3 code/step10_trees_bootstrap.py boosting 100 20
python3 code/step10_trees_bootstrap.py forest 100 20
python3 code/step11_india_random_telling.py 100
python3 code/step7_tables.py
python3 code/step8_figures.py
```

Steps 9 to 11 are post hoc analyses. They were added on 1 January 2027, after the estimates were known, and run before the tables and figures of steps 7 and 8.

The bootstrap saves its samples in pieces in `data/boot/`. A stopped run continues from the last saved piece, and a saved piece is used again only when the code, the settings and the data are unchanged.

**Tests on simulated women**

`code/tests/make_simulated_files.py` writes 18 simulated survey files in SPSS format, so the whole sequence of scripts can run without DHS data. The simulated women are random numbers whose sample sizes and shares follow published DHS tables. Results from the simulated files are not findings.

```bash
python3 code/tests/make_simulated_files.py FOLDER 0.2 published
DHS_ROOT=FOLDER python3 code/step1_extract.py
```

- `test_coding.py` checks the coding of violence and telling on 23 invented women.
- `test_enet.py` checks the elastic-net estimates.
- `test_bootstrap_fits.py` compares the faster fits of the bootstrap with full fits. The average risk ranks may differ by less than 0.05 points.
- `test_table2.py` checks that Table 2 equals the average of the nine country means, computed again from the survey weights.
- `test_saved_pieces.py` checks that saved bootstrap pieces are not used again after a change in the data or the settings.

**Statistical power**

`code/power.py` simulates the 18 surveys at full size and runs the complete models on every simulated data set. `published` gives women the differences in telling someone in the DHS tables, `half` gives half of the differences in log odds, and `null` gives no differences. The numbers are the first data set and the number after the last data set. The second command writes `power.csv` in the same folder, and `code/power_results.csv` is the copy that `step7_tables.py` reads.

```bash
DHS_BOOT=4 python3 code/power.py run published 0 30 FOLDER
DHS_BOOT=3 python3 code/power.py run half 0 20 FOLDER
DHS_BOOT=3 python3 code/power.py run null 0 20 FOLDER
python3 code/power.py table FOLDER
```

**Use of the risk scores**

The risk scores in the study exist to measure error in risk models. A risk score must never replace a woman’s own decision to tell someone about violence, and contacting a woman because of a risk score could expose her to more violence.

**Licence**

The code is under the MIT License. The DHS files remain under the terms of use of the DHS Program.
