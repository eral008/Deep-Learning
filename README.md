# DLC Assignment 1

## Data (not included, do not commit)
From the official CIC-IDS2017 page download `MachineLearningCSV.zip` and `.md5`. Put both in `data/`, then
`cd data && md5sum -c MachineLearningCSV.md5 && unzip MachineLearningCSV.zip`

## Run
Python 3.12 or newer for the pinned versions.

    pip install -r requirements.txt
    jupyter notebook                  # open one task notebook, Restart & Run All, save

Set `DATA_DIR` if the data is elsewhere. Each task writes to `results/taskN/`.

## Report
After the run: put screenshots in `report/screenshots/A1.png` ... `A19.png`, fill every TODO,
and compile `report/report.tex` from the `report/` folder (on Overleaf upload `report/` and `results/`).

## Order, seeds
Each notebook runs in its own kernel. Later tasks read files saved by earlier ones in `artifacts/`,
so for the first run keep this order; afterwards any task can be rerun alone.

| Notebook | Needs first |
|---|---|
| Task1_data_audit | nothing |
| Task2_cleaning_splits | nothing |
| Task3_baselines | 2 |
| Task4_mlp | 2 |
| Task5_evaluation | 2, 3, 4 |
| Task6_leakage | 2, 3, 5 |

If you rerun an earlier task, rerun the tasks that depend on it.
 Split and baselines: 42. MLP: 42, 43, 44.

## Hardware and run time
TODO after your run: CPU, RAM, total time. Run time on the full data has not been measured;
allow a few hours on a laptop. 16 GB RAM is safer than 8 GB.

## Status
The code was tested only on a small synthetic stand-in, not on CIC-IDS2017. The notebook ships
without outputs.
