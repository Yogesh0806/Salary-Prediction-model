# Income Prediction System


![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00?style=for-the-badge&logoColor=black)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Joblib](https://img.shields.io/badge/Joblib-3776AB?style=for-the-badge&logoColor=white)
![Git](https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white)
![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)


An end-to-end machine learning application that classifies whether an individual's annual income is **<=50K** or **>50K** from demographic, educational and employment attributes (UCI Adult Census data). It is a supervised binary classification project built with a single algorithm, **CatBoostClassifier**, and served through a 3-page Streamlit app.

> The dataset contains income *categories*, not salaries, so the app never outputs a numeric salary.

## What changed from the previous version

| Previous implementation | Rebuild |
|---|---|
| Imputation, outlier clipping, label encoding and `StandardScaler` all fitted on the **full dataset before the split** (data leakage) | Only stateless cleaning happens before the split; every learned step is fitted on the training split only (and re-fitted inside each CV fold) |
| `LabelEncoder` on nominal columns, scaler fitted on encoded categories | CatBoost native categorical features, no scaler |
| Prediction applied a scaler to the whole row although it was fitted differently | One `apply_preprocessor()` used for training and prediction, with schema validation |
| IQR clipping of `capital-gain` / `capital-loss` (destroys real signal) | Outliers are inspected and reported, not altered |
| Best of 7 models chosen by **test accuracy** (test-set selection) | Single model; 5-fold CV on training data, one evaluation on the untouched test set |
| Target = "last column"; hard-coded `C:\Users\HP\...` path | Target validated explicitly as `income`; paths relative to `app.py` |
| Race, gender, `fnlwgt` used as inputs; `warnings.filterwarnings("ignore")` | Excluded (see below); warnings are not suppressed |
| 5+ page analytics dashboard | 3 pages, focused on the model |

## Features used (8)

`age`, `workclass`, `education`, `marital-status`, `occupation`, `capital-gain`, `capital-loss`, `hours-per-week`

Not used: `race`, `gender` (sensitive), `native-country` (proxy for national origin / ethnicity), `relationship` (Husband/Wife is a direct gender proxy and overlaps marital status; removing it changed test ROC-AUC by about 0.001 in a quick check), `fnlwgt` (census sampling weight), `educational-num` (duplicate of `education`). Even without these columns, other features can still correlate with protected attributes, so this is not a fairness guarantee.

## Results (from the saved training run, test set of 9,758 rows)

| Metric | Test | 5-fold CV (train) |
|---|---|---|
| Accuracy | 0.8699 | 0.8731 ± 0.0023 |
| Precision (>50K) | 0.7742 | 0.7854 ± 0.0063 |
| Recall (>50K) | 0.6443 | 0.6468 ± 0.0120 |
| F1 (>50K) | 0.7033 | 0.7093 ± 0.0072 |
| Balanced accuracy | 0.7926 | 0.7956 ± 0.0053 |
| ROC-AUC | 0.9247 | 0.9289 ± 0.0012 |
| PR-AUC | 0.8185 | 0.8305 ± 0.0031 |

Confusion matrix (rows = actual, columns = predicted; order <=50K, >50K): `[[6983, 439], [831, 1505]]`

The dataset is imbalanced (about 24% >50K). At the default 0.5 threshold the model finds roughly 64% of true >50K cases, so look at recall, F1 and PR-AUC, not just accuracy. Your numbers will match these only if you train on the same data with the same library versions; the app always shows the metrics of the model it actually loaded.

## Project structure

```text
├── app.py                         # whole app: data, training, evaluation, persistence, prediction, 3 pages
├── adult 3.csv                    # dataset (also accepted: adult_3.csv)
├── requirements.txt
├── README.md
├── .streamlit/config.toml         # dark theme
└── artifacts/                     # generated on first run (included, so the app starts instantly)
    ├── catboost_income_model.cbm  # CatBoost native model
    └── model_metadata.json        # schema, class mapping, config, metrics, importances
```

## Install and run (Windows, VS Code)

Python 3.10-3.12 is recommended (CatBoost wheels for the newest Python versions may lag).

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

- If `artifacts/` is missing or does not match the code's schema, the first launch trains the model once (about 1-3 minutes, with a progress bar) and saves it. Later launches just load it.
- Train without the UI: `python app.py --train`
- Retrain from the **Model Insights** page (expander "Retrain model").

## How the pipeline works

1. Load and validate schema, target (`income`) and numeric ranges.
2. Clean: trim whitespace, normalise labels, `?`/blank to `Unknown`, drop exact duplicates (52 found) before splitting so copies cannot land in both train and test.
3. Stratified 80/20 split (`random_state=42`).
4. Fit preprocessing on train only (numeric medians for any missing values, category levels), inspect outliers without deleting.
5. 5-fold stratified CV on the training split, then fit the final CatBoost model and evaluate once on the test set.
6. Save model + metadata; the app validates input against the saved schema (field names, ranges, known categories, column order) before every prediction.

Probabilities shown in the app are model-estimated probabilities of the >50K class from historical census data. They are not guaranteed confidence, and the model should not be used for decisions about real people.

## Author

Yogesh Yadav, Data Scientist, ML Developer
 
