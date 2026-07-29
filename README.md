# 🎓 Student Performance Predictor

A machine-learning web app (Streamlit) that predicts a student's final exam
score and pass/fail likelihood based on study habits and background factors.

## Features

- **Predict tab** — interactive sliders for study hours, attendance, previous
  score, sleep, extracurriculars, parental support, internet access, and
  study-group participation. Outputs a predicted score (gauge chart) and a
  pass-probability with a plain-language recommendation.
- **Data Explorer tab** — scatter plots and histograms over the training
  dataset, plus a sample data table.
- **Model Insights tab** — feature importance chart and model performance
  metrics (MAE, R², F1).

Under the hood: a `RandomForestRegressor` predicts the continuous final
score, and a `RandomForestClassifier` predicts pass/fail. Both are trained
on a synthetic dataset (`data/generate_data.py`) designed to mimic real
student performance factors.

## Project structure

```
student_performance_app/
├── app.py                     # Streamlit app (entry point)
├── requirements.txt
├── .streamlit/config.toml     # theme
├── data/
│   ├── generate_data.py       # synthetic dataset generator
│   └── student_data.csv       # generated dataset (1200 rows)
└── model/
    ├── train_model.py         # trains + saves regressor & classifier
    └── artifacts/             # saved .joblib models & metrics
```

## Setup & run locally

```bash
# 1. Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Re)generate the dataset and train the models
python data/generate_data.py
python model/train_model.py

# 4. Launch the app
streamlit run app.py
```

The app will open at `http://localhost:8501`.

## Using your own data

Replace `data/student_data.csv` with your real dataset, keeping these
columns (or edit `FEATURES` in `model/train_model.py` and `app.py` to
match your columns):

| column | type | description |
|---|---|---|
| hours_studied | float | weekly study hours |
| attendance_pct | float | attendance percentage |
| previous_score | float | previous exam score |
| sleep_hours | float | average nightly sleep |
| extracurricular | int | number of activities |
| parental_support | int (0-2) | low/medium/high |
| internet_access | int (0/1) | home internet access |
| study_group | int (0/1) | studies in a group |
| final_score | float | **target** — final exam score (0-100) |
| passed | int (0/1) | **target** — derived as final_score >= 50 |

Then re-run `python model/train_model.py` to retrain on the new data.

## Deploying

The easiest free option is [Streamlit Community Cloud](https://streamlit.io/cloud):
push this folder to a GitHub repo and connect it — no server setup needed.
It also runs anywhere that supports Python + `streamlit run`, including
Docker, Render, or a plain VM.
