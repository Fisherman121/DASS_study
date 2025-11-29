# Mental Wellbeing Toolkit

A fast, practical toolkit for mental wellbeing analytics:
- Web app with DASS‑21/42 assessment, model metrics viewer, and dataset findings
- Rapid text‑to‑metrics CLI (`fast_run.py`) using TF‑IDF + baseline ML

## 1) Setup
```powershell
python -m venv .venv_drd
.venv_drd\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2) Open the Web App
The web interface lives under `web/` and runs locally in your browser.

```powershell
Start-Process "d:\project DRD\web\index.html"
```

Web sections:
- DASS‑21/42 Assessment: Interactive questionnaire, save/restore, print/PDF, JSON export.
- Model Metrics: Loads CSVs from `RESULTS/FAST` (holdout, detailed, cv, and per‑model reports).
- Dataset Findings: Parses the student CSV and shows summary + sample rows. Paths tried:
	- `../Students  Data for -Mental well-being Prediction-model (Responses).csv` (relative to `web/`)
	- If not found, the page shows a file picker to upload the CSV manually.

## 3) Run the Fast Classifier (CLI)
`fast_run.py` trains Logistic Regression and Random Forest on TF‑IDF features and writes metrics to `RESULTS/FAST`.

Common examples:
- Single text column
```powershell
python fast_run.py --data "path\to\survey.csv" --text-column "FreeText" --label-column "Outcome"
```

- Auto‑detect multiple questionnaire columns (concat) + given label
```powershell
python fast_run.py --data "path\to\survey.csv" --label-column "RiskLevel"
```

- Explicit multiple columns to concatenate
```powershell
python fast_run.py --data "path\to\survey.csv" --text-columns "Q1,Felt blue,Q5" --label-column "RiskLevel"
```

- Smoke test (limit rows, skip CV)
```powershell
python fast_run.py --data "path\to\survey.csv" --sample 500 --no-cv --label-column "RiskLevel"
```

Outputs under `RESULTS/FAST/`:
- `holdout_metrics.csv` – metrics on 80/20 split
- `cv_metrics.csv` – cross‑validation summary (if CV enabled)
- `detailed_metrics.csv` – per‑class specificity + confusion matrix cells
- `classification_report_<Model>.csv` – per‑model class reports

## 4) Project Structure
- `fast_run.py` – CLI pipeline for quick metrics
- `web/index.html` – integrated UI (assessment, metrics, dataset)
- `web/dass_assessment.html` – standalone assessment page
- `RESULTS/FAST/` – metrics artifacts from the CLI
- `requirements.txt` – minimal deps (`numpy`, `pandas`, `scikit-learn`)

## Notes
This project is for educational screening and rapid prototyping; it is not a medical device. DASS items are paraphrased to avoid copyright issues. Replace with official wording only if you have the right to do so.

## License
Internal / research use. Add a formal license if distributing.
    
