# Student Success Prediction

This project builds a predictive model to identify at-risk students and recommend interventions.

## Deliverables
- `src/data_prep.py`
- `src/feature_engineering.py`
- `src/model_training.py`
- `notebooks/analysis_report.ipynb`
- `BUSINESS_RECOMMENDATIONS.MD`

## Setup
```powershell
pip install -r requirements.txt
```

## Run
```powershell
python src/data_prep.py
python src/feature_engineering.py
python src/model_training.py
```

## Notes
The pipeline generates a synthetic dataset with 5,500 student records if raw data is not present.
