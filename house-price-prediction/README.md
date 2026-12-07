# House Price Prediction

An end-to-end machine learning project: data -> cleaning -> EDA -> feature engineering -> model comparison -> tuning -> evaluation -> saved model -> CLI + web app.

## Project structure

```
house-price-prediction/
├── data/housing.csv              # generated dataset (5,050 rows)
├── src/
│   ├── generate_data.py          # synthetic data generator (with missing values, duplicates, outliers)
│   ├── features.py               # feature engineering + preprocessing (shared by train & predict)
│   ├── train.py                  # full training pipeline
│   └── predict.py                # CLI / Python prediction
├── app.py                        # Streamlit web app
├── tests/test_pipeline.py        # sanity tests
├── models/                       # saved model (after training)
├── reports/                      # metrics.json, model_comparison.csv, figures/
└── requirements.txt
```

## Quick start

```bash
pip install -r requirements.txt
python src/generate_data.py      # create data/housing.csv
python src/train.py              # train, evaluate, save model + plots
python src/predict.py --area 2000 --bedrooms 3 --bathrooms 2 --location Suburb
streamlit run app.py             # web UI
pytest                           # run tests
```

## What the pipeline does

1. **Cleaning**: removes duplicates, invalid rows and suspicious listings (price per sqft far from the median of its location, using a robust MAD z-score). Missing values are kept and imputed *inside* the sklearn pipeline, so there is no data leakage and the model handles missing inputs at prediction time.
2. **EDA**: price distribution, correlation heatmap, key relationships (`reports/figures/01-03`).
3. **Feature engineering**: `total_rooms`, `area_per_bedroom`, `is_new`.
4. **Preprocessing**: median-impute + scale numerics, ordinal-encode `condition`, one-hot `location`.
5. **Target transform**: models predict `log(price)` and convert back, which handles the right-skewed price distribution.
6. **Model comparison**: 5-fold CV of Linear Regression, Ridge, Random Forest, Gradient Boosting.
7. **Tuning**: `RandomizedSearchCV` on the winning model.
8. **Evaluation**: held-out 20% test set (R², MAE, RMSE, MAPE), actual-vs-predicted, residual plots, permutation feature importance.

## Results (on the generated data)

| Model | CV R² | CV MAE | CV RMSE |
|---|---|---|---|
| Linear Regression | 0.889 | 27,109 | 45,244 |
| Ridge | 0.889 | 27,105 | 45,193 |
| Random Forest | 0.952 | 21,378 | 29,656 |
| **Gradient Boosting** | **0.964** | **18,699** | **25,642** |

Tuned Gradient Boosting on the test set: **R² 0.97, MAE ≈ 16,900, MAPE ≈ 6.5%**.
The data has ~7% random market noise built in, so a MAPE near 6-7% is close to the best achievable. Re-run `train.py` for exact current numbers (`reports/metrics.json`).

Most important features: area, location, age, distance to center, condition.

## Using your own data

Replace `data/housing.csv` with a real dataset (e.g. Kaggle "House Prices - Advanced Regression Techniques"), then edit `NUMERIC`, `ORDINAL`, `NOMINAL`, `RAW_COLUMNS` and `TARGET` in `src/features.py`. Everything else (cleaning, CV, tuning, plots, app inputs) follows from those lists; update the form fields in `app.py` and arguments in `predict.py` to match.

## Ideas for improvement

- Try XGBoost / LightGBM / CatBoost
- Add geospatial features (latitude/longitude, neighbourhood price index)
- Prediction intervals (quantile gradient boosting)
- Track experiments with MLflow, deploy the app with Docker / Streamlit Cloud
