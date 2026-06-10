# California House Price Prediction

Regression modeling of California district median home values — comparing five regressors
under one tuned pipeline and wrapping the winner in an interactive predictor.

🔗 **Repo:** _TBD — not yet created (see note below)_

## Problem
Automated valuation models help price homes consistently and fast. Goal: predict the
`median_house_value` of a California district from its demographic and housing characteristics.

## Data
California housing dataset (Géron / `handson-ml2`), **20,640** districts, target `median_house_value`.
Capped values (≥ $500K) removed to avoid a ceiling artifact.

## Approach
1. Clean: drop capped values, IQR outlier removal
2. Feature engineering: `rooms_per_household`, `bedrooms_per_room`, `population_per_household`
3. `StandardScaler` + one-hot encoding of `ocean_proximity`, 80/20 split
4. `GridSearchCV` (3-fold) over 5 models, judged on held-out RMSE and R²
5. Interactive `ipywidgets` price predictor for the winning model

## Results
| Model | R² | RMSE |
|---|---|---|
| Linear Regression | 0.578 | $61.8K |
| Decision Tree | 0.588 | $61.0K |
| KNN | 0.647 | $56.4K |
| Random Forest | 0.659 | $55.5K |
| **XGBoost** | **0.672** | **$54.5K** |

**XGBoost** wins, explaining ~67% of price variance — clearly ahead of the linear baseline.

Slide summary: [`California_House_Price_Prediction.pptx`](California_House_Price_Prediction.pptx).

## Run it
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost ipywidgets
jupyter notebook house_price_prediction_menu.ipynb
```

## Stack
Python · pandas · scikit-learn · XGBoost · ipywidgets · matplotlib / seaborn
