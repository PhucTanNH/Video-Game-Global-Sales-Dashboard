# Hyperparameter search (final-period models)

Protocol: for each model, the same 20 random configurations (scikit-learn `ParameterSampler`, `random_state=42`) are scored on both input sets
(original 27 inputs; rebuilt inputs with gap G=2). Score = mean RMSE (M) of year-ahead validation over 2009-2013:
for each validation year v, the model is trained on all records released before v and validated on year v.
The best configuration is refitted on all records released up to 2013 and evaluated on 2014+ (Table 5).

## Search spaces

| Model | Parameter | Distribution |
|---|---|---|
| XGBoost | n_estimators | integer uniform 200-800 |
| XGBoost | max_depth | integer uniform 3-8 |
| XGBoost | learning_rate | log-uniform 0.01-0.2 |
| XGBoost | subsample | uniform 0.6-1.0 |
| XGBoost | colsample_bytree | uniform 0.6-1.0 |
| XGBoost | min_child_weight | log-uniform 1-20 |
| XGBoost | reg_lambda | log-uniform 0.1-10 |
| LightGBM | n_estimators | integer uniform 200-800 |
| LightGBM | num_leaves | integer uniform 15-127 |
| LightGBM | learning_rate | log-uniform 0.01-0.2 |
| LightGBM | min_child_samples | integer uniform 10-100 |
| LightGBM | colsample_bytree | uniform 0.6-1.0 |
| LightGBM | reg_lambda | log-uniform 0.1-10 |
| CatBoost | iterations | integer uniform 300-900 |
| CatBoost | depth | integer uniform 4-8 |
| CatBoost | learning_rate | log-uniform 0.02-0.2 |
| CatBoost | l2_leaf_reg | log-uniform 1-10 |

Fixed: XGBoost `objective=reg:squarederror`; CatBoost `loss_function=RMSE` with native categorical features; seed 42; 2 threads; target log1p(sales).

## Selected configurations

| Model | Inputs | Validation RMSE (mean +- SD) | Selected configuration |
|---|---|---|---|
| XGBoost | original | 1.029 +- 0.144 | colsample_bytree=0.7708, learning_rate=0.1159, max_depth=3, min_child_weight=2.4919, n_estimators=655, reg_lambda=1.17, subsample=0.7939 |
| XGBoost | rebuilt_g2 | 1.093 +- 0.193 | colsample_bytree=0.6092, learning_rate=0.0482, max_depth=4, min_child_weight=1.15, n_estimators=389, reg_lambda=0.1518, subsample=0.8474 |
| LightGBM | original | 1.087 +- 0.161 | colsample_bytree=0.9887, learning_rate=0.1272, min_child_samples=14, n_estimators=417, num_leaves=28, reg_lambda=0.9718 |
| LightGBM | rebuilt_g2 | 1.153 +- 0.185 | colsample_bytree=0.8827, learning_rate=0.0888, min_child_samples=42, n_estimators=578, num_leaves=19, reg_lambda=7.122 |
| CatBoost | original | 1.076 +- 0.155 | depth=5, iterations=501, l2_leaf_reg=7.8492, learning_rate=0.0792 |
| CatBoost | rebuilt_g2 | 1.145 +- 0.180 | depth=5, iterations=766, l2_leaf_reg=1.2589, learning_rate=0.0576 |

## Table 3 models (earlier run)

XGBoost (tuned): n_estimators=414, max_depth=4, learning_rate=0.0541, subsample=0.6064, colsample_bytree=0.9769.
LightGBM (tuned): n_estimators=494, num_leaves=63, learning_rate=0.0482, min_child_samples=53.
These come from a 10-iteration randomized search whose search space was not preserved.
