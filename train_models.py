import pandas as pd

file_path = '/content/drive/MyDrive/Data ADY201m/DATA.xlsx'
df = pd.read_excel(file_path)

print("Dataset shape:", df.shape)
display(df.head())

df = df.dropna(subset=['Global_Sales']).copy()

def get_console_gen(platform):
    if platform in ['PS', 'N64', 'SAT']:
        return 'Gen_5'
    elif platform in ['PS2', 'XB', 'GC', 'GBA']:
        return 'Gen_6'
    elif platform in ['PS3', 'X360', 'Wii', 'DS', 'PSP']:
        return 'Gen_7'
    elif platform in ['PS4', 'XOne', 'WiiU', '3DS', 'Vita']:
        return 'Gen_8'
    else:
        return 'Other'

df['ConsoleGen'] = df['Platform'].apply(get_console_gen)

categorical_features = ['Platform', 'Genre', 'Publisher', 'ConsoleGen']
numerical_features = ['Year']


for col in categorical_features:
    df[col] = df[col].fillna('Unknown').astype(str)

df['Year'] = pd.to_numeric(df['Year'], errors='coerce')  

X = df[['Platform', 'Year', 'Genre', 'Publisher', 'ConsoleGen']]
y = df['Global_Sales']

from sklearn.model_selection import train_test_split

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42)

print("\nKích thước dữ liệu:")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.compose import ColumnTransformer

preprocessor = ColumnTransformer(transformers=[
    ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features),
    ('numerical', Pipeline([
        ('imputer', SimpleImputer(strategy='median')),  # fit chỉ trên train, tránh leakage
        ('scaler', MinMaxScaler())
    ]), numerical_features)
])

!pip install lightgbm -q

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0, random_state=42),
    "Lasso": Lasso(alpha=0.01, random_state=42, max_iter=5000),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
    "LightGBM": LGBMRegressor(n_estimators=300, random_state=42),
}

results = []
fitted_pipelines = {}

for name, model in models.items():
    pipe = Pipeline([('prep', preprocessor), ('model', model)])
    pipe.fit(X_train, y_train)
    fitted_pipelines[name] = pipe

    pred_val = pipe.predict(X_val)
    results.append({
        "Model": name,
        "RMSE_val": np.sqrt(mean_squared_error(y_val, pred_val)),
        "MAE_val": mean_absolute_error(y_val, pred_val),
        "R2_val": r2_score(y_val, pred_val),
    })

results_df = pd.DataFrame(results).sort_values("RMSE_val")
display(results_df)

best_model_name = results_df.iloc[0]["Model"]
best_pipe = fitted_pipelines[best_model_name]
pred_test = best_pipe.predict(X_test)

print(f"\nModel tốt nhất trên validation: {best_model_name}")
print("RMSE_test:", np.sqrt(mean_squared_error(y_test, pred_test)))
print("MAE_test :", mean_absolute_error(y_test, pred_test))
print("R2_test  :", r2_score(y_test, pred_test))
