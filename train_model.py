import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import joblib

# 1. Baca data
data = pd.read_csv("D:/project_ai_mobil/toyota.csv")

# 2. Pilih fitur dan target
X = data[['model', 'year', 'transmission', 'mileage', 'fuelType', 'tax', 'mpg', 'engineSize']]
y = data['price']

# 3. Bagi data untuk training dan testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Pra-pemrosesan: encode kolom kategorikal
categorical_features = ['model', 'transmission', 'fuelType']
numeric_features = ['year', 'mileage', 'tax', 'mpg', 'engineSize']

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ],
    remainder='passthrough'
)

# 5. Bangun pipeline model
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# 6. Latih model
model.fit(X_train, y_train)

# 7. Evaluasi model
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
print(f"R2 Score: {r2:.2f}")
print(f"RMSE: {rmse:.2f}")

# 8. Simpan model ke file
joblib.dump(model, "model.pkl")
print("✅ Model berhasil disimpan ke model.pkl")
