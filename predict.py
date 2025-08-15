import pandas as pd
import numpy as np
import pickle
import tensorflow as tf
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder, PolynomialFeatures
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.linear_model import ElasticNet
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

df = pd.read_csv("/content/crop_yield_dataset_5000.csv")
df.fillna(df.mean(numeric_only=True), inplace=True)

label_encoders = {}
categorical_cols = ['Crop_Type']
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

X = df.drop(columns=['Crop_Yield'])
y = df['Crop_Yield']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_poly)
X_test_scaled = scaler.transform(X_test_poly)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open("poly_features.pkl", "wb") as f:
    pickle.dump(poly, f)

models = {
    "Random Forest": RandomForestRegressor(random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    "SVR": SVR(kernel='rbf'),
    "XGBoost": XGBRegressor(random_state=42),
    "ElasticNet": ElasticNet(random_state=42)
}

param_grids = {
    "Random Forest": {
        "n_estimators": [50, 100, 200],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
    },
    "Gradient Boosting": {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.01, 0.05, 0.1],
        "max_depth": [3, 5, 7],
    },
    "SVR": {
        "C": [0.1, 1, 10],
        "epsilon": [0.01, 0.1, 0.2],
    },
    "XGBoost": {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.01, 0.05, 0.1],
        "max_depth": [3, 5, 7],
    },
    "ElasticNet": {
        "alpha": [0.001, 0.01, 0.1, 1],
        "l1_ratio": [0.1, 0.5, 0.7, 0.9],
    },
}

best_model_name = None
best_model = None
best_r2 = -np.inf

for name, model in models.items():
    grid_search = GridSearchCV(model, param_grids[name], cv=5, scoring='r2', n_jobs=-1)
    grid_search.fit(X_train_scaled, y_train)
    y_pred = grid_search.predict(X_test_scaled)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mape = mean_absolute_percentage_error(y_test, y_pred)

    print(f"{name} Model - Best Params: {grid_search.best_params_}")
    print(f"{name} Model - R²: {r2:.4f}, MAE: {mae:.4f}, RMSE: {rmse:.4f}, MAPE: {mape:.4f}")

    if r2 > best_r2:
        best_r2 = r2
        best_model = grid_search.best_estimator_
        best_model_name = name

print(f"\nBest Model: {best_model_name} (R²: {best_r2:.4f})")

with open("best_ml_model.pkl", "wb") as f:
    pickle.dump(best_model, f)
with open("label_encoders.pkl", "wb") as f:
    pickle.dump(label_encoders, f)

dl_model = Sequential([
    Dense(512, activation='relu', kernel_initializer='he_normal', input_shape=(X_train_scaled.shape[1],)),
    BatchNormalization(),
    Dropout(0.5),
    Dense(256, activation='relu', kernel_initializer='he_normal'),
    BatchNormalization(),
    Dropout(0.5),
    Dense(128, activation='relu', kernel_initializer='he_normal'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(1, activation='linear')
])

optimizer = Adam(learning_rate=0.001)
dl_model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])

callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=1e-6)
]

history = dl_model.fit(
    X_train_scaled, y_train,
    epochs=100,
    batch_size=32,
    validation_data=(X_test_scaled, y_test),
    callbacks=callbacks,
    verbose=1
)

dl_model.save('deep_learning_crop_yield.h5')

dl_loss, dl_mae = dl_model.evaluate(X_test_scaled, y_test)
y_pred_dl = dl_model.predict(X_test_scaled)
dl_r2 = r2_score(y_test, y_pred_dl)
dl_mape = mean_absolute_percentage_error(y_test, y_pred_dl)

print(f"Deep Learning Model - MAE: {dl_mae:.4f}, R²: {dl_r2:.4f}, MAPE: {dl_mape:.4f}")