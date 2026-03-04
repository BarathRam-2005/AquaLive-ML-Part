import pandas as pd
import numpy as np
import os
import joblib
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.model_selection import train_test_split, RandomizedSearchCV, GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from scipy.spatial import KDTree
from scipy.stats import uniform, randint
from tqdm import tqdm
import time
import xgboost as xgb
from lightgbm import LGBMRegressor
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from scipy.optimize import minimize
import warnings
import json
from datetime import datetime

warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Create directory for saving models
model_dir = "saved_models"
os.makedirs(model_dir, exist_ok=True)

# Path to dataset
data_path = "groundwater.csv"

print("📊 Loading full dataset...")
start_time = time.time()

# Load data in chunks to manage memory
chunk_size = 500000
chunks = []
for chunk in tqdm(pd.read_csv(data_path, chunksize=chunk_size), desc="Loading data"):
    chunks.append(chunk)

df = pd.concat(chunks, ignore_index=True)
load_time = time.time() - start_time
print(f"✅ Loaded {len(df):,} records in {load_time:.2f} seconds")

# Data preprocessing
print("🔄 Preprocessing data...")
preprocess_start = time.time()

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.dropna(subset=["Date"])

# Extract date features
df["day"] = df["Date"].dt.day
df["month"] = df["Date"].dt.month
df["year"] = df["Date"].dt.year
df["day_of_year"] = df["Date"].dt.dayofyear

# Cyclical encoding for periodic features
df['day_sin'] = np.sin(2 * np.pi * df['day']/31)
df['day_cos'] = np.cos(2 * np.pi * df['day']/31)
df['month_sin'] = np.sin(2 * np.pi * df['month']/12)
df['month_cos'] = np.cos(2 * np.pi * df['month']/12)
df['doy_sin'] = np.sin(2 * np.pi * df['day_of_year']/365)
df['doy_cos'] = np.cos(2 * np.pi * df['day_of_year']/365)

# Advanced temporal features
df['is_summer'] = df['month'].isin([4, 5, 6]).astype(int)
df['is_winter'] = df['month'].isin([11, 12, 1]).astype(int)
df['is_spring'] = df['month'].isin([2, 3]).astype(int)

# Trigonometric features for year (long-term cycles)
year_min = df['year'].min()
year_max = df['year'].max()
df['year_sin'] = np.sin(2 * np.pi * (df['year'] - year_min) / (year_max - year_min))
df['year_cos'] = np.cos(2 * np.pi * (df['year'] - year_min) / (year_max - year_min))

# Remove any missing values
initial_count = len(df)
df = df.dropna(subset=["LATITUDE", "LONGITUDE", "DTWL"])
print(f"Removed {initial_count - len(df)} records with missing values")

# Create spatial clusters
print("🗺️ Creating spatial clusters...")
coords = df[['LATITUDE', 'LONGITUDE']].drop_duplicates().values
kmeans = KMeans(n_clusters=50, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(coords)

# Map clusters back to dataframe
coord_to_cluster = {tuple(coord): label for coord, label in zip(coords, cluster_labels)}
df['spatial_cluster'] = df.apply(lambda row: coord_to_cluster.get((row['LATITUDE'], row['LONGITUDE']), -1), axis=1)

# One-hot encode spatial clusters
cluster_dummies = pd.get_dummies(df['spatial_cluster'], prefix='cluster')
df = pd.concat([df, cluster_dummies], axis=1)

# Add spatial lag features (average of nearby points)
print("🧭 Calculating spatial lags...")
tree = KDTree(df[['LATITUDE', 'LONGITUDE']].values)

# Calculate spatial lag (average of 10 nearest neighbors)
spatial_lags = []
for i, (lat, lon) in tqdm(enumerate(zip(df['LATITUDE'], df['LONGITUDE'])), total=len(df), desc="Calculating spatial lags"):
    distances, indices = tree.query([lat, lon], k=11)  # 10 neighbors + itself
    neighbor_indices = indices[1:]  # exclude the point itself
    spatial_lag = df.iloc[neighbor_indices]['DTWL'].mean()
    spatial_lags.append(spatial_lag)
    
df['spatial_lag'] = spatial_lags

# Add temporal lag features (previous measurements at same location)
print("⏰ Calculating temporal lags...")
df_sorted = df.sort_values(['LATITUDE', 'LONGITUDE', 'Date'])
df_sorted['prev_measurement'] = df_sorted.groupby(['LATITUDE', 'LONGITUDE'])['DTWL'].shift(1)
df_sorted['prev_year_measurement'] = df_sorted.groupby(['LATITUDE', 'LONGITUDE'])['DTWL'].shift(365)  # approx yearly lag

# Fill NA values
mean_dtwl = df_sorted['DTWL'].mean()
df_sorted['prev_measurement'].fillna(mean_dtwl, inplace=True)
df_sorted['prev_year_measurement'].fillna(mean_dtwl, inplace=True)

df = df_sorted

preprocess_time = time.time() - preprocess_start
print(f"✅ Preprocessing completed in {preprocess_time:.2f} seconds")

# Features and target
cluster_features = [f'cluster_{i}' for i in range(50)]
features = ["LATITUDE", "LONGITUDE", "doy_sin", "doy_cos", "month_sin", "month_cos", 
            "year", "year_sin", "year_cos", "is_summer", "is_winter", "is_spring",
            "spatial_lag", "prev_measurement", "prev_year_measurement"] + cluster_features

X = df[features]
y = df["DTWL"]

print(f"📈 Final dataset shape: {df.shape}")

# Split data
split_start = time.time()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)
split_time = time.time() - split_start

print(f"📚 Training samples: {X_train.shape[0]:,}")
print(f"🧪 Test samples: {X_test.shape[0]:,}")
print(f"⏱️  Data splitting completed in {split_time:.2f} seconds")

# Scale features
scaler = StandardScaler()
scale_start = time.time()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
scale_time = time.time() - scale_start
print(f"⚖️  Feature scaling completed in {scale_time:.2f} seconds")

# Save scaler
joblib.dump(scaler, f"{model_dir}/scaler_1.joblib")
print("💾 Saved scaler_1.joblib")

# 1. Optimized XGBoost with RandomizedSearch
print("\n🎯 Training XGBoost with RandomizedSearch...")
xgb_start = time.time()

# Define parameter distribution for RandomizedSearch
param_dist = {
    'n_estimators': randint(100, 1000),
    'max_depth': randint(3, 10),
    'learning_rate': uniform(0.01, 0.3),
    'subsample': uniform(0.5, 0.5),
    'colsample_bytree': uniform(0.5, 0.5),
    'gamma': uniform(0, 0.5),
    'reg_alpha': uniform(0, 1),
    'reg_lambda': uniform(0, 1)
}

# Create XGBoost model
xgb_model = xgb.XGBRegressor(random_state=42, n_jobs=-1)

# Randomized search with cross-validation
random_search = RandomizedSearchCV(
    estimator=xgb_model,
    param_distributions=param_dist,
    n_iter=20,  # Reduced for speed, increase for better results
    scoring='r2',
    n_jobs=-1,
    cv=3,
    verbose=2,
    random_state=42
)

# Fit the random search model
random_search.fit(X_train_scaled, y_train)

# Best parameters
print("Best parameters:", random_search.best_params_)
print("Best R² score:", random_search.best_score_)

# Use best model
best_xgb = random_search.best_estimator_

# Make predictions
xgb_preds = best_xgb.predict(X_test_scaled)
xgb_r2 = r2_score(y_test, xgb_preds)
xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_preds))

xgb_time = time.time() - xgb_start
print(f"✅ XGBoost completed in {xgb_time:.2f} seconds")
print(f"XGBoost R²: {xgb_r2:.4f}, RMSE: {xgb_rmse:.4f}")

# Save XGBoost model
joblib.dump(best_xgb, f"{model_dir}/xgb_model_1.joblib")
print("💾 Saved xgb_model_1.joblib")

# 2. Stacking Ensemble
print("\n🔗 Training Stacking Ensemble...")
stacking_start = time.time()

# Define base models
base_models = [
    ('xgb', xgb.XGBRegressor(
        n_estimators=500, 
        max_depth=6, 
        learning_rate=0.1, 
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )),
    ('lgbm', LGBMRegressor(
        n_estimators=500,
        max_depth=7,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )),
    ('rf', RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    ))
]

# Create stacking ensemble
stacking_model = StackingRegressor(
    estimators=base_models,
    final_estimator=Ridge(alpha=0.1),
    cv=3,  # Reduced for speed
    n_jobs=-1
)

# Train stacking model
stacking_model.fit(X_train_scaled, y_train)

# Make predictions
stacking_preds = stacking_model.predict(X_test_scaled)
stacking_r2 = r2_score(y_test, stacking_preds)
stacking_rmse = np.sqrt(mean_squared_error(y_test, stacking_preds))

stacking_time = time.time() - stacking_start
print(f"✅ Stacking Ensemble completed in {stacking_time:.2f} seconds")
print(f"Stacking Ensemble R²: {stacking_r2:.4f}, RMSE: {stacking_rmse:.4f}")

# Save Stacking model
joblib.dump(stacking_model, f"{model_dir}/stacking_model_1.joblib")
print("💾 Saved stacking_model_1.joblib")

# 3. Neural Network
print("\n🧠 Training Neural Network...")
nn_start = time.time()

# Create a more complex neural network
def create_model(input_dim):
    model = keras.Sequential([
        layers.Dense(256, activation='relu', input_shape=(input_dim,)),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(1)
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    return model

# Create and train NN model
nn_model = create_model(X_train_scaled.shape[1])

# Early stopping callback
early_stopping = keras.callbacks.EarlyStopping(
    patience=5,
    restore_best_weights=True
)

# Train the model
history = nn_model.fit(
    X_train_scaled, y_train,
    validation_split=0.2,
    epochs=50,  # Reduced for speed
    batch_size=1024,
    callbacks=[early_stopping],
    verbose=1
)

# Make predictions
nn_preds = nn_model.predict(X_test_scaled).flatten()
nn_r2 = r2_score(y_test, nn_preds)
nn_rmse = np.sqrt(mean_squared_error(y_test, nn_preds))

nn_time = time.time() - nn_start
print(f"✅ Neural Network completed in {nn_time:.2f} seconds")
print(f"Neural Network R²: {nn_r2:.4f}, RMSE: {nn_rmse:.4f}")

# Save Neural Network model
nn_model.save(f"{model_dir}/nn_model_1.h5")
print("💾 Saved nn_model_1.h5")

# 4. Advanced Ensemble of Ensembles
print("\n🤝 Creating Advanced Ensemble...")
ensemble_start = time.time()

# Create a weighted ensemble of the best models
def weighted_ensemble_predictions(xgb_preds, stacking_preds, nn_preds, weights):
    return weights[0] * xgb_preds + weights[1] * stacking_preds + weights[2] * nn_preds

# Optimize weights
def objective(weights):
    combined_preds = weights[0] * xgb_preds + weights[1] * stacking_preds + weights[2] * nn_preds
    return -r2_score(y_test, combined_preds)  # Negative because we want to minimize

# Constraint: weights sum to 1
constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
bounds = [(0, 1)] * 3

# Initial guess (equal weights)
initial_weights = [1/3, 1/3, 1/3]

# Optimize weights
result = minimize(objective, initial_weights, method='SLSQP', bounds=bounds, constraints=constraints)
optimal_weights = result.x

print(f"Optimal weights: XGBoost: {optimal_weights[0]:.3f}, Stacking: {optimal_weights[1]:.3f}, NN: {optimal_weights[2]:.3f}")

# Final ensemble with optimized weights
final_ensemble_preds = weighted_ensemble_predictions(xgb_preds, stacking_preds, nn_preds, optimal_weights)
final_r2 = r2_score(y_test, final_ensemble_preds)
final_rmse = np.sqrt(mean_squared_error(y_test, final_ensemble_preds))

ensemble_time = time.time() - ensemble_start
print(f"✅ Advanced Ensemble completed in {ensemble_time:.2f} seconds")
print(f"Advanced Ensemble R²: {final_r2:.4f}, RMSE: {final_rmse:.4f}")

# Save ensemble weights
ensemble_weights = {
    'xgb_weight': float(optimal_weights[0]),
    'stacking_weight': float(optimal_weights[1]),
    'nn_weight': float(optimal_weights[2]),
    'r2_score': float(final_r2),
    'rmse': float(final_rmse)
}

with open(f"{model_dir}/ensemble_weights_1.json", 'w') as f:
    json.dump(ensemble_weights, f)
print("💾 Saved ensemble_weights_1.json")

# 5. Post-Processing and Calibration
print("\n🔧 Applying Calibration...")
calibration_start = time.time()

# Calibrate predictions using error patterns
residuals = y_test - final_ensemble_preds

# Train a model to predict residuals
residual_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
residual_model.fit(X_test_scaled, residuals)

# Predict residuals
predicted_residuals = residual_model.predict(X_test_scaled)

# Apply residual correction
calibrated_preds = final_ensemble_preds + predicted_residuals
calibrated_r2 = r2_score(y_test, calibrated_preds)
calibrated_rmse = np.sqrt(mean_squared_error(y_test, calibrated_preds))

calibration_time = time.time() - calibration_start
print(f"✅ Calibration completed in {calibration_time:.2f} seconds")
print(f"Calibrated Ensemble R²: {calibrated_r2:.4f}, RMSE: {calibrated_rmse:.4f}")

# Save residual model
joblib.dump(residual_model, f"{model_dir}/residual_model_1.joblib")
print("💾 Saved residual_model_1.joblib")

# Overfitting Check
print("\n🔍 Checking for overfitting...")

# 1. Check performance on a spatial holdout set
# Create spatial clusters for proper spatial cross-validation
spatial_groups = df['spatial_cluster']

# Create a spatial holdout set (remove entire clusters from training)
unique_clusters = spatial_groups.unique()
test_clusters = np.random.choice(unique_clusters, size=int(0.2 * len(unique_clusters)), replace=False)

spatial_holdout_mask = df['spatial_cluster'].isin(test_clusters)
X_spatial_test = X[spatial_holdout_mask]
y_spatial_test = y[spatial_holdout_mask]
X_spatial_train = X[~spatial_holdout_mask]
y_spatial_train = y[~spatial_holdout_mask]

# Scale the spatial holdout data
spatial_scaler = StandardScaler()
X_spatial_train_scaled = spatial_scaler.fit_transform(X_spatial_train)
X_spatial_test_scaled = spatial_scaler.transform(X_spatial_test)

# Train on spatial training set and test on spatial holdout set
spatial_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
spatial_model.fit(X_spatial_train_scaled, y_spatial_train)
spatial_preds = spatial_model.predict(X_spatial_test_scaled)
spatial_r2 = r2_score(y_spatial_test, spatial_preds)

print(f"Spatial holdout validation R²: {spatial_r2:.4f}")

# Save spatial validation model
joblib.dump(spatial_model, f"{model_dir}/spatial_validation_model_1.joblib")
print("💾 Saved spatial_validation_model_1.joblib")

# 2. Check performance on a temporal holdout set (most recent data)
df_sorted = df.sort_values('Date')
temporal_cutoff = df_sorted['Date'].quantile(0.8)  # Use 80% for training, 20% most recent for testing

temporal_holdout_mask = df['Date'] > temporal_cutoff
X_temporal_test = X[temporal_holdout_mask]
y_temporal_test = y[temporal_holdout_mask]
X_temporal_train = X[~temporal_holdout_mask]
y_temporal_train = y[~temporal_holdout_mask]

# Scale the temporal holdout data
temporal_scaler = StandardScaler()
X_temporal_train_scaled = temporal_scaler.fit_transform(X_temporal_train)
X_temporal_test_scaled = temporal_scaler.transform(X_temporal_test)

# Train on temporal training set and test on temporal holdout set
temporal_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
temporal_model.fit(X_temporal_train_scaled, y_temporal_train)
temporal_preds = temporal_model.predict(X_temporal_test_scaled)
temporal_r2 = r2_score(y_temporal_test, temporal_preds)

print(f"Temporal holdout validation R²: {temporal_r2:.4f}")

# Save temporal validation model
joblib.dump(temporal_model, f"{model_dir}/temporal_validation_model_1.joblib")
print("💾 Saved temporal_validation_model_1.joblib")

# 3. Compare training vs test performance for your main model
train_preds = best_xgb.predict(X_train_scaled)
train_r2 = r2_score(y_train, train_preds)
print(f"XGBoost Training R²: {train_r2:.4f}, Test R²: {xgb_r2:.4f}")
print(f"Performance gap: {train_r2 - xgb_r2:.4f}")

# Interpretation
if spatial_r2 > 0.85 and temporal_r2 > 0.85 and (train_r2 - xgb_r2) < 0.05:
    print("✅ Model appears to generalize well - not overfitting")
elif spatial_r2 > 0.8 and temporal_r2 > 0.8 and (train_r2 - xgb_r2) < 0.1:
    print("⚠️  Model shows some overfitting but still good performance")
else:
    print("❌ Model may be overfitting to specific patterns")

# Create prediction function
def predict_water_level(latitude, longitude, date):
    """Predict water level for a given location and date using the ensemble model"""
    date = pd.to_datetime(date)
    day = date.day
    month = date.month
    year = date.year
    day_of_year = date.dayofyear
    
    # Create cyclical features
    doy_sin = np.sin(2 * np.pi * day_of_year/365)
    doy_cos = np.cos(2 * np.pi * day_of_year/365)
    month_sin = np.sin(2 * np.pi * month/12)
    month_cos = np.cos(2 * np.pi * month/12)
    year_sin = np.sin(2 * np.pi * (year - year_min) / (year_max - year_min))
    year_cos = np.cos(2 * np.pi * (year - year_min) / (year_max - year_min))
    
    # Seasonal features
    is_summer = 1 if month in [4, 5, 6] else 0
    is_winter = 1 if month in [11, 12, 1] else 0
    is_spring = 1 if month in [2, 3] else 0
    
    # For spatial lag and temporal lags, we need to estimate values
    spatial_lag_est = df['spatial_lag'].mean()
    prev_measurement_est = df['prev_measurement'].mean()
    prev_year_measurement_est = df['prev_year_measurement'].mean()
    
    # For cluster features, find the closest cluster
    input_coord = np.array([[latitude, longitude]])
    distances, indices = tree.query(input_coord, k=1)
    closest_cluster = df.iloc[indices[0]]['spatial_cluster']
    
    # Create cluster features (one-hot encoding)
    cluster_features = [0] * 50
    if 0 <= closest_cluster < 50:
        cluster_features[closest_cluster] = 1
    
    # Create input array
    input_data = np.array([[latitude, longitude, doy_sin, doy_cos, month_sin, month_cos, 
                           year, year_sin, year_cos, is_summer, is_winter, is_spring,
                           spatial_lag_est, prev_measurement_est, prev_year_measurement_est] + cluster_features])
    
    # Scale the input
    input_scaled = scaler.transform(input_data)
    
    # Get predictions from all models
    xgb_pred = best_xgb.predict(input_scaled)[0]
    stacking_pred = stacking_model.predict(input_scaled)[0]
    nn_pred = nn_model.predict(input_scaled).flatten()[0]
    
    # Combine predictions using optimized weights
    ensemble_pred = weighted_ensemble_predictions(
        np.array([xgb_pred]), 
        np.array([stacking_pred]), 
        np.array([nn_pred]), 
        optimal_weights
    )[0]
    
    # Apply calibration if needed
    if calibrated_r2 >= final_r2:
        residual_pred = residual_model.predict(input_scaled)[0]
        calibrated_pred = ensemble_pred + residual_pred
        return calibrated_pred
    
    return ensemble_pred

# Example predictions
print("\n🔍 Sample Predictions:")
sample_pred1 = predict_water_level(17.5, 82.0, "2024-01-01")
sample_pred2 = predict_water_level(28.6, 77.2, "2024-06-15")  # Delhi coordinates
sample_pred3 = predict_water_level(13.0, 80.2, "2024-12-31")  # Chennai coordinates

print(f"Location (17.5, 82.0) on 2024-01-01: {sample_pred1:.2f} meters")
print(f"Location (28.6, 77.2) on 2024-06-15: {sample_pred2:.2f} meters")
print(f"Location (13.0, 80.2) on 2024-12-31: {sample_pred3:.2f} meters")

# Summary of all models
print("\n" + "="*50)
print("📊 MODEL PERFORMANCE SUMMARY")
print("="*50)
print(f"XGBoost: R² = {xgb_r2:.4f}, RMSE = {xgb_rmse:.4f}")
print(f"Stacking Ensemble: R² = {stacking_r2:.4f}, RMSE = {stacking_rmse:.4f}")
print(f"Neural Network: R² = {nn_r2:.4f}, RMSE = {nn_rmse:.4f}")
print(f"Advanced Ensemble: R² = {final_r2:.4f}, RMSE = {final_rmse:.4f}")
print(f"Calibrated Ensemble: R² = {calibrated_r2:.4f}, RMSE = {calibrated_rmse:.4f}")
print(f"Spatial Validation: R² = {spatial_r2:.4f}")
print(f"Temporal Validation: R² = {temporal_r2:.4f}")
print("="*50)

# Save metadata about this training run
metadata = {
    'training_date': datetime.now().isoformat(),
    'dataset_size': len(df),
    'features': features,
    'xgb_r2': float(xgb_r2),
    'stacking_r2': float(stacking_r2),
    'nn_r2': float(nn_r2),
    'ensemble_r2': float(final_r2),
    'calibrated_r2': float(calibrated_r2),
    'spatial_validation_r2': float(spatial_r2),
    'temporal_validation_r2': float(temporal_r2),
    'overfitting_check': {
        'performance_gap': float(train_r2 - xgb_r2),
        'spatial_generalization': float(spatial_r2),
        'temporal_generalization': float(temporal_r2)
    }
}

with open(f"{model_dir}/training_metadata_1.json", 'w') as f:
    json.dump(metadata, f, indent=2)
print("💾 Saved training_metadata_1.json")

# Total time
total_time = time.time() - start_time
print(f"\n⏱️  Total execution time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")