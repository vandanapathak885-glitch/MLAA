import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib
from utils.evaluate import evaluate_model

# Load dataset
df = pd.read_csv("data/traffic_data.csv")

# Encode Location
location_map = {'Intersection A': 0, 'Intersection B': 1, 'Intersection C': 2}
df['Location'] = df['Location'].map(location_map)

# Convert Time to datetime and extract hour
df['Time'] = pd.to_datetime(df['Time'], errors='coerce')
df['Hour'] = df['Time'].dt.hour

df.dropna(inplace=True)

# Features and target
X = df[['Location', 'Hour', 'Accidents']]
y = df['Vehicles']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print(evaluate_model(y_test, y_pred))

# Save
joblib.dump(model, "model/vehicle_count_model.pkl")
print("Model trained and saved in model/vehicle_count_model.pkl")
