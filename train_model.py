import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import pickle

# 1. Load the medical dataset
url = "https://raw.githubusercontent.com/kb22/Heart-Disease-Prediction/master/dataset.csv"
data = pd.read_csv(url)

# 2. Separate features and target
X = data.drop('target', axis=1)
y = data['target']

# 3. Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Scale features (Important for ML performance)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# 5. Train the Random Forest Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# 6. Save the model and scaler to use in the web app
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("✅ SUCCESS: AI Model trained and saved as model.pkl")