# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# 1. Load the dataset
df = pd.read_csv('flood.csv')  # Replace with your actual file name

# 2. Exploratory Data Analysis (EDA)
print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())

# Visualize correlations
# plt.figure(figsize=(15,10))
# sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
# plt.title('Correlation Matrix')
# plt.show()

# 3. Data Preprocessing
# Fill missing values if any (example: with mean)
df.fillna(df.mean(), inplace=True)

# Features and target
X = df.drop('FloodProbability', axis=1)
y = df['FloodProbability']

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# 5. Model Training
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 6. Prediction and Evaluation
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse:.4f}")
print(f"R2 Score: {r2:.4f}")

# 7. Feature Importance
importances = model.feature_importances_
feature_names = X.columns
feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)

# plt.figure(figsize=(10,6))
# sns.barplot(x=feat_imp, y=feat_imp.index)
# plt.title('Feature Importances')
# plt.show()

# 8. Save the model (optional)
joblib.dump(model, 'flood_probability_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

# 9. Predict on new data (example)
# new_data = pd.DataFrame({...})  # Provide new data as a DataFrame
# new_data_scaled = scaler.transform(new_data)
# prediction = model.predict(new_data_scaled)