import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load Dataset
df = pd.read_csv("housing.csv")

# Handle Missing Values
df['total_bedrooms'] = df['total_bedrooms'].fillna(
    df['total_bedrooms'].median()
)

# Convert Text Data into Numbers
df = pd.get_dummies(df, columns=['ocean_proximity'])

# Features and Target
X = df.drop('median_house_value', axis=1)
y = df['median_house_value']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Data Split Successfully!")

# Train Model
model = LinearRegression()

model.fit(X_train, y_train)

print("Model Trained Successfully!")

# Predictions
predictions = model.predict(X_test)

# Accuracy
score = r2_score(y_test, predictions)

print("R2 Score:", score)

# Sample Prediction
sample_house = X_test.iloc[0]

predicted_price = model.predict([sample_house])

print("Predicted House Price:", predicted_price[0])


import matplotlib.pyplot as plt

plt.scatter(y_test, predictions)

plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")

plt.show()