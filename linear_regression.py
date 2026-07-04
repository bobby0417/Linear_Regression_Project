# Import required libraries
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# -----------------------------
# Load Dataset
# -----------------------------
try:
    dataset_path = os.path.join("dataset", "house_price.csv")

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            "Dataset not found. Please place house_price.csv inside the dataset folder."
        )

    data = pd.read_csv(dataset_path)

except Exception as e:
    print("Error loading dataset:", e)
    exit()

# -----------------------------
# Check Missing Values
# -----------------------------
if data.isnull().sum().sum() > 0:
    data = data.dropna()

# -----------------------------
# Simple Linear Regression
# -----------------------------
X_simple = data[['Area']]
y = data['Price']

X_train, X_test, y_train, y_test = train_test_split(
    X_simple,
    y,
    test_size=0.2,
    random_state=42
)

simple_model = LinearRegression()
simple_model.fit(X_train, y_train)

y_pred = simple_model.predict(X_test)

print("\n===== Simple Linear Regression =====")
print("Intercept:", simple_model.intercept_)
print("Coefficient:", simple_model.coef_[0])

print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("RMSE:", mean_squared_error(y_test, y_pred) ** 0.5)
print("R2 Score:", r2_score(y_test, y_pred))

# -----------------------------
# Plot Regression Line
# -----------------------------
plt.figure(figsize=(8,5))
plt.scatter(X_simple, y, color="blue", label="Actual Data")
plt.plot(X_simple, simple_model.predict(X_simple),
         color="red", linewidth=2, label="Regression Line")

plt.title("Simple Linear Regression")
plt.xlabel("Area")
plt.ylabel("Price")
plt.legend()

os.makedirs("output", exist_ok=True)
plt.savefig("output/regression_plot.png")
plt.show()

# -----------------------------
# Multiple Linear Regression
# -----------------------------
X_multi = data[['Area', 'Bedrooms', 'Age']]

X_train, X_test, y_train, y_test = train_test_split(
    X_multi,
    y,
    test_size=0.2,
    random_state=42
)

multi_model = LinearRegression()
multi_model.fit(X_train, y_train)

predictions = multi_model.predict(X_test)

print("\n===== Multiple Linear Regression =====")

print("Intercept:")
print(multi_model.intercept_)

print("\nCoefficients:")

for feature, coef in zip(X_multi.columns, multi_model.coef_):
    print(feature, ":", coef)

print("\nEvaluation")

print("MAE:", mean_absolute_error(y_test, predictions))
print("MSE:", mean_squared_error(y_test, predictions))
print("RMSE:", mean_squared_error(y_test, predictions) ** 0.5)
print("R2 Score:", r2_score(y_test, predictions))

# -----------------------------
# User Prediction
# -----------------------------
print("\nPredict House Price")

try:
    area = float(input("Enter Area: "))
    bedrooms = int(input("Enter Bedrooms: "))
    age = int(input("Enter House Age: "))

    if area <= 0 or bedrooms <= 0 or age < 0:
        raise ValueError

    predicted_price = multi_model.predict([[area, bedrooms, age]])

    print("\nPredicted House Price = ₹{:,.2f}".format(predicted_price[0]))

except ValueError:
    print("Invalid input. Please enter valid positive numbers.")
except Exception as e:
    print("Error:", e)