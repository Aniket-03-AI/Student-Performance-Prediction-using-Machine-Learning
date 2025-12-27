import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

data = {
    "study_hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "attendance": [50, 55, 60, 65, 70, 75, 80, 85, 90, 95],
    "score": [35, 40, 45, 50, 60, 65, 70, 80, 85, 90]
}

df = pd.DataFrame(data)
print(df)

X = df[["study_hours", "attendance"]]
y = df["score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

print("✅ Model trained successfully")

predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)

print("📉 Mean Absolute Error:", mae)

study_hours = int(input("Enter study hours per day: "))
attendance = int(input("Enter attendance percentage: "))

if study_hours < 0 or attendance < 0 or attendance > 100:
    print("❌ Invalid input")
else:
    predicted_score = model.predict([[study_hours, attendance]])
    print("📊 Predicted Student Score:", round(predicted_score[0], 2))

