from statistics import linear_regression, LinearRegression

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

data = {
    "study_hours": np.random.randint(1, 20, 120),
    "attendance_rate": np.random.randint(50, 100, 120),
    "assignment_score": np.random.randint(40, 100, 120),
    "sleep_hours": np.random.randint(4, 9, 120),
    "previous_grade": np.random.randint(40, 100, 120)
}

df = pd.DataFrame(data)

# Create realistic relationship
df["final_score"] = (
    2 * df["study_hours"] +
    0.3 * df["attendance_rate"] +
    0.4 * df["assignment_score"] +
    1.5 * df["sleep_hours"] +
    0.5 * df["previous_grade"] +
    np.random.randint(-10, 10, 120)   # noise
)
print(df.head())

#Defining features (X) and target (Y)
x= df.drop("final_score", axis=1) #all input variables
y=df["final_score"] #value to predict
print("\n Features shape:",x.shape)
print("\n Target shape:",y.shape)
print(x.head(10))
print("\n",y.head(10))

#Splitting the data into training and testing data
x_train, x_test, y_train, y_test = train_test_split(
    x,y, test_size=0.2, random_state=42
)
print("\n Training data:",x_train.shape)
print("Testing data:",x_test.shape)

#Training the model(linear regression)
model= LinearRegression()
model.fit(x_train,y_train)
#Now the model understands the dataset. The model has been training using real data patterns.

#Predicting the performance of the model.
#We test the intelligence of the model using data the model has never seen.
predictions= model.predict(x_test)
print("\n",predictions[:5]) #Predicted values
print("\n Actual values",y_test[:5].values) #The actual values of target variables

plt.scatter(y_test,predictions)
plt.xlabel("Actual final score")
plt.ylabel("Predicted final score")
plt.title("Actual vs predicted final score")

#Draw ideal prediction line
plt.plot([y_test.min(),y_test.max()],
         [y_test.min(), y_test.max()])
plt.show()