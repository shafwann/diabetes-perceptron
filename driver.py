from Perceptron import Perceptron
import pandas as pd
from sklearn.model_selection import train_test_split

#read data from .csv file
data=pd.read_csv("diabetes.csv")

# data.columns=["Glucose","BloodPressure","BMI","Age","Outcome"]
classes=data["Outcome"]
data=data.drop(columns="Outcome")

#splitting test and train data for diabetes dataset
x_train, x_test, y_train, y_test = train_test_split(data, classes, test_size=0.25, random_state=42)

model=Perceptron()
model.fit(x_train,y_train,0.5,10)

pred=model.predict(x_test)
print("accuracy: ",model.accuracy(pred,y_test))
print("weights: ",model.getweights())
print("\nInterpretasi Weights:")
print("Glucose:", model.getweights()[0])
print("BloodPressure:", model.getweights()[1])
print("BMI:", model.getweights()[2])
print("Age:", model.getweights()[3])