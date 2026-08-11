import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv(Breastcancer_dataset2.csv")
print(df)

# X = Indepedent Variables | y = Target Variable
x = df.drop("Classification", axis=1)
y = df["Classification"]

# Splitting Data into Train & Test
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Creating a new LogisticRegression model object
model = LogisticRegression()

# Training the model with training set
model.fit(x_train, y_train)

# Making model predict disease
y_pred = model.predict(x_test)

print("Predicted Disease:", y_pred)
print("\n")
print("Actual Disease:   ", y_test.values)

# Evaluating Model Accuracy
cr = classification_report(y_pred, y_test)
print(cr)

# Predicting Breast Cancer from a new patient's data
new_patient_data = [[71, 25.510204, 112, 10.395, 2.871792, 19.0653, 5.486100, 42.74470, 799.898]]
result = model.predict(new_patient_data)

print('''Breast Cancer Prediction based on;

1. Age: 71, 
2. BMI: 25.510204,
3. Glucose: 112,
4. Insulin: 10.395,
5. HOMA: 2.871792,
6. Leptin: 19.0653,
7. Adiponectin: 5.486100
8. Resistin: 42.74470,
9. MCP.1: 799.898''')

print("\n")

from IPython.display import display, HTML

if result == 1:
    display(HTML('<span style="color:#FF0000; font-size:28px; font-weight:bold">🚨 Cancer Detected</span>'))
elif result == 0:
    display(HTML('<span style="color:#008000; font-size:28px; font-weight:bold">✅ No Disease</span>'))
else:
    display(HTML('<span style="color:#FF8C00; font-size:28px; font-weight:bold">❌ Invalid Input</span>'))

