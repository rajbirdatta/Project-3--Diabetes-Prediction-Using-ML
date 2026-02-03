import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import svm
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

dataset = pd.read_csv('diabetes.csv')   

X = dataset.drop(columns='Outcome', axis=1)
Y = dataset['Outcome']

scaler = StandardScaler()
scaler.fit(X)
standardized_data = scaler.transform(X)
X = standardized_data

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, stratify=Y, random_state=2)

classifier = svm.SVC(kernel='linear')
classifier.fit(X_train, Y_train)

X_train_prediction = classifier.predict(X_train)
training_data_accuracy = accuracy_score(X_train_prediction, Y_train)
print(f'SVM Training Accuracy: {training_data_accuracy:.2f}')

X_test_prediction = classifier.predict(X_test)
test_data_accuracy = accuracy_score(X_test_prediction, Y_test)
print(f'SVM Test Accuracy: {test_data_accuracy:.2f}')

dt = DecisionTreeClassifier(random_state=0, max_depth=3)
dt.fit(X_train, Y_train)

dt_train_pred = dt.predict(X_train)
print(f'Decision Tree Training Accuracy: {accuracy_score(dt_train_pred, Y_train):.2f}')

dt_test_pred = dt.predict(X_test)
print(f'Decision Tree Test Accuracy: {accuracy_score(dt_test_pred, Y_test):.2f}')

mlp = MLPClassifier(random_state=42, max_iter=500)
mlp.fit(X_train, Y_train)

mlp_train_pred = mlp.predict(X_train)
print(f'MLP Training Accuracy: {accuracy_score(mlp_train_pred, Y_train):.2f}')

mlp_test_pred = mlp.predict(X_test)
print(f'MLP Test Accuracy: {accuracy_score(mlp_test_pred, Y_test):.2f}')

input_data = (5,166,72,19,175,25.8,0.587,51)
input_data_as_numpy_array = np.asarray(input_data)
input_data_reshaped = input_data_as_numpy_array.reshape(1,-1)
std_data = scaler.transform(input_data_reshaped)

prediction = classifier.predict(std_data)

if (prediction[0] == 0):
  print('The person is not diabetic')
else:
  print('The person is diabetic')

plt.figure(figsize=(10, 6))
plt.scatter(dataset['Glucose'], dataset['BMI'], c=dataset['Outcome'], cmap='viridis', alpha=0.7)
plt.xlabel('Glucose Level')
plt.ylabel('BMI')
plt.title('Diabetes Data: Glucose vs BMI')
plt.colorbar(label='Outcome (0=No, 1=Yes)')
plt.show()