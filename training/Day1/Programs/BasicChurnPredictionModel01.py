# -*- coding: utf-8 -*-
"""
Created on Mon Mar 25 08:53:27 2024
Basic Chrun Prediction
@author: adminuser
"""
# =============================================================================
# Import Libraries & Datasets
# =============================================================================
import numpy as np
import pandas as pd

dataset = pd.read_csv('Churn Modelling-Bank Customers.csv')

X = dataset.iloc[:, 3:13].values  # X 2d numpy array, Input data
y = dataset.iloc[:,13].values    # Y 1d array, output data

# =============================================================================
# Encoding Column Geography ar index 1, Gender at Index 2
# =============================================================================

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

# Create Object of OneHotEncoder
# Encoder artifact which we need to preserve
colTF = ColumnTransformer([('encoder',OneHotEncoder(drop='first'), [1,2])],
                          remainder='passthrough')

X = colTF.fit_transform(X).astype('float')

# =============================================================================
# Train-Test Split
# =============================================================================
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2, random_state=0)

# =============================================================================
# Scaling of Values
# =============================================================================
from sklearn.preprocessing import StandardScaler
scObj = StandardScaler()

# Scaler artifact to preserver
scObj.fit(X_train)      # scale is learned

X_train = scObj.transform(X_train)
X_test = scObj.transform(X_test)

X_train[0,:]   # X_train[rowIndex, colIndex]  0th row , : all columns
intf = scObj.inverse_transform(X_train[0,:])

# =============================================================================
# Modle Implementation
# =============================================================================
from sklearn.svm import SVC
classifier = SVC(kernel='rbf')

classifier.fit(X_train,y_train)   # trained model classifier
# Trained Model artifact

# =============================================================================
# Model Testing
# =============================================================================
y_pred = classifier.predict(X_test)

from sklearn.metrics import accuracy_score, confusion_matrix
acc =  accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

# =============================================================================
# K-Fold Cross validation
# =============================================================================
from sklearn.model_selection import cross_val_score
cvs = cross_val_score(classifier,X_train,y_train,cv=10)

print("Mean of all score ", cvs.mean())
print("Std of all score ", cvs.std())

# =============================================================================
# Single Prediction
# =============================================================================
userInput = [[619, 'France', 'Female', 42, 2, 0.0, 1, 1, 1, 101348.88]]

# Encoding on userInput
userInputEncoded = colTF.transform(userInput).astype('float')

# Scale the userInput
userInputScaled = scObj.transform(userInputEncoded)
# Take prediction

prediction = classifier.predict(userInputScaled)

print("Predicted value ", prediction[0])

# =============================================================================
# Saving all the Artifacts Encoder,Scaler, Model
# =============================================================================

import joblib

joblib.dump(colTF , 'encoder.pkl')

joblib.dump(scObj , 'scaler.pkl')

joblib.dump(classifier , 'model.pkl')


























