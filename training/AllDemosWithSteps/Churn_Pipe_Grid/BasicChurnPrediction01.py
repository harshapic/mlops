# -*- coding: utf-8 -*-
"""

Basic Algorithm  = BasicChurnPrediction01.py
@author: adminuser
"""


# =============================================================================
# Import Libraries & Datasets
# =============================================================================
import numpy as np
import pandas as pd

dataset = pd.read_csv("Churn Modelling-Bank Customers.csv")

X = dataset.iloc[:,3:13].values
y = dataset.iloc[:,13].values

# =============================================================================
# Encoding Column Geography at index 1 , Gender at index 2
# =============================================================================
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

# create object of OneHotEncoder

# artifact ohe.pkl
colTF = ColumnTransformer([('encoder',OneHotEncoder(drop='first'),
                            [1,2])], 
                            remainder='passthrough')

X = colTF.fit_transform(X).astype('float')

# =============================================================================
# Train-Test Split
# =============================================================================

from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test = train_test_split(X,y, test_size=0.2,
                                                 random_state=0)

# =============================================================================
# Scaling Of Values
# =============================================================================
from sklearn.preprocessing import StandardScaler
scObj = StandardScaler()

#artifact scaler.pkl
scObj.fit(X_train)   # scale is learned 

X_train = scObj.transform(X_train)  # apply the scaling
X_test = scObj.transform(X_test)    # apply the scaling

# X_train[0,:]
# intf = scObj.inverse_transform(X_train[0,:])


# =============================================================================
# Model Implementation
# =============================================================================

from sklearn.svm import SVC
classifier = SVC(kernel='rbf')

classifier.fit(X_train,y_train)  # trained model classifier
# artifact model.pkl

# =============================================================================
# Model Testing
# =============================================================================
y_pred = classifier.predict(X_test)

from sklearn.metrics import accuracy_score,confusion_matrix
acc = accuracy_score(y_test,y_pred)
cm =confusion_matrix(y_test,y_pred)

# =============================================================================
# K-Fold Cross validation
# =============================================================================
from sklearn.model_selection import cross_val_score
cvs = cross_val_score(classifier, X_train,y_train, cv=10)

print("Mean of all scores ", cvs.mean())
print("Std of all scores ", cvs.std())

# =============================================================================
# Accept Single input from user and send to model 
# =============================================================================

userInput = [[619, 'France', 'Female', 42, 2, 0.0, 1, 1, 1, 101348.88]]

#Encoding
userInputEncoded  = colTF.transform(userInput).astype('float')
#scaling
userInputScaled = scObj.transform(userInputEncoded)

#Take Prediction

prediction = classifier.predict(userInputScaled)

print("Predicted value ", prediction[0])

# =============================================================================
# Svaing All Artifacts to carry in Production Environment 
# =============================================================================

import pickle

pickle.dump(colTF, open('encoder.pkl','wb'))
pickle.dump(scObj, open('scaler.pkl','wb'))
pickle.dump(classifier, open('model.pkl','wb'))

























