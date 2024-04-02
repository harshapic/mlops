# -*- coding: utf-8 -*-
"""

SkLearn PipeLine For model Creation => ChurnPipeLine.py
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
# Train-Test Split
# =============================================================================

from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test = train_test_split(X,y, test_size=0.2,
                                                 random_state=0)

# =============================================================================
# Object and Pipeline creation
# =============================================================================
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

import warnings
warnings.filterwarnings('ignore')

# Sklearn PipeLine

pipelin_svm = Pipeline(steps=[('tfOHE',ColumnTransformer([('encoder',OneHotEncoder(drop='first'),[1,2])], remainder='passthrough')),
                              ('tfScaler',StandardScaler()),
                              ('model',SVC(kernel='rbf'))])

pipelin_lr = Pipeline(steps=[('tfOHE',ColumnTransformer([('encoder',OneHotEncoder(drop='first'),[1,2])], remainder='passthrough')),
                              ('tfScaler',StandardScaler()),
                              ('model',LogisticRegression())])

pipelin_nb = Pipeline(steps=[('tfOHE',ColumnTransformer([('encoder',OneHotEncoder(drop='first'),[1,2])], remainder='passthrough')),
                              ('tfScaler',StandardScaler()),
                              ('model',GaussianNB())])

pipelin_dt = Pipeline(steps=[('tfOHE',ColumnTransformer([('encoder',OneHotEncoder(drop='first'),[1,2])], remainder='passthrough')),
                              ('tfScaler',StandardScaler()),
                              ('model',DecisionTreeClassifier())])

# =============================================================================
# Model Training & Testing
# =============================================================================
pipeLineList = [pipelin_svm,pipelin_nb,pipelin_lr,pipelin_dt]

pipeDict = {0:"Support Vector Machine", 1:"Naive Bayes",2:"Logistic Regression",
            3:"Decision Tree"}


for pipe in pipeLineList:
    pipe.fit(X_train,y_train)
    
for i,pipe in enumerate(pipeLineList):    
    print("{0} Test Accuracy: {1}".format(pipeDict[i],pipe.score(X_test,y_test)))

# =============================================================================
# K-fold Cross validation
# =============================================================================

from sklearn.model_selection import cross_val_score
cvs = cross_val_score(pipelin_svm, X_train,y_train,cv=10)

print("Mean of all scores ", cvs.mean())
print("Std of all scores ", cvs.std())


# =============================================================================
# Accept Single input from user and send to model 
# =============================================================================

userInput = [[619, 'France', 'Female', 42, 2, 0.0, 1, 1, 1, 101348.88]]

#Take Prediction

prediction = pipelin_svm.predict(userInput)

print("Predicted value ", prediction[0])


# =============================================================================
# Svaing All Artifacts to carry in Production Environment 
# =============================================================================

import pickle

pickle.dump(pipelin_svm, open('pipeSVM.pkl','wb'))

















