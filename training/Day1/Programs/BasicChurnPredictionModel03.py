# -*- coding: utf-8 -*-
"""
Created on Mon Mar 25 11:17:39 2024
Sklearn Pipeline For model Creation 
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
# Train-Test Split
# =============================================================================
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2, random_state=0)

# =============================================================================
# Object & Pipeline Creation

"""
A machine learning pipeline can be created by putting together a sequence 
of steps involved in training a machine learning model. 
It can be used to automate a machine learning workflow.
 The pipeline can involve pre-processing, feature selection, 
 classification/regression, and post-processing. 
 More complex applications may need to fit in other necessary steps
 within this pipeline.

Pipeline is a powerful tool to standardise your operations and chain then in a sequence 

create a simple pipeline of default sklearn estimators/transformers
create our own estimator/transformer
create a pipeline which will process features in a different way and then join them 

"""
# =============================================================================
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

import warnings
warnings.filterwarnings('ignore')


pipeline_svm = Pipeline(steps=[('tfOHE',ColumnTransformer([('encoder',OneHotEncoder(drop='first'), [1,2])],remainder='passthrough')),
                ('tfScaler',StandardScaler()),
                ('model',SVC(kernel='rbf'))])


pipeline_lr = Pipeline(steps=[('tfOHE',ColumnTransformer([('encoder',OneHotEncoder(drop='first'), [1,2])],remainder='passthrough')),
                ('tfScaler',StandardScaler()),
                ('model',LogisticRegression())])

pipeline_nb = Pipeline(steps=[('tfOHE',ColumnTransformer([('encoder',OneHotEncoder(drop='first'), [1,2])],remainder='passthrough')),
                ('tfScaler',StandardScaler()),
                ('model',GaussianNB())])


pipeline_dt = Pipeline(steps=[('tfOHE',ColumnTransformer([('encoder',OneHotEncoder(drop='first'), [1,2])],remainder='passthrough')),
                ('tfScaler',StandardScaler()),
                ('model',DecisionTreeClassifier())])

pipeline_knn = Pipeline(steps=[('tfOHE',ColumnTransformer([('encoder',OneHotEncoder(drop='first'), [1,2])],remainder='passthrough')),
                ('tfScaler',StandardScaler()),
                ('model',KNeighborsClassifier())])

# =============================================================================
# Model Training & Testing 
# =============================================================================
pipeList = [pipeline_svm,pipeline_lr,pipeline_nb,pipeline_dt,pipeline_knn]

pipeDict = {0:"Support Vector Machine",1:"Logistic Regression",2:"Naive Bayes",3:"DecisionTree",4:"KNN"}


for pipe in pipeList:
    pipe.fit(X_train,y_train)
    
for i , pipe in enumerate(pipeList):
    print("{0} Test Accuracy: {1}".format(pipeDict[i],pipe.score(X_test,y_test)))
    

# =============================================================================
# K-Fold Cross validation
# =============================================================================
from sklearn.model_selection import cross_val_score
cvs = cross_val_score(pipeline_svm,X_train,y_train,cv=10)

print("Mean of all score ", cvs.mean())
print("Std of all score ", cvs.std())

# =============================================================================
# Single Prediction
# =============================================================================
userInput = [[619, 'France', 'Female', 42, 2, 0.0, 1, 1, 1, 101348.88]]

prediction = pipeline_svm.predict(userInput)

print("Predicted value ", prediction[0])

# =============================================================================
# Saving all the Artifacts Encoder,Scaler, Model
# =============================================================================

import joblib

joblib.dump(pipeline_svm , 'modelPipeSVM.pkl')

    


































