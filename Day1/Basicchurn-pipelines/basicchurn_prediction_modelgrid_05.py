# -*- coding: utf-8 -*-
"""
Created on Mon Mar 25 11:50:00 2024
Gird Serach Best Model with Hyperparameter Tunning
@author: Halvi Sriharsha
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
# =============================================================================
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

import warnings
warnings.filterwarnings('ignore')

pipeline_preprocessing = Pipeline(steps=[('tfOHE',ColumnTransformer([('encoder',OneHotEncoder(drop='first'), [1,2])],remainder='passthrough')),
                ('tfScaler',StandardScaler())])

pipe_model = Pipeline(steps=[('prepData',pipeline_preprocessing),
                             ('model',SVC())])

grid_param = [{"model":[SVC()],
               "model__kernel":['rbf','linear']
               },
              
              {"model":[LogisticRegression()],
               "model__penalty":['l2','l1']
               },
              
              {"model":[LogisticRegression()],
               "model__penalty":['l2'],
               "model__solver":['newton-cg','saga','sag','liblinear']
               },
              {"model":[RandomForestClassifier()],
               "model__n_estimators":[10,100,300],
               "model__max_depth":[5,8,15,25,30,None]
               }]

RandomForestClassifier()

from sklearn.model_selection import GridSearchCV

gridSearch = GridSearchCV(pipe_model, grid_param, cv=10, scoring='accuracy')

gridSearch.fit(X_train,y_train)

print("Best score ", gridSearch.best_score_)

final_model = gridSearch.best_estimator_

print("Validation score ", final_model.score(X_test,y_test))
print("Best Model", final_model)












