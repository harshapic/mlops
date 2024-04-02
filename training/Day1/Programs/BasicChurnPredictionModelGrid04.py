# -*- coding: utf-8 -*-
"""
Created on Mon Mar 25 11:50:00 2024
Gird Serach Best Model with Hyperparameter Tunning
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
GridSearchCV is the process of performing hyperparameter tuning in order to determine 
the optimal values for a given model.  
the performance of a model significantly depends on the value of hyperparameters. 
There is no way to know in advance the best values for hyperparameters so ideally, 
we need to try all possible values to know the optimal values. 
Doing this manually could take a considerable amount of time and resources and thus we use 
GridSearchCV to automate the tuning of hyperparameters.

GridSearchCV is a function that comes in Scikit-learn’s(or SK-learn) 
model_selection package.So an important point here to note is that we need to have the 
Scikit learn library installed on the computer. This function helps to loop through 
predefined hyperparameters and fit your estimator (model) on your training set. 
So, in the end, we can select the best parameters from the listed hyperparameters 
in the variable grid_params.
GridSearchCV also performs cross validation by accepting cv=__ as parameters to define 
number of folds

gridSearch.best_score_  returns the best score after searching for best model

gridSearch.best_estimator_   returns the best model with the optimal value of hyper parameter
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


from sklearn.model_selection import GridSearchCV

gridSearch = GridSearchCV(pipe_model, grid_param, cv=10, scoring='accuracy')

gridSearch.fit(X_train,y_train)

print("Best score ", gridSearch.best_score_)

final_model = gridSearch.best_estimator_

print("Validation score ", final_model.score(X_test,y_test))
print("Best Model", final_model)












