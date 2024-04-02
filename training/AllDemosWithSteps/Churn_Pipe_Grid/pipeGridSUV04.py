# -*- coding: utf-8 -*-
"""


@author: tsecl
"""




# =============================================================================
# Import Libraries & Datasets
# =============================================================================
import numpy as np
import pandas as pd

dataset = pd.read_csv("04SUV_Ad.csv")

X = dataset.iloc[:,[2,3]].values
y = dataset.iloc[:,4].values

# =============================================================================
# Train-Test Split
# =============================================================================

from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test = train_test_split(X,y, test_size=0.25,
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

import warnings
warnings.filterwarnings('ignore')

# Sklearn PipeLine

pipeline_preprosessing = Pipeline(steps=[('tfScaler',StandardScaler())])


pipe_model = Pipeline(steps=[('prepData',pipeline_preprosessing),
                              ('model',SVC())])

grid_param = [{"model": [SVC()],
                 "model__kernel": ['rbf','linear']
                 },
        
                {"model": [LogisticRegression()],
                 "model__penalty": ['l2','l1'],
                 },
                {"model": [LogisticRegression()],
                 "model__penalty": ['l2'],
                 "model__solver":['newton-cg','saga','sag','liblinear'] ##This solvers don't allow L1 penalty
                 },
                {"model": [RandomForestClassifier()],
                 "model__n_estimators": [10, 100, 300],
                 "model__max_depth":[5,8,15,25,30,None],
                 "model__min_samples_leaf":[1,2,5,10,15,100],
                 "model__max_leaf_nodes": [2, 5,10]}]


gridsearch = GridSearchCV(pipe_model, grid_param,cv=10,scoring="accuracy")



gridsearch.fit(X_train,y_train)

print(f"BEST SCORE: {gridsearch.best_score_}")

final_classifier = gridsearch.best_estimator_

print(f"VALIDATION_SCORE: {final_classifier.score(X_test,y_test)}")
print(f"\n\nBEST CLASSIFIER: {final_classifier}")

