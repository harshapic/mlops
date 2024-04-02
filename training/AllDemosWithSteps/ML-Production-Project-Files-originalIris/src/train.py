# -*- coding: utf-8 -*-
"""
Iris_Data_ClassifierModelCreation01.py
Random Forest Classifier
@author: TSE
"""

# =============================================================================
# Import Libraries
# =============================================================================
import pandas as pd
from sklearn.datasets import load_iris
import numpy as np
# =============================================================================
# Loading dataset
# =============================================================================
iris = load_iris()

X = iris.data
y = iris.target

# =============================================================================
# Tain-Test Split
# =============================================================================
from sklearn.model_selection import train_test_split
X_train,X_test , y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=0)

# =============================================================================
# Model Implementation
# =============================================================================
from sklearn.ensemble import RandomForestClassifier
classifier = RandomForestClassifier(n_estimators=10)
classifier.fit(X_train,y_train)


# =============================================================================
# Download Model 
# =============================================================================
import joblib
joblib.dump(classifier,r'C:\Users\adminuser\Desktop\ML-Production-Project-Files\artifacts\IrisModel.pkl')   # Preserve the Learning










