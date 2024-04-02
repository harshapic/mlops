# -*- coding: utf-8 -*-
"""
Normal Call To Pickle
@author: TSE
"""
import joblib
model = joblib.load(r'C:\Users\adminuser\Desktop\ML-Production-Project-Files\artifacts\IrisModel.pkl')

from sklearn.datasets import load_iris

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
_,X_test , _, y_test = train_test_split(X,y,test_size=0.2,random_state=0)

# =============================================================================
# Model Testing
# =============================================================================
y_pred = model.predict(X_test)

from sklearn.metrics import mean_squared_error
mse = mean_squared_error(y_pred,y_test)

print("Mean Squared Error OF Model",mse)






