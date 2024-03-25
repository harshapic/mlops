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

X = dataset.iloc[:, 3:13].values  # X 2d numpy array
y = dataset.iloc[:,13].values    # Y 1d array



