# -*- coding: utf-8 -*-
"""
Created on Mon Mar 25 08:56:47 2024

@author: adminuser
"""

#Import Libraries
# =============================================================================
# Import Libraries & Datasets
# =============================================================================
import numpy as np
import pandas as pd

dataset = pd.read_csv('Churn Modelling-Bank Customers.csv')

x = dataset.iloc[:, 3:12].values # x 2d numpy array
y = dataset.iloc[:,13].values # y 1d array

