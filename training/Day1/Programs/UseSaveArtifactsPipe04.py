# -*- coding: utf-8 -*-
"""
Created on Mon Mar 25 11:44:34 2024
Use the Saved Pipeline
@author: adminuser
"""

import joblib

varModelPipe = joblib.load('modelPipeSVM.pkl')

userInput = [[619, 'France', 'Female', 42, 2, 0.0, 1, 1, 1, 101348.88]]

prediction = varModelPipe.predict(userInput)

print("Predicted value ", prediction[0])