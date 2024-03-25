# -*- coding: utf-8 -*-
"""
Created on Mon Mar 25 11:14:25 2024

@author: Halvi Sriharsha
"""
import joblib

varScaler = joblib.load('scaler.pkl')
varEncoder = joblib.load('encoder.pkl')
varModel = joblib.load('model.pkl')

userInput = [[619, 'France', 'Female', 42, 2, 0.0, 1, 1, 1, 101348.88]]

encodedInput = varEncoder.transform(userInput).astype('float')

scaledInput = varScaler.transform(encodedInput)

prediction = varModel.predict(scaledInput)

print("Predicted value ", prediction[0])
