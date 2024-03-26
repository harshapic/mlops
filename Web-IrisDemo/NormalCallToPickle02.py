# -*- coding: utf-8 -*-
"""
Normal Call To Pickle
@author: Halvi Sriharsha
"""
import joblib
model = joblib.load(r"IrisModel.pkl")

prediction = model.predict([[5.9,3.0,5.1,1.8]])

print("Prediction Class is ", prediction[0])
