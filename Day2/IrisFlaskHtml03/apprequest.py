# -*- coding: utf-8 -*-
"""
Created on Tue Mar 26 07:07:23 2024
appRequest.py    => Flask webservice with our own designed html UI
@author: adminuser
"""

import numpy as np
import joblib
from flask import Flask, request , render_template
from sklearn.datasets import load_iris

# Loading Iris Dataset
iris= load_iris()

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict',methods=['GET','POST'])
def predict():
    
    if request.method=='POST':
        v1 = float(request.form['s_length'])
        v2 = float(request.form['s_width'])
        v3 = float(request.form['p_length'])
        v4 = float(request.form['p_width'])

        userInput = np.array([[v1,v2,v3,v4]])
        
        IrisModel = joblib.load(r"IrisModel.pkl")
        
        prediction = IrisModel.predict(userInput)
        
        flowerClass = iris.target_names[prediction[0]]
        
        return render_template('home.html',output=flowerClass)
    
if __name__=='__main__':
    app.run()    



























