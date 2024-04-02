
import numpy as np
import joblib
from flask import Flask, render_template, request

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict',methods=['GET','POST'])
def predict():
    if request.method == 'POST':
        v1 = float(request.form['var_1'])
        v2 = float(request.form['var_2'])
        v3 = float(request.form['var_3'])
        v4 = float(request.form['var_4'])
        v5 = float(request.form['var_5'])
        
        pred_args = [v1,v2,v3,v4,v5]        
        pred_arr = np.array(pred_args)        
        preds = pred_arr.reshape(1,-1)  # preds variable is numpy arr of shape 2d
    
        model = open(r"C:\Users\adminuser\Desktop\flaskLRDemo\linear_regression_model.pkl","rb")
        
        lr_model = joblib.load(model)
        
        model_prediction = lr_model.predict(preds)
        
        model_prediction = round(float(model_prediction),2)
        
    return render_template('home.html',output = model_prediction )

if __name__=='__main__':
    app.run(host='0.0.0.0')
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
