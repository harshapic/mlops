# -*- coding: utf-8 -*-
"""
Flask Web Service Server at Host localhost port 8005
@author: TSE
"""

from flask import Flask, request
import joblib
import numpy as np

model = joblib.load(r"C:\Users\adminuser\Desktop\IrisDemoFlask\IrisModel.pkl")

app = Flask(__name__)   # create the flask instance

@app.route('/model', methods=['POST'])
def app_predict():
    request_data = request.get_json(force=True)  # mimie type is ignored force=True
    s_length = request_data['s_length']
    s_width = request_data['s_width']
    p_length = request_data['p_length']
    p_width = request_data['p_width']
    
    prediction = model.predict(np.array([[s_length,s_width,p_length,p_width]]))
    
    return "The Predicted value is {}".format(prediction[0])

if __name__=="__main__":
    app.run(port=8005,debug=True)
    















