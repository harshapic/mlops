# -*- coding: utf-8 -*-
"""
Flask Web Service Server at Host localhost port 8005
@author: TSE
"""


from flasgger import Swagger
from flask import Flask,request
import joblib
import numpy as np
import pandas as pd

model = joblib.load(r'C:\Users\adminuser\Desktop\IrisDemoFlask\IrisModel.pkl')

app = Flask(__name__)   # creates the Flask Instance
swagObj = Swagger(app)

@app.route('/model',methods=['POST'])
def app_predict():
    """Example endpoint returning a prediction of iris
    ---
    parameters:
      - name: s_length
        in: query
        type: number
        required: true
      - name: s_width
        in: query
        type: number
        required: true
      - name: p_length
        in: query
        type: number
        required: true
      - name: p_width
        in: query
        type: number
        required: true
    response:
        200:
            description: "text"
    """
    
    s_length = request.args.get('s_length')
    s_width = request.args.get('s_width')
    p_length = request.args.get('p_length')
    p_width = request.args.get('p_width')
    
    prediction = model.predict(np.array([[s_length,s_width,p_length, p_width]]))
    return "The prediction is {}".format(prediction[0])

@app.route('/predict_file',methods=['POST'])
def oraPredict_file():
    """Example endpoint returning a prediction of iris
    ---
    parameters:
      - name: input_file
        in: formData
        type: file
        required: true
    """
    input_data = pd.read_csv(request.files.get("input_file"),header=None)
    prediction = model.predict(input_data)
    return str(list(prediction))


if __name__=="__main__":
    app.run(port=8005, debug=True)











