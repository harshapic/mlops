"""
Flask  + flasgger		=> Host the model with a UI designed by using "flassger python module" and
					associate it with the model and host it  as a web service
					=> predictions would be taken just using the URL & interact with the UI
					=> "flassger python module" allows us to design UI within python scripts using YAML syntax

Flask web service with UI designed using flasgger python module


# Anaconda Prompt

python Iris_Flassger05.py
"""

from flasgger import Swagger
from flask import Flask,request
import joblib
import numpy as np
import pandas as pd

modelIris = joblib.load(r'IrisModel.pkl')

app = Flask(__name__)   # create the Flask web service
swagObj = Swagger(app)   # Associate Swagger UI with Flask web service URL

@app.route("/model", methods=["POST"])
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
   
    var_slen = request.args.get('s_length')
    var_swidth = request.args.get('s_width')
    var_plen = request.args.get('p_length')
    var_pwidth = request.args.get('p_width')
    
    userInput = np.array([[var_slen,var_swidth,var_plen,var_pwidth]]) # 2d numpy array
    
    prediction = modelIris.predict(userInput)
    
    return "The Prediction class is {}".format(prediction[0])

@app.route("/file", methods=["POST"])
def file_predict():
    """Example endpoint returning a prediction of iris from input file
    ---
    parameters:
      - name: input_file
        in: formData
        type: file
        required: true
    """    
    varInputData = pd.read_csv(request.files.get("input_file"), header=None)
    prediction = modelIris.predict(varInputData)
    return str(list(prediction))    
    
    
    
if __name__=="__main__":
    app.run(port=8005)
    
    
    
    
    
    
    
    
    
    
    
    
    