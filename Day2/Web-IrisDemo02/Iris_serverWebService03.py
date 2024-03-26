"""
Flask Web service Server at Host localhost & Port 8005

curl request from Client to Flask Server
curl  http://127.0.0.1:8005/model&s_length=5.9&s_width=3.0&p_length=5.1&p_width=1.8

# Anaconda Prompt
python Iris_serverWebService03.py

"""

from flask import Flask,request
import joblib
import numpy as np

modelIris = joblib.load(r'IrisModel.pkl')

app = Flask(__name__)

@app.route("/model", methods=["POST"])
def app_predict():
    varRequest_data = request.get_json(force=True)
    var_slen = varRequest_data['s_length']
    var_swidth = varRequest_data['s_width']
    var_plen = varRequest_data['p_length']
    var_pwidth = varRequest_data['p_width']
    
    userInput = np.array([[var_slen,var_swidth,var_plen,var_pwidth]]) # 2d numpy array
    
    prediction = modelIris.predict(userInput)
    
    return "The Prediction value is {}".format(prediction[0])    
    
    
if __name__=="__main__":
    app.run(port=8005)