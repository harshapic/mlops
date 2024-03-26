# -*- coding: utf-8 -*-
"""
Created on Tue Mar 26 09:37:07 2024
Model Hosting using Streamlit web service and UI 
@author: Halvi Sriharsha


# anaconda prompt

streamlit run Iris_streamlit_07.py

"""

import streamlit
import joblib
import numpy as np
import pandas as pd

irisModel = joblib.load(r'IrisModel.pkl')

def run():
    streamlit.title("Iris Flower Category Prediction- Oracle India development Center")
    html_temp="""
            Demo Code
    """
    streamlit.markdown(html_temp)
    
    s_length = streamlit.text_input("s_length")
    s_width = streamlit.text_input("s_width")
    p_length = streamlit.text_input("p_length")
    p_width = streamlit.text_input("p_width")
    
    prediction=""
    
    if streamlit.button("Predict"):
        prediction = irisModel.predict(np.array([[s_length,s_width,p_length,p_width]]))
        
    streamlit.success("The prediction is {}".format(prediction[0]))
    
if __name__=='__main__'    :
    run()