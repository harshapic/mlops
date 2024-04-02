# -*- coding: utf-8 -*-
"""
Client Request
@author: TSE
"""


serverURL_myMac = "http://127.0.0.1:8005/model"   # only on my laptop

import json
import requests

request_data = json.dumps({'s_length':5.9,'s_width':3.0,'p_length':5.1,'p_width':1.8})


response = requests.post(serverURL_myMac, request_data)

print("Prediction from my laptop ",response.text)

























