# -*- coding: utf-8 -*-
"""
Created on Tue Mar 26 04:22:27 2024

Simple python flask web app
python flaskDemo01.py
@author: Halvi Sriharsha
"""

from flask import Flask

app = Flask(__name__)

@app.route("/welcome")
def hello():
    return "Hello Flask!!"

@app.route("/info")
def info():
    return "Flask infor page"

if __name__=='__main__':
    app.run(port=5001)