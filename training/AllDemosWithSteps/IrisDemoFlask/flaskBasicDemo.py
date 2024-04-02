# -*- coding: utf-8 -*-
"""
Basic Demo on Flask
@author: TSE
"""

from flask import Flask
app = Flask(__name__)

@app.route('/')      # Routing is a way of mapping the URL directly to the code that creates the webpage 
def hello_work():
    return "Hello All, We present you Flask !!!"

if __name__ == '__main__':
    app.run()

