# -*- coding: utf-8 -*-
"""
Using the Pickle=> usingPickles.py
@author: adminuser
"""

# =============================================================================
# Svaing All Artifacts to carry in Production Environment 
# =============================================================================

import pickle

encoder = pickle.load( open('encoder.pkl','rb'))
scaler = pickle.load( open('scaler.pkl','rb'))
model = pickle.load( open('model.pkl','rb'))

# =============================================================================
# Accept Single input from user and send to model 
# =============================================================================

userInput = [[619, 'France', 'Female', 42, 2, 0.0, 1, 1, 1, 101348.88]]

#Encoding
userInputEncoded  = encoder.transform(userInput).astype('float')
#scaling
userInputScaled = scaler.transform(userInputEncoded)

#Take Prediction

prediction = model.predict(userInputScaled)

print("Predicted value ", prediction[0])

