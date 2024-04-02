# -*- coding: utf-8 -*-
"""

Using Pipe Pickle => usingPipeLine.py
@author: adminuser
"""


# =============================================================================
# Read the Pickle 
# =============================================================================

import pickle
model = pickle.load(open('pipeSVM.pkl','rb'))

# =============================================================================
# Accept Single input from user and send to model 
# =============================================================================

prediction = model.predict([[619, 'France', 'Female', 42, 2, 0.0, 1, 1, 1, 101348.88]])
print("Predicted value ", prediction[0])

# =============================================================================
# ReTrain the Model
# =============================================================================

import pandas as pd
datasetNew = pd.read_csv(r'C:\Users\adminuser\Desktop\PracticeFiles\PipeLineDataReTrain\TrainLessValues.csv')

model.fit(datasetNew.iloc[:,0:-1].values,
          datasetNew.iloc[:,-1].values)

model.score(pd.read_csv(r'C:\Users\adminuser\Desktop\PracticeFiles\PipeLineDataReTrain\fileX_test.csv'),
            pd.read_csv(r'C:\Users\adminuser\Desktop\PracticeFiles\PipeLineDataReTrain\filey_test.csv'))

# =============================================================================
# Save the New model
# =============================================================================

pickle.dump(model, open("pipeSVM_v1_01.pkl",'wb'))






