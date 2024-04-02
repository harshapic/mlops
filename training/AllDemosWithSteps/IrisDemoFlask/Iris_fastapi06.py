from fastapi import FastAPI,Response, File, UploadFile,Form
import uvicorn
from sklearn.datasets import load_iris
from pydantic import BaseModel
import io
import pandas as pd
import json

# http://127.0.0.1:8000/docs
# pip install fastapi uvicorn
# pip install python-multipart

import joblib
model = joblib.load(r'C:\Users\adminuser\Desktop\IrisDemoFlask\IrisModel.pkl')

# Loading Iris Dataset
iris = load_iris()

# Creating FastAPI instance
app = FastAPI()

# Creating class to define the request body for accepting input
# defining schema using pydantic.BaseModel and define fields as annotated attributes
class request_body(BaseModel):
	sepal_length : float
	sepal_width : float
	petal_length : float
	petal_width : float




# Creating an Endpoint to receive the data
# to make prediction on.
@app.post('/predictValues')
def predict(data : request_body):
	# Making the data in a form suitable for prediction
	test_data = [[
			data.sepal_length,
			data.sepal_width,
			data.petal_length,
			data.petal_width
	]]
	
	# Predicting the Class
	prediction = model.predict(test_data)[0]
	
	# Return the Result
	return { 'class' : iris.target_names[prediction]}

# define POST endpoint "insert" using async
@app.post("/predictFile")
async def insert(
  response: Response, # for returning the dataframe that we insert
  
  file: UploadFile = File()
):
  # retrieve insertion params as dictionary

  content = await file.read()

  with io.BytesIO(content) as data:
      if 'csv' in file.content_type:
          df = pd.read_csv(data)
          
    
  prediction = model.predict(df)
  return str(list(prediction))


@app.post("/predictForm")
async def login(sepal_length: int = Form(), sepal_width: int = Form(),
                petal_length: int = Form(),petal_width: int = Form()):
    prediction = model.predict([[sepal_length,sepal_width,petal_length,petal_width]])
    return {"class": json.dumps(prediction.tolist()),"value":iris.target_names[int(json.dumps(prediction.tolist())[1])]}

          
if __name__ == '__main__':
  uvicorn.run(app,host="127.0.0.1",port=8000)
