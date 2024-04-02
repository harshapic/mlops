from monitoring.prometheus import REQUEST_TIME, start_http_server, COUNT_p, COUNT_w
import joblib
from fastapi import FastAPI,Response, File, UploadFile
import uvicorn
from sklearn.datasets import load_iris
import io
import pandas as pd


# http://127.0.0.1:8081/docs


model = joblib.load(r'C:\Users\adminuser\Desktop\ML-Production-Project-Files\artifacts\IrisModel.pkl')

# Loading Iris Dataset
iris = load_iris()

# Creating FastAPI instance
app = FastAPI()


@REQUEST_TIME.time()
@app.post("/predictFile")
async def insert(
  response: Response, # for returning the dataframe that we insert
  
  file: UploadFile = File(...)
):
    
  # retrieve insertion params as dictionary
    COUNT_w.inc()
    content = await file.read()

    with io.BytesIO(content) as data:
        if 'csv' in file.content_type:
            df = pd.read_csv(data).values
          
    

    prediction=[]
    for row in range(len(df)):  
        prediction.append(iris.target_names[model.predict(df[row].reshape(1,4))[0]])
        COUNT_p.inc()
    return str(list(prediction))


          
if __name__ == '__main__':

    start_http_server(5000)
    
    uvicorn.run(app,host="localhost",port=8081)
