#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import joblib


# In[2]:


df=pd.read_csv('Linear_regression_dataset.csv',header='infer')


# In[3]:


df.sample(5)


# In[6]:


#create X ( input variables with all columns except for outout/target column )
X=df.loc[:,df.columns !='output']


# In[7]:


#create the y data with only output column
y=df['output']


# In[8]:


#Train the Linear Regression model on training dataset
lr = LinearRegression().fit(X, y)


# In[9]:


lr.score(X,y)


# In[12]:


joblib.dump(lr,'linear_regression_model.pkl')


# In[13]:


test_data=[600,588,90,0.358,0.333]


# In[14]:


pred_arr=np.array(test_data)
print(pred_arr)
preds=pred_arr.reshape(1,-1)
print(preds)
model=open("linear_regression_model.pkl","rb")
lr_model=joblib.load(model)
model_prediction=lr_model.predict(preds)
print(model_prediction)


# In[ ]:




