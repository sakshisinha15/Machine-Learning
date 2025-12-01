# -*- coding: utf-8 -*-
"""
Created on Wed Nov 26 11:25:30 2025

@author: saksh
"""
#Q->Hands-on SLR(how diabetes disese develops worsen over time in a patient with respect to BMI)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error,r2_score,mean_absolute_error,root_mean_squared_error
from sklearn.linear_model import LinearRegression
dia=load_diabetes()
df=pd.DataFrame(dia.data,columns=dia.feature_names)
df['target']=dia.target
print(df['target'])
print(dia.feature_names)
print(df.info())
print(df.describe())
print(df.head(10))
sc=MinMaxScaler()
num_col=['age','sex','bmi','bp','s1','s2','s3','s4','s5','s6']
df_norm=pd.DataFrame(sc.fit_transform(df[num_col]),columns=num_col)
print(df_norm.describe())
X=df[['bmi']]
y=df[['target']]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(X_train,y_train)
plt.scatter(X,y,color='blue')
plt.plot(X,model.predict(X),color='red',linewidth=3)
plt.xlabel("BMI")
plt.ylabel("Diabetes")
plt.title("Linear regression fit")
plt.show()
y_pred=model.predict(X_test)
mse=mean_squared_error(y_test,y_pred)
print(f"Mean Squared Error (MSE): {mse:.4f}")
r=r2_score(y_test,y_pred)
print(f"R2 Score : {r:.4f}")
mae=mean_absolute_error(y_test,y_pred)
print(f"Mean absolute error: {mae:.4f}")
rmse=np.sqrt(mse)
print(f"Root mean Squared Error: {rmse:.4f}")