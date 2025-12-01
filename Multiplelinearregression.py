# -*- coding: utf-8 -*-
"""
Created on Mon Nov 17 10:18:08 2025

@author: saksh
"""

#Regression:-whenever predicaator is numeric
#classification:-whenever predicator is categorical
#linear regression:-model represents the linear relationship between a independent variable and dependent variable via a sloped straight line
#y=mx+c
#y->dependent
#x-independent
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error,r2_score,mean_absolute_error,root_mean_squared_error
from sklearn.linear_model import LinearRegression
df=pd.read_csv("Lungcap.csv")
print(df.info())
print(df.describe())
 ##Normalixation
scaler=MinMaxScaler()
df[['Age','Height','LungCap']]=scaler.fit_transform(df[['Age','Height','LungCap']])
print("After Normalization\n")
print(df[['Age','Height','LungCap']].describe())

#nultiple regresssion Model
X=df[['Age','Height']]
y=df[['LungCap']]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(X_train,y_train)
#predict
checklungs=pd.DataFrame({'Age': [25],'Height': [70], 'LungCap':[0]})
input_scaled=scaler.transform(checklungs)
input_scaled_df=pd.DataFrame(input_scaled,columns=['Age','Height','LungCap'])
chech=input_scaled_df[['Age','Height']]
result=model.predict(chech)
print("Predicted Lung capacity(normalizeed input):",result[0][0])
y_pred=model.predict(X_test)
plt.scatter(y_test,y_pred,color='purple')
plt.plot([0,1],[0,1],'r--')
plt.xlabel("Actual lung  capacity")
plt.ylabel("Predicted Lung Capacity")
plt.show()
mse=mean_squared_error(y_test,y_pred)
print(f"Mean Squared Error (MSE): {mse:.4f}")
r=r2_score(y_test,y_pred)
print(f"R2 Score : {r:.4f}")
mae=mean_absolute_error(y_test,y_pred)
print(f"Mean absolute error: {mae:.4f}")
rmse=np.sqrt(mse)
print(f"Root mean Squared Error: {rmse:.4f}")
#acc=accuracy_score(y_test, y_pred)*100
#print("Accuracy",acc)
#we cannot find the accuracy of this linear regression beacuse accuracy is not in linear regression
#because we dont have any classification