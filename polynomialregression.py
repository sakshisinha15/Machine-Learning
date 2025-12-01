# -*- coding: utf-8 -*-
"""
Created on Mon Dec  1 09:12:10 2025

@author: saksh
"""

#polynomial regression
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import  PolynomialFeatures
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score,mean_absolute_error
#load dataset
data=fetch_california_housing()
X=data.data[:,0].reshape(-1,1)#medInc features
y=data.target#medhouseval
#polynomial transformation(degree=2)
poly=PolynomialFeatures(degree=8)
X_poly=poly.fit_transform(X)
#fit polynomial_feAatures
model=LinearRegression()
model.fit(X_poly,y)
#prediction
y_pred=model.predict(X_poly)
mse=mean_squared_error(y,y_pred)
print(f"Mean Squared Error (MSE): {mse:.4f}")
r=r2_score(y,y_pred)
print(f"R2 Score : {r:.4f}")
mae=mean_absolute_error(y,y_pred)
print(f"Mean absolute error: {mae:.4f}")
rmse=np.sqrt(mse)
print(f"Root mean Squared Error: {rmse:.4f}")
#plot
plt.scatter(X,y,label="Actual Data",alpha=0.5)
plt.scatter(X,y_pred,label="Polynomial fit(degree=2)",alpha=0.5)
plt.xlabel("Median Label")
plt.ylabel("Median house value")
plt.legend()
plt.show()
############CONCLUSION#############
##AS we compare the degree from 2 to 7 ,the rmse score is both increasing and decreasing from the range 2 to 7
#and for the nest performance model the rmse score must be high so while comparing to degree 8 ,we got the maximum rmse score and above degree 8 the rmse score is decreasing after 8
