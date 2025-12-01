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
from sklearn.metrics import r2_score,mean_squared_error
from sklearn.linear_model import LinearRegression
df=pd.read_csv("Lungcap.csv")
print(df.info())
print(df.describe())
 ##Normalixation
scaler=MinMaxScaler()
df[['Age','Height','LungCap']]=scaler.fit_transform(df[['Age','Height','LungCap']])
print("After Normalization\n")
print(df[['Age','Height','LungCap']].describe())
#scatter plot
plt.scatter(df['Age'],df['LungCap'])
plt.xlabel("Age(normalized)")
plt.ylabel("lung capicity")
plt.title("Scatterplot: age vs lung Capacity")
plt.grid(True)
plt.show()

#linear regresssion Model
X=df[['Age']]
y=df[['LungCap']]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(X_train,y_train)


#predict
checklungs=pd.DataFrame({'Age': [25]})
result=model.predict(checklungs)

print("Predicted Lung capacity for age 25:",result)
##plot regression line
plt.scatter(X,y,color='blue')
plt.plot(X,model.predict(X),color='red',linewidth=3)
plt.xlabel("AGe:")
plt.ylabel("Lung capacity")
plt.title("Linear regression fit")
plt.show()

#mean squared error
#measures average squared difference between actual and prediccted values
y_pred=model.predict(X_test)
mse=mean_squared_error(y_test,y_pred)
print(f"Mean Squared Error (MSE): {mse:.4f}")
r=r2_score(y_test,y_pred)
print(f"R2 Score : {r:.4f}")
#acc=accuracy_score(y_test, y_pred)*100
#print("Accuracy",acc)
#we cannot find the accuracy of this linear regression beacuse accuracy is not in linear regression
#because we dont have any classification