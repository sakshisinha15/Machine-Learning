# -*- coding: utf-8 -*-
"""
Created on Sun Nov 23 10:45:09 2025

@author: saksh
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
df=pd.read_csv("LungCap.csv")
print(df.info())
print(df.describe())
print(df.isnull().sum())
sc=MinMaxScaler()
df1=['LungCap','Age','Height']
dfnorm=pd.DataFrame(sc.fit_transform(df[df1]),columns=df1)
print(dfnorm.info())
print(dfnorm.describe())
X=dfnorm[['LungCap','Age','Height']]
y=df['Gender']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
knn= KNeighborsClassifier()
knn.fit(X_train,y_train)
pro=pd.DataFrame({'LungCap':[50.2],'Age':[32],'Height':[134.5]})
pre=knn.predict(X_test)
print(pre)
acc=accuracy_score(y_test,pre)*100
print("accuracy:",acc)
con=confusion_matrix(y_test,pre)
print("\nConfusion matrix:",con)
