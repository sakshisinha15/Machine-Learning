# -*- coding: utf-8 -*-
"""
Created on Mon Nov 24 10:33:41 2025

@author: saksh
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
df=pd.read_excel("Dataset.xlsx")
print(df.info())
print(df.describe())
print(df.isnull().sum())
scaler=MinMaxScaler()
df1=pd.DataFrame(scaler.fit_transform(df.iloc[:,2:]),columns=df[2:])
X=df1
y=df['review_type']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
nv=GaussianNB()
nv.fit(X_train,y_train)
pre=nv.predict(X_test)
acc=accuracy_score(y_test,pre)*100
print("Accuracy Score: ",acc)
con=confusion_matrix(y_test,pre)
print("Confusion Matrix: ",con)
classs=classification_report(y_test,pre)
print("Classification report: ",classs)