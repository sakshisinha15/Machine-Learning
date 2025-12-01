# -*- coding: utf-8 -*-
"""
Created on Mon Nov 24 10:07:40 2025

@author: saksh
"""

from sklearn.datasets import load_linnerud
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.inspection import DecisionBoundaryDisplay
lin=load_linnerud()
print(lin)
df=pd.DataFrame(lin.data,columns=lin.target_names)
print(df.info())
print(df.describe())
print(df.head())
num_col=['Chins','Situps','Jumps']
sc=MinMaxScaler()
df1=pd.DataFrame(sc.fit_transform(df[num_col]),columns=df[num_col])
print(df1.describe())
X=df1
y=lin.target_names
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
svcc=SVC(kernel="linear")
svcc.fit(X_train,y_train)
pre=svcc.predict(X_test)
acc=accuracy_score(y_test,pre)*100
print("Accuracy Score: ",acc)
con=confusion_matrix(y_test,pre)
print("Confusion Matrix: ",con)
classs=classification_report(y_test,pre)
print("Classification report: ",classs)
