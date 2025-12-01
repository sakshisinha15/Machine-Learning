# -*- coding: utf-8 -*-
"""
Created on Wed Oct 29 10:24:03 2025

@author: saksh


"""
#train and test error->length not equal
#improving the acuracy->home task
#random sample
#excluiding the 1st column
#improve the accuracy->labtation method,increase or decreasing the train and test 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix,accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree

df=pd.read_csv("BREAST CANCER.csv")
#view dataset structure
print(df.info())
print(df.head())
print(df.describe())
#normalize

scaler=MinMaxScaler()
num_cols=df.select_dtypes(include=[np.number]).columns
num=pd.DataFrame(scaler.fit_transform(df[num_cols]),columns=num_cols)
X=num
y=df['diagnosis']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.1,random_state=42,stratify=y)

model=DecisionTreeClassifier()
model.fit(X_train,y_train)

plot_tree(model,filled=True)
plt.show()

#predict
pred=model.predict(X_test)

#Confusion Matrix and accuracy
dab=confusion_matrix(y_test,pred)
print("\nConfusion Matrix:\n",dab)
acc=accuracy_score(y_test,pred)*100
print(f"\nAccuracy: {acc:.2f}%")




