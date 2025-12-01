# -*- coding: utf-8 -*-
"""
Created on Mon Dec  1 10:35:47 2025

@author: saksh
"""
###FOR GENERATIVE MODEL##################(Logistic regression)
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix,precision_score,f1_score,recall_score,classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_breast_cancer
from sklearn.naive_bayes import GaussianNB
#load dataset
cancer=load_breast_cancer()
data=pd.DataFrame(cancer.data,columns=cancer.feature_names)
data['target']=cancer.target
#view the structure
print(data.info())
print(data.describe())
#Normalize
scaler=MinMaxScaler()
data['mean radius']=scaler.fit_transform(data[['mean radius']])
print("\n After Normalization :-")
print(data[['mean radius']].describe())
#features of logistic regression 
X=data[['mean radius']]
y=data['target']
#train_test
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=95)
model=GaussianNB()
model.fit(X_train,y_train)
pred=model.predict(X_test)
acc=accuracy_score(y_test,pred)
f11=f1_score(y_test,pred)
con=confusion_matrix(y_test,pred)
pre=precision_score(y_test,pred)
re=recall_score(y_test,pred)
print("ACCURACY: ",acc*100)
print("F1 SCORE:- ",f11)
print("CONFUSION MATRIX:- ",con)
print("RECALL:- ",re)
print("CLASSIFICATION REPORT:-",classification_report(y_test,pred))
#plot
sns.scatterplot(x=X['mean radius'],y=y,hue=y,palette='Set1',alpha=0.6)
radius_vals=np.linspace(X['mean radius'].min(),X['mean radius'].max(),100).reshape(-1,1)
probs=model.predict_proba(radius_vals)[:,1]
plt.plot(radius_vals,probs,color='black',linewidth=2)
plt.xlabel("Mean Radius (Normalized)")
plt.ylabel("Probability of Malignant(target=1)")
plt.title("Logistic regression: Cancer Prediction Curve")
plt.grid(True)
plt.show()

