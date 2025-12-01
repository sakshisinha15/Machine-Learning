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


df=pd.read_csv("BREAST CANCER.csv")
#view dataset structure
print(df.info())
print(df.head())
#split into train and test 
train=df.iloc[:450,:]
test=df.iloc[451:,:]

#normalize
scaler=MinMaxScaler()
#copy to preserve original data 
train_scaled=train.copy()
test_scaled=test.copy()

#identify numeric columns(excluding 'diagnosis')
num_cols=train.select_dtypes(include=[np.number]).columns
train_scaled[num_cols]=scaler.fit_transform(train[num_cols])
test_scaled[num_cols]=scaler.transform(test[num_cols])

#Train Naive-Bayes Model
X_train=train_scaled.drop('diagnosis',axis=1)
y_train=train_scaled['diagnosis']
X_test=test_scaled.drop('diagnosis',axis=1)
y_test=test_scaled['diagnosis']
model=GaussianNB()
model.fit(X_train,y_train)


#predict
pred=model.predict(X_test)

#Confusion Matrix and accuracy
dab=confusion_matrix(y_test,pred)
print("\nConfusion Matrix:\n",dab)
acc=accuracy_score(y_test,pred)*100
print(f"\nAccuracy: {acc:.2f}%")




