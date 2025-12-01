# -*- coding: utf-8 -*-
"""
Created on Sun Nov 23 16:44:53 2025

@author: saksh
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.svm import SVC
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
df=load_iris()
dir(df)
df.feature_names
df1=pd.DataFrame(df.data,columns=df.feature_names)
print(df1.head())
df1['target']=df.target
print(df1.head())
print(df.target_names)
print(df1[df1.target==1].head())
df1['flower_name']=df1.target.apply(lambda x: df.target_names[x])
df1.head()
df0=df1[df1.target==0]
df3=df1[df1.target==1]
df2=df1[df1.target==2]
print(df0)
plt.xlabel('sepal length(cm)')
plt.ylabel('sepal width (cm)')
plt.scatter(df0['sepal length (cm)'], df0['sepal width (cm)'], color='blue',marker='+')
plt.scatter(df3['sepal length (cm)'], df3['sepal width (cm)'], color='red',marker='+')
plt.show()
plt.xlabel('petal length(cm)')
plt.ylabel('petal width (cm)')
plt.scatter(df0['petal length (cm)'], df0['petal width (cm)'], color='blue',marker='+')
plt.scatter(df3['petal length (cm)'], df3['petal width (cm)'], color='red',marker='+')

X=df1.iloc[:,:4]
print(X)
y=df1['target']
print(y)
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2)
print(len(X_train))
print(len(X_test))
model=SVC(kernel="linear")
model.fit(X_train,y_train)
pre=model.predict(X_test)
print(pre)
acc=accuracy_score(y_test,pre)*100
print("Accuracy: ",acc)
con=confusion_matrix(y_test,pre)
print("\n Confusion Matrix: ",con)
sns.pairplot(df1, hue='target', diag_kind='hist')
plt.show()