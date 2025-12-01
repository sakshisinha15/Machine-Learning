# -*- coding: utf-8 -*-
"""
Created on Sat Oct 25 14:23:24 2025

@author: saksh
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay
#from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df1=sns.load_dataset('diamonds')
df1
print(df1.head(10))
print(df1.info())
print(df1.describe())
#for sample selection
#random_seed->use to generate the same copy of the random sample and use that as many time it is  executed  
np.random.seed(42)
ran=np.random.choice(df1.index,size=int(0.90*len(df1)),replace=False)
ran
#normalization
cols_to_normalize=['carat','depth','table','price','x','y','z']
print(cols_to_normalize)
scaler=MinMaxScaler()
df1_norm=pd.DataFrame(scaler.fit_transform(df1[cols_to_normalize]),columns=cols_to_normalize)
#print(np.sqrt(53940))

#summaries
print("\nOriginal Data Summary:")
print(df1.describe())
print("\nNormalized Data Summary: ")
print(df1_norm.describe())

#eextract training and testing dataset
df1_train=df1_norm.iloc[ran,:]
df1_test=df1_norm.drop(ran)

#target column('cut'),converted to categorical
df1_target=df1.loc[ran,'cut']
test_target=df1.drop(ran)['cut']

#knn
knn=KNeighborsClassifier(n_neighbors=22)
knn.fit(df1_train,df1_target)
pr=knn.predict(df1_test)

#confusion matrix
tab=confusion_matrix(test_target,pr,labels=df1['cut'].unique())
print("\nConfusion Matrix:\n",tab)

#accuracy
acc=accuracy_score(test_target,pr)*100
print("\n Model Accuracy: {:.2f}%".format(acc))
 


#above 70 % the accuracy is still okaymeans likely to be happen 