# -*- coding: utf-8 -*-
"""
Created on Mon Nov 17 11:47:03 2025

@author: saksh
"""

# -*- coding: utf-8 -*-
"""
Created on Wed Oct 22 11:39:20 2025

@author: saksh
"""

##IMPORT THE LIBRARIES
#MINMAXSCALER-DATA NORMALIZATION
#kneigbors-knn algo
#evaluation-confusion maetrics (best to evaluatre the classifiers)

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay
#from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
##k=train datat entries
#LOAD THE DATASET
df=sns.load_dataset('iris')
print(df.info())
#Generate random indices for 90% of the rows
np.random.seed(42)
ran=np.random.choice(df.index,size=int(0.9*len(df)),replace=False)
ran
print(df.info())
#normalization using minmaxscaler (same as R normalization function)
scaler=MinMaxScaler()
iris_norm=pd.DataFrame(scaler.fit_transform(df.iloc[:,0:4]),columns=df.columns[0:4])

#summaries
print("\nOriginal Data Summary:")
print(df.describe())
print("\nNormalized Data Summary: ")
print(iris_norm.describe())

#extract training and testing sets
#iris_train=iris_norm.iloc[ran,:]
#iris_test=iris_norm.drop(ran)
#iris_target_category=df.iloc[ran,4]
#iris_test_category=df.drop(ran)['species']

X=iris_norm
y=df['species']
iris_train,iris_test,iris_target_category,iris_test_category=train_test_split(X,y,test_size=0.1,random_state=42,stratify=y)
#Run KNN
knn=GaussianNB()
knn.fit(iris_train,iris_target_category)
pr=knn.predict(iris_test)

#confusion matrix
tab=confusion_matrix(iris_test_category,pr)
print("\nConfusion Matrix:\n",tab)

#accuracy
acc=accuracy_score(iris_test_category,pr)*100
print("\n Accuracy: {:.2f}%".format(acc))
