# -*- coding: utf-8 -*-
"""
Created on Mon Nov 10 10:38:43 2025

@author: saksh
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import confusion_matrix,classification_report,accuracy_score
from sklearn.model_selection import train_test_split
# ginni->disorganizwation of the data in the samole train data 
##load dataset
iris_data=load_iris()
iris=pd.DataFrame(iris_data.data,columns=iris_data.feature_names
)
iris['species']=iris_data.target
#split dataset
#np.random.seed(678)
#s=np.random.choice(iris.index,100,replace=False)
#iris_train=iris.loc[s]
#iris_test=iris.drop(s)
#X_train=iris_train.drop(columns=['species'])
#y_train=iris_train['species']
#X_test=iris_test.drop(columns=['species'])
#y_test=iris_test['species']
X=iris.iloc[:,:4]
y=iris_data.target
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.33,random_state=42)

#train model
model=DecisionTreeClassifier(max_depth=2)
model.fit(X_train,y_train)

#plot tree
plot_tree(model,filled=True)
plt.show()

##predict and evaluate
y_pred=model.predict(X_test)
conf_matrix=confusion_matrix(y_test,y_pred)
acc=accuracy_score(y_test,y_pred)*100
print("\nConfusion Matrix:\n",conf_matrix)
print(f"\nAccuracy: {acc:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))