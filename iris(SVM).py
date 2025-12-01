# -*- coding: utf-8 -*-
"""
Created on Wed Nov 12 11:52:14 2025

@author: saksh
"""

# -*- coding: utf-8 -*-
"""
Created on Wed Nov 12 10:46:54 2025

@author: saksh
"""
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.svm import SVC
import pandas as pd
from sklearn.metrics import confusion_matrix,classification_report,accuracy_score
from sklearn.model_selection import train_test_split
import seaborn as sns
#load dataset
cancer=load_iris()

#convert to Dataframe
df=pd.DataFrame(cancer.data,columns=cancer.feature_names)
df['target']=cancer.target


##difference in the accuracy :- because we are taking the random samples,3.
#show  summary of the data
##569 samples(rows),30 features(columns)
#target:0=malignant,1=benign
print(df.describe())
print(df.head())
print(df.info())

# use only first 2 features for visulization
X=cancer.data[:,:2]
y=cancer.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42) 

#train SVM Model
svm=SVC(kernel="linear")
svm.fit(X_train,y_train)

##Plot the DecisionBoundariess
DecisionBoundaryDisplay.from_estimator(
    svm,
    X,
    response_method="predict",
    alpha=0.8,
    cmap="Pastel1",
    xlabel=cancer.feature_names[0],
    ylabel=cancer.feature_names[1],
)

#Scatter plot of datapoints
plt.scatter(X[:,0],X[:,1],c=y,s=20,edgecolors="k")
plt.show()
y_pred=svm.predict(X_test)

#visulaize pairwise relationship
#sns.pairplot(df.iloc[:,:6].join(df['target']),hue=df['target'])
#plt.show()
acc=accuracy_score(y_test,y_pred)*100
print(f"\nAccuracy: {acc:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

##CA-QUESTIONS tYPE(SAMPLE)
#take a built in cancer datset to opredict the diagnosis with 80% train and 20% test data,and using SVM and naive Bayes.Evaluate the models and visulaization results to mention the have of outperforming Model