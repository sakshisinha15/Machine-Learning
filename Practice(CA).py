import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.svm import SVC
from sklearn.inspection import DecisionBoundaryDisplay

df=sns.load_dataset("iris")
print(df.info())
print(df.describe())
print(df.isnull().sum())

np.random.seed(42)
ran=np.random.choice(df.index,size=int(0.90*len(df)),replace=False)
ran

sc=MinMaxScaler()
df2=pd.DataFrame(sc.fit_transform(df.iloc[:,0:4]),columns=df.columns[0:4])
print(df2.info())
print(df2.describe())

X_train=df2.iloc[ran,:]
X_test=df2.drop(ran)
y_train=df.iloc[ran,4]
y_test=df.drop(ran)['species']

Knn=KNeighborsClassifier(n_neighbors=10)
Knn.fit(X_train,y_train)
predict=Knn.predict(X_test)

#Kn=GaussianNB()
#Kn.fit(X_train,y_train)
#predict=Kn.predict(X_test)

con=confusion_matrix(y_test,predict)
print(con)
acc=accuracy_score(y_test,predict)*100
print("Accuracy: {:.2f}%".format(acc))
