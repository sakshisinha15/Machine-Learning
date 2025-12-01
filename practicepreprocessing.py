import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix,accuracy_score,classification_report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.svm import SVC
from sklearn.inspection import DecisionBoundaryDisplay 

df=pd.read_csv("SalesDatafor preprocessing(maneet kaur).csv")
print(df.info())
print(df.describe())
print(df.head())

print(df.isnull().sum())

for col in ['Order Priority','Ship Mode','Customer Name']:
    df[col].fillna(df[col].mode()[0],inplace=True)
df.info()
print(df.isnull().sum())

for col in ['Sales','Profit','Unit Price']:
    df[col].fillna(df[col].mean(),inplace=True)
df.info()
print(df.isnull().sum())

num_col=["Order Quantity","Sales","Profit","Unit Price","Shipping Cost"]
outliers=[]
for col in num_col:
    Q1=df[col].quantile(0.25)
    Q3=df[col].quantile(0.75)
    IQR=Q3-Q1
    lower_bound=Q1-IQR*1.5
    upper_bound=Q3+IQR*1.5
    outliers.extend(df[(df[col]<lower_bound)|(df[col]>upper_bound)].index)
outliers
print(len(outliers))
df2 = df.drop(set(outliers))
df2
    
    