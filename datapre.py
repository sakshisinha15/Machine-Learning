# -*- coding: utf-8 -*-
"""
Created on Mon Nov 24 01:04:44 2025

@author: saksh
"""

import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns
df=pd.read_csv("SalesDatafor preprocessing(maneet kaur).csv")
print(df.describe())
print(df.info())
print(df.isnull().sum())
for col in ['Sales','Profit','Unit Price']:
    df[col].fillna(df[col].mean(),inplace=True)
print(df.isnull().sum())
for col in ['Order Priority','Ship Mode','Customer Name']:
    df[col].fillna(df[col].mode()[0],inplace=True)
print(df.isnull().sum())
num_cols=df.select_dtypes(include=[np.number]).columns
print(num_cols)
outliers=[]
for col in num_cols:
    Q1=df[col].quantile(0.25)
    Q3=df[col].quantile(0.75)
    IQR=Q3-Q1
    lower_bound=Q1-1.5*IQR
    upper_bound=Q3+1.5*IQR
    outliers.extend(df[(df[col]<lower_bound)|(df[col]>upper_bound)].index)
print(outliers)
print(len(outliers))
df2=df.drop(set(outliers))
df2

#num_col=["Order Quantity","Sales","Profit","Unit Price","Shipping Cost"]
#outliers=[]
#for col in num_col:
#    Q1=df[col].quantile(0.25)
#    Q3=df[col].quantile(0.75)
 #   IQR=Q3-Q1
 #   lower_bound=Q1-IQR*1.5
 #   upper_bound=Q3+IQR*1.5
  #  outliers.extend(df[(df[col]<lower_bound)|(df[col]>upper_bound)].index)
#outliers
#print(len(outliers))
#df2 = df.drop(set(outliers))
#df2
