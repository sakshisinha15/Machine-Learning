# -*- coding: utf-8 -*-
"""
Created on Mon Oct 13 11:14:44 2025

@author: saksh
"""
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns
df=pd.read_csv("SalesDatafor preprocessing(maneet kaur).csv")
#display stucture and summary of the dataset
print(df.describe())
print(df.info())
print(df.columns)
#identify the na's
print(df.isnull().sum())
# removing the na's 
# in colums-2:-discrete,3-continous,4-discrete,5-continous,6-contnious,8-discrete
#total -3-discrete and 3-continous
#means of the colums and dropna and and can have any values in the range of min to max
#without loop
df["Sales"].fillna(df["Sales"].mean(), inplace=True)
df["Profit"].fillna(df["Profit"].mean(), inplace=True)
df["Unit Price"].fillna(df["Unit Price"].mean(), inplace=True)
print(df.isnull().sum())

#with loop
for col in ["Order Priority","Ship Mode","Customer Name"]:
    df[col].fillna(df[col].mode()[0],inplace=True)

#without loop
df["Order Priority"].fillna(df["Sales"].mode()[0], inplace=True)
df["Ship Mode"].fillna(df['Profit'].mode()[0], inplace=True)
df["Customer Name"].fillna(df['Unit Price'].mode()[0], inplace=True)
print(df.isnull().sum())


##method 2
for col in ["Sales","Profit","Unit Price"]:
    df[col].fillna(np.random.uniform(df[col].min(),df[col].max()),inplace=True)

#without loop
df["Sales"].fillna(np.random.uniform(df["Sales"].min(),df[col].max()), inplace=True)
df["Profit"].fillna(np.random.uniform(df["Profit"].min(),df[col].max()), inplace=True)
df["Unit Price"].fillna(np.random.uniform(df["Unit Price"].min(),df[col].max()), inplace=True)
print(df.info())
#imp
#quartile 1->25% oof the data below the amount 
#detecting the outliers and inliners
#1,5 is the width of the line
numericcol=["Order Quantity","Sales","Profit","Unit Price","Shipping Cost"]
outliers=[]
for col in numericcol:
    Q1=df[col].quantile(0.25)#it marks the point below which 25% of the data fails
    Q3=df[col].quantile(0.75)#it marks the point below which 75% of the data fails
    IQR=Q3-Q1
    lower_bound=Q1-1.5*IQR
    upper_bound=Q3+1.5*IQR
    outliers.extend(df[(df[col]<lower_bound)|(df[col]>upper_bound)].index)
outliers
s2=s1.drop(set(outliers))
s2

#fix categorical data noise
s2.loc[s2["Order Prioprity"]=="Loww","Order Priority"]="Low"          
