#!/usr/bin/env python
# coding: utf-8

# # Problem Statement
# Business Problem:
# 
# To ensure there is no discrimination between employees, it is imperative for the Human Resources department of Delta Ltd. to maintain a salary range for each employee with similar profiles Apart from the existing salary, there is a considerable number of factors regarding an employee’s experience and other abilities to which they get evaluated in interviews. Given the data related to individuals who applied in Delta Ltd, models can be built that can automatically determine salary which should be offered if the prospective candidate is selected in the company. This model seeks to minimize human judgment with regard to salary to be offered.
# 
# Goal & Objective:
# 
# The objective of this exercise is to build a model, using historical data that will determine an employee's salary to be offered, such that manual judgments on selection are minimized. It is intended to have a robust approach and eliminate any discrimination in salary among similar employee profiles

# In[1]:


import numpy as np
import pandas as pd

df=pd.read_csv(r"C:\Users\shama\Downloads\HRDATASET.csv",encoding='utf-8')
df.shape


# In[2]:


df.head()


# In[3]:


df['Last_Appraisal_Rating'].value_counts()


# In[4]:


df.info()


# In[5]:


df.describe()


# In[6]:


df.describe().T


# In[7]:


df.describe(include=object)


# In[8]:


df.columns


# In[9]:


import matplotlib.pyplot as plt
des=df.describe()
ax=des.plot(kind='barh')

plt.savefig('des.png',bbox_inches='tight')


# ### Check for Missing Data

# In[10]:


df.isnull().sum()


# ### Fill Missing data

# In[11]:


get_ipython().system('pip install missingno')


# In[12]:


import missingno as msno
msno.bar(df)


# In[13]:


print(df.dtypes)


# In[14]:


import warnings
warnings.filterwarnings('ignore')


# In[15]:


df.fillna(method='bfill',inplace=True)


# In[16]:


print(df.isna().sum())


# In[17]:


msno.bar(df)


# In[18]:


df.to_csv('hr.csv')


# In[19]:


df1=pd.read_csv('hr.csv',encoding='utf-8')
df1.head(2)


# In[20]:


df1=df1.drop('Unnamed: 0',axis=1) #axis 1 is columns, 0 is rows
df1.head(2)


# In[21]:


df.info()


# ##  Counts

# In[22]:


df1['Total_Experience'].value_counts()


# In[23]:


df1['Total_Experience_in_field_applied'].value_counts()


# In[27]:


# ─────────────────────────────────────────────
# Loop through each column in df1
# ─────────────────────────────────────────────
for col in df1.columns:
    print(f"\nValue counts for column: {col}")
    print(df1[col].value_counts())


# In[25]:


import seaborn as sns
import plotly.express as px


# In[26]:


print(df1['Curent_Location'].value_counts())

plot_city = df1['Curent_Location'].value_counts()[0:50].reset_index()
plot_city.columns = ['Curent_Location','Count']
px.bar(plot_city,x='Curent_Location',y='Count',template='gridon',title='Curent_Location',color='Count')


# In[29]:


plt.figure(figsize=(12,6))
sns.boxplot(x=df1['Current_CTC'])
plt.title("Box plot of Current CTC")
plt.xlabel('Current CTC')
plt.show()


# In[31]:


# Select numeric columns only
numeric_cols = df1.select_dtypes(include=['int64','float64']).columns

# Loop through numeric columns and plot boxplots
for col in numeric_cols:
    plt.figure(figsize=(6,4))
    df1.boxplot(column=col)
    plt.title(f"Boxplot for {col}")
    plt.ylabel(col)
    plt.show()



# ### Encoding

# In[33]:


df['Last_Appraisal_Rating'].value_counts()


# In[32]:


from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()

le.fit( df1['Last_Appraisal_Rating'])
encoded_Last_Appraisal_Rating = le.transform(df1['Last_Appraisal_Rating'])
print("ENcoded ",encoded_Last_Appraisal_Rating)


# Decode
df1['Last_Appraisal_Rating']=encoded_Last_Appraisal_Rating
le.fit(df1['Last_Appraisal_Rating'])
print(le.classes_)


# In[34]:


object_columns = df1.select_dtypes(include=['object']).columns
object_columns

#from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
col_list = df1.select_dtypes(include = "object").columns
for i in col_list:
    df1[i] = le.fit_transform(df1[i].astype(str))


# In[35]:


df1.head()


# In[36]:


for i in df1.columns:
    df1.boxplot(column=i)
    #plt.savefig('plot'+str(i)+'.png')
    plt.show()
    plt.close()


# In[ ]:




