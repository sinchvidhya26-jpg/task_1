import pandas as pd 
data =pd.read_csv('Titanic-Dataset.csv')
print(data.head())

#checking missing values 
print(data.isnull().sum())

#Handle Missing Values Using Mean
data['Age'].fillna(data['Age'].mean(), inplace=True)
print(data['Age'].isnull().sum())
data['Embarked'].fillna(data['Embarked'].mode()[0], inplace=True)
#Convert categorical features into numerical using encoding
data['Sex'] = data['Sex'].map({'male': 1, 'female': 0})
data['Embarked'] = data['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})
print(data.head())

#normalizing the data
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
data[['Age', 'Fare']] = scaler.fit_transform(data[['Age', 'Fare']])
print(data.head())

#Visualizing outliers using boxplots and removing them
import matplotlib.pyplot as plt
import seaborn as sns
sns.boxplot(x=data['Age'])
plt.show()
sns.boxplot(x=data['Fare'])
plt.show()
Q1 = data['Age'].quantile(0.25)
Q3 = data['Age'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
data = data[(data['Age'] >= lower_bound) & (data['Age'] <= upper_bound)]
Q1 = data['Fare'].quantile(0.25)
Q3 = data['Fare'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR    
upper_bound = Q3 + 1.5 * IQR
data = data[(data['Fare'] >= lower_bound) & (data['Fare'] <= upper_bound)]
print(data.head())
