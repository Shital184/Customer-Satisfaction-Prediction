# ===================================================
# Customer Satisfaction Analysis & Prediction Project
# ===================================================

# 1️⃣ Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# 2️⃣ Load Dataset
data = pd.read_csv('customer_satisfaction.csv')  # replace with your CSV file
eda_data = data.copy()  # keep a copy for EDA (categorical values intact)

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

# 3️⃣ Initial Exploration
print(data.head())
print(data.info())
print(data.describe())
print(data.columns)

# 4️⃣ Data Cleaning
# Drop missing values
data = data.dropna()
# Replace inf/-inf values with NaN
data.replace([np.inf, -np.inf], np.nan, inplace=True)
data.dropna(inplace=True)

# Encode categorical variables
label_encoders = {}
for column in data.select_dtypes(include=['object']).columns:
    label_encoders[column] = LabelEncoder()
    data[column] = label_encoders[column].fit_transform(data[column])

# 5️⃣ Feature & Target Definition
X = data.drop(['CustomerID', 'Customer Satisfaction Rating'], axis=1, errors='ignore')
y = data['Customer Satisfaction Rating']

# 6️⃣ Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 7️⃣ Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 8️⃣ Model Building
rfc = RandomForestClassifier(random_state=42)
rfc.fit(X_train, y_train)

# 9️⃣ Predictions
y_pred = rfc.predict(X_test)

# 1️⃣0️⃣ Model Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 1️⃣1️⃣ Feature Importance Visualization
feature_importances = pd.Series(rfc.feature_importances_, index=X.columns)
feature_importances.nlargest(10).plot(kind='barh', color='skyblue')
plt.title('Top 10 Feature Importances')
plt.xlabel('Importance Score')
plt.ylabel('Features')
plt.show()

# 1️⃣2️⃣ Exploratory Data Analysis (EDA)

# Customer Satisfaction Distribution
plt.figure(figsize=(10,6))
sns.histplot(eda_data['Customer Satisfaction Rating'], bins=5, kde=True, color='skyblue')
plt.title('Customer Satisfaction Distribution')
plt.xlabel('Satisfaction Rating')
plt.ylabel('Frequency')
plt.show()

# Ticket Status Distribution
ticket_status_distribution = eda_data['Ticket Status'].value_counts()
plt.figure(figsize=(8,8))
plt.pie(ticket_status_distribution, labels=ticket_status_distribution.index,
        autopct='%1.1f%%', colors=sns.color_palette('pastel'), startangle=140)
plt.title('Ticket Status Distribution')
plt.axis('equal')
plt.show()

# Customer Age Distribution
plt.figure(figsize=(10,6))
sns.histplot(eda_data['Customer Age'], bins=20, kde=True, color='salmon')
plt.title('Customer Age Distribution')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.show()

# Customer Gender Distribution
customer_gender_distribution = eda_data['Customer Gender'].value_counts()
plt.figure(figsize=(8,8))
plt.pie(customer_gender_distribution, labels=customer_gender_distribution.index,
        autopct='%1.1f%%', colors=sns.color_palette('Set2'), startangle=90)
plt.title('Customer Gender Distribution')
plt.axis('equal')
plt.show()

# Ticket Channel Distribution
plt.figure(figsize=(10,6))
ticket_channel_distribution = eda_data['Ticket Channel'].value_counts()
sns.barplot(x=ticket_channel_distribution.index, y=ticket_channel_distribution, palette='rocket')
plt.title('Ticket Channel Distribution')
plt.xlabel('Ticket Channel')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.show()

# Average Customer Satisfaction by Gender
average_satisfaction = eda_data.groupby('Customer Gender')['Customer Satisfaction Rating'].mean().reset_index()
plt.figure(figsize=(8,6))
sns.barplot(x='Customer Gender', y='Customer Satisfaction Rating', data=average_satisfaction,
            palette='muted', order=['Male', 'Female', 'Other'])
plt.title('Average Customer Satisfaction by Gender')
plt.xlabel('Gender')
plt.ylabel('Average Satisfaction Rating')
plt.ylim(1,5)
plt.show()

# Top 10 Products Purchased
plt.figure(figsize=(10,6))
top_products = eda_data['Product Purchased'].value_counts().head(10)
sns.barplot(y=top_products.index, x=top_products.values, palette='magma')
plt.title('Top 10 Products Purchased')
plt.xlabel('Count')
plt.ylabel('Product')
plt.show()

# Top Products Purchased by Gender
plt.figure(figsize=(15,6))

# Males
plt.subplot(1,3,1)
eda_data[eda_data['Customer Gender']=='Male']['Product Purchased'].value_counts().head(5).plot(kind='barh', color='skyblue')
plt.title('Top Items Purchased by Males')
plt.xlabel('Count')
plt.ylabel('Product')

# Females
plt.subplot(1,3,2)
eda_data[eda_data['Customer Gender']=='Female']['Product Purchased'].value_counts().head(5).plot(kind='barh', color='salmon')
plt.title('Top Items Purchased by Females')
plt.xlabel('Count')
plt.ylabel('Product')

# Other
plt.subplot(1,3,3)
eda_data[eda_data['Customer Gender']=='Other']['Product Purchased'].value_counts().head(5).plot(kind='barh', color='lightgreen')
plt.title('Top Items Purchased by Other Genders')
plt.xlabel('Count')
plt.ylabel('Product')

plt.tight_layout()
plt.show()

# Ticket Type Distribution
plt.figure(figsize=(8,6))
eda_data['Ticket Type'].value_counts().plot(kind='pie', autopct='%1.1f%%', colors=['skyblue','salmon','lightgreen'])
plt.title('Ticket Type Distribution')
plt.ylabel('')
plt.show()

# Ticket Priority Distribution
plt.figure(figsize=(8,6))
eda_data['Ticket Priority'].value_counts().plot(kind='pie', autopct='%1.1f%%',
                                            colors=['lightblue','lightgreen','lightsalmon','skyblue'])
plt.title('Priority Level Distribution')
plt.ylabel('')
plt.show()

# Age Group Analysis
bins = [0,20,30,40,50,60,70,80,90,100]
labels = ['0-20','21-30','31-40','41-50','51-60','61-70','71-80','81-90','91-100']
eda_data['Age Group'] = pd.cut(eda_data['Customer Age'], bins=bins, labels=labels, right=False)

tickets_by_age_group = eda_data.groupby('Age Group').size()
plt.figure(figsize=(10,6))
tickets_by_age_group.plot(kind='bar', color='skyblue')
plt.title('Tickets Raised by Age Group')
plt.xlabel('Age Group')
plt.ylabel('Number of Tickets Raised')
plt.xticks(rotation=45)
plt.grid(axis='y')
plt.show()

# Ticket Type Distribution by Age (FacetGrid)
g = sns.FacetGrid(eda_data, col='Ticket Type', col_wrap=3, height=5, aspect=1.5)
g.map(sns.histplot, 'Customer Age', bins=20, kde=True)
g.set_titles('{col_name}')
g.set_axis_labels('Age', 'Number of Tickets')
plt.subplots_adjust(top=0.9)
g.fig.suptitle('Distribution of Ticket Types by Age')
plt.show()
