import pandas as pd
import numpy as np
from scipy import stats
from mlxtend.frequent_patterns import apriori
from mlxtend.frequent_patterns import association_rules
from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import OneHotEncoder


# https://www.kaggle.com/code/mervetorkan/association-rules-with-python

# Load to read dataset
df = pd.read_csv("Megastore Dataset.csv")

# Inspect Data Set
# show # of rows and columns
print(df.shape)           

# see column data types (numeric vs categorical)
print(df.info())

# verify missing values
print(df.isna().sum())

# Clean dataset
# Clean column names (strip leading/trailing whitespace)
df.columns = df.columns.str.strip()

# Convert string UnitPrice and TotalCost values to float after removing symbols
df['UnitPrice'] = df['UnitPrice'].replace('[\$,]', '', regex=True).astype('float64')
df['TotalCost'] = df['TotalCost'].replace('[\$,]', '', regex=True).astype('float64')

print(df.info())

# Creating our basket anaysis
# columns we need for basket analysis
basket_data = df[['OrderID', 'ProductName', 'Quantity']]

# Pivot the data to create a basket (rows = OrderID, columns = ProductName)
basket = (basket_data
          .groupby(['OrderID', 'ProductName'])['Quantity']
          .sum() # aggregate in case same item appears multiple times
          .unstack() # pivot ProductName into columns
          .fillna(0)) # replace missing values with 0

# Convert all values to 0/1 (presence/absence, not actual quantity)
# https://medium.com/@amit25173/understanding-pandas-applymap-aadce6bae7c6
basket = basket.applymap(lambda x: 1 if x > 0 else 0)

# Preview the transformed dataset
print(basket.head())

# Preview sample rows
print(basket_data.head())


# Run Apriori to find frequent itemsets.  We are looking for any products or combinations that appear
# in at least 1% of all transactions
frequent_itemsets = apriori(basket, min_support=0.01, use_colnames=True)

# Show the first 10 frequent itemsets
print(frequent_itemsets.head(10))

# Generate association rules
# Looking for relationships between products
# https://www.geeksforgeeks.org/machine-learning/apriori-algorithm/?utm_source=chatgpt.com
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)

# Show first 10 rules
print(rules.head(10))


# Filter by confidence ---
# Keep only rules where confidence is at least 0.5 (50%)
rules = rules[rules['confidence'] >= 0.5]

# Sort rules by lift (strongest associations first)
rules_sorted = rules.sort_values(by="lift", ascending=False)

# Preview top 3 rules
top3 = rules_sorted.head(3)
print("Top 3 Rules by Lift:")
print(top3)

# Create bins for Quantity (Low, Medium, High)
df['Quantity_Level'] = pd.cut(df['Quantity'],
                              bins=[0, 1, 3, df['Quantity'].max() +1],
                              labels=['Low', 'Medium', 'High'])

# Create bins for UnitPrice (Low, Medium, High)
df['UnitPrice_Level'] = pd.qcut(df['UnitPrice'], q=3, labels=['Low','Medium','High'])

# Apply Ordinal Encoding
ordinal_encoder = OrdinalEncoder(categories=[['Low', 'Medium', 'High'],
                                             ['Low', 'Medium', 'High']])
df[['Quantity_Enc', 'UnitPrice_Enc']] = ordinal_encoder.fit_transform(df[['Quantity_Level', 'UnitPrice_Level']])

# NOMINAL VARIABLES 
# One-Hot Encoding for ProductName and Country
onehot = pd.get_dummies(df[['ProductName', 'Country']], drop_first=True)
df = pd.concat([df, onehot], axis=1)

# Save basket analysis dataset
basket.to_csv("Megastore_Transactions.csv", index=True)
print("Transactional dataset saved as: Megastore_Transactions.csv")

# Save association rules
rules_file = "Megastore_Association_Rules.csv"
rules_sorted.to_csv(rules_file, index=False)
print(f"Association rules saved as: {rules_file}")

# Save encoded dataset
encoded_file = "Megastore_Encoded.csv"
df.to_csv(encoded_file, index=False)
print(f"Encoded dataset saved as: {encoded_file}")