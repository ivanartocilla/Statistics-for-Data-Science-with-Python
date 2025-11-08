# Statistics-for-Data-Science-with-Python


from sklearn.datasets import fetch_openml
import pandas as pd

# Load Boston Housing dataset from OpenML
boston = fetch_openml(name="boston", version=1, as_frame=True)

# Convert to DataFrame
df = boston.frame

# Display first rows
print(df.head())

# Display dataset info
print(df.info())

# Basic statistics
print(df.describe())

import matplotlib.pyplot as plt

# Histogram of MEDV (Target Variable)
plt.hist(df["MEDV"])
plt.xlabel("Median value of owner-occupied homes (MEDV)")
plt.ylabel("Frequency")
plt.title("Distribution of MEDV")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(12, 8))
plt.imshow(df.corr(), cmap="coolwarm")
plt.colorbar()
plt.xticks(range(len(df.columns)), df.columns, rotation=90)
plt.yticks(range(len(df.columns)), df.columns)
plt.title("Correlation Heatmap")
plt.show()
