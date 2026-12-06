## EDA Questions

# We want to investigate:

# - What is the average total_delivery_hours?
# - What is the median total_delivery_hours?
# - What are the minimum and maximum total_delivery_hours?
# - What is the distribution of total_delivery_hours?
# - Are there any outliers?
# - Are total_delivery_hours concentrated around 24, 48, 72, or 96 hours?

#Import the necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load the data
data = pd.read_csv('data/raw/data-shipping.csv')

print(data.info())

print(data.isna().sum())
# There are no missing values in the dataset.

print("Average shipping time:", data['total_delivery_hours'].mean())
# Average shipping time: 108.34018550286396

print("Median shipping time:", data['total_delivery_hours'].median())
# Median shipping time: 120.0

print("Minimum shipping time:", data['total_delivery_hours'].min())
# Minimum shipping time: 48.0

print("Maximum shipping time:", data['total_delivery_hours'].max())
# Maximum shipping time: 168.0


# plot = data['total_delivery_hours'].hist(bins=10)
# plt.xlabel('Total Delivery Hours')
# plt.ylabel('Frequency')
# plt.title('Distribution of Shipping Times')
# plt.show()

# Detect potential outliers

# plt.boxplot(data['total_delivery_hours'])

# plt.title('Shipping Time Boxplot')
# plt.ylabel('Shipping Time (Hours)')

# plt.show()

# Calculate quartiles
Q1 = data['total_delivery_hours'].quantile(0.25)
Q2 = data['total_delivery_hours'].quantile(0.50)
Q3 = data['total_delivery_hours'].quantile(0.75)

# Calculate Interquartile Range
IQR = Q3 - Q1

print("Q1:", Q1)
print("Median (Q2):", Q2)
print("Q3:", Q3)
print("IQR:", IQR)

# Calculate outlier boundaries
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

print("Lower bound:", lower_bound)
print("Upper bound:", upper_bound)

# Q1: 96.0
# Median (Q2): 120.0
# Q3: 144.0
# IQR: 48.0
# Lower bound: 24.0
# Upper bound: 216.0


delivery_frequencies = data['total_delivery_hours'].value_counts().sort_index()

print(delivery_frequencies)

# total_delivery_hours
# 48.0     2789
# 72.0     5699
# 96.0     8538
# 120.0    8701
# 144.0    5738
# 168.0    2928
# Name: count, dtype: int64