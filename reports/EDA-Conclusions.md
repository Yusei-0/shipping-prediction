# EDA Conclusions

## 1. Target Variable Analysis

**Target variable:** `total_delivery_hours`

The target represents the total time, in hours, between order creation and delivery to the customer.

### 1.1 Descriptive Statistics

| Metric | Value |
|---|---:|
| Mean | 108.34 hours |
| Median | 120 hours |
| Minimum | 48 hours |
| Maximum | 168 hours |
| Q1 (25th percentile) | 96 hours |
| Q2 (50th percentile) | 120 hours |
| Q3 (75th percentile) | 144 hours |
| IQR | 48 hours |

### 1.2 Key Findings

- The average delivery time is approximately 108.34 hours (4.51 days).
- The median delivery time is 120 hours (5 days).
- The observed delivery times range from 48 to 168 hours (2 to 7 days).
- The central 50% of deliveries fall between 96 and 144 hours (4 to 6 days).
- The mean is lower than the median, but the observed frequency distribution appears approximately symmetric.
- No missing values were found in the target variable.

### 1.3 Delivery Time Distribution

Only six distinct delivery times were observed:

| Delivery Time | Number of Orders | Percentage |
|---:|---:|---:|
| 48 hours | 2,789 | 11.49% |
| 72 hours | 5,699 | 23.48% |
| 96 hours | 8,538 | 35.18% |
| 120 hours | 8,701 | 35.85% |
| 144 hours | 5,738 | 23.64% |
| 168 hours | 2,928 | 12.06% |

Key observations:

- The target variable has a discrete distribution with six observed values.
- The most frequent delivery times are 96 and 120 hours.
- Together, these two values account for approximately 71% of all orders.
- The frequency distribution is approximately symmetric around the center of the observed range.

### 1.4 Outlier Analysis

The Interquartile Range (IQR) method was used to identify potential outliers.

The calculated boundaries are:

- Lower bound: 24 hours.
- Upper bound: 216 hours.

All observed delivery times fall within these boundaries. Therefore, no outliers were detected using the 1.5 × IQR criterion.

No observations were removed during this analysis.

### 1.5 Initial Conclusions

- Delivery times are concentrated around six discrete values, ranging from 48 to 168 hours.
- Most deliveries take between 96 and 120 hours.
- The central 50% of deliveries fall within a relatively narrow interval of 48 hours.
- No statistical outliers were detected using the IQR method.
- The discrete nature of the target variable should be considered when interpreting regression predictions.
- Further investigation is required to determine whether the available features can explain and predict variations in delivery times.

### 1.6 Next Steps

- Analyze numerical features and their distributions.
- Investigate categorical features such as carrier and ZIP code.
- Analyze temporal patterns.
- Explore relationships between the available features and `total_delivery_hours`.