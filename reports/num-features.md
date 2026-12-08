# Numerical Features Analysis

## 1. Objective

The objective of this analysis is to investigate whether the numerical features in our dataset contain useful information for predicting `total_delivery_hours`.

We selected the following numerical features:

- `total_amount`
- `shipping_fee`
- `orders_last_7_days`
- `orders_last_30_days`

We examined their distributions and relationships with the target variable using descriptive statistics, visualizations, and correlation analysis.

## 2. Total Amount

The `total_amount` feature represents the total monetary value of an order.

The scatter plot showed no clear linear relationship between the order amount and delivery time.

The calculated Pearson correlation was:

**Correlation: 0.00115**

This value is extremely close to zero, indicating practically no linear correlation between these variables.

Most orders have relatively low amounts, and these orders appear across different delivery times. Some high-value orders were observed at 72 and 144 hours, but these observations do not establish a consistent relationship.

**Conclusion:** No meaningful linear relationship was identified between `total_amount` and `total_delivery_hours`.

## 3. Shipping Fee

The `shipping_fee` feature represents the shipping cost associated with an order.

The exploratory visual analysis did not reveal a clear relationship between shipping fees and delivery times.

At this stage, there is no strong evidence that shipping cost helps explain delivery time variations.

**Conclusion:** No clear predictive relationship was identified during the initial analysis.

## 4. Orders in the Previous 7 and 30 Days

The following features were included to investigate whether recent order volume could be related to delivery times:

- `orders_last_7_days`
- `orders_last_30_days`

The visualizations did not reveal an obvious trend between these variables and the target.

The distributions of delivery times appeared relatively similar across the observed order-volume values.

Although these observations suggest a weak relationship, correlation analysis and model evaluation will be needed before making a definitive decision.

**Conclusion:** No clear relationship was identified through visual inspection.

## 5. General Findings

The numerical feature analysis did not reveal strong linear relationships with `total_delivery_hours`.

In particular, `total_amount` showed an almost zero Pearson correlation with the target.

The other numerical features also showed no obvious predictive patterns in the visual analysis.

These findings are consistent with the possibility that delivery times were generated independently of the available order characteristics.

However, exploratory analysis alone cannot establish that the target is completely random or that the features have no predictive value.

## 6. Implications for Machine Learning

Despite the weak relationships observed during EDA, we will retain the selected features for our initial Linear Regression experiment.

The objective is to understand how Linear Regression behaves when the available features have limited predictive information.

We will evaluate the model against a baseline and use the test dataset to determine whether it provides any meaningful improvement.

A feature's usefulness will ultimately be assessed by its contribution to predictive performance, not only by its individual correlation with the target.

## 7. Next Steps

- Complete the initial feature analysis.
- Prepare the selected numerical and categorical features.
- Split the dataset into training and testing sets.
- Build the first Linear Regression model.
- Evaluate its performance using MAE, RMSE, and R².
- Compare its performance against a baseline model.