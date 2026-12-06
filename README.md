# E-commerce Shipping Time Prediction

A Machine Learning project focused on analyzing and predicting e-commerce shipping delivery times using historical order and shipping data.

The project explores how different factors may influence delivery time, starting with exploratory data analysis and progressing toward the development, evaluation and deployment of a Linear Regression model.

> **Project status:** Initial data extraction and project setup.

## Project Objective

The main objective is to investigate whether historical e-commerce data contains meaningful linear relationships that can be used to explain and predict how long an order takes to reach its destination.

The project will initially focus on predicting **shipping time**, measured in hours from the moment an order is shipped until it is delivered.

A secondary objective is to investigate total delivery time, measured from order creation until delivery.

Using Linear Regression, the project aims to analyze the relationships between available features and shipping duration, interpret the model's coefficients, and evaluate whether these relationships provide useful predictive information.

The project will also cover the complete Machine Learning workflow, including model training, evaluation, serialization and prediction using the saved model.

### Prediction Targets

- **Shipping time:** `delivered_at - shipped_at`
- **Total delivery time:** `delivered_at - order_creation_date`

The primary target will be `shipping_hours`.

## Dataset

The dataset comes from the [SQL Tutorial E-commerce project](https://github.com/civilian7/sql-tutorial).

It contains synthetic e-commerce data generated through a relational database, including information about customers, addresses, orders, products, and shipments.

The initial dataset extraction uses PostgreSQL and combines information from the following tables:

| Table | Relevant information |
|---|---|
| `orders` | Order identifiers, customer relationships, address references, status and creation dates |
| `customer_addresses` | Customer address information and postal codes |
| `shipping` | Shipping identifiers, shipment dates and delivery dates |

### Initial Data Extraction

The initial SQL query retrieves confirmed orders with completed shipping information.

```sql

SELECT 
    ca.customer_id,
    ca.id AS address_id,
    sh.id AS shipping_id,
    o.id AS order_id,
    ca.zip_code,

    sh.carrier,
    DENSE_RANK() OVER (ORDER BY sh.carrier) AS carrier_id,

    o.created_at AS order_creation_date,
    o.total_amount,
    o.shipping_fee,

    -- Pedidos anteriores durante los últimos 30 días
    (
        SELECT COUNT(*)
        FROM orders AS prev
        WHERE prev.created_at >= o.created_at - INTERVAL '30 days'
          AND prev.created_at < o.created_at
    ) AS orders_last_30_days,

    -- Pedidos anteriores durante los últimos 7 días
    (
        SELECT COUNT(*)
        FROM orders AS prev
        WHERE prev.created_at >= o.created_at - INTERVAL '7 days'
          AND prev.created_at < o.created_at
    ) AS orders_last_7_days,

    sh.created_at AS shipping_creation_date,
    sh.shipped_at AS shipped_date,
    sh.delivered_at AS delivered_date,

    ROUND(
        (EXTRACT(EPOCH FROM (sh.delivered_at - o.created_at)) / 3600)::numeric,
        2
    ) AS total_delivery_hours,

    ROUND(
        (EXTRACT(EPOCH FROM (sh.delivered_at - sh.shipped_at)) / 3600)::numeric,
        2
    ) AS shipping_hours

FROM orders AS o

JOIN customer_addresses AS ca
    ON o.address_id = ca.id

JOIN shipping AS sh
    ON o.id = sh.order_id

WHERE o.status = 'confirmed'
  AND sh.shipped_at IS NOT NULL
  AND sh.delivered_at IS NOT NULL

ORDER BY total_delivery_hours ASC;

```

The relationship between orders and addresses uses `orders.address_id` to ensure that each order is associated with its actual delivery address.

## Methodology

The project will follow these stages:

1. **Data extraction:** Retrieve relevant information from the PostgreSQL database.
2. **Data cleaning:** Identify missing values, duplicates, inconsistent records and potential data quality issues.
3. **Exploratory Data Analysis (EDA):** Understand delivery-time distributions and investigate relationships between potential predictors and shipping duration.
4. **Feature engineering:** Create meaningful variables from available order, shipping, address and calendar information.
5. **Data splitting:** Divide the dataset into 80% training data and 20% testing data, prioritizing chronological splitting to simulate predictions on future records.
6. **Model development:** Implement Multiple Linear Regression and analyze the coefficients to understand the relationships learned by the model.
7. **Model evaluation:** Evaluate performance using appropriate regression metrics and compare it against a baseline prediction.
8. **Model packaging:** Save the trained model and its preprocessing pipeline using Joblib.
9. **Prediction testing:** Load the saved model and test its predictions on previously unseen records.
10. **Model improvement:** Experiment with feature selection, regularization and alternative regression approaches if the initial results justify it.

## Potential Features

The following variables will be investigated. Their usefulness will depend on what the dataset actually contains and whether they provide predictive information.

| Feature | Description |
|---|---|
| `zip_code` | Destination postal code |
| `carrier` | Shipping carrier |
| `shipping_fee` | Shipping cost |
| `total_amount` | Order total |
| `discount_amount` | Applied discount |
| `order_weekday` | Day of the week when the order was created |
| `order_month` | Month when the order was created |
| `order_hour` | Hour when the order was created |
| `order_season` | Season of the year |

Additional features may be introduced during exploratory analysis.

## Evaluation Strategy

Since the dataset contains historical records, the project will prioritize chronological validation rather than randomly mixing past and future observations.

The initial dataset split will follow an 80/20 distribution:

- **80% Training set:** Used to train the Linear Regression model.
- **20% Testing set:** Reserved for evaluating the model on unseen data.

The evaluation will investigate metrics such as:

- MAE (Mean Absolute Error)
- MSE (Mean Squared Error)
- RMSE (Root Mean Squared Error)
- R² (Coefficient of Determination)

The model's performance will also be compared against a simple baseline predictor to determine whether Linear Regression provides an actual improvement.

The objective is not simply to obtain a good metric, but to understand whether meaningful linear relationships exist in the dataset and how well the model generalizes to unseen future records.

## Model Packaging and Prediction

After training and evaluating the model, the complete preprocessing pipeline and trained Linear Regression model will be serialized using Joblib.

The saved model will then be loaded independently to generate predictions on previously unseen records.

This stage will demonstrate the complete workflow of training, saving, loading and using a Machine Learning model.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| uv | Python project and dependency management |
| PostgreSQL | Data extraction |
| NumPy | Numerical computing |
| Pandas | Data manipulation and analysis |
| Matplotlib | Data visualization |
| Scikit-learn | Machine Learning models and evaluation |
| Joblib | Model serialization and loading |

Dependencies will be installed as the project progresses.

## Project Structure

The working structure follows this layout:

```text
ecommerce-shipping-prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   └── 02_feature_engineering.ipynb
│
├── src/
│   ├── main.py
│   ├── data/
│   ├── features/
│   ├── models/
│   └── evaluation/
│
├── models/
│
├── tests/
│
├── pyproject.toml
├── uv.lock
└── README.md
```

Empty directories are kept in version control with `.gitkeep` files until project files are added. Raw and processed data should be kept in their respective `data/` folders and should not be committed unless their data terms allow it.

## Current Progress

- [x] Create the Python project using uv.
- [x] Explore the source database schema.
- [x] Identify the relevant database tables.
- [x] Build the initial SQL extraction query.
- [x] Correct the relationship between orders and customer addresses.
- [x] Add additional features to the SQL extraction.
- [x] Extract the dataset into CSV.
- [ ] Validate the extracted dataset.
- [ ] Perform exploratory data analysis.
- [ ] Investigate potential predictive features.
- [ ] Engineer features for Linear Regression.
- [ ] Split the dataset into training and testing sets (80/20).
- [ ] Build the first Linear Regression model.
- [ ] Interpret model coefficients.
- [ ] Evaluate model performance against a baseline.
- [ ] Package the trained model using Joblib.
- [ ] Test predictions using the saved model.

## Important Dataset Limitation

The source database uses synthetic data.

This means that observed relationships may reflect the data-generation process rather than real-world shipping behavior.

For example, if shipping durations are generated independently of postal codes or carriers, a model may not discover meaningful relationships between these variables and delivery time.

Understanding these limitations will be an important part of the analysis. The project will document both successful findings and cases where the model fails to identify useful predictive relationships.

## License and Data Source

The project source code is licensed under the [MIT License](LICENSE). This license does not apply to the dataset or other material from [civilian7/sql-tutorial](https://github.com/civilian7/sql-tutorial); refer to that repository for its licensing terms and data-generation details.