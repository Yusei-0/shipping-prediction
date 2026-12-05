# E-commerce Shipping Time Prediction

A Machine Learning project focused on analyzing and predicting e-commerce shipping delivery times using historical order and shipping data.

The project explores how different factors may influence delivery time, starting with exploratory data analysis and progressing toward the development and evaluation of regression models.

> **Project status:** Initial data extraction and project setup.

## Project Objective

The main objective is to investigate whether historical e-commerce data can be used to predict how long an order takes to reach its destination.

The project will initially focus on predicting **shipping time**, measured in hours from the moment an order is shipped until it is delivered.

A secondary objective is to investigate total delivery time, measured from order creation until delivery.

### Prediction Targets

- **Shipping time:** `delivered_at - shipped_at`
- **Total delivery time:** `delivered_at - order_created_at`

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

    o.created_at AS order_creation_date,
    sh.created_at AS shipping_creation_date,
    sh.shipped_at AS shipped_date,
    sh.delivered_at AS delivered_date,

    ROUND(
        (EXTRACT(EPOCH FROM
            (sh.delivered_at - o.created_at)
        ) / 3600)::numeric,
        2
    ) AS total_delivery_hours,

    ROUND(
        (EXTRACT(EPOCH FROM
            (sh.delivered_at - sh.shipped_at)
        ) / 3600)::numeric,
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

ORDER BY ca.zip_code ASC;
```

The relationship between orders and addresses uses `orders.address_id` to ensure that each order is associated with its actual delivery address.

## Methodology

The project will follow these stages:

1. **Data extraction:** Retrieve relevant information from the PostgreSQL database.
2. **Data cleaning:** Identify missing values, duplicates, inconsistent records and potential data quality issues.
3. **Exploratory Data Analysis (EDA):** Understand delivery-time distributions and investigate relationships between potential predictors and shipping duration.
4. **Feature engineering:** Create meaningful variables from available order, shipping, address and calendar information.
5. **Model development:** Implement regression models, starting with Linear Regression.
6. **Model evaluation:** Evaluate performance using appropriate metrics and validation strategies.
7. **Model improvement:** Experiment with feature selection, regularization and alternative regression approaches.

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

The evaluation will investigate metrics such as:

- MAE (Mean Absolute Error)
- MSE (Mean Squared Error)
- RMSE (Root Mean Squared Error)
- R² (Coefficient of Determination)

The objective is not simply to obtain a good metric, but to understand how well the model generalizes to unseen future records.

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

- [x] Create the Python project using `uv`.
- [x] Explore the source database schema.
- [x] Identify the relevant database tables.
- [x] Build the initial SQL extraction query.
- [x] Correct the relationship between orders and customer addresses.
- [ ] Validate the extracted dataset.
- [ ] Perform exploratory data analysis.
- [ ] Investigate potential predictive features.
- [ ] Build the first regression model.
- [ ] Evaluate and improve model performance.

## Important Dataset Limitation

The source database uses synthetic data.

This means that observed relationships may reflect the data-generation process rather than real-world shipping behavior.

For example, if shipping durations are generated independently of postal codes or carriers, a model may not discover meaningful relationships between these variables and delivery time.

Understanding these limitations will be an important part of the analysis.

## License and Data Source

The project source code is licensed under the [MIT License](LICENSE). This license does not apply to the dataset or other material from [civilian7/sql-tutorial](https://github.com/civilian7/sql-tutorial); refer to that repository for its licensing terms and data-generation details.
