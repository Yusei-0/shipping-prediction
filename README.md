# E-commerce Shipping Time Prediction

A Machine Learning project focused on analyzing and predicting e-commerce delivery times using historical order and shipping data.

The project follows an end-to-end regression workflow, starting with data extraction and exploratory data analysis, then moving through feature preparation, model training, coefficient interpretation, and predictions on previously unseen data.

> **Project status:** First Linear Regression model successfully trained and tested.

## Project Objective

The main objective is to investigate whether historical e-commerce data contains meaningful relationships that can be used to explain and predict how long an order takes to reach its destination.

The primary prediction target is **total delivery time**, measured in hours from the moment an order is created until it is delivered.

Using Multiple Linear Regression, the project explores the relationships between available order and shipping features and total delivery duration. It also investigates how a model behaves when the available features provide little predictive information.

An important part of this project is understanding the complete Machine Learning workflow, including data extraction, exploratory analysis, feature preparation, model training, coefficient interpretation, testing, and model evaluation.

### Prediction Targets

- **Primary target — Total delivery time:** `delivered_at - order_creation_date`
- **Secondary target — Shipping transit time:** `delivered_at - shipped_at`

The primary target is `total_delivery_hours`, because the goal is to predict the delivery experience from the customer's perspective, starting when an order is created.

The `shipping_hours` variable is retained as an additional dataset field, but it is not used as a predictor for the primary model because it depends on information available only after shipment.

## Dataset

The dataset comes from the [SQL Tutorial E-commerce project](https://github.com/civilian7/sql-tutorial).

It contains synthetic e-commerce data generated through a relational database, including information about customers, addresses, orders, products, and shipments.

The dataset was extracted using PostgreSQL by combining information from the following tables:

| Table | Relevant information |
|---|---|
| `orders` | Order identifiers, customer relationships, address references, status, amounts, and creation dates |
| `customer_addresses` | Customer address information and postal codes |
| `shipping` | Shipping identifiers, carriers, shipment dates, and delivery dates |

### Initial Data Extraction

The SQL query retrieves confirmed orders with completed shipping information.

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

    -- Orders placed during the previous 30 days
    (
        SELECT COUNT(*)
        FROM orders AS prev
        WHERE prev.created_at >= o.created_at - INTERVAL '30 days'
          AND prev.created_at < o.created_at
    ) AS orders_last_30_days,

    -- Orders placed during the previous 7 days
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

The query also calculates the number of orders placed during the previous 7 and 30 days, providing potential indicators of recent order activity.

An index on `orders.created_at` was added to improve the performance of the historical order-count queries.

## Methodology

The project followed these stages:

1. **Data extraction:** Retrieve relevant information from the PostgreSQL database.
2. **Data validation:** Inspect the extracted dataset and verify its structure and consistency.
3. **Exploratory Data Analysis (EDA):** Analyze delivery-time distributions and investigate relationships between potential predictors and the target.
4. **Feature selection:** Select features based on their availability at prediction time, data characteristics, and exploratory findings.
5. **Data preparation:** Convert dates, sort observations chronologically, and split the dataset into training and testing sets.
6. **Categorical encoding:** Transform categorical variables using One-Hot Encoding.
7. **Model development:** Train a Multiple Linear Regression model using Scikit-learn.
8. **Coefficient interpretation:** Inspect the learned coefficients and understand how the model uses each feature.
9. **Prediction testing:** Generate predictions on previously unseen testing records and compare them with actual delivery times.
10. **Model evaluation:** Evaluate prediction errors and compare model performance against a simple baseline.
11. **Model packaging:** Serialize the trained model and preprocessing components using Joblib.

The initial implementation uses explicit preprocessing and model training steps rather than a Scikit-learn Pipeline. This makes each stage of the process easier to inspect and understand.

## Exploratory Data Analysis

The extracted dataset contains **34,393 records**.

### Target Analysis

The primary target, `total_delivery_hours`, was analyzed using descriptive statistics and visualizations.

| Statistic | Result |
|---|---:|
| Mean | 108.34 hours |
| Median | 120 hours |
| Minimum | 48 hours |
| Maximum | 168 hours |
| Q1 | 96 hours |
| Q3 | 144 hours |
| IQR | 48 hours |

The target contains six distinct observed values:

| Delivery time | Number of records |
|---|---:|
| 48 hours | 2,789 |
| 72 hours | 5,699 |
| 96 hours | 8,538 |
| 120 hours | 8,701 |
| 144 hours | 5,738 |
| 168 hours | 2,928 |

No outliers were identified using the IQR method.

The target distribution is concentrated around 96 and 120 hours, with approximately 50% of observations falling into these two categories.

### Feature Analysis

Several potential predictors were investigated, including order amounts, shipping fees, postal codes, carriers, and recent order activity.

The analysis revealed weak or unclear relationships between the available features and total delivery time.

Some observations:

- `total_amount` showed an almost nonexistent Pearson correlation with the target (approximately 0.00115).
- Carrier groups showed very similar average delivery times and standard deviations.
- Postal codes did not reveal an evident relationship with delivery time. They also have high cardinality, making direct One-Hot Encoding impractical for the initial model.
- Recent order activity variables did not reveal a clear visual relationship with the target.

These findings suggested that the available features might have limited predictive power.

Rather than abandoning the modeling stage, the project continued to investigate how Linear Regression behaves when trained with data that contains weak predictive relationships.

## Feature Selection

The first model uses the following five features:

| Feature | Type | Description |
|---|---|---|
| `total_amount` | Numerical | Total order amount |
| `shipping_fee` | Numerical | Shipping cost |
| `orders_last_7_days` | Numerical | Number of orders placed during the previous 7 days |
| `orders_last_30_days` | Numerical | Number of orders placed during the previous 30 days |
| `carrier` | Categorical | Shipping carrier |

`zip_code` was investigated during EDA but excluded from the first model because of its high cardinality.

Other potential variables were considered during the analysis, but were not included in the initial model.

The selected features represent information intended to be available when an order is created. Variables such as `shipped_date` and `delivered_date` are not used as predictors because they contain future information.

## Data Preparation

The dataset was sorted chronologically using `order_creation_date` and divided into training and testing sets.

The split follows an 80/20 distribution:

| Dataset | Records |
|---|---:|
| Training | 27,514 |
| Testing | 6,879 |
| Total | 34,393 |

Chronological splitting was chosen to simulate a more realistic prediction scenario, where historical observations are used to train the model and later observations are reserved for testing.

### Categorical Encoding

The `carrier` feature was transformed using Scikit-learn's `OneHotEncoder`.

The encoder was fitted using the training data and then applied to the testing data using the same learned categories.

This produced four binary carrier columns.

Together with the four numerical features, the final datasets contain eight model input features.

| Dataset | Original features | Processed features |
|---|---:|---:|
| Training | 5 | 8 |
| Testing | 5 | 8 |

The preprocessing transformation was performed explicitly using `ColumnTransformer`.

## Model Development

The first model was built using Scikit-learn's `LinearRegression`.

The model was trained using:

- `X_train_processed`: preprocessed training features.
- `y_train`: actual total delivery times for the training records.

The model learns coefficients and an intercept to estimate delivery time through the following linear equation:

\[
\hat{y} = w_1x_1 + w_2x_2 + \cdots + w_nx_n + b
\]

Where:

- \(\hat{y}\) is the predicted total delivery time.
- \(x_i\) represents an input feature.
- \(w_i\) represents the learned coefficient for that feature.
- \(b\) is the intercept.

The trained model produced eight coefficients, corresponding to the eight processed input features.

The coefficients were inspected together with their corresponding feature names using `preprocessor.get_feature_names_out()`.

This made it possible to examine the direction and magnitude of the relationships learned by the model.

## Prediction Testing

After training, the model generated predictions using `X_test_processed`.

The testing features were passed to `model.predict()` without exposing the actual target values to the model.

The predictions were then compared with `y_test`, allowing the calculation of individual prediction errors.

An important observation was that the model produced predictions concentrated around approximately 108 hours, while actual delivery times ranged from 48 to 168 hours.

This behavior is consistent with a model that has found little useful predictive information in the available features and tends to predict values close to the average target.

The testing stage demonstrates why training a model successfully does not necessarily mean that it has learned relationships that generalize well to unseen data.

## Evaluation Strategy

The project uses regression metrics to evaluate prediction performance:

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted delivery times.
- **MSE (Mean Squared Error):** Measures the average squared prediction error.
- **RMSE (Root Mean Squared Error):** Expresses the squared-error-based metric in the original target units.
- **R² (Coefficient of Determination):** Measures how well the model explains the variation in the target relative to a mean-based prediction.

A simple baseline predictor will also be used for comparison. This baseline predicts the mean delivery time from the training set for every testing observation.

The purpose of this comparison is to determine whether Linear Regression provides a meaningful improvement over a much simpler prediction strategy.

The main focus is not simply obtaining a good metric, but understanding model performance, generalization, and the limitations imposed by the available data.

## Model Packaging and Prediction

The trained model and its preprocessing component can be serialized using Joblib.

Both components are necessary because new observations must undergo the same categorical transformation used during training.

The saved artifacts can subsequently be loaded to transform new input records and generate predictions without retraining the model.

This stage completes the model reuse workflow:

1. Train the model.
2. Save the preprocessing component and trained model.
3. Load the saved artifacts.
4. Transform new observations.
5. Generate predictions.

## Important Dataset Limitation

The source database uses synthetic data.

This means that observed relationships may reflect the data-generation process rather than real-world shipping behavior.

During the analysis, the target showed a discrete distribution, with delivery times taking six observed values between 48 and 168 hours.

The investigated features showed little evidence of strong predictive relationships with the target.

Consequently, the first Linear Regression model produced predictions concentrated near the average delivery time.

This does not establish that delivery times are inherently unpredictable in real-world logistics. It indicates that the features and synthetic data available in this project may not contain enough useful information for the model to predict individual delivery times accurately.

This limitation is an important finding of the project, not a reason to hide or discard the results.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| uv | Python project and dependency management |
| PostgreSQL | Data extraction |
| NumPy | Numerical computing |
| Pandas | Data manipulation and analysis |
| Matplotlib | Data visualization |
| Seaborn | Statistical data visualization |
| Scikit-learn | Preprocessing, Machine Learning models, and evaluation |
| Joblib | Model serialization and loading |

## Project Structure

The project uses Python scripts for data preparation, exploratory analysis, and model training.

```text
shipping-prediction/
│
├── data/
│   ├── raw/
│   │   └── data-shipping.csv
│   │
│   └── processed/
│       ├── train.csv
│       └── test.csv
│
├── analysis/
│   └── eda/
│       ├── 01_target_analysis.py
│       ├── 02_numerical_features.py
│       ├── 03_categorical_features.py
│       ├── 04_temporal_analysis.py
│       └── 05_feature_relationships.py
│
├── reports/
│   └── eda/
│       └── eda_conclusions.md
│
├── src/
│   ├── __init__.py
│   ├── constants.py
│   ├── train.py
│   └── data/
│       ├── __init__.py
│       └── preparation_data.py
│
├── models/
│
├── pyproject.toml
├── uv.lock
└── README.md
```

Raw and processed data are kept in their respective `data/` folders. Dataset files should not be committed unless their data terms allow it.

## Current Progress

- [x] Create the Python project using uv.
- [x] Explore the source database schema.
- [x] Identify the relevant database tables.
- [x] Build the initial SQL extraction query.
- [x] Correct the relationship between orders and customer addresses.
- [x] Add additional features to the SQL extraction.
- [x] Optimize the historical order-count query using an index.
- [x] Extract the dataset into CSV.
- [x] Validate the extracted dataset.
- [x] Perform exploratory data analysis.
- [x] Analyze the target distribution and potential outliers.
- [x] Investigate potential predictive features.
- [x] Select the initial model features.
- [x] Split the dataset chronologically into training and testing sets (80/20).
- [x] Transform categorical features using One-Hot Encoding.
- [x] Train the first Multiple Linear Regression model.
- [x] Inspect and interpret the learned model coefficients.
- [x] Generate predictions on the testing dataset.
- [x] Compare individual predictions with actual delivery times.
- [ ] Complete quantitative evaluation against a baseline using MAE, RMSE, and R².
- [ ] Export and independently reload the trained model and preprocessor.

## Future Work

Possible extensions include:

- Compare Linear Regression against alternative regression algorithms.
- Investigate regularization techniques such as Ridge and Lasso.
- Explore additional feature engineering strategies.
- Experiment with different categorical encoding approaches.
- Investigate whether other datasets contain stronger predictive signals.
- Learn to combine preprocessing and model training using Scikit-learn Pipelines.

These extensions are opportunities for further experimentation, not requirements for considering the first modeling workflow complete.

## License and Data Source

The project source code is licensed under the [MIT License](LICENSE).

This license does not apply to the dataset or other material from [civilian7/sql-tutorial](https://github.com/civilian7/sql-tutorial); refer to that repository for its licensing terms and data-generation details.