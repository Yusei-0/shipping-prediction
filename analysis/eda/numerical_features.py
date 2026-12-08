import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


data = pd.read_csv('data/raw/data-shipping.csv')


# plt.scatter(
#     data['zip_code'],
#     data['total_delivery_hours']
# )

# plt.xlabel('Zip Code')
# plt.ylabel('Total Delivery Hours')
# plt.show()

# plt.scatter(
#     data['total_amount'],
#     data['total_delivery_hours']
# )

# plt.title("Total Amount vs Total Delivery Hours")
# plt.xlabel('Total Amount')
# plt.ylabel('Total Delivery Hours')
# plt.show()

# plt.scatter(
#     data['orders_last_7_days'],
#     data['total_delivery_hours']
# )
# plt.title("Orders in Last 7 Days vs Total Delivery Hours")
# plt.xlabel('Orders in Last 7 Days')
# plt.ylabel('Total Delivery Hours')
# plt.show()

# plt.scatter(
#     data['orders_last_30_days'],
#     data['total_delivery_hours']
# )
# plt.title("Orders in Last 30 Days vs Total Delivery Hours")
# plt.xlabel('Orders in Last 30 Days')
# plt.ylabel('Total Delivery Hours')
# plt.show()

print(
    data['total_amount'].corr(
        data['total_delivery_hours']
    )
)

print(
    data.groupby('carrier_id')['total_delivery_hours']
        .agg(['count', 'mean', 'median', 'std'])
)