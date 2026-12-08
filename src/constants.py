from enum import Enum


class Feature(str, Enum):
    TOTAL_AMOUNT = "total_amount"
    SHIPPING_FEE = "shipping_fee"
    ORDERS_LAST_7_DAYS = "orders_last_7_days"
    ORDERS_LAST_30_DAYS = "orders_last_30_days"
    CARRIER = "carrier"
    ZIP_CODE = "zip_code"


class Target(str, Enum):
    TOTAL_DELIVERY_HOURS = "total_delivery_hours"


class DatasetColumn(str, Enum):
    ORDER_CREATION_DATE = "order_creation_date"

FEATURES = [
    Feature.TOTAL_AMOUNT,
    Feature.SHIPPING_FEE,
    Feature.ORDERS_LAST_7_DAYS,
    Feature.ORDERS_LAST_30_DAYS,
    Feature.CARRIER,
    Feature.ZIP_CODE
]

TARGET = Target.TOTAL_DELIVERY_HOURS