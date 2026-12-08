
import logging
import sys
from pathlib import Path

import pandas as pd

from src.constants import DatasetColumn, TARGET, FEATURES


# --------------------------------------------------
# Logging configuration
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    try:
        # Project paths
        project_root = Path(__file__).resolve().parents[2]

        input_path = project_root / "data/raw/data-shipping.csv"
        output_dir = project_root / "data/processed"

        train_path = output_dir / "train.csv"
        test_path = output_dir / "test.csv"

        logger.info("Starting data preparation...")
        logger.info("Input file: %s", input_path)

        # Check input file
        if not input_path.exists():
            raise FileNotFoundError(
                f"Input dataset not found: {input_path}"
            )

        # Load dataset
        data = pd.read_csv(input_path)

        if data.empty:
            raise ValueError("The input dataset is empty.")

        logger.info("Dataset loaded successfully: %s rows", len(data))

        # Validate required columns
        required_columns = [
            *FEATURES,
            TARGET
        ]

        missing_columns = [
            column for column in required_columns
            if column not in data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        logger.info("Required columns validated successfully.")

        # Convert dates
        data[DatasetColumn.ORDER_CREATION_DATE] = pd.to_datetime(
            data[DatasetColumn.ORDER_CREATION_DATE],
            errors="raise"
        )

        if data[DatasetColumn.ORDER_CREATION_DATE].isna().any():
            raise ValueError(
                "Order creation date contains missing values."
            )

        carriers = sorted(data['carrier'].unique())

        carrier_mapping = {
            carrier: index
            for index, carrier in enumerate(carriers, start=1)
        }

        data['carrier'] = data['carrier'].map(carrier_mapping)

        # Sort chronologically
        data = data.sort_values(
            by=DatasetColumn.ORDER_CREATION_DATE
        ).reset_index(drop=True)

        logger.info("Dataset sorted chronologically.")

        # Split dataset
        columns = FEATURES + [TARGET]

        split_index = int(len(data) * 0.8)

        if split_index == 0 or split_index == len(data):
            raise ValueError(
                "Not enough rows to create training and testing sets."
            )

        train_data = data.iloc[:split_index].copy()
        test_data = data.iloc[split_index:].copy()

        logger.info(
            "Dataset split completed: %s training rows, %s testing rows.",
            len(train_data),
            len(test_data)
        )

        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # Export datasets
        train_data[columns].to_csv(train_path, index=False)
        test_data[columns].to_csv(test_path, index=False)

        logger.info("Training dataset exported: %s", train_path.resolve())
        logger.info("Testing dataset exported: %s", test_path.resolve())

        logger.info("Data preparation completed successfully!")

        return 0

    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
        logger.error("Data preparation failed: %s", error)
        return 1

    except Exception:
        logger.exception("Unexpected error during data preparation.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
