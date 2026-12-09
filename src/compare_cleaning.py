
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"

# Original dataset is an Excel workbook
original = pd.read_excel(
    DATA_DIR / "E_Commerce_Dataset.xlsx"
)

# Cleaned dataset is a CSV file
cleaned = pd.read_csv(
    DATA_DIR / "cleaned_ecommerce_data.csv"
)

comparison = pd.DataFrame({
    "Parameter": [
        "Number of Rows",
        "Number of Columns",
        "Missing Values",
        "Duplicate Rows"
    ],
    "Before Cleaning": [
        original.shape[0],
        original.shape[1],
        original.isnull().sum().sum(),
        original.duplicated().sum()
    ],
    "After Cleaning": [
        cleaned.shape[0],
        cleaned.shape[1],
        cleaned.isnull().sum().sum(),
        cleaned.duplicated().sum()
    ]
})

print("\nDATA CLEANING COMPARISON")
print("=" * 55)
print(comparison.to_string(index=False))
