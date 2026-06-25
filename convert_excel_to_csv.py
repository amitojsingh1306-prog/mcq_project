import pandas as pd
from pathlib import Path

excel_path = Path("data/your_excel_file.xlsx")   # change this
csv_path = Path("data/converted_mcqs.csv")

df = pd.read_excel(excel_path)
df.to_csv(csv_path, index=False)

print(f"Converted: {excel_path}")
print(f"Saved CSV: {csv_path}")
