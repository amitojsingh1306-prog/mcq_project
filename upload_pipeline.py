import os
import pandas as pd
import boto3
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Step 1: Convert Excel -> CSV
excel_path = Path("data/teacher_upload.xlsx")
csv_path = Path("data/converted_mcqs.csv")

df = pd.read_excel(excel_path)
df.to_csv(csv_path, index=False)

print("Excel converted to CSV")

# Step 2: Upload CSV -> S3
s3 = boto3.client(
    "s3",
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    region_name=os.getenv("AWS_REGION")
)

bucket = os.getenv("S3_BUCKET")
prefix = os.getenv("S3_UPLOAD_PREFIX", "raw_uploads/")

s3.upload_file(
    str(csv_path),
    bucket,
    f"{prefix}{csv_path.name}"
)

print("CSV uploaded to S3")