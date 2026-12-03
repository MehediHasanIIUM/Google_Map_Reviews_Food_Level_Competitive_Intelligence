import pandas as pd
import ast
import json
import os

# File path
file_path = "/Users/tanvirhasan/Downloads/BDA-Final-Project/Raw Data/Google Maps Extractor/all-task-1.csv"

# Check if file exists
if not os.path.exists(file_path):
    raise FileNotFoundError(f"CSV file not found at: {file_path}")

# Read CSV
df = pd.read_csv(file_path)

# Required columns validation
required_cols = ['place_id', 'name', 'reviews', 'image_count', 'reviews_per_rating']
missing_cols = [col for col in required_cols if col not in df.columns]
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

# Safe parsing function for dictionary strings
def parse_rating_dict(val):
    if pd.isna(val) or val == '':
        return {'1': 0, '2': 0, '3': 0, '4': 0, '5': 0}
    try:
        # Try JSON parsing first (handles proper JSON format)
        return json.loads(val)
    except (json.JSONDecodeError, TypeError):
        try:
            # Fallback to ast.literal_eval for Python dict strings
            return ast.literal_eval(val)
        except (ValueError, SyntaxError):
            # If parsing fails, return zeros
            print(f"Warning: Could not parse value '{val}'. Using zeros.")
            return {'1': 0, '2': 0, '3': 0, '4': 0, '5': 0}

# Parse reviews_per_rating column
rating_dicts = df['reviews_per_rating'].apply(parse_rating_dict)

# Create star rating columns
for star in range(1, 6):
    df[f'{star}_star'] = rating_dicts.apply(lambda x: x.get(str(star), 0))

# Create final dataframe with required columns
final_df = df[[
    'place_id', 
    'name', 
    'reviews', 
    'image_count', 
    '1_star', 
    '2_star', 
    '3_star', 
    '4_star', 
    '5_star'
]].copy()

# Optional: Verify transformation with sample output
print("Sample transformed data:")
print(final_df.head())

# Optional: Save to new CSV file
output_path = "/Users/tanvirhasan/Downloads/BDA-Final-Project/Processed Data/restaurant_ratings_transformed.csv"
os.makedirs(os.path.dirname(output_path), exist_ok=True)
final_df.to_csv(output_path, index=False)
print(f"\nTransformed data saved to: {output_path}")

# Optional: Basic validation
print("\nValidation check:")
print(f"Total rows: {len(final_df)}")
print(f"Sum of all star ratings should equal 'reviews' column for each row:")
mismatch = final_df[
    final_df['reviews'] != (final_df['1_star'] + final_df['2_star'] + final_df['3_star'] + final_df['4_star'] + final_df['5_star'])
]
print(f"Rows with mismatched totals: {len(mismatch)}")
if len(mismatch) > 0:
    print("Example mismatches (may indicate data inconsistencies):")
    print(mismatch.head())