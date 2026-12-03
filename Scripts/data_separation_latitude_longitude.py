import pandas as pd
import json
import ast

# Read the CSV file
df = pd.read_csv(
    r"C:\Users\tanvir\Desktop\Google Maps Extractor\all-task-1.csv")

# Select only the required columns
df_filtered = df[['place_id', 'reviews_per_rating',
                  'image_count', 'coordinates']].copy()

# Function to safely parse coordinates string into dict


def parse_coordinates(coord_str):
    if pd.isna(coord_str) or coord_str == '':
        return {'latitude': None, 'longitude': None}
    try:
        # Try JSON parsing first
        return json.loads(coord_str)
    except (json.JSONDecodeError, TypeError):
        try:
            # Fallback to ast.literal_eval for Python dict strings
            return ast.literal_eval(coord_str)
        except (ValueError, SyntaxError):
            return {'latitude': None, 'longitude': None}


# Parse coordinates column
coords_parsed = df_filtered['coordinates'].apply(parse_coordinates)

# Extract latitude and longitude into separate columns
df_filtered['latitude'] = coords_parsed.apply(lambda x: x.get('latitude'))
df_filtered['longitude'] = coords_parsed.apply(lambda x: x.get('longitude'))

# Drop the original coordinates column
df_filtered = df_filtered.drop(columns=['coordinates'])

# Reorder columns to match desired output
df_final = df_filtered[['place_id', 'reviews_per_rating',
                        'image_count', 'latitude', 'longitude']]

# Save to new CSV file (optional)
output_path = r"C:\Users\tanvir\Desktop\Google Maps Extractor\filtered_places.csv"
df_final.to_csv(output_path, index=False)

print(f"Processed {len(df_final)} rows. Output saved to: {output_path}")
print("\nSample output:")
print(df_final.head())
