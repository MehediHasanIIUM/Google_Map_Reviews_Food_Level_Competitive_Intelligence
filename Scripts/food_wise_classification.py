import pandas as pd
import ast
import os

# Configuration
input_file = '/Users/tanvirhasan/Downloads/BDA-Final-Project/Processed Data/aggregated_restaurant_reviews.csv'
output_file = '/Users/tanvirhasan/Downloads/BDA-Final-Project/Processed Data/food_sentiments_normalized.csv'

# Read the CSV
df = pd.read_csv(input_file)

# Safely parse dictionary strings in 'Food_Sentiments_Aggregated' column
def parse_dict(val):
    if pd.isna(val) or val == '' or val == '{}':
        return {}
    try:
        # Handle single quotes by converting to double quotes for JSON compatibility
        # ast.literal_eval works with Python dict syntax (single quotes)
        return ast.literal_eval(val)
    except:
        # Fallback: try to clean and parse
        try:
            cleaned = val.replace("'", '"')
            return eval(cleaned)  # Use cautiously; ast.literal_eval preferred
        except:
            return {}

# Apply parsing
df['food_dict'] = df['Food_Sentiments_Aggregated'].apply(parse_dict)

# Explode dictionary into separate rows
rows = []
for idx, row in df.iterrows():
    place_name = row['place_name']
    for food_item, sentiment_score in row['food_dict'].items():
        rows.append({
            'place_name': place_name,
            'food_name': food_item,
            'sentiment_score': sentiment_score
        })

# Create new dataframe
normalized_df = pd.DataFrame(rows, columns=['place_name', 'food_name', 'sentiment_score'])

# Save to CSV
normalized_df.to_csv(output_file, index=False)

print(f"✓ Successfully created normalized CSV with {len(normalized_df)} rows")
print(f"✓ Output saved to: {output_file}")
print("\nSample output:")
print(normalized_df.head(10))