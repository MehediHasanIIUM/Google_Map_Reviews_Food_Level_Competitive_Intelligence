import pandas as pd
import ast
from collections import defaultdict

# Configuration
input_path = "/Users/tanvirhasan/Downloads/BDA-Final-Project/Processed Data/foodname_and_sentiments_only.csv"
output_path = "/Users/tanvirhasan/Downloads/BDA-Final-Project/Processed Data/food_sentiment_summary.csv"

# Read CSV (handle potential encoding issues)
df = pd.read_csv(input_path, encoding='utf-8', on_bad_lines='skip')

# Initialize aggregators
sentiment_sums = defaultdict(float)
frequencies = defaultdict(int)

# Process each row in the 'Food_Sentiments_Aggregated' column
for entry in df['Food_Sentiments_Aggregated'].fillna('{}'):
    entry = str(entry).strip()
    
    # Skip empty/invalid entries
    if not entry or entry == '{}' or entry == 'nan':
        continue
    
    try:
        # Safely parse Python dict syntax (e.g., "{'coffee': 0.686}")
        food_dict = ast.literal_eval(entry)
        
        # Aggregate data for each food item
        for food, sentiment in food_dict.items():
            food_clean = str(food).strip().lower()  # Normalize case/spaces
            if food_clean:  # Skip empty keys
                sentiment_sums[food_clean] += float(sentiment)
                frequencies[food_clean] += 1
    except (SyntaxError, ValueError) as e:
        print(f"Warning: Skipping malformed entry '{entry}' - {e}")
        continue

# Compute averages and build results
results = []
for food in frequencies:
    avg = sentiment_sums[food] / frequencies[food]
    results.append({
        'food_name': food,
        'frequency': frequencies[food],
        'average_sentiment': round(avg, 3)  # Rounded to 3 decimals
    })

# Create output DataFrame and sort by frequency (descending)
output_df = pd.DataFrame(results).sort_values('frequency', ascending=False)

# Save to CSV
output_df.to_csv(output_path, index=False)
print(f"✅ Successfully saved results to: {output_path}")
print("\nPreview of top 10 foods:")
print(output_df.head(10).to_string(index=False))