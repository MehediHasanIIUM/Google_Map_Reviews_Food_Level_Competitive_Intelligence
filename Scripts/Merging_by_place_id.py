import pandas as pd
import json
import ast
from collections import defaultdict

# Load the data
df = pd.read_csv(r'C:\Users\tanvir\Desktop\reviews_with_food_sentiments.csv')

# Helper: safely parse food sentiment JSON strings


def parse_food_sentiment(val):
    if pd.isna(val) or val == '' or val == '{}':
        return {}
    try:
        # Handle both stringified JSON and literal dict representations
        if isinstance(val, str):
            # Fix single quotes if needed
            return json.loads(val.replace("'", '"'))
        return val
    except:
        try:
            return ast.literal_eval(val)
        except:
            return {}


# Aggregate by place_id (and place_name)
aggregated = []

for (place_id, place_name), group in df.groupby(['place_id', 'place_name']):
    # 1. Average rating (exclude nulls)
    avg_rating = group['rating'].dropna().mean()

    # 2. Combine food sentiments with averaging
    food_sentiments = defaultdict(list)
    for val in group['food_name_and_sentiment_cleaned'].dropna():
        parsed = parse_food_sentiment(val)
        for food, score in parsed.items():
            # Handle scores like "+0.440" or numeric
            if isinstance(score, str):
                score = float(score.replace('+', ''))
            food_sentiments[food].append(float(score))

    avg_food_sentiments = {
        food: round(sum(scores) / len(scores), 3)
        for food, scores in food_sentiments.items()
    }

    # 3. Average response time (exclude nulls)
    avg_response_time = group['response_time_hours'].dropna().mean()

    # 4. Unique Service_Type (exclude nulls/empty)
    service_types = group['Service_Type'].dropna().unique().tolist()

    # 5-7. Average ratings (exclude nulls)
    avg_food_rating = group['Food_Rating'].dropna().mean()
    avg_service_rating = group['Service_Rating'].dropna().mean()
    avg_atmosphere_rating = group['Atmosphere_Rating'].dropna().mean()

    # 8. Unique Meal_type (exclude nulls/empty)
    meal_types = group['Meal_type'].dropna().unique().tolist()

    # 9. Unique Price_per_person (exclude nulls/empty)
    price_ranges = group['Price_per_person'].dropna().unique().tolist()

    # Build aggregated record
    aggregated.append({
        'place_id': place_id,
        'place_name': place_name,
        'Average_Rating': round(avg_rating, 2) if not pd.isna(avg_rating) else None,
        'Food_Sentiments_Aggregated': avg_food_sentiments,
        'Average_Response_Time_Hours': round(avg_response_time, 2) if not pd.isna(avg_response_time) else None,
        'Service_Types': service_types,
        'Average_Food_Rating': round(avg_food_rating, 2) if not pd.isna(avg_food_rating) else None,
        'Average_Service_Rating': round(avg_service_rating, 2) if not pd.isna(avg_service_rating) else None,
        'Average_Atmosphere_Rating': round(avg_atmosphere_rating, 2) if not pd.isna(avg_atmosphere_rating) else None,
        'Meal_Types': meal_types,
        'Price_Ranges': price_ranges
    })

# Create result DataFrame
result_df = pd.DataFrame(aggregated)

# Optional: Save to new CSV
result_df.to_csv(r'C:\Users\tanvir\Desktop\aggregated_restaurant_reviews.csv',
                 index=False, encoding='utf-8-sig')

# Display results
print("Aggregation complete! Preview:")
print(result_df[['place_id', 'place_name', 'Average_Rating',
      'Average_Response_Time_Hours']].head())
print("\nSample Food Sentiments (first restaurant):")
if len(result_df) > 0:
    print(json.dumps(result_df.iloc[0]
          ['Food_Sentiments_Aggregated'], indent=2))
