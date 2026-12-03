import pandas as pd
import os

# File paths
reviews_path = r"C:\Users\tanvir\Desktop\reviews_combined_clean.csv"
sentiments_path = r"C:\Users\tanvir\Desktop\food_sentiments_cleaned.csv"
output_path = r"C:\Users\tanvir\Desktop\reviews_with_food_sentiments.csv"

# Read datasets
print("Reading datasets...")
reviews_df = pd.read_csv(reviews_path, encoding='utf-8-sig')
sentiments_df = pd.read_csv(sentiments_path, encoding='utf-8-sig')

print(f"Dataset 2 shape: {reviews_df.shape}")
print(f"Dataset 3 shape: {sentiments_df.shape}")

# Verify required columns exist
required_cols_reviews = {'place_id', 'place_name', 'review_id', 'rating', 'review_text',
                         'response_time_hours', 'Service_Type', 'Food_Rating', 'Service_Rating',
                         'Atmosphere_Rating', 'Meal_type', 'Price_per_person'}
required_cols_sentiments = {'review_id', 'food_name_and_sentiment_cleaned'}

missing_reviews = required_cols_reviews - set(reviews_df.columns)
missing_sentiments = required_cols_sentiments - set(sentiments_df.columns)

if missing_reviews:
    raise ValueError(f"Missing columns in Dataset 2: {missing_reviews}")
if missing_sentiments:
    raise ValueError(f"Missing columns in Dataset 3: {missing_sentiments}")

# Merge datasets (left join to preserve all reviews)
print("Merging datasets on 'review_id'...")
merged_df = pd.merge(
    reviews_df,
    sentiments_df[['review_id', 'food_name_and_sentiment_cleaned']],
    on='review_id',
    how='left'
)

# Reorder columns as requested
column_order = [
    'place_id', 'place_name', 'review_id', 'rating', 'review_text',
    'food_name_and_sentiment_cleaned', 'response_time_hours', 'Service_Type',
    'Food_Rating', 'Service_Rating', 'Atmosphere_Rating', 'Meal_type', 'Price_per_person'
]

merged_df = merged_df[column_order]

# Report merge statistics
reviews_with_sentiment = merged_df['food_name_and_sentiment_cleaned'].notna(
).sum()
print(f"\nMerge complete!")
print(f"- Total reviews: {len(merged_df)}")
print(f"- Reviews with food sentiment: {reviews_with_sentiment}")
print(
    f"- Reviews without food sentiment: {len(merged_df) - reviews_with_sentiment}")

# Save result
merged_df.to_csv(output_path, index=False, encoding='utf-8-sig')
print(f"\n✅ Combined dataset saved to:\n{output_path}")

# Optional: Show first 2 rows as preview
print("\nPreview of merged data:")
print(merged_df.head(2).to_string())
