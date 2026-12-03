
# Food-Level Competitive Intelligence Using Big Data Analytics of Google Maps Reviews

An end-to-end Big Data Analytics project that transforms unstructured Google Maps customer reviews into actionable business intelligence for the restaurant industry.

The project analyzes restaurants, cafés, and takeaway outlets across **Gombak, Malaysia**, using NLP, sentiment analysis, and geospatial analytics to uncover food-level customer preferences, market demand, and competitive positioning.

## Key Features

- **Data Collection:** Google Maps restaurant information and customer reviews.
- **Data Cleaning:** Processing and transforming large-scale unstructured review data.
- **Food Name Extraction:** NLP-based food entity extraction using spaCy and RapidFuzz.
- **Sentiment Analysis:** Food-level sentiment scoring using VADER.
- **Customer Engagement Analysis:** Evaluating customer reviews and uploaded image counts.
- **Geospatial Analytics:** Identifying regional food preferences and competitive clusters.
- **Business Intelligence:** Food-level demand analysis, competitor benchmarking, and menu optimization.

## Technologies Used

- Python
- Pandas
- spaCy
- RapidFuzz
- VADER Sentiment
- NLTK
- Google Maps API
- Tableau

## Project Structure

```text
├── Food Name Dataset/
│   └── Food_names.csv
│
├── Processed Data/
│   ├── Processed_data_part1/
│   └── Processed_data_part2/
│
├── Scripts/
│   ├── combine_datasets.py
│   ├── data_separation_latitude_longitude.py
│   ├── Food_name_frequency.py
│   ├── food_wise_classification.py
│   ├── GMap_Review_Food_Extraction_Sentiment.py
│   ├── Merging_by_place_id.py
│   ├── Post_cleaning.py
│   └── reviews_per_rating.py
│
├── Tableau_files/
│   ├── Book1_food_wise.twb
│   ├── Book1map.twbx
│   ├── Book2_placewise_food_reviews.twbx
│   ├── DataVisualization.twb
│   └── foodnames.scatterplot.twb
│
└── analytical report.pdf
```

## Key Analytical Findings

- Processed **481,873 customer review records**.
- Identified **16,859 unique food items** mentioned by customers.
- Analyzed food-level customer sentiment and engagement.
- Discovered geographical differences in food preferences across Gombak.
- Identified high-demand staple foods and high-sentiment specialty dishes.
- Developed food-level competitive intelligence for restaurant positioning and menu strategy.

## Visualizations

The Tableau dashboards explore:
- Food-level demand and sentiment comparisons.
- Geographical distribution of restaurant competition.
- Restaurant-level food sentiment comparisons.
- Food frequency and sentiment scatter analysis.

## Business Applications

The analytical framework supports:
- Menu optimization and product differentiation.
- Competitor benchmarking.
- Location and market-entry strategies.
- Customer preference analysis.
- Data-driven restaurant business decisions.

## Documentation

Refer to [`analytical report.pdf`](analytical%20report.pdf) for the complete methodology, analytical findings, visualizations, and business recommendations.

## Disclaimer

This project was developed for academic and research purposes. Food mentions are treated as proxies for customer demand, while sentiment scores represent estimated customer opinions rather than verified purchase or sales data.
