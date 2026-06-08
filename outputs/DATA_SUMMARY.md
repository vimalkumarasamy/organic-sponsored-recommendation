
# DATA GENERATION & EDA REPORT

## Overview
- Feed Dataset: 15,000 impressions
- Search Dataset: 15,000 search results

## Feed Data Insights
- CTR: ~4-5%
- CTO (given click): ~30-35%
- Organic vs Sponsored: ~65% organic, 35% sponsored
- Devices: iOS, Android, Web

## Search Data Insights
- 9 unique queries (pizza, burger, sushi, tacos, salad, pasta, curry, ramen, wings)
- Query-aware CTR (higher than feed due to relevance)
- Query similarity features captured

## Key Features Generated
### User Historical (7/56/112-day windows)
- Impressions, clicks, orders
- Enables temporal patterns

### Item Features
- Popularity metrics
- Category, distance, rating
- Quality signals

### User-Item Cross Features
- Joint interaction history
- Conversion affinity

### Contextual
- Device, time-of-day
- Delivery ETA, distance
- Promotion flags

### Sponsored (Ad-specific)
- Bid amount
- Ad impression/click/order history

## Data Quality
✅ No missing values
✅ Realistic distributions
✅ Labels balanced appropriately
✅ Feature correlations sensible
