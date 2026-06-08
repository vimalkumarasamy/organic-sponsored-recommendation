# Organic & Sponsored Recommendation System

A production-grade recommendation model for marketplace platforms that need to balance organic and sponsored results across multiple user surfaces (feed, search, etc.).

## Overview

This package implements a dual-surface recommendation architecture that predicts two key metrics:
- **Click-Through Rate (CTR)**: Likelihood a user will interact with an item
- **Conversion-Through Rate (CTO)**: Likelihood a user will complete a transaction after clicking

The system supports two model architectures:
- **Feed Model**: HeteroMMOE-style multi-head model for popularity-driven recommendations
- **Search Model**: DCNv2-style with cross-network layers for query-aware recommendations

An integrated auction engine (GSP and AdsMOO) handles pricing and ranking for sponsored placements.

## Key Features

### 1. **Multi-Surface Coverage**
   - Feed recommendations: optimized for engagement & conversion
   - Search recommendations: optimized for relevance & conversion
   - Query context handling in search mode

### 2. **Multi-Head Architecture**
   - Shared representation learning through multi-task learning
   - Separate heads for CTR and CTO predictions
   - Task-specific training data sampling (CTR on impressions, CTO on clicks)

### 3. **Advanced Feature Engineering**
   - User historical features (7/56/112-day windows)
   - Item popularity and quality signals
   - Cross features (user-item interaction history)
   - Contextual features (time, device, geo, promo)

### 4. **Query-Aware Search (DCNv2)**
   - Cross-network layers for explicit feature interaction
   - Query-item semantic similarity
   - Query-category affinity

### 5. **Auction & Pricing**
   - Generalized Second Price (GSP) auction
   - AdsMOO variant: quality-adjusted scoring
   - Reserve price filtering
   - Competitive equilibrium pricing

## Architecture

```
┌─────────────────────────────────────────┐
│         Data Generation / ETL           │
└────────────────┬────────────────────────┘
                 │
        ┌────────▼────────┐
        │   Feature Prep   │
        └────────┬────────┘
                 │
    ┌────────────┴────────────┐
    │                         │
┌───▼──────────┐      ┌──────▼────────┐
│ Feed Model   │      │ Search Model   │
│ (HeteroMMOE) │      │ (DCNv2)        │
│              │      │                │
│ CTR Head │    │ CTR Head │
│ CTO Head │    │ CTO Head │
└───┬──────────┘      └──────┬────────┘
    │                        │
    └────────────┬───────────┘
                 │
    ┌────────────▼────────────┐
    │   Auction Engine (GSP)   │
    │   - Ranking             │
    │   - Pricing (CPC)       │
    │   - Quality bonus       │
    └────────────────────────┘
```

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

## Quick Start

### 1. Generate Data

```python
from organic_sponsored_recommendation.data.generate import generate_feed_data, generate_search_data

# Create synthetic datasets
feed_df = generate_feed_data(n=15000)
search_df = generate_search_data(n=15000)
```

### 2. Train Model

```python
from organic_sponsored_recommendation.models import MultiHeadRecoModel
from sklearn.model_selection import train_test_split

train_feed, val_feed = train_test_split(feed_df, test_size=0.2)

model = MultiHeadRecoModel(mode='feed')
model.fit(train_feed)

metrics = model.evaluate(val_feed)
print(f"CTR AUC: {metrics['ctr_auc']:.4f}, CTO AUC: {metrics['cto_auc']:.4f}")
```

### 3. Get Predictions

```python
p_ctr, p_cto = model.predict_proba(val_feed)
```

### 4. Run Auction

```python
from organic_sponsored_recommendation.auction import run_auction

# Score items
results = run_auction(
    df=val_feed, 
    p_ctr=p_ctr, 
    mode='standard',  # or 'adsmoo'
    reserve_ecpm=0.05
)

print(results[['rank', 'bid', 'p_ctr', 'cpc']].head(10))
```

## Configuration

### Feature Sets

**Feed Features:**
- User historical (7/56/112-day): impressions, clicks, conversions
- Item popularity: impressions, clicks, conversions
- Cross features: user-item interaction history
- Contextual: device, hour, time-of-day flags, fare, ETA, promo
- Sponsored: is_ad flag, bid, ad impression/click/conversion history

**Search Features:**
- All feed features +
- Query embedding / similarity scores
- Query-item semantic similarity
- Query category affinity

### Hyperparameters

Model architecture is configurable:

```python
model = MultiHeadRecoModel(
    mode='feed',                  # 'feed' or 'search'
    hidden=(256, 128, 64),        # MLP hidden layers
    seed=42
)
```

## Data Schema

### Expected Input Columns

#### User Historical Features
- `user_imps_7d`, `user_clicks_7d`, `user_orders_7d` (7-day window)
- `user_imps_56d`, `user_clicks_56d`, `user_orders_56d` (56-day window)
- `user_imps_112d`, `user_clicks_112d`, `user_orders_112d` (112-day window)

#### Item Features
- `item_imps_7d`, `item_clicks_7d`, `item_orders_7d` (popularity)
- `item_category` (categorical)
- `item_distance_km` (relevance/availability)
- `item_rating` (quality signal)

#### User-Item Cross Features
- `ui_imps`, `ui_clicks`, `ui_orders` (interaction history)
- `avg_cvr` (user-item conversion affinity)

#### Contextual Features
- `device` ('ios', 'android', 'web')
- `hour_of_day` (0-23)
- `is_lunch`, `is_dinner` (derived time-of-day)
- `fare`, `eta_minutes` (context-specific)
- `has_promo` (promotion flag)

#### Sponsored Features
- `is_ad` (0/1 binary)
- `bid` (advertiser bid)
- `ads_imps_7d`, `ads_clicks_7d`, `ads_orders_7d`, `ads_imps_112d`

#### Labels
- `clicked` (CTR target, 0/1)
- `ordered` (CTO target, only valid when clicked=1, 0/1)

#### Search-Specific Features
- `query` (search term)
- `query_item_sim` (semantic similarity)
- `query_category_sim` (query-category affinity)
- `query_conversion_sim` (historical conversion for this query)

## Pipeline Examples

See `examples/` directory for complete workflows:
- `feed_example.py`: End-to-end feed recommendation training & evaluation
- `search_example.py`: End-to-end search recommendation with cross-network
- `auction_example.py`: Auction pricing and ranking demonstration

## Output Schemas

### Model Predictions

```python
p_ctr, p_cto = model.predict_proba(df)
# p_ctr: shape (n,), probability of click [0, 1]
# p_cto: shape (n,), probability of conversion given click [0, 1]
```

### Auction Results

```python
results = run_auction(df, p_ctr, mode='standard')

# Columns:
# - rank: final ranking position
# - bid: advertiser bid
# - p_ctr: predicted CTR
# - auction_score: ranking score
# - cpc: cost-per-click (GSP pricing)
# - is_ad, store_rating, etc.: original features
```

## Evaluation Metrics

- **CTR AUC**: Area under ROC curve for click prediction
- **CTO AUC**: Area under ROC curve for conversion prediction (evaluated on clicked-only samples)

Higher AUC indicates better ranking ability.

## Advanced Topics

### Multi-Task Learning

The model learns shared representations across CTR and CTO tasks:
- **CTR head**: trained on all impressions (larger dataset, broad patterns)
- **CTO head**: trained on clicked impressions only (sparse signal, specific patterns)

This balances data abundance vs. signal quality.

### Cross-Network (DCNv2)

The search model includes explicit feature cross layers:

```
x_{l+1} = x_0 ⊙ (W_l @ x_l + b_l) + x_l
```

Where:
- `⊙` is element-wise multiplication
- `x_0` is the input feature vector
- `W_l, b_l` are learnable parameters

This enables capturing high-order feature interactions (e.g., query-category-time) without combinatorial explosion.

### Auction Pricing

**Standard GSP:**
```
auction_score = pCTR × bid
cpc = auction_score_next / pCTR_winner + ε
```

**AdsMOO (Quality-Adjusted):**
```
auction_score = α × pCTR × bid + HMOO
cpc = (auction_score_next - HMOO_winner) / (α × pCTR_winner) + ε
```

Where HMOO is a quality bonus (e.g., item rating).

## Troubleshooting

**Model not improving:**
- Check feature distributions (may need normalization)
- Verify label balance (class imbalance can hurt convergence)
- Increase max_iter in MLPClassifier

**Low CTO AUC:**
- CTO is sparse (only trained on clicked samples); requires more data
- Verify clicked-only sample size (needs > 10 samples)

**Auction producing no results:**
- Check reserve price threshold
- Verify `is_ad` and `bid` columns are present
- Ensure some items have sufficient pCTR × bid

## Contributing

This is a reference implementation. Feel free to extend with:
- Custom feature engineering
- Alternative architectures (gradient boosting, deep learning)
- A/B testing framework
- Production serving layer

## License

MIT

## Citation

Inspired by production recommendation systems literature:
- MMoE: Multi-gate Mixture-of-Experts (Ma et al., 2018)
- DCNv2: Deep & Cross Network v2 (Wang et al., 2021)
- GSP Auction: Generalized Second Price (Edelman et al., 2007)
