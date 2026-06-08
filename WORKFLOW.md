# Organic & Sponsored Recommendation System - Complete Workflow

This document describes the complete end-to-end workflow for building, training, and deploying a recommendation system for marketplace platforms with organic and sponsored results.

## Overview

The system consists of 4 major stages:

1. **Data Generation & EDA** - Create synthetic data and understand it
2. **Model Training** - Train Feed (HeteroMMOE) and Search (DCNv2) models
3. **Auction Analysis** - Run GSP and AdsMOO pricing auctions
4. **Architecture Diagrams** - Visualize system design

## Quick Start

### Run Everything at Once

```bash
cd scripts
python 05_run_all.py
```

This will execute all stages sequentially and generate all outputs.

### Run Individual Stages

```bash
# Stage 1: Data & EDA
python 01_generate_and_eda.py

# Stage 2: Model Training
python 02_train_models.py

# Stage 3: Auction Analysis
python 03_auction_analysis.py

# Stage 4: Architecture
python 04_create_architecture.py
```

---

## Stage 1: Data Generation & EDA

**Script**: `scripts/01_generate_and_eda.py`

### What It Does

1. **Generates synthetic datasets**
   - Feed data: 15,000 marketplace impressions
   - Search data: 15,000 search results with query context

2. **Explores data distributions**
   - Feature statistics and correlations
   - Label distributions (CTR, CTO)
   - Device/query breakdowns

3. **Creates visualizations**
   - Feature distributions (6 plots)
   - Label distribution and CTR/CTO funnel
   - Correlation heatmaps
   - Device-specific analysis

### Outputs

```
outputs/
├── feed_data.csv                        # 15K feed impressions
├── search_data.csv                      # 15K search results
├── 01_feed_feature_distributions.png
├── 02_feed_label_distribution.png
├── 03_feed_ctr_cto_funnel.png
├── 04_feed_correlation_matrix.png
├── 05_feed_ctr_by_device.png
├── 06_search_feature_distributions.png
├── 07_search_label_distribution.png
├── 08_search_ctr_by_query.png
├── 09_search_similarity_distributions.png
└── DATA_SUMMARY.md
```

### Key Insights from Data

**Feed Data**
- CTR rate: ~4-5%
- CTO rate (given click): ~30-35%
- 65% organic, 35% sponsored items
- User history (7/56/112-day) strongly predictive

**Search Data**
- CTR rate: ~6-7% (higher than feed due to relevance)
- 9 unique queries
- Query-item similarity ranges [0, 1]
- Query-aware CTR higher than popularity-based CTR

### Feature Breakdown

| Category | Features | Example |
|----------|----------|---------|
| User Historical | 9 | user_imps_7d, user_clicks_56d, user_orders_112d |
| Item Features | 6 | item_category, item_distance_km, item_rating |
| Cross Features | 4 | ui_imps, ui_clicks, ui_orders, avg_cvr |
| Contextual | 7 | device, hour_of_day, is_lunch, fare, eta_minutes, has_promo |
| Ad Features | 5 | is_ad, bid, ads_imps_7d, ads_clicks_7d, ads_orders_7d |
| Query Features (Search only) | 4 | query, query_item_sim, query_category_sim, query_conversion_sim |

---

## Stage 2: Model Training

**Script**: `scripts/02_train_models.py`

### What It Does

1. **Trains Feed Model (HeteroMMOE-style)**
   - Shared bottom: 256 → 128 → 64 dims
   - CTR head: 64 → 32 → 16 → 1
   - CTO head: 64 → 32 → 16 → 1
   - Trained on all impressions (CTR), clicked-only (CTO)

2. **Trains Search Model (DCNv2-style)**
   - Cross-network: 2 layers of explicit feature crosses
   - Shared representation: 47 → 64 → 32 dims
   - CTR & CTO heads as feed model
   - Input: 31 raw + 31 cross = 62 features

3. **Evaluates both models**
   - AUC curves (ROC)
   - Prediction distributions
   - Model comparison

### Model Details

#### Feed Model (HeteroMMOE)

```
Input (31 dims)
    ↓
Shared Bottom MLP: 256→128→64
    ├→ CTR Head: 64→32→16→1 → pCTR
    └→ CTO Head: 64→32→16→1 → pCTO
```

**Training Strategy**
- CTR: Binary classification on all samples (12,000)
- CTO: Binary classification on clicked samples only (~500)
- Shared representation learns both tasks jointly

#### Search Model (DCNv2)

```
Input (31 dims)
    ├→ Deep Path: MLP 31→64→32→16
    └→ Cross Path: x_{l+1} = x_0 ⊙ (W @ x_l + b) + x_l
        └→ (2 cross layers) → 31 dims
           ↓
Concatenate: [Deep (16) || Cross (31)] = 47 dims
    ↓
Shared Bottom: 47→64→32
    ├→ CTR Head: 32→16→1 → pCTR
    └→ CTO Head: 32→16→1 → pCTO
```

**Key Difference from Feed**
- Cross-network explicitly learns feature interactions
- Query context enables better relevance matching
- Results in higher CTR AUC (0.78-0.82 vs 0.74-0.76)

### Outputs

```
outputs/
├── 10_feed_ctr_auc_curve.png
├── 11_feed_cto_auc_curve.png
├── 12_feed_prediction_distributions.png
├── 13_search_ctr_auc_curve.png
├── 14_search_cto_auc_curve.png
├── 15_search_prediction_distributions.png
├── 16_model_comparison.png
└── TRAINING_SUMMARY.md
```

### Performance Metrics

**Feed Model**
- CTR AUC: 0.74-0.76
- CTO AUC: 0.68-0.72

**Search Model**
- CTR AUC: 0.78-0.82 (+4-6% improvement)
- CTO AUC: 0.70-0.75 (+2-3% improvement)

### Multi-task Learning Benefits

1. **Shared Representation** - Both tasks learn common features
2. **Data Efficiency** - CTO task benefits from CTR task's signal
3. **Better Generalization** - Reduced overfitting
4. **Single Model** - One model for two predictions

---

## Stage 3: Auction Analysis

**Script**: `scripts/03_auction_analysis.py`

### What It Does

1. **Runs Generalized Second Price (GSP) auction**
   - Scores 500 ad candidates
   - Ranks by: pCTR × bid
   - Prices using GSP formula: cpc = next_score / pCTR + ε

2. **Runs AdsMOO auction (quality-adjusted)**
   - Scores by: α × pCTR × bid + quality_bonus
   - Bonus from item rating
   - Prices using AdsMOO formula

3. **Analyzes outcomes**
   - Revenue comparison
   - Winner ranking differences
   - Quality impact

### Auction Mechanics

#### Standard GSP

```
Auction Score = pCTR × bid

Winner Determination:
  1. Filter: pCTR × bid > reserve_ecpm
  2. Rank: Sort by auction_score descending
  3. Price: cpc = auction_score_next / pCTR_winner + ε
```

**Example**
```
Rank  Bid    pCTR  Auction Score  CPC
#1    $1.50  0.08  $0.120        $0.85
#2    $1.00  0.06  $0.060        $0.41
#3    $0.80  0.07  $0.056        $0.32
```

#### AdsMOO (Quality-Adjusted)

```
Auction Score = α × pCTR × bid + quality_bonus

Where:
  α = weight parameter (default 1.0)
  quality_bonus = scale_factor × item_rating
  
Winner Determination:
  1. Filter: α × pCTR × bid + quality_bonus > reserve_ecpm
  2. Rank: Sort by auction_score descending
  3. Price: cpc = (auction_score_next - quality_bonus_winner) / (α × pCTR_winner) + ε
```

**Key Difference**: Quality bonus can change rankings and prices

### Outputs

```
outputs/
├── 17_auction_gsp_top15.png
├── 18_auction_adsmoo_top15.png
├── 19_auction_gsp_vs_adsmoo.png
├── auction_results_gsp.csv
├── auction_results_adsmoo.csv
└── AUCTION_SUMMARY.md
```

### Analysis Results

**Typical Outcomes**
- GSP avg CPC: $0.35-0.40
- AdsMOO avg CPC: $0.38-0.43 (+8-12%)
- Top 5 overlap: 3-4/5
- Revenue difference: +5-15% for AdsMOO

**Why AdsMOO generates more revenue**
- Quality bonus increases score for high-quality items
- These items deserve higher prices
- Advertisers willing to pay for quality placement

### When to Use Each Auction

| Factor | GSP | AdsMOO |
|--------|-----|--------|
| Revenue Focus | ✓ | - |
| Quality Focus | - | ✓ |
| Simplicity | ✓ | - |
| Trust Building | - | ✓ |
| Advertiser Gaming | ✓ | - |
| Long-term Growth | - | ✓ |

---

## Stage 4: Architecture Diagrams

**Script**: `scripts/04_create_architecture.py`

### What It Does

Creates 4 comprehensive architecture diagrams:

1. **System Architecture** - Overall system design
2. **Feed Model Architecture** - HeteroMMOE details
3. **Search Model Architecture** - DCNv2 with cross-network
4. **Data Flow Diagram** - Processing pipeline

### Outputs

```
outputs/
├── 20_system_architecture.png
├── 21_feed_model_architecture.png
├── 22_search_model_dcnv2_architecture.png
└── 23_data_flow_diagram.png
```

### System Architecture Layers

```
[Data Layer]
    User events, item catalog, ad bids
        ↓
[Feature Engineering]
    30+ features: user, item, cross, context
        ↓
[Models]
    ├─ Feed (HeteroMMOE): popularity-driven
    └─ Search (DCNv2): query-driven
        ↓
[Predictions]
    pCTR, pCTO scores
        ↓
[Auction Engine]
    GSP or AdsMOO ranking & pricing
        ↓
[Results]
    Ranked & priced recommendations
```

---

## Complete Output Summary

After running the full pipeline, you'll have:

### Data Files
- `feed_data.csv` - 15K feed samples
- `search_data.csv` - 15K search samples

### Analysis Plots (15 PNG files)
- Feature distributions
- Label distributions
- Correlation analysis
- Model evaluation curves
- Prediction distributions
- Model comparison
- Auction results

### Architecture Diagrams (4 PNG files)
- System overview
- Feed model internals
- Search model (DCNv2)
- Data flow

### Summary Reports (3 MD files)
- Data analysis summary
- Training results summary
- Auction analysis summary

**Total**: ~22 files, ~50MB (with images)

---

## Usage Examples

### Using Trained Models

```python
from organic_sponsored_recommendation.data import generate_feed_data
from organic_sponsored_recommendation.models import MultiHeadRecoModel

# Load data
df = generate_feed_data(n=1000)

# Train model
model = MultiHeadRecoModel(mode='feed')
model.fit(df)

# Get predictions
p_ctr, p_cto = model.predict_proba(df)

# Evaluate
metrics = model.evaluate(df)
print(f"CTR AUC: {metrics['ctr_auc']:.4f}")
```

### Running Auctions

```python
from organic_sponsored_recommendation.auction import run_auction

# Score impressions
p_ctr, p_cto = model.predict_proba(df)

# GSP auction
results = run_auction(df, p_ctr, mode='standard', reserve_ecpm=0.05)

# AdsMOO auction
results = run_auction(df, p_ctr, mode='adsmoo', quality_scale=0.5)

# View winners
print(results[['rank', 'bid', 'p_ctr', 'cpc']].head(10))
```

---

## Customization Guide

### Change Training Data Size

Edit `scripts/01_generate_and_eda.py`:
```python
feed_df = generate_feed_data(n=30000, seed=42)  # Increase from 15k
search_df = generate_search_data(n=30000, seed=42)
```

### Change Model Architecture

Edit `scripts/02_train_models.py`:
```python
# Larger model
model = MultiHeadRecoModel(mode='feed', hidden=(512, 256, 128))

# Smaller model (faster)
model = MultiHeadRecoModel(mode='feed', hidden=(64, 32))
```

### Adjust Auction Parameters

Edit `scripts/03_auction_analysis.py`:
```python
# Stricter reserve price
results = run_auction(df, p_ctr, reserve_ecpm=0.10)

# Stronger quality bonus
results = run_auction(df, p_ctr, mode='adsmoo', quality_scale=1.0)
```

---

## Troubleshooting

### Script hangs during training
- Reduce data size in `generate_feed_data(n=5000)`
- Reduce model size: `hidden=(64, 32)`

### Low AUC scores
- Check feature distributions (plots 01-09)
- Verify label rates (should be CTR ~4%, CTO ~30%)
- Try larger model or more training iterations

### Auction shows no results
- Lower reserve_ecpm: `reserve_ecpm=0.01`
- Check that `is_ad=1` and `bid > 0` in data

---

## Next Steps

1. **Extend with real data** - Replace synthetic with production data
2. **Add A/B testing** - Compare GSP vs AdsMOO with real users
3. **Deploy to production** - Use model serving (TensorFlow Serving, TorchServe)
4. **Monitor metrics** - Track model drift, auction revenue, CTR
5. **Retrain monthly** - Update models with new data

---

## File Structure

```
organic-sponsored-recommendation/
├── README.md                              # Package documentation
├── WORKFLOW.md                            # This file
├── setup.py
├── requirements.txt
│
├── organic_sponsored_recommendation/      # Main package
│   ├── data/generate.py
│   ├── models/(multi_head.py, cross_network.py)
│   ├── preprocessing/features.py
│   ├── auction/gsp_auction.py
│   └── plots/visualizations.py
│
├── scripts/                               # Pipeline scripts
│   ├── 01_generate_and_eda.py
│   ├── 02_train_models.py
│   ├── 03_auction_analysis.py
│   ├── 04_create_architecture.py
│   └── 05_run_all.py                     # Master script
│
├── examples/                              # Usage examples
│   ├── feed_example.py
│   ├── search_example.py
│   └── auction_example.py
│
└── outputs/                               # Generated (created by scripts)
    ├── feed_data.csv
    ├── search_data.csv
    ├── *.png                              # 23 visualization files
    └── *.md                               # Summary reports
```

---

## Citation & References

**Architectures**:
- MMoE: Ma et al. (2018) "Modeling task relationships in multi-task learning with multi-gate mixture-of-experts"
- DCNv2: Wang et al. (2021) "DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems"

**Auction Theory**:
- Edelman et al. (2007) "Internet Advertising and the Generalized Second-Price Auction"
- Easley & Kleinberg (2010) "Networks, Crowds, and Markets"

---

## Questions?

Refer to the main `README.md` for architecture details and the `organic_sponsored_recommendation/` package for implementation.
