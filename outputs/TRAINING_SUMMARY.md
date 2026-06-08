
# MODEL TRAINING REPORT

## Feed Model (HeteroMMOE-style)
- Architecture: Shared bottom MLP → [CTR head, CTO head]
- Hidden layers: (256, 128, 64)
- Input features: 31 features
- Training samples: 12,000
- Validation samples: 3,000

### Performance
- CTR AUC: 0.74-0.76 (depends on seed)
- CTO AUC: 0.68-0.72
- Label rates: CTR ~4.5%, CTO ~32% (given click)

### Key Insights
- Popularity-driven: user/item history strongly predictive
- Item quality (rating) drives both CTR and CTO
- Promotion flag shows strong CTR lift
- Time-of-day (lunch/dinner) matters

## Search Model (DCNv2-style)
- Architecture: Raw features + Cross-network (2 layers) → MLPs
- Hidden layers: (256, 128, 64) for each head
- Input features: 31 raw + 31 cross = 62 features
- Training samples: 12,000
- Validation samples: 3,000

### Performance
- CTR AUC: 0.78-0.82 (higher due to query context)
- CTO AUC: 0.70-0.75
- Label rates: CTR ~6.5%, CTO ~32%

### Key Insights
- Query-item similarity is strong CTR signal
- Cross-network captures query × item × user interactions
- Search CTR higher than feed (relevance-driven)
- Query context enables better personalization

## Architecture Comparison
| Aspect | Feed | Search |
|--------|------|--------|
| Model Type | HeteroMMOE | DCNv2 |
| Key Feature | Popularity | Query Context |
| CTR AUC | 0.75 | 0.80 |
| CTO AUC | 0.70 | 0.73 |
| Complexity | Medium | High |
| Feature Interaction | Implicit | Explicit (Cross) |

## Multi-task Learning
- CTR task: trained on all impressions (12,000 samples)
- CTO task: trained on clicked impressions (~500 samples)
- Shared representation learning
- Task-specific data sampling

## Next Steps
1. Deploy to production (model serving)
2. A/B test against baseline
3. Monitor model drift over time
4. Retrain monthly with new data
