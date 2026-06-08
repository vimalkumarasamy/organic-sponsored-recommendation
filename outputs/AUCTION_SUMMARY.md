
# AUCTION ANALYSIS REPORT

## Auction Setup
- Auction slot: 500 ad candidates
- Eligible ads (GSP): 148
- Eligible ads (AdsMOO): 148
- Reserve eCPM: $0.05

## Generalized Second Price (GSP) Results
- Average CPC: $1.2972
- Min CPC: $0.1687
- Max CPC: $2.5010
- Total Revenue: $45.87

### Top 3 Winners (GSP)
 rank      bid    p_ctr      cpc
    1 2.412653 0.428777 1.818481
    2 2.404119 0.322545 2.330690
    3 2.493624 0.300176 2.426363

## AdsMOO (Quality-Adjusted Auction) Results
- Average CPC: $1.2776
- Min CPC: $0.1323
- Max CPC: $2.4995
- Total Revenue: $45.38

### Top 3 Winners (AdsMOO)
 rank      bid    p_ctr  quality_bonus      cpc
    1 1.808014 0.371301       2.444809 1.655870
    2 1.557692 0.366041       2.485743 1.486260
    3 1.820923 0.320684       2.442174 1.766451

## Comparison: GSP vs AdsMOO

### Revenue Impact
- GSP Revenue: $45.87
- AdsMOO Revenue: $45.38
- **Difference: $-0.49 (-1.1%)**

### Ranking Impact
- Top 5 overlap: 5/5
- Average CPC difference: $0.0196

### Quality Bonus Analysis
- AdsMOO avg quality bonus: 1.9801
- Quality bonus range: [1.501, 2.499]

## Key Insights

### Standard GSP
✓ Simple price-per-click model
✓ Reward high CTR + high bid
✗ Ignores quality signals
✗ May promote spam/low-quality ads

### AdsMOO (Quality-Adjusted)
✓ Incorporates quality bonus (item rating)
✓ Better long-term quality metrics
✓ Higher average prices for quality items
✗ More complex for advertisers to understand
✗ Potential gaming if quality metric is weak

## Auction Mechanics

### Standard GSP Formula
auction_score = pCTR × bid
cpc = auction_score_next / pCTR_winner + ε

### AdsMOO Formula
auction_score = α × pCTR × bid + quality_bonus
cpc = (auction_score_next - quality_bonus_winner) / (α × pCTR_winner) + ε

## Recommendations
1. Monitor for advertiser complaints about GSP vs AdsMOO
2. Consider time-based quality scores (recency decay)
3. A/B test both approaches with real users
4. Use AdsMOO if quality matters (marketplace trust)
5. Use GSP if pure revenue matters (supply-constrained)
