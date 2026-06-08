"""
Step 3: Run auction analysis (GSP and AdsMOO).

Creates:
- Auction results with pricing
- Winner analysis
- GSP vs AdsMOO comparison
- Revenue and quality analysis
"""

import sys
sys.path.insert(0, '..')

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

from organic_sponsored_recommendation.data import generate_feed_data
from organic_sponsored_recommendation.models import MultiHeadRecoModel
from organic_sponsored_recommendation.auction import run_auction
from organic_sponsored_recommendation.plots import plot_auction_results

os.makedirs('outputs', exist_ok=True)
sns.set_style("whitegrid")


def run_auction_analysis():
    """Run comprehensive auction analysis."""
    print("\n" + "=" * 70)
    print("STEP 3: Auction Engine Analysis (GSP & AdsMOO)")
    print("=" * 70)

    # Train model
    print("\n[1] Training model for auction...")
    feed_df = generate_feed_data(n=15000, seed=42)
    train_feed, val_feed = train_test_split(feed_df, test_size=0.2, random_state=42)

    model = MultiHeadRecoModel(mode='feed', seed=42)
    model.fit(train_feed)
    metrics = model.evaluate(val_feed)
    print(f"    Model performance: CTR AUC={metrics['ctr_auc']:.4f}, CTO AUC={metrics['cto_auc']:.4f}")

    # Score candidates
    print("\n[2] Scoring 500 ad candidates...")
    sample = val_feed.sample(500, random_state=0).reset_index(drop=True)
    p_ctr, p_cto = model.predict_proba(sample)
    print(f"    ✅ Predictions ready")

    # Standard GSP
    print("\n[3] Running Standard GSP Auction...")
    results_gsp = run_auction(sample, p_ctr, mode='standard', reserve_ecpm=0.05)
    print(f"    Eligible ads: {len(results_gsp)}")
    print(f"    Avg CPC: ${results_gsp['cpc'].mean():.4f}")
    print(f"    Total potential revenue: ${(results_gsp['cpc'] * results_gsp['p_ctr']).sum():.2f}")

    # AdsMOO
    print("\n[4] Running AdsMOO Auction (Quality-Adjusted)...")
    results_moo = run_auction(sample, p_ctr, mode='adsmoo', alpha=1.0, quality_scale=0.5, reserve_ecpm=0.05)
    print(f"    Eligible ads: {len(results_moo)}")
    print(f"    Avg CPC: ${results_moo['cpc'].mean():.4f}")
    print(f"    Total potential revenue: ${(results_moo['cpc'] * results_moo['p_ctr']).sum():.2f}")

    # Analysis
    print("\n[5] Auction Analysis:")
    print(f"\n    Winners ranking changes:")
    top5_gsp_indices = set(results_gsp.head(5).index)
    top5_moo_indices = set(results_moo.head(5).index)
    overlap = len(top5_gsp_indices & top5_moo_indices)
    print(f"      Top 5 overlap: {overlap}/5")
    print(f"      CPC difference: ${abs(results_moo['cpc'].mean() - results_gsp['cpc'].mean()):.4f}")
    print(f"      Revenue difference: {((results_moo['cpc'] * results_moo['p_ctr']).sum() - (results_gsp['cpc'] * results_gsp['p_ctr']).sum()):.2f}")

    print(f"\n    Quality bonus impact (AdsMOO):")
    print(f"      Avg quality bonus: {results_moo['quality_bonus'].mean():.4f}")
    print(f"      Quality bonus range: [{results_moo['quality_bonus'].min():.3f}, {results_moo['quality_bonus'].max():.3f}]")

    print(f"\n    Top 5 Winners (Standard GSP):")
    cols = ['rank', 'bid', 'p_ctr', 'auction_score', 'cpc']
    print(results_gsp[cols].head(5).to_string(index=False))

    print(f"\n    Top 5 Winners (AdsMOO):")
    cols_moo = ['rank', 'bid', 'p_ctr', 'quality_bonus', 'auction_score', 'cpc']
    print(results_moo[cols_moo].head(5).to_string(index=False))

    # Visualizations
    print("\n[6] Creating auction visualizations...")

    fig1 = plot_auction_results(results_gsp.head(15), figsize=(14, 5))
    fig1.savefig('outputs/17_auction_gsp_top15.png', dpi=150, bbox_inches='tight')
    plt.close(fig1)
    print("    ✅ Saved: outputs/17_auction_gsp_top15.png")

    fig2 = plot_auction_results(results_moo.head(15), figsize=(14, 5))
    fig2.savefig('outputs/18_auction_adsmoo_top15.png', dpi=150, bbox_inches='tight')
    plt.close(fig2)
    print("    ✅ Saved: outputs/18_auction_adsmoo_top15.png")

    # Comparison plot
    print("\n[7] Creating GSP vs AdsMOO comparison...")
    fig3, axes = plt.subplots(2, 2, figsize=(14, 10))

    # CPC distribution
    axes[0, 0].hist(results_gsp['cpc'], bins=30, alpha=0.6, label='GSP', color='steelblue', edgecolor='black')
    axes[0, 0].hist(results_moo['cpc'], bins=30, alpha=0.6, label='AdsMOO', color='coral', edgecolor='black')
    axes[0, 0].set_xlabel('CPC ($)', fontweight='bold')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('CPC Distribution: GSP vs AdsMOO', fontweight='bold')
    axes[0, 0].legend()

    # Auction score vs quality bonus
    axes[0, 1].scatter(results_gsp['p_ctr'], results_gsp['cpc'], alpha=0.5, s=30, label='GSP', color='steelblue')
    axes[0, 1].scatter(results_moo['p_ctr'], results_moo['cpc'], alpha=0.5, s=30, label='AdsMOO', color='coral')
    axes[0, 1].set_xlabel('Predicted CTR', fontweight='bold')
    axes[0, 1].set_ylabel('CPC ($)', fontweight='bold')
    axes[0, 1].set_title('CTR vs CPC', fontweight='bold')
    axes[0, 1].legend()

    # Rank comparison for top 20
    top_n = 20
    axes[1, 0].plot(range(1, top_n + 1), results_gsp['cpc'].head(top_n).values, marker='o', label='GSP', linewidth=2)
    axes[1, 0].plot(range(1, top_n + 1), results_moo['cpc'].head(top_n).values, marker='s', label='AdsMOO', linewidth=2)
    axes[1, 0].set_xlabel('Rank', fontweight='bold')
    axes[1, 0].set_ylabel('CPC ($)', fontweight='bold')
    axes[1, 0].set_title('Top 20: CPC by Rank', fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    # Revenue comparison
    revenue_gsp = (results_gsp['cpc'] * results_gsp['p_ctr']).sum()
    revenue_moo = (results_moo['cpc'] * results_moo['p_ctr']).sum()
    axes[1, 1].bar(['GSP', 'AdsMOO'], [revenue_gsp, revenue_moo], color=['steelblue', 'coral'], edgecolor='black', linewidth=2)
    axes[1, 1].set_ylabel('Total Revenue (CPC × CTR)', fontweight='bold')
    axes[1, 1].set_title('Auction Revenue Comparison', fontweight='bold')
    for i, v in enumerate([revenue_gsp, revenue_moo]):
        axes[1, 1].text(i, v, f'${v:.2f}', ha='center', va='bottom', fontweight='bold')

    fig3.tight_layout()
    fig3.savefig('outputs/19_auction_gsp_vs_adsmoo.png', dpi=150, bbox_inches='tight')
    plt.close(fig3)
    print("    ✅ Saved: outputs/19_auction_gsp_vs_adsmoo.png")

    # Save auction results
    results_gsp.to_csv('outputs/auction_results_gsp.csv', index=False)
    results_moo.to_csv('outputs/auction_results_adsmoo.csv', index=False)
    print("    ✅ Saved: outputs/auction_results_gsp.csv")
    print("    ✅ Saved: outputs/auction_results_adsmoo.csv")

    return results_gsp, results_moo


def create_auction_summary(results_gsp, results_moo):
    """Create auction analysis summary."""
    print("\n[8] Creating auction summary report...")

    revenue_gsp = (results_gsp['cpc'] * results_gsp['p_ctr']).sum()
    revenue_moo = (results_moo['cpc'] * results_moo['p_ctr']).sum()
    revenue_diff = revenue_moo - revenue_gsp

    summary = f"""
# AUCTION ANALYSIS REPORT

## Auction Setup
- Auction slot: 500 ad candidates
- Eligible ads (GSP): {len(results_gsp)}
- Eligible ads (AdsMOO): {len(results_moo)}
- Reserve eCPM: $0.05

## Generalized Second Price (GSP) Results
- Average CPC: ${results_gsp['cpc'].mean():.4f}
- Min CPC: ${results_gsp['cpc'].min():.4f}
- Max CPC: ${results_gsp['cpc'].max():.4f}
- Total Revenue: ${revenue_gsp:.2f}

### Top 3 Winners (GSP)
{results_gsp[['rank', 'bid', 'p_ctr', 'cpc']].head(3).to_string(index=False)}

## AdsMOO (Quality-Adjusted Auction) Results
- Average CPC: ${results_moo['cpc'].mean():.4f}
- Min CPC: ${results_moo['cpc'].min():.4f}
- Max CPC: ${results_moo['cpc'].max():.4f}
- Total Revenue: ${revenue_moo:.2f}

### Top 3 Winners (AdsMOO)
{results_moo[['rank', 'bid', 'p_ctr', 'quality_bonus', 'cpc']].head(3).to_string(index=False)}

## Comparison: GSP vs AdsMOO

### Revenue Impact
- GSP Revenue: ${revenue_gsp:.2f}
- AdsMOO Revenue: ${revenue_moo:.2f}
- **Difference: ${revenue_diff:+.2f} ({revenue_diff/revenue_gsp*100:+.1f}%)**

### Ranking Impact
- Top 5 overlap: {len(set(results_gsp.head(5).index) & set(results_moo.head(5).index))}/5
- Average CPC difference: ${abs(results_moo['cpc'].mean() - results_gsp['cpc'].mean()):.4f}

### Quality Bonus Analysis
- AdsMOO avg quality bonus: {results_moo['quality_bonus'].mean():.4f}
- Quality bonus range: [{results_moo['quality_bonus'].min():.3f}, {results_moo['quality_bonus'].max():.3f}]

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
"""

    with open('outputs/AUCTION_SUMMARY.md', 'w') as f:
        f.write(summary)
    print("    ✅ Saved: outputs/AUCTION_SUMMARY.md")


if __name__ == '__main__':
    results_gsp, results_moo = run_auction_analysis()
    create_auction_summary(results_gsp, results_moo)

    print("\n" + "=" * 70)
    print("✅ STEP 3 COMPLETE: Auction analysis done")
    print("=" * 70)
    print("\nGenerated files:")
    print("  - 3 auction visualization plots")
    print("  - 2 auction results CSV files")
    print("  - outputs/AUCTION_SUMMARY.md")
    print("\nNext: Run `python 04_create_architecture.py`")
    print("=" * 70)
