"""
Auction engine demonstration.

Demonstrates:
- Training a feed model
- Running GSP and AdsMOO auctions
- Comparing pricing and ranking strategies
- Visualizing auction winners
"""

from sklearn.model_selection import train_test_split
import sys
sys.path.insert(0, '..')

from organic_sponsored_recommendation.data import generate_feed_data
from organic_sponsored_recommendation.models import MultiHeadRecoModel
from organic_sponsored_recommendation.auction import run_auction
from organic_sponsored_recommendation.plots import (
    plot_auction_results,
    plot_model_comparison,
)


def main():
    print("=" * 70)
    print("AUCTION ENGINE - GSP & AdsMOO Demonstration")
    print("=" * 70)

    # 1. Generate and train
    print("\n[1] Generating and training feed model...")
    df = generate_feed_data(n=15000, seed=42)
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)

    model = MultiHeadRecoModel(mode='feed')
    model.fit(train_df)

    metrics = model.evaluate(val_df)
    print(f"   CTR AUC: {metrics['ctr_auc']:.4f} | CTO AUC: {metrics['cto_auc']:.4f}")

    # 2. Score auction candidates
    print("\n[2] Scoring 500 ad candidates...")
    sample = val_df.sample(500, random_state=0).reset_index(drop=True)
    p_ctr, p_cto = model.predict_proba(sample)

    # 3. Run standard GSP
    print("\n[3] Running Standard GSP Auction...")
    results_gsp = run_auction(sample, p_ctr, mode='standard', reserve_ecpm=0.05)
    print(f"   Eligible ads: {len(results_gsp)}")
    print(f"   Avg CPC: ${results_gsp['cpc'].mean():.4f}")
    print(f"   Min CPC: ${results_gsp['cpc'].min():.4f}")
    print(f"   Max CPC: ${results_gsp['cpc'].max():.4f}")

    print("\n   Top 5 winners (Standard GSP):")
    cols = ['rank', 'bid', 'p_ctr', 'auction_score', 'cpc']
    print(results_gsp[cols].head(5).to_string(index=False))

    # 4. Run AdsMOO
    print("\n[4] Running AdsMOO Auction (Quality-Adjusted)...")
    results_moo = run_auction(sample, p_ctr, mode='adsmoo', alpha=1.0, quality_scale=0.5, reserve_ecpm=0.05)
    print(f"   Eligible ads: {len(results_moo)}")
    print(f"   Avg CPC: ${results_moo['cpc'].mean():.4f}")
    print(f"   Min CPC: ${results_moo['cpc'].min():.4f}")
    print(f"   Max CPC: ${results_moo['cpc'].max():.4f}")

    print("\n   Top 5 winners (AdsMOO):")
    cols_moo = ['rank', 'bid', 'p_ctr', 'quality_bonus', 'auction_score', 'cpc']
    print(results_moo[cols_moo].head(5).to_string(index=False))

    # 5. Compare outcomes
    print("\n[5] Comparing GSP vs AdsMOO...")
    print(f"   Rank changes for top 5:")
    top5_gsp = set(results_gsp.head(5)['bid'].values)
    top5_moo = set(results_moo.head(5)['bid'].values)
    overlap = top5_gsp & top5_moo
    print(f"   - Top 5 overlap: {len(overlap)}/5")
    print(f"   - Avg CPC difference: ${(results_moo['cpc'].mean() - results_gsp['cpc'].mean()):.4f}")

    # 6. Visualize results
    print("\n[6] Generating visualizations...")
    fig1 = plot_auction_results(results_gsp.head(20))
    fig1.savefig('auction_gsp_results.png', dpi=100, bbox_inches='tight')
    print("   Saved: auction_gsp_results.png")

    fig2 = plot_auction_results(results_moo.head(20))
    fig2.savefig('auction_adsmoo_results.png', dpi=100, bbox_inches='tight')
    print("   Saved: auction_adsmoo_results.png")

    # 7. Model comparison
    print("\n[7] Model & Auction Analysis...")
    metrics_dict = {'Feed': metrics}
    fig3 = plot_model_comparison(metrics_dict)
    fig3.savefig('model_comparison.png', dpi=100, bbox_inches='tight')
    print("   Saved: model_comparison.png")

    # 8. Summary
    print("\n" + "=" * 70)
    print("AUCTION SUMMARY")
    print("=" * 70)
    print(f"Standard GSP: {len(results_gsp)} winners, avg CPC ${results_gsp['cpc'].mean():.4f}")
    print(f"AdsMOO:       {len(results_moo)} winners, avg CPC ${results_moo['cpc'].mean():.4f}")
    print(f"Quality bonus impact: {(results_moo['cpc'].mean() - results_gsp['cpc'].mean()):.4f}")
    print("\nKey insights:")
    print("- AdsMOO rewards high-quality items via quality_bonus")
    print("- Quality bonus affects ranking and pricing")
    print("- Reserve price filters low-quality / low-bid ads")
    print("=" * 70)


if __name__ == '__main__':
    main()
