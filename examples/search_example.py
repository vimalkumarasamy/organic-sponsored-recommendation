"""
End-to-end search recommendation example.

Demonstrates:
- Data generation with query context
- Model training with DCNv2-style cross network
- Query-aware feature engineering
- Evaluation on search results
"""

from sklearn.model_selection import train_test_split
import sys
sys.path.insert(0, '..')

from organic_sponsored_recommendation.data import generate_search_data
from organic_sponsored_recommendation.models import MultiHeadRecoModel
from organic_sponsored_recommendation.plots import (
    plot_feature_distributions,
    plot_label_distribution,
    plot_auc_curves,
)


def main():
    print("=" * 70)
    print("SEARCH RECOMMENDATION MODEL - End-to-End Example (DCNv2)")
    print("=" * 70)

    # 1. Generate search data
    print("\n[1] Generating synthetic search data with query context...")
    df = generate_search_data(n=15000, seed=42)
    print(f"   Generated {len(df)} search impressions")
    print(f"   Unique queries: {df['query'].nunique()}")
    print(f"   Query distribution:")
    print(df['query'].value_counts().head())

    # 2. Visualize
    print("\n[2] Visualizing search data distributions...")
    fig1 = plot_feature_distributions(df, mode='search')
    fig1.savefig('search_feature_distributions.png', dpi=100, bbox_inches='tight')
    print("   Saved: search_feature_distributions.png")

    fig2 = plot_label_distribution(df)
    fig2.savefig('search_label_distribution.png', dpi=100, bbox_inches='tight')
    print("   Saved: search_label_distribution.png")

    # 3. Split data
    print("\n[3] Splitting into train/val...")
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
    print(f"   Train: {len(train_df)} | Val: {len(val_df)}")

    # 4. Train search model with cross-network
    print("\n[4] Training search model (DCNv2 with cross-network)...")
    model = MultiHeadRecoModel(mode='search', hidden=(256, 128, 64), seed=42)
    model.fit(train_df)

    # 5. Evaluate
    print("\n[5] Evaluating on validation set...")
    metrics = model.evaluate(val_df)
    print(f"   CTR AUC: {metrics['ctr_auc']:.4f}")
    print(f"   CTO AUC: {metrics['cto_auc']:.4f}")

    # 6. Plot AUC curves
    print("\n[6] Plotting evaluation curves...")
    p_ctr, p_cto = model.predict_proba(val_df)

    fig3 = plot_auc_curves(val_df['clicked'].values, p_ctr, 'Search CTR ROC Curve')
    fig3.savefig('search_ctr_auc.png', dpi=100, bbox_inches='tight')
    print("   Saved: search_ctr_auc.png")

    click_mask = val_df['clicked'].values == 1
    if click_mask.sum() > 0:
        fig4 = plot_auc_curves(
            val_df.loc[click_mask, 'ordered'].values,
            p_cto[click_mask],
            'Search CTO ROC Curve'
        )
        fig4.savefig('search_cto_auc.png', dpi=100, bbox_inches='tight')
        print("   Saved: search_cto_auc.png")

    # 7. Query-level analysis
    print("\n[7] Query-level performance:")
    sample = val_df.sample(100, random_state=0)
    p_ctr_sample, p_cto_sample = model.predict_proba(sample)
    sample['pred_ctr'] = p_ctr_sample

    query_performance = sample.groupby('query').agg({
        'pred_ctr': 'mean',
        'clicked': 'mean',
        'query_item_sim': 'mean',
    }).round(4)
    query_performance.columns = ['avg_pred_ctr', 'actual_ctr', 'avg_query_sim']
    print(query_performance.head(10))

    print("\n" + "=" * 70)
    print("Search model training complete!")
    print("=" * 70)


if __name__ == '__main__':
    main()
