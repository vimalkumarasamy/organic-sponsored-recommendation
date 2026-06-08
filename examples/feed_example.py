"""
End-to-end feed recommendation example.

Demonstrates:
- Data generation for feed surface
- Model training with HeteroMMOE-style architecture
- Model evaluation
- Prediction and analysis
"""

from sklearn.model_selection import train_test_split
import sys
sys.path.insert(0, '..')

from organic_sponsored_recommendation.data import generate_feed_data
from organic_sponsored_recommendation.models import MultiHeadRecoModel
from organic_sponsored_recommendation.plots import (
    plot_feature_distributions,
    plot_label_distribution,
    plot_auc_curves,
)
from sklearn.metrics import roc_curve, auc


def main():
    print("=" * 70)
    print("FEED RECOMMENDATION MODEL - End-to-End Example")
    print("=" * 70)

    # 1. Generate data
    print("\n[1] Generating synthetic feed data...")
    df = generate_feed_data(n=15000, seed=42)
    print(f"   Generated {len(df)} impressions")
    print(f"   Columns: {list(df.columns)}")

    # 2. Visualize data
    print("\n[2] Visualizing data distributions...")
    fig1 = plot_feature_distributions(df, mode='feed')
    fig1.savefig('feed_feature_distributions.png', dpi=100, bbox_inches='tight')
    print("   Saved: feed_feature_distributions.png")

    fig2 = plot_label_distribution(df)
    fig2.savefig('feed_label_distribution.png', dpi=100, bbox_inches='tight')
    print("   Saved: feed_label_distribution.png")

    # 3. Split data
    print("\n[3] Splitting into train/val...")
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
    print(f"   Train: {len(train_df)} | Val: {len(val_df)}")

    # 4. Train model
    print("\n[4] Training feed model (HeteroMMOE-style)...")
    model = MultiHeadRecoModel(mode='feed', hidden=(256, 128, 64), seed=42)
    model.fit(train_df)

    # 5. Evaluate
    print("\n[5] Evaluating on validation set...")
    metrics = model.evaluate(val_df)
    print(f"   CTR AUC: {metrics['ctr_auc']:.4f}")
    print(f"   CTO AUC: {metrics['cto_auc']:.4f}")

    # 6. Plot AUC curves
    print("\n[6] Plotting evaluation curves...")
    p_ctr, p_cto = model.predict_proba(val_df)

    fig3 = plot_auc_curves(val_df['clicked'].values, p_ctr, 'Feed CTR ROC Curve')
    fig3.savefig('feed_ctr_auc.png', dpi=100, bbox_inches='tight')
    print("   Saved: feed_ctr_auc.png")

    # CTO AUC (only on clicked)
    click_mask = val_df['clicked'].values == 1
    if click_mask.sum() > 0:
        fig4 = plot_auc_curves(
            val_df.loc[click_mask, 'ordered'].values,
            p_cto[click_mask],
            'Feed CTO ROC Curve'
        )
        fig4.savefig('feed_cto_auc.png', dpi=100, bbox_inches='tight')
        print("   Saved: feed_cto_auc.png")

    # 7. Sample predictions
    print("\n[7] Sample predictions (top 10 by CTR):")
    sample = val_df.sample(100, random_state=0)
    p_ctr_sample, p_cto_sample = model.predict_proba(sample)

    sample['pred_ctr'] = p_ctr_sample
    sample['pred_cto'] = p_cto_sample
    print(sample[['pred_ctr', 'pred_cto', 'clicked', 'ordered']].head(10))

    print("\n" + "=" * 70)
    print("Feed model training complete!")
    print("=" * 70)


if __name__ == '__main__':
    main()
