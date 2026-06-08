"""Visualization functions for recommendation system analysis."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 5)


def plot_feature_distributions(df, mode='feed', figsize=(14, 8)):
    """
    Plot distributions of key numeric features.

    Args:
        df: Input DataFrame
        mode: 'feed' or 'search'
        figsize: Figure size
    """
    features = [
        'user_clicks_7d', 'item_clicks_7d', 'item_distance_km',
        'item_rating', 'bid', 'has_promo'
    ]
    if mode == 'search':
        features.extend(['query_item_sim', 'query_category_sim'])

    features = [f for f in features if f in df.columns]

    # Limit to 6 features max
    features = features[:6]

    fig, axes = plt.subplots(2, 3, figsize=figsize)
    axes = axes.flatten()

    for idx, feat in enumerate(features):
        axes[idx].hist(df[feat], bins=30, color='skyblue', edgecolor='black', alpha=0.7)
        axes[idx].set_title(f'Distribution: {feat}', fontsize=11, fontweight='bold')
        axes[idx].set_xlabel(feat)
        axes[idx].set_ylabel('Frequency')

    for idx in range(len(features), len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()
    return fig


def plot_label_distribution(df, figsize=(10, 4)):
    """
    Plot CTR and CTO label distributions.

    Args:
        df: Input DataFrame with 'clicked' and 'ordered' columns
        figsize: Figure size
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # CTR
    ctr_counts = df['clicked'].value_counts()
    axes[0].bar(['Not Clicked', 'Clicked'], ctr_counts.values, color=['#FF6B6B', '#4ECDC4'], edgecolor='black')
    axes[0].set_title(f'CTR Distribution (Rate: {df["clicked"].mean():.3f})', fontweight='bold')
    axes[0].set_ylabel('Count')
    for i, v in enumerate(ctr_counts.values):
        axes[0].text(i, v + 100, str(v), ha='center', fontweight='bold')

    # CTO
    cto_counts = df[df['clicked'] == 1]['ordered'].value_counts()
    axes[1].bar(['Not Ordered', 'Ordered'], cto_counts.values, color=['#FFE66D', '#95E1D3'], edgecolor='black')
    axes[1].set_title(f'CTO Distribution (Rate: {(df["ordered"].sum() / (df["clicked"].sum() + 1e-9)):.3f})', fontweight='bold')
    axes[1].set_ylabel('Count')
    for i, v in enumerate(cto_counts.values):
        axes[1].text(i, v + 20, str(v), ha='center', fontweight='bold')

    plt.tight_layout()
    return fig


def plot_ctr_cto_relationship(df, figsize=(10, 6)):
    """
    Show relationship between CTR and CTO events.

    Args:
        df: Input DataFrame
        figsize: Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Confusion matrix style
    categories = ['No Click\n(CTO=0)', 'Click\nNo Order', 'Click\nWith Order']
    counts = [
        (df['clicked'] == 0).sum(),
        ((df['clicked'] == 1) & (df['ordered'] == 0)).sum(),
        ((df['clicked'] == 1) & (df['ordered'] == 1)).sum(),
    ]
    colors = ['#FF6B6B', '#FFE66D', '#4ECDC4']

    bars = ax.bar(categories, counts, color=colors, edgecolor='black', linewidth=2)
    ax.set_ylabel('Count', fontweight='bold')
    ax.set_title('CTR → CTO Funnel', fontsize=13, fontweight='bold')

    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height,
                f'{count}\n({count/len(df)*100:.1f}%)',
                ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    return fig


def plot_auc_curves(y_true, y_pred, title='ROC Curve', figsize=(8, 6)):
    """
    Plot ROC curve.

    Args:
        y_true: True labels
        y_pred: Predicted probabilities
        title: Plot title
        figsize: Figure size
    """
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontweight='bold')
    ax.set_title(title, fontweight='bold', fontsize=12)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    return fig


def plot_auction_results(auction_df, figsize=(14, 5)):
    """
    Visualize auction results: ranking and pricing.

    Args:
        auction_df: DataFrame from run_auction()
        figsize: Figure size
    """
    if len(auction_df) == 0:
        print("No auction results to plot")
        return None

    top_n = min(20, len(auction_df))
    top_results = auction_df.head(top_n)

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Auction scores
    axes[0].barh(range(len(top_results)), top_results['auction_score'].values, color='steelblue', edgecolor='black')
    axes[0].set_yticks(range(len(top_results)))
    axes[0].set_yticklabels([f"#{r}" for r in top_results['rank'].values])
    axes[0].set_xlabel('Auction Score', fontweight='bold')
    axes[0].set_ylabel('Rank', fontweight='bold')
    axes[0].set_title('Top Auction Winners', fontweight='bold')
    axes[0].invert_yaxis()

    # CPC pricing
    axes[1].barh(range(len(top_results)), top_results['cpc'].values, color='coral', edgecolor='black')
    axes[1].set_yticks(range(len(top_results)))
    axes[1].set_yticklabels([f"#{r}" for r in top_results['rank'].values])
    axes[1].set_xlabel('Cost Per Click ($)', fontweight='bold')
    axes[1].set_ylabel('Rank', fontweight='bold')
    axes[1].set_title('Winning CPCs', fontweight='bold')
    axes[1].invert_yaxis()

    plt.tight_layout()
    return fig


def plot_model_comparison(metrics_dict, figsize=(10, 5)):
    """
    Compare metrics across models.

    Args:
        metrics_dict: Dict of {model_name: {metric_name: value}}
        figsize: Figure size

    Example:
        metrics = {
            'Feed': {'ctr_auc': 0.75, 'cto_auc': 0.68},
            'Search': {'ctr_auc': 0.81, 'cto_auc': 0.72},
        }
        plot_model_comparison(metrics)
    """
    models = list(metrics_dict.keys())
    ctr_aucs = [metrics_dict[m].get('ctr_auc', 0) for m in models]
    cto_aucs = [metrics_dict[m].get('cto_auc', 0) for m in models]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=figsize)
    bars1 = ax.bar(x - width / 2, ctr_aucs, width, label='CTR AUC', color='skyblue', edgecolor='black')
    bars2 = ax.bar(x + width / 2, cto_aucs, width, label='CTO AUC', color='lightcoral', edgecolor='black')

    ax.set_ylabel('AUC', fontweight='bold')
    ax.set_title('Model Performance Comparison', fontweight='bold', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)

    # Add value labels
    for bar in bars1 + bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    return fig
