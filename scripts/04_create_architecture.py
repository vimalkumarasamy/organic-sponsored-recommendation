"""
Step 4: Create architecture diagrams.

Creates:
- System architecture diagram
- Feed model architecture
- Search model architecture (DCNv2)
- Data flow diagram
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

os.makedirs('outputs', exist_ok=True)


def draw_system_architecture():
    """Draw overall system architecture."""
    print("\n[1] Creating system architecture diagram...")

    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Title
    ax.text(5, 9.5, 'Organic & Sponsored Recommendation System Architecture',
            ha='center', fontsize=16, fontweight='bold')

    # Layer 1: Data
    rect1 = FancyBboxPatch((0.5, 7.5), 9, 1.2, boxstyle="round,pad=0.1",
                           edgecolor='#2C3E50', facecolor='#ECF0F1', linewidth=2)
    ax.add_patch(rect1)
    ax.text(5, 8.1, 'Data Layer: User Events, Item Catalog, Ad Bids',
            ha='center', fontsize=11, fontweight='bold')

    # Layer 2: Feature Engineering
    rect2 = FancyBboxPatch((0.5, 6), 9, 1.2, boxstyle="round,pad=0.1",
                           edgecolor='#16A085', facecolor='#D5F4E6', linewidth=2)
    ax.add_patch(rect2)
    ax.text(5, 6.6, 'Feature Engineering: 30+ Features (User, Item, Cross, Context)',
            ha='center', fontsize=11, fontweight='bold')

    # Layer 3: Models (split into feed and search)
    # Feed model
    rect3a = FancyBboxPatch((0.5, 4), 4, 1.8, boxstyle="round,pad=0.1",
                            edgecolor='#2980B9', facecolor='#D6EAF8', linewidth=2)
    ax.add_patch(rect3a)
    ax.text(2.5, 5.5, 'Feed Model (HeteroMMOE)', ha='center', fontsize=10, fontweight='bold')
    ax.text(2.5, 5.1, '• Shared Bottom MLP', ha='center', fontsize=8)
    ax.text(2.5, 4.8, '• CTR Head (256-128-64)', ha='center', fontsize=8)
    ax.text(2.5, 4.5, '• CTO Head (256-128-64)', ha='center', fontsize=8)

    # Search model
    rect3b = FancyBboxPatch((5.5, 4), 4, 1.8, boxstyle="round,pad=0.1",
                            edgecolor='#8E44AD', facecolor='#EBDEF0', linewidth=2)
    ax.add_patch(rect3b)
    ax.text(7.5, 5.5, 'Search Model (DCNv2)', ha='center', fontsize=10, fontweight='bold')
    ax.text(7.5, 5.1, '• Cross-Network (2x)', ha='center', fontsize=8)
    ax.text(7.5, 4.8, '• Query-Item Features', ha='center', fontsize=8)
    ax.text(7.5, 4.5, '• CTR & CTO Heads', ha='center', fontsize=8)

    # Layer 4: Predictions
    rect4 = FancyBboxPatch((0.5, 2.2), 9, 1.5, boxstyle="round,pad=0.1",
                           edgecolor='#C0392B', facecolor='#FADBD8', linewidth=2)
    ax.add_patch(rect4)
    ax.text(5, 3.3, 'Predictions: pCTR, pCTO', ha='center', fontsize=11, fontweight='bold')
    ax.text(2.5, 2.7, 'Feed Scores', ha='center', fontsize=9)
    ax.text(5, 2.7, 'Search Scores', ha='center', fontsize=9)
    ax.text(7.5, 2.7, 'Ad Relevance', ha='center', fontsize=9)

    # Layer 5: Auction
    rect5 = FancyBboxPatch((0.5, 0.5), 9, 1.5, boxstyle="round,pad=0.1",
                           edgecolor='#D68910', facecolor='#FCF3CF', linewidth=2)
    ax.add_patch(rect5)
    ax.text(5, 1.6, 'Auction Engine: GSP & AdsMOO', ha='center', fontsize=11, fontweight='bold')
    ax.text(2.5, 1, 'Ranking', ha='center', fontsize=9)
    ax.text(5, 1, 'Pricing (CPC)', ha='center', fontsize=9)
    ax.text(7.5, 1, 'Quality Bonus', ha='center', fontsize=9)

    # Arrows
    arrow_props = dict(arrowstyle='->', lw=2, color='#34495E')
    ax.annotate('', xy=(5, 7.5), xytext=(5, 6), arrowprops=arrow_props)
    ax.annotate('', xy=(2.5, 6), xytext=(2.5, 5.8), arrowprops=arrow_props)
    ax.annotate('', xy=(7.5, 6), xytext=(7.5, 5.8), arrowprops=arrow_props)
    ax.annotate('', xy=(2.5, 4), xytext=(2.5, 3.7), arrowprops=arrow_props)
    ax.annotate('', xy=(7.5, 4), xytext=(7.5, 3.7), arrowprops=arrow_props)
    ax.annotate('', xy=(5, 2.2), xytext=(5, 2), arrowprops=arrow_props)

    plt.tight_layout()
    fig.savefig('outputs/20_system_architecture.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print("    ✅ Saved: outputs/20_system_architecture.png")


def draw_feed_model_architecture():
    """Draw feed model architecture details."""
    print("\n[2] Creating feed model architecture diagram...")

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    ax.text(5, 9.5, 'Feed Model: HeteroMMOE-Style Architecture',
            ha='center', fontsize=14, fontweight='bold')

    # Input features
    rect_input = FancyBboxPatch((0.5, 7.5), 9, 1.5, boxstyle="round,pad=0.1",
                                edgecolor='#2C3E50', facecolor='#ECF0F1', linewidth=2)
    ax.add_patch(rect_input)
    ax.text(5, 8.5, 'Input: 31 Features', ha='center', fontsize=11, fontweight='bold')
    ax.text(2, 8, 'User History', ha='center', fontsize=9)
    ax.text(4, 8, 'Item Features', ha='center', fontsize=9)
    ax.text(6, 8, 'Cross Features', ha='center', fontsize=9)
    ax.text(8, 8, 'Context', ha='center', fontsize=9)

    # Shared bottom
    rect_shared = FancyBboxPatch((2, 5.5), 6, 1.5, boxstyle="round,pad=0.1",
                                 edgecolor='#16A085', facecolor='#D5F4E6', linewidth=2)
    ax.add_patch(rect_shared)
    ax.text(5, 6.5, 'Shared Bottom MLP: 256 → 128 → 64 dims',
            ha='center', fontsize=10, fontweight='bold')
    ax.text(5, 6, 'ReLU activation, Batch normalization', ha='center', fontsize=8)

    # CTR Head
    rect_ctr = FancyBboxPatch((0.5, 3), 4, 2, boxstyle="round,pad=0.1",
                              edgecolor='#2980B9', facecolor='#D6EAF8', linewidth=2)
    ax.add_patch(rect_ctr)
    ax.text(2.5, 4.6, 'CTR Head', ha='center', fontsize=11, fontweight='bold')
    ax.text(2.5, 4.1, '64 → 32 → 16 → 1', ha='center', fontsize=9)
    ax.text(2.5, 3.6, 'Sigmoid output', ha='center', fontsize=9)
    ax.text(2.5, 3.2, 'Training: All 12K samples', ha='center', fontsize=8, style='italic')

    # CTO Head
    rect_cto = FancyBboxPatch((5.5, 3), 4, 2, boxstyle="round,pad=0.1",
                              edgecolor='#8E44AD', facecolor='#EBDEF0', linewidth=2)
    ax.add_patch(rect_cto)
    ax.text(7.5, 4.6, 'CTO Head', ha='center', fontsize=11, fontweight='bold')
    ax.text(7.5, 4.1, '64 → 32 → 16 → 1', ha='center', fontsize=9)
    ax.text(7.5, 3.6, 'Sigmoid output', ha='center', fontsize=9)
    ax.text(7.5, 3.2, 'Training: ~500 clicked samples', ha='center', fontsize=8, style='italic')

    # Outputs
    rect_out = FancyBboxPatch((0.5, 1), 9, 1.5, boxstyle="round,pad=0.1",
                              edgecolor='#C0392B', facecolor='#FADBD8', linewidth=2)
    ax.add_patch(rect_out)
    ax.text(5, 2, 'Outputs', ha='center', fontsize=11, fontweight='bold')
    ax.text(3.5, 1.4, 'pCTR ∈ [0,1]', ha='center', fontsize=9)
    ax.text(6.5, 1.4, 'pCTO ∈ [0,1]', ha='center', fontsize=9)

    # Arrows
    arrow_props = dict(arrowstyle='->', lw=2.5, color='#34495E')
    ax.annotate('', xy=(3, 5.5), xytext=(3, 7.5), arrowprops=arrow_props)
    ax.annotate('', xy=(7, 5.5), xytext=(7, 7.5), arrowprops=arrow_props)
    ax.annotate('', xy=(2.5, 5), xytext=(2.5, 5), arrowprops=arrow_props)
    ax.annotate('', xy=(7.5, 5), xytext=(7.5, 5), arrowprops=arrow_props)
    ax.annotate('', xy=(2.5, 3), xytext=(2.5, 2.5), arrowprops=arrow_props)
    ax.annotate('', xy=(7.5, 3), xytext=(7.5, 2.5), arrowprops=arrow_props)

    plt.tight_layout()
    fig.savefig('outputs/21_feed_model_architecture.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print("    ✅ Saved: outputs/21_feed_model_architecture.png")


def draw_search_model_architecture():
    """Draw search model (DCNv2) architecture."""
    print("\n[3] Creating search model (DCNv2) architecture diagram...")

    fig, ax = plt.subplots(figsize=(12, 9))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    ax.text(5, 9.5, 'Search Model: DCNv2 Architecture with Cross-Network',
            ha='center', fontsize=13, fontweight='bold')

    # Input
    rect_input = FancyBboxPatch((0.5, 8), 9, 1, boxstyle="round,pad=0.1",
                                edgecolor='#2C3E50', facecolor='#ECF0F1', linewidth=2)
    ax.add_patch(rect_input)
    ax.text(5, 8.5, 'Input: 31 Features (User, Item, Cross, Context, Query)',
            ha='center', fontsize=10, fontweight='bold')

    # Deep path
    rect_deep = FancyBboxPatch((0.5, 5.5), 4, 2, boxstyle="round,pad=0.1",
                               edgecolor='#2980B9', facecolor='#D6EAF8', linewidth=2)
    ax.add_patch(rect_deep)
    ax.text(2.5, 7.1, 'Deep Path', ha='center', fontsize=10, fontweight='bold')
    ax.text(2.5, 6.6, 'MLP Layers', ha='center', fontsize=9)
    ax.text(2.5, 6.2, '31 → 64 → 32 → 16', ha='center', fontsize=9)
    ax.text(2.5, 5.8, 'Dense features', ha='center', fontsize=8)

    # Cross network path
    rect_cross = FancyBboxPatch((5.5, 5.5), 4, 2, boxstyle="round,pad=0.1",
                                edgecolor='#16A085', facecolor='#D5F4E6', linewidth=2)
    ax.add_patch(rect_cross)
    ax.text(7.5, 7.1, 'Cross-Network Path', ha='center', fontsize=10, fontweight='bold')
    ax.text(7.5, 6.6, 'x_{l+1} = x_0 ⊙ (W @ x_l + b) + x_l', ha='center', fontsize=8, family='monospace')
    ax.text(7.5, 6.2, '2 Cross Layers', ha='center', fontsize=9)
    ax.text(7.5, 5.8, 'Explicit feature crosses', ha='center', fontsize=8)

    # Concatenation
    rect_concat = FancyBboxPatch((2, 4), 6, 1, boxstyle="round,pad=0.1",
                                 edgecolor='#D68910', facecolor='#FCF3CF', linewidth=2)
    ax.add_patch(rect_concat)
    ax.text(5, 4.5, 'Concatenate: [Deep (16) || Cross (31)] = 47 dims',
            ha='center', fontsize=9, fontweight='bold')

    # Shared bottom after concat
    rect_shared = FancyBboxPatch((1.5, 2.5), 7, 1.2, boxstyle="round,pad=0.1",
                                 edgecolor='#16A085', facecolor='#D5F4E6', linewidth=2)
    ax.add_patch(rect_shared)
    ax.text(5, 3.3, 'Shared Representation: 47 → 64 → 32 dims',
            ha='center', fontsize=9, fontweight='bold')
    ax.text(5, 2.8, 'Multi-task learning foundation', ha='center', fontsize=8)

    # CTR & CTO Heads
    rect_ctr = FancyBboxPatch((0.5, 0.5), 4.2, 1.8, boxstyle="round,pad=0.1",
                              edgecolor='#2980B9', facecolor='#D6EAF8', linewidth=2)
    ax.add_patch(rect_ctr)
    ax.text(2.6, 2, 'CTR Head', ha='center', fontsize=10, fontweight='bold')
    ax.text(2.6, 1.5, '32 → 16 → 1', ha='center', fontsize=8)
    ax.text(2.6, 0.9, 'Output: pCTR', ha='center', fontsize=8)

    rect_cto = FancyBboxPatch((5.3, 0.5), 4.2, 1.8, boxstyle="round,pad=0.1",
                              edgecolor='#8E44AD', facecolor='#EBDEF0', linewidth=2)
    ax.add_patch(rect_cto)
    ax.text(7.4, 2, 'CTO Head', ha='center', fontsize=10, fontweight='bold')
    ax.text(7.4, 1.5, '32 → 16 → 1', ha='center', fontsize=8)
    ax.text(7.4, 0.9, 'Output: pCTO', ha='center', fontsize=8)

    # Arrows
    arrow_props = dict(arrowstyle='->', lw=2, color='#34495E')
    ax.annotate('', xy=(2.5, 8), xytext=(2.5, 7.5), arrowprops=arrow_props)
    ax.annotate('', xy=(7.5, 8), xytext=(7.5, 7.5), arrowprops=arrow_props)
    ax.annotate('', xy=(3.5, 5.5), xytext=(3.5, 5), arrowprops=arrow_props)
    ax.annotate('', xy=(6.5, 5.5), xytext=(6.5, 5), arrowprops=arrow_props)
    ax.annotate('', xy=(5, 4), xytext=(5, 3.7), arrowprops=arrow_props)
    ax.annotate('', xy=(2.6, 2.5), xytext=(2.6, 2.3), arrowprops=arrow_props)
    ax.annotate('', xy=(7.4, 2.5), xytext=(7.4, 2.3), arrowprops=arrow_props)

    plt.tight_layout()
    fig.savefig('outputs/22_search_model_dcnv2_architecture.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print("    ✅ Saved: outputs/22_search_model_dcnv2_architecture.png")


def draw_data_flow():
    """Draw data flow diagram."""
    print("\n[4] Creating data flow diagram...")

    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 8)
    ax.axis('off')

    ax.text(6.5, 7.5, 'Data Flow: From Raw Data to Auction Results',
            ha='center', fontsize=13, fontweight='bold')

    # Step boxes
    boxes = [
        (1, 6, 'Raw Events', '#ECF0F1'),
        (3.5, 6, 'Feature Prep', '#D5F4E6'),
        (6, 6, 'Model Score', '#D6EAF8'),
        (8.5, 6, 'Auction', '#FCF3CF'),
        (11, 6, 'Results', '#FADBD8'),
    ]

    for x, y, label, color in boxes:
        rect = FancyBboxPatch((x-0.7, y-0.4), 1.4, 0.8, boxstyle="round,pad=0.05",
                              edgecolor='#34495E', facecolor=color, linewidth=2)
        ax.add_patch(rect)
        ax.text(x, y, label, ha='center', va='center', fontweight='bold', fontsize=9)

    # Arrows between boxes
    arrow_props = dict(arrowstyle='->', lw=2.5, color='#2C3E50')
    for i in range(len(boxes)-1):
        x1, x2 = boxes[i][0], boxes[i+1][0]
        ax.annotate('', xy=(x2-0.7, 6), xytext=(x1+0.7, 6), arrowprops=arrow_props)

    # Details under each step
    details = [
        (1, 5.2, ['User clicks', 'Ad views', 'Conversions']),
        (3.5, 5.2, ['Encode', 'Scale', 'Cross features']),
        (6, 5.2, ['Feed model', 'Search model', 'pCTR, pCTO']),
        (8.5, 5.2, ['GSP auction', 'AdsMOO', 'Ranking']),
        (11, 5.2, ['Ranked ads', 'CPC prices', 'Quality scores']),
    ]

    for x, y, items in details:
        for i, item in enumerate(items):
            ax.text(x, y - i*0.35, f'• {item}', ha='center', fontsize=7, style='italic')

    # Example data flow (bottom)
    ax.text(6.5, 3.5, 'Example Data Flow', ha='center', fontsize=11, fontweight='bold')

    example_boxes = [
        (1.5, 2.8, 'Input:\nUser_ID: 123\nItem_ID: 456\nQuery: "pizza"', '#ECF0F1'),
        (4.5, 2.8, 'Features:\nuser_clicks_7d: 42\nitem_rating: 4.5\nquery_sim: 0.85', '#D5F4E6'),
        (7.5, 2.8, 'Predictions:\npCTR: 0.062\npCTO: 0.28', '#D6EAF8'),
        (10.5, 2.8, 'Auction:\nRank: #3\nBid: $0.50\nCPC: $0.32', '#FCF3CF'),
    ]

    for x, y, text, color in example_boxes:
        rect = FancyBboxPatch((x-0.85, y-0.5), 1.7, 1, boxstyle="round,pad=0.05",
                              edgecolor='#34495E', facecolor=color, linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x, y, text, ha='center', va='center', fontsize=7, family='monospace')

    # Arrows for example
    for i in range(len(example_boxes)-1):
        x1, x2 = example_boxes[i][0], example_boxes[i+1][0]
        ax.annotate('', xy=(x2-0.85, 2.8), xytext=(x1+0.85, 2.8),
                   arrowprops=dict(arrowstyle='->', lw=1.5, color='#34495E'))

    # Key processing steps
    ax.text(6.5, 1.5, 'Key Processing Steps', ha='center', fontsize=10, fontweight='bold')
    steps_text = """
    1. Data Cleaning: Remove nulls, validate ranges, dedup
    2. Feature Engineering: Compute ratios, aggregations, crosses
    3. Scaling: StandardScaler (mean=0, std=1) per feature
    4. Model Inference: Feed or Search model predicts pCTR, pCTO
    5. Auction Scoring: auction_score = pCTR × bid (+ quality_bonus)
    6. Ranking: Sort by auction_score descending
    7. Pricing: GSP formula: cpc = next_score / pCTR + ε
    """
    ax.text(6.5, 0.3, steps_text, ha='center', va='top', fontsize=7, family='monospace',
           bbox=dict(boxstyle='round', facecolor='#F8F9F9', alpha=0.8))

    plt.tight_layout()
    fig.savefig('outputs/23_data_flow_diagram.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print("    ✅ Saved: outputs/23_data_flow_diagram.png")


if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("STEP 4: Creating Architecture Diagrams")
    print("=" * 70)
    print()

    draw_system_architecture()
    draw_feed_model_architecture()
    draw_search_model_architecture()
    draw_data_flow()

    print("\n" + "=" * 70)
    print("✅ STEP 4 COMPLETE: Architecture diagrams created")
    print("=" * 70)
    print("\nGenerated files:")
    print("  - 4 architecture/diagram PNG files")
    print("\nNext: Run `python 05_run_all.py` for complete workflow")
    print("=" * 70)
