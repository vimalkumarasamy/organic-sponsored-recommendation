"""Generalized Second Price (GSP) auction and AdsMOO variant."""

import pandas as pd
import numpy as np


def run_auction(df, p_ctr, mode='standard', alpha=1.0, quality_scale=0.5, reserve_ecpm=0.05):
    """
    Run Generalized Second Price (GSP) auction for sponsored results.

    Standard GSP:
        auction_score = pCTR × bid
        cpc = auction_score_next / pCTR_winner + ε

    AdsMOO (Quality-Adjusted):
        auction_score = α × pCTR × bid + quality_bonus
        cpc = (auction_score_next - quality_bonus_winner) / (α × pCTR_winner) + ε

    Args:
        df: DataFrame with 'is_ad' and 'bid' columns
        p_ctr: Predicted CTR array aligned to df
        mode: 'standard' or 'adsmoo'
        alpha: Weight on CTR×bid term (AdsMOO)
        quality_scale: Scale factor for quality bonus (e.g., item rating)
        reserve_ecpm: Minimum eCPM threshold for eligibility

    Returns:
        DataFrame with auction results: rank, auction_score, cpc, etc.
    """
    df = df.copy()
    df['p_ctr'] = p_ctr

    # Pre-auction filter: must meet reserve price
    eligible = (df['is_ad'] == 1) & ((df['p_ctr'] * df['bid']) > reserve_ecpm)
    ads = df[eligible].copy().reset_index(drop=True)

    if len(ads) == 0:
        print("  No eligible ads after reserve price filter.")
        return ads

    # Quality bonus (e.g., item rating or seller quality)
    ads['quality_bonus'] = quality_scale * ads.get('item_rating', pd.Series(np.ones(len(ads)), index=ads.index))

    # Compute auction score
    if mode == 'standard':
        ads['auction_score'] = ads['p_ctr'] * ads['bid']
    else:  # adsmoo
        ads['auction_score'] = alpha * ads['p_ctr'] * ads['bid'] + ads['quality_bonus']

    # Sort by score descending and assign ranks
    ads = ads.sort_values('auction_score', ascending=False).reset_index(drop=True)
    ads['rank'] = ads.index + 1

    # GSP pricing: winner pays second-place score
    next_score = ads['auction_score'].shift(-1).fillna(0).values
    if mode == 'standard':
        ads['cpc'] = next_score / (ads['p_ctr'] + 1e-9) + 0.01
    else:  # adsmoo
        ads['cpc'] = (next_score - ads['quality_bonus']) / (alpha * ads['p_ctr'] + 1e-9) + 0.01

    # Floor CPC at reserve price / CTR
    floor = reserve_ecpm / (ads['p_ctr'] + 1e-9)
    ads['cpc'] = ads['cpc'].clip(lower=floor)

    return ads
