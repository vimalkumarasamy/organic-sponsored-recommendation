"""Feature preprocessing and engineering."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder


FEED_FEATURES = [
    'user_imps_7d', 'user_clicks_7d', 'user_orders_7d',
    'user_imps_56d', 'user_clicks_56d', 'user_orders_56d',
    'user_imps_112d', 'user_clicks_112d', 'user_orders_112d',
    'item_imps_7d', 'item_clicks_7d', 'item_orders_7d',
    'item_category_enc', 'item_distance_km', 'item_rating',
    'ui_imps', 'ui_clicks', 'ui_orders', 'avg_cvr',
    'device_enc', 'hour_of_day', 'is_lunch', 'is_dinner',
    'fare', 'eta_minutes', 'has_promo',
    'is_ad', 'ads_imps_7d', 'ads_clicks_7d', 'ads_orders_7d', 'ads_imps_112d',
    'user_ctr_7d', 'item_ctr_7d', 'user_order_rate_7d',
]

SEARCH_FEATURES = FEED_FEATURES + [
    'query_enc', 'query_item_sim', 'query_category_sim', 'query_conversion_sim',
]


def preprocess(df, mode='feed', encoders=None, fit=True):
    """
    Encode categoricals, derive cross features, and scale numerics.

    Args:
        df: Input DataFrame with raw features
        mode: 'feed' or 'search'
        encoders: Dictionary of fitted encoders (for inference)
        fit: Whether to fit new encoders or use existing ones

    Returns:
        X: Processed feature array (n_samples, n_features)
        encoders: Dictionary of fitted encoders for later use
    """
    df = df.copy()

    if encoders is None:
        encoders = {
            'item_category': LabelEncoder(),
            'device': LabelEncoder(),
        }
        if mode == 'search':
            encoders['query'] = LabelEncoder()

    # Encode categoricals
    if fit:
        df['item_category_enc'] = encoders['item_category'].fit_transform(df['item_category'])
        df['device_enc'] = encoders['device'].fit_transform(df['device'])
        if mode == 'search':
            df['query_enc'] = encoders['query'].fit_transform(df['query'])
    else:
        df['item_category_enc'] = encoders['item_category'].transform(df['item_category'])
        df['device_enc'] = encoders['device'].transform(df['device'])
        if mode == 'search':
            df['query_enc'] = encoders['query'].transform(df['query'])

    # Derived ratio features
    df['user_ctr_7d'] = df['user_clicks_7d'] / (df['user_imps_7d'] + 1)
    df['item_ctr_7d'] = df['item_clicks_7d'] / (df['item_imps_7d'] + 1)
    df['user_order_rate_7d'] = df['user_orders_7d'] / (df['user_clicks_7d'] + 1)

    feature_cols = SEARCH_FEATURES if mode == 'search' else FEED_FEATURES
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols].values.astype(np.float32)
    return X, encoders
