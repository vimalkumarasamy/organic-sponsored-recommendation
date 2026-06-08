"""Multi-head recommendation model for CTR and CTO prediction."""

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from organic_sponsored_recommendation.preprocessing import preprocess
from organic_sponsored_recommendation.models.cross_network import (
    CrossNetwork, build_search_features_with_cross
)


class MultiHeadRecoModel:
    """
    Multi-head recommendation model for predicting CTR and CTO.

    Architecture:
    - Feed mode: Shared bottom MLP → [CTR head, CTO head] (HeteroMMOE-style)
    - Search mode: Cross network + DNN → [CTR head, CTO head] (DCNv2-style)

    Training strategy:
    - CTR: trained on all impressions (large dataset)
    - CTO: trained only on clicked impressions (sparse but high-quality signal)

    Args:
        mode: 'feed' or 'search'
        hidden: Tuple of hidden layer sizes (default: (256, 128, 64))
        seed: Random seed
    """

    def __init__(self, mode='feed', hidden=(256, 128, 64), seed=42):
        self.mode = mode
        self.seed = seed
        self.scaler = StandardScaler()
        self.encoders = None
        self.cross_net = None

        self.ctr_model = MLPClassifier(
            hidden_layer_sizes=hidden,
            activation='relu',
            max_iter=200,
            random_state=seed,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
        )
        self.cto_model = MLPClassifier(
            hidden_layer_sizes=hidden,
            activation='relu',
            max_iter=200,
            random_state=seed + 1,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
        )

    def _prepare(self, df, fit=True):
        """Preprocess features: encoding, feature engineering, scaling."""
        X, self.encoders = preprocess(
            df, mode=self.mode, encoders=self.encoders, fit=fit
        )

        if self.mode == 'search':
            if fit:
                self.cross_net = CrossNetwork(X.shape[1], n_layers=2, seed=self.seed)
            X = build_search_features_with_cross(X, self.cross_net)

        if fit:
            X = self.scaler.fit_transform(X)
        else:
            X = self.scaler.transform(X)

        return X

    def fit(self, df):
        """
        Train CTR and CTO heads.

        Args:
            df: DataFrame with features and labels ('clicked', 'ordered')

        Returns:
            self
        """
        X = self._prepare(df, fit=True)
        y_ctr = df['clicked'].values
        y_cto = df['ordered'].values

        print(f"  CTR label rate: {y_ctr.mean():.3f}  |  CTO label rate: {y_cto.mean():.3f}")
        print(f"  Feature dim: {X.shape[1]}")

        print("  Training CTR head...")
        self.ctr_model.fit(X, y_ctr)

        click_mask = y_ctr == 1
        print(f"  Training CTO head on {click_mask.sum()} clicked samples...")
        self.cto_model.fit(X[click_mask], y_cto[click_mask])

        return self

    def predict_proba(self, df):
        """
        Get probability predictions.

        Args:
            df: DataFrame with features

        Returns:
            p_ctr: Predicted CTR (n_samples,)
            p_cto: Predicted CTO (n_samples,)
        """
        X = self._prepare(df, fit=False)
        p_ctr = self.ctr_model.predict_proba(X)[:, 1]
        p_cto = self.cto_model.predict_proba(X)[:, 1]
        return p_ctr, p_cto

    def evaluate(self, df):
        """
        Evaluate model on validation set.

        Args:
            df: DataFrame with features and labels

        Returns:
            Dictionary with 'ctr_auc' and 'cto_auc'
        """
        X = self._prepare(df, fit=False)
        y_ctr = df['clicked'].values
        y_cto = df['ordered'].values

        p_ctr = self.ctr_model.predict_proba(X)[:, 1]
        p_cto = self.cto_model.predict_proba(X)[:, 1]

        ctr_auc = roc_auc_score(y_ctr, p_ctr)

        click_mask = y_ctr == 1
        if click_mask.sum() > 10 and y_cto[click_mask].sum() > 0:
            cto_auc = roc_auc_score(y_cto[click_mask], p_cto[click_mask])
        else:
            cto_auc = float('nan')

        return {'ctr_auc': ctr_auc, 'cto_auc': cto_auc}
