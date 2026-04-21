"""
ml_model.py
Trains Logistic Regression, Random Forest, Gradient Boosting,
and an Ensemble (weighted soft-voting) model on CI/CD pipeline data.
Exposes predict() and get_metrics() for use by the Flask API.
"""

import os
import pickle
import numpy as np
import pandas as pd

from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing   import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics         import (accuracy_score, precision_score,
                                     recall_score, f1_score, roc_auc_score)

# ── paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, '..', 'dataset')
CSV_PATH    = os.path.join(DATASET_DIR, 'pipeline_logs.csv')
MODEL_PATH  = os.path.join(BASE_DIR, 'models.pkl')

# ── feature columns ────────────────────────────────────────────────────────────
FEATURES = [
    'build_time', 'test_pass_rate', 'cpu_usage', 'memory_usage',
    'stage', 'branch', 'execution_time', 'previous_failure_count',
    'user_activity', 'hour', 'day_of_week'
]
TARGET = 'failure'
CAT_COLS = ['stage', 'branch']

# ── ensemble weights (LR, RF, GB) ─────────────────────────────────────────────
WEIGHTS = [0.15, 0.40, 0.45]


class CICDPredictor:
    def __init__(self):
        self.models    = {}       # {'lr': ..., 'rf': ..., 'gb': ...}
        self.metrics   = {}       # per-model metric dicts
        self.scaler    = None
        self.encoders  = {}       # one LabelEncoder per CAT_COL
        self.is_trained = False

    # ── preprocessing ──────────────────────────────────────────────────────────
    def _preprocess(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        df = df.copy()
        for col in CAT_COLS:
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.encoders[col] = le
            else:
                le = self.encoders[col]
                # handle unseen labels gracefully
                df[col] = df[col].astype(str).map(
                    lambda v, le=le: le.transform([v])[0]
                    if v in le.classes_ else 0
                )
        X = df[FEATURES].values.astype(float)
        if fit:
            self.scaler = StandardScaler()
            X = self.scaler.fit_transform(X)
        else:
            X = self.scaler.transform(X)
        return X

    # ── training ───────────────────────────────────────────────────────────────
    def train(self, csv_path: str = CSV_PATH):
        df = pd.read_csv(csv_path)
        X  = self._preprocess(df, fit=True)
        y  = df[TARGET].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )

        model_defs = {
            'lr': LogisticRegression(max_iter=1000, random_state=42, C=1.0),
            'rf': RandomForestClassifier(n_estimators=150, max_depth=10,
                                          random_state=42, n_jobs=-1),
            'gb': GradientBoostingClassifier(n_estimators=150, learning_rate=0.08,
                                              max_depth=4, random_state=42),
        }

        self.metrics = {}
        for name, clf in model_defs.items():
            clf.fit(X_train, y_train)
            self.models[name] = clf
            y_pred = clf.predict(X_test)
            y_prob = clf.predict_proba(X_test)[:, 1]
            self.metrics[name] = {
                'accuracy':  round(accuracy_score (y_test, y_pred) * 100, 2),
                'precision': round(precision_score(y_test, y_pred, zero_division=0) * 100, 2),
                'recall':    round(recall_score   (y_test, y_pred, zero_division=0) * 100, 2),
                'f1':        round(f1_score        (y_test, y_pred, zero_division=0) * 100, 2),
                'roc_auc':   round(roc_auc_score  (y_test, y_prob) * 100, 2),
            }
            print(f"[{name.upper():2}] accuracy={self.metrics[name]['accuracy']}%  "
                  f"f1={self.metrics[name]['f1']}%  "
                  f"roc_auc={self.metrics[name]['roc_auc']}%")

        # ensemble metrics on test set
        ens_prob = self._ensemble_proba(X_test)
        ens_pred = (ens_prob >= 0.5).astype(int)
        self.metrics['ensemble'] = {
            'accuracy':  round(accuracy_score (y_test, ens_pred) * 100, 2),
            'precision': round(precision_score(y_test, ens_pred, zero_division=0) * 100, 2),
            'recall':    round(recall_score   (y_test, ens_pred, zero_division=0) * 100, 2),
            'f1':        round(f1_score        (y_test, ens_pred, zero_division=0) * 100, 2),
            'roc_auc':   round(roc_auc_score  (y_test, ens_prob) * 100, 2),
        }
        print(f"[ENS] accuracy={self.metrics['ensemble']['accuracy']}%  "
              f"f1={self.metrics['ensemble']['f1']}%  "
              f"roc_auc={self.metrics['ensemble']['roc_auc']}%")

        self.is_trained = True
        self._save()
        return self.metrics

    # ── ensemble soft voting ───────────────────────────────────────────────────
    def _ensemble_proba(self, X: np.ndarray) -> np.ndarray:
        probas = np.array([
            self.models['lr'].predict_proba(X)[:, 1],
            self.models['rf'].predict_proba(X)[:, 1],
            self.models['gb'].predict_proba(X)[:, 1],
        ])
        return np.average(probas, axis=0, weights=WEIGHTS)

    # ── prediction ─────────────────────────────────────────────────────────────
    def predict(self, input_dict: dict) -> dict:
        """
        input_dict keys: build_time, test_pass_rate, cpu_usage, memory_usage,
                         branch, stage, execution_time, previous_failure_count,
                         user_activity, hour, day_of_week
        Returns dict with predictions from all models + ensemble.
        """
        if not self.is_trained:
            self._load()

        df = pd.DataFrame([input_dict])
        # fill missing optional columns
        for col in FEATURES:
            if col not in df.columns:
                df[col] = 0

        X = self._preprocess(df, fit=False)

        results = {}
        for name, clf in self.models.items():
            prob = float(clf.predict_proba(X)[0, 1])
            results[name] = {
                'probability': round(prob * 100, 2),
                'prediction':  int(prob >= 0.5),
            }

        ens_prob = float(self._ensemble_proba(X)[0])
        results['ensemble'] = {
            'probability': round(ens_prob * 100, 2),
            'prediction':  int(ens_prob >= 0.5),
        }

        # feature importance from RF
        fi = self.models['rf'].feature_importances_
        fi_dict = dict(sorted(zip(FEATURES, fi.round(4).tolist()),
                               key=lambda x: x[1], reverse=True))

        return {
            'models':              results,
            'feature_importance':  fi_dict,
            'final_prediction':    results['ensemble']['prediction'],
            'final_probability':   results['ensemble']['probability'],
        }

    # ── persistence ───────────────────────────────────────────────────────────
    def _save(self):
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        with open(MODEL_PATH, 'wb') as f:
            pickle.dump({'models': self.models,
                         'scaler': self.scaler,
                         'encoders': self.encoders,
                         'metrics': self.metrics}, f)
        print(f"Models saved → {MODEL_PATH}")

    def _load(self):
        if not os.path.exists(MODEL_PATH):
            print("No saved model found — training now...")
            self.train()
            return
        with open(MODEL_PATH, 'rb') as f:
            data = pickle.load(f)
        self.models   = data['models']
        self.scaler   = data['scaler']
        self.encoders = data['encoders']
        self.metrics  = data['metrics']
        self.is_trained = True
        print("Models loaded from disk.")

    def get_metrics(self) -> dict:
        if not self.is_trained:
            self._load()
        return self.metrics


# ── standalone train ──────────────────────────────────────────────────────────
if __name__ == '__main__':
    predictor = CICDPredictor()
    predictor.train()
    print("\n=== Sample prediction ===")
    sample = {
        'build_time': 380, 'test_pass_rate': 61, 'cpu_usage': 88,
        'memory_usage': 82, 'branch': 'hotfix', 'stage': 'deploy',
        'execution_time': 210, 'previous_failure_count': 4,
        'user_activity': 7, 'hour': 23, 'day_of_week': 6,
    }
    result = predictor.predict(sample)
    print(f"  Ensemble probability : {result['final_probability']}%")
    print(f"  Final prediction     : {'FAILURE' if result['final_prediction'] else 'SUCCESS'}")
    print(f"  Top features         : {list(result['feature_importance'].items())[:4]}")
