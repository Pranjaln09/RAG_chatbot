import numpy as np
import joblib
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.metrics import (classification_report, accuracy_score,
                              f1_score, precision_score, recall_score)
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False

from config import config


class ClassicalModelManager:
    """Train, evaluate, and compare classical ML models for text classification."""

    PARAM_GRIDS = {
        "logistic_regression": {"C": [0.01, 0.1, 1, 10], "penalty": ["l2"]},
        "random_forest": {"n_estimators": [50, 100], "max_depth": [None, 10, 20]},
        "xgboost": {"learning_rate": [0.01, 0.1], "max_depth": [3, 5, 7], "n_estimators": [50, 100]},
        "naive_bayes": {"alpha": [0.1, 0.5, 1.0]},
        "svm": {"C": [0.1, 1.0, 10.0]},
    }

    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True)
        self.label_encoder = LabelEncoder()
        self.models: Dict[str, Any] = {
            "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
            "naive_bayes": MultinomialNB(),
            "random_forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            "svm": LinearSVC(max_iter=2000, random_state=42),
            "xgboost": xgb.XGBClassifier(eval_metric="logloss", random_state=42, verbosity=0),
        }
        self._fitted_models: Dict[str, Any] = {}

    def prepare_features(self, X_text: List[str], y: List,
                         fit: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        if fit:
            X_vec = self.vectorizer.fit_transform(X_text).toarray()
            y_enc = self.label_encoder.fit_transform(y)
        else:
            X_vec = self.vectorizer.transform(X_text).toarray()
            y_enc = self.label_encoder.transform(y)
        return X_vec, y_enc

    def train(self, model_name: str, X_train: List[str], y_train: List,
              log_mlflow: bool = False) -> Any:
        if model_name not in self.models:
            raise ValueError(f"Unknown model: {model_name}. Choose from {list(self.models)}")
        X_vec, y_enc = self.prepare_features(X_train, y_train, fit=True)
        model = self.models[model_name]

        if MLFLOW_AVAILABLE and log_mlflow:
            with mlflow.start_run(run_name=model_name):
                model.fit(X_vec, y_enc)
                mlflow.sklearn.log_model(model, model_name)
        else:
            model.fit(X_vec, y_enc)

        self._fitted_models[model_name] = model
        return model

    def evaluate(self, model_name: str, X_test: List[str], y_test: List) -> Dict[str, Any]:
        model = self._fitted_models.get(model_name)
        if model is None:
            raise RuntimeError(f"Model '{model_name}' not trained yet.")
        X_vec, y_enc = self.prepare_features(X_test, y_test)
        preds = model.predict(X_vec)
        report = classification_report(y_enc, preds, output_dict=True, zero_division=0)

        auc = 0.0
        if hasattr(model, "predict_proba") and len(np.unique(y_enc)) == 2:
            from sklearn.metrics import roc_auc_score
            probs = model.predict_proba(X_vec)[:, 1]
            auc = float(roc_auc_score(y_enc, probs))

        return {
            "accuracy": round(accuracy_score(y_enc, preds), 4),
            "f1_macro": round(f1_score(y_enc, preds, average="macro", zero_division=0), 4),
            "precision": round(precision_score(y_enc, preds, average="macro", zero_division=0), 4),
            "recall": round(recall_score(y_enc, preds, average="macro", zero_division=0), 4),
            "roc_auc": round(auc, 4),
            "report": report,
        }

    def cross_validate(self, model_name: str, X: List[str], y: List, cv: int = 5) -> Dict[str, Any]:
        X_vec, y_enc = self.prepare_features(X, y, fit=True)
        model = self.models[model_name]
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        scores_acc = cross_val_score(model, X_vec, y_enc, cv=skf, scoring="accuracy")
        scores_f1 = cross_val_score(model, X_vec, y_enc, cv=skf, scoring="f1_macro")
        return {
            "accuracy_mean": round(float(scores_acc.mean()), 4),
            "accuracy_std": round(float(scores_acc.std()), 4),
            "f1_mean": round(float(scores_f1.mean()), 4),
            "f1_std": round(float(scores_f1.std()), 4),
        }

    def tune_hyperparameters(self, model_name: str, X: List[str], y: List) -> Dict[str, Any]:
        X_vec, y_enc = self.prepare_features(X, y, fit=True)
        param_grid = self.PARAM_GRIDS.get(model_name, {})
        if not param_grid:
            return {"message": "No hyperparameter grid defined for this model."}
        gs = GridSearchCV(self.models[model_name], param_grid, cv=3,
                          scoring="f1_macro", n_jobs=-1, verbose=0)
        gs.fit(X_vec, y_enc)
        self.models[model_name] = gs.best_estimator_
        return {"best_params": gs.best_params_, "best_score": round(gs.best_score_, 4)}

    def compare_all(self, X_train: List[str], y_train: List,
                    X_test: List[str], y_test: List) -> Dict[str, Dict]:
        results = {}
        for name in self.models:
            try:
                self.train(name, X_train, y_train)
                results[name] = self.evaluate(name, X_test, y_test)
            except Exception as e:
                results[name] = {"error": str(e)}
        return results

    def save_model(self, model_name: str, path: str = None):
        path = path or str(config.paths.model_dir / f"{model_name}.joblib")
        joblib.dump({"model": self._fitted_models[model_name],
                     "vectorizer": self.vectorizer,
                     "label_encoder": self.label_encoder}, path)

    def load_model(self, model_name: str, path: str = None):
        path = path or str(config.paths.model_dir / f"{model_name}.joblib")
        data = joblib.load(path)
        self._fitted_models[model_name] = data["model"]
        self.vectorizer = data["vectorizer"]
        self.label_encoder = data["label_encoder"]
