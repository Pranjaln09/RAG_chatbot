import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, roc_auc_score
import xgboost as xgb
from typing import Dict, Any, Tuple

class GRUClassifier(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.gru = nn.GRU(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        
    def forward(self, text):
        embedded = self.embedding(text)
        _, hidden = self.gru(embedded)
        # Concatenate forward and backward final hidden layers
        hidden = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
        return self.fc(hidden)

class EnterpriseModelManager:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=5000)
        self.models = {
            "logistic_regression": LogisticRegression(max_iter=1000),
            "random_forest": RandomForestClassifier(n_estimators=100),
            "xgboost": xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
        }
        
    def prepare_data(self, X: list, y: list, fit: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        if fit:
            X_vec = self.vectorizer.fit_transform(X).toarray()
        else:
            X_vec = self.vectorizer.transform(X).toarray()
        return X_vec, np.array(y)

    def train_classical(self, model_name: str, X_train: list, y_train: list) -> Any:
        if model_name not in self.models:
            raise ValueError(f"Unknown classical model: {model_name}")
        X_vec, y_arr = self.prepare_data(X_train, y_train, fit=True)
        self.models[model_name].fit(X_vec, y_arr)
        return self.models[model_name]

    def evaluate_model(self, model_name: str, X_test: list, y_test: list) -> Dict[str, Any]:
        X_vec, y_arr = self.prepare_data(X_test, y_test, fit=False)
        preds = self.models[model_name].predict(X_vec)
        probs = self.models[model_name].predict_proba(X_vec) if hasattr(self.models[model_name], "predict_proba") else None
        
        report = classification_report(y_arr, preds, output_dict=True)
        auc = roc_auc_score(y_arr, probs[:, 1]) if probs is not None and len(np.unique(y_arr)) == 2 else 0.0
        
        return {"metrics": report, "auc": auc}