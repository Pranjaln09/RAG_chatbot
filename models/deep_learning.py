import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report
from typing import List, Dict, Tuple, Any, Type
from collections import Counter


class _TextDataset(Dataset):
    def __init__(self, tensors: torch.Tensor, labels: torch.Tensor):
        self.tensors = tensors
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.tensors[idx], self.labels[idx]


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int, output_dim: int,
                 dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        emb = self.dropout(self.embedding(x))
        _, (hidden, _) = self.lstm(emb)
        return self.fc(self.dropout(hidden[-1]))


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int, output_dim: int,
                 dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True,
                            bidirectional=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, x):
        emb = self.dropout(self.embedding(x))
        _, (hidden, _) = self.lstm(emb)
        hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.fc(self.dropout(hidden))


class GRUClassifier(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int, output_dim: int,
                 dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(embedding_dim, hidden_dim, batch_first=True,
                          bidirectional=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, x):
        emb = self.dropout(self.embedding(x))
        _, hidden = self.gru(emb)
        hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.fc(self.dropout(hidden))


class DeepLearningManager:
    """Train and evaluate LSTM, BiLSTM, GRU text classifiers."""

    def __init__(self, embedding_dim: int = 128, hidden_dim: int = 256):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.label_encoder = LabelEncoder()
        self.vocab: Dict[str, int] = {}
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim

    def build_vocab(self, texts: List[str], min_freq: int = 1) -> Dict[str, int]:
        counter: Counter = Counter()
        for text in texts:
            counter.update(text.lower().split())
        vocab = {"<PAD>": 0, "<UNK>": 1}
        for word, freq in counter.items():
            if freq >= min_freq:
                vocab[word] = len(vocab)
        self.vocab = vocab
        return vocab

    def texts_to_tensor(self, texts: List[str], max_len: int = 128) -> torch.Tensor:
        result = []
        for text in texts:
            ids = [self.vocab.get(w.lower(), 1) for w in text.split()][:max_len]
            ids += [0] * (max_len - len(ids))
            result.append(ids)
        return torch.tensor(result, dtype=torch.long)

    def train_model(self, model_class: Type[nn.Module], X_train: List[str], y_train: List,
                    epochs: int = 10, batch_size: int = 32, lr: float = 1e-3,
                    max_len: int = 128) -> Tuple[nn.Module, Dict]:
        self.build_vocab(X_train)
        y_enc = torch.tensor(self.label_encoder.fit_transform(y_train), dtype=torch.long)
        X_tensor = self.texts_to_tensor(X_train, max_len)

        num_classes = len(self.label_encoder.classes_)
        model = model_class(len(self.vocab), self.embedding_dim,
                            self.hidden_dim, num_classes).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        dataset = _TextDataset(X_tensor, y_enc)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        history = {"loss": [], "accuracy": []}
        model.train()
        for epoch in range(epochs):
            total_loss, correct = 0.0, 0
            for X_batch, y_batch in loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                optimizer.zero_grad()
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                correct += (logits.argmax(1) == y_batch).sum().item()
            acc = correct / len(dataset)
            history["loss"].append(round(total_loss / len(loader), 4))
            history["accuracy"].append(round(acc, 4))

        return model, history

    def train_lstm(self, X: List[str], y: List, **kwargs) -> Tuple[nn.Module, Dict]:
        return self.train_model(LSTMClassifier, X, y, **kwargs)

    def train_bilstm(self, X: List[str], y: List, **kwargs) -> Tuple[nn.Module, Dict]:
        return self.train_model(BiLSTMClassifier, X, y, **kwargs)

    def train_gru(self, X: List[str], y: List, **kwargs) -> Tuple[nn.Module, Dict]:
        return self.train_model(GRUClassifier, X, y, **kwargs)

    def evaluate(self, model: nn.Module, X_test: List[str], y_test: List,
                 max_len: int = 128) -> Dict[str, Any]:
        model.eval()
        y_enc = self.label_encoder.transform(y_test)
        X_tensor = self.texts_to_tensor(X_test, max_len).to(self.device)
        with torch.no_grad():
            logits = model(X_tensor)
            preds = logits.argmax(1).cpu().numpy()
        return {
            "accuracy": round(float(accuracy_score(y_enc, preds)), 4),
            "f1_macro": round(float(f1_score(y_enc, preds, average="macro", zero_division=0)), 4),
            "report": classification_report(y_enc, preds, zero_division=0),
        }

    def predict(self, model: nn.Module, texts: List[str], max_len: int = 128) -> List:
        model.eval()
        X_tensor = self.texts_to_tensor(texts, max_len).to(self.device)
        with torch.no_grad():
            preds = model(X_tensor).argmax(1).cpu().numpy()
        return self.label_encoder.inverse_transform(preds).tolist()
