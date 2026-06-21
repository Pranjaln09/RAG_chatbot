import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from typing import List, Dict, Any, Optional
from pathlib import Path
from config import config


class TextClassificationDataset(Dataset):
    def __init__(self, encodings: Dict, labels: List[int]):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


class TransformerModelManager:
    """Fine-tune and run inference with BERT, RoBERTa, and DistilBERT."""

    SUPPORTED_MODELS = {
        "bert": "bert-base-uncased",
        "roberta": "roberta-base",
        "distilbert": "distilbert-base-uncased",
    }

    def __init__(self):
        self.label_encoder = LabelEncoder()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizers: Dict[str, Any] = {}
        self._models: Dict[str, Any] = {}

    def load_model(self, model_name: str, num_labels: int):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        checkpoint = self.SUPPORTED_MODELS.get(model_name, model_name)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        model = AutoModelForSequenceClassification.from_pretrained(
            checkpoint, num_labels=num_labels)
        model.to(self.device)
        self._tokenizers[model_name] = tokenizer
        self._models[model_name] = model
        return tokenizer, model

    def tokenize(self, texts: List[str], model_name: str, max_length: int = 256) -> Dict:
        tokenizer = self._tokenizers.get(model_name)
        if tokenizer is None:
            raise RuntimeError(f"Model '{model_name}' not loaded. Call load_model first.")
        return tokenizer(texts, padding=True, truncation=True,
                         max_length=max_length, return_tensors="pt")

    def fine_tune(self, model_name: str, X_train: List[str], y_train: List,
                  X_val: List[str] = None, y_val: List = None,
                  epochs: int = 3, batch_size: int = 16,
                  output_dir: str = None) -> Dict[str, Any]:
        from transformers import Trainer, TrainingArguments

        y_enc = self.label_encoder.fit_transform(y_train).tolist()
        num_labels = len(self.label_encoder.classes_)
        tokenizer, model = self.load_model(model_name, num_labels)

        train_enc = tokenizer(X_train, padding=True, truncation=True,
                              max_length=256, return_tensors=None)
        train_dataset = TextClassificationDataset(train_enc, y_enc)

        eval_dataset = None
        if X_val is not None and y_val is not None:
            y_val_enc = self.label_encoder.transform(y_val).tolist()
            val_enc = tokenizer(X_val, padding=True, truncation=True,
                                max_length=256, return_tensors=None)
            eval_dataset = TextClassificationDataset(val_enc, y_val_enc)

        out_dir = output_dir or str(config.paths.model_dir / model_name)
        args = TrainingArguments(
            output_dir=out_dir, num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            evaluation_strategy="epoch" if eval_dataset else "no",
            save_strategy="no", logging_steps=50, report_to="none",
        )
        trainer = Trainer(model=model, args=args,
                          train_dataset=train_dataset, eval_dataset=eval_dataset)
        train_result = trainer.train()
        return {"train_loss": round(train_result.training_loss, 4),
                "epochs": epochs, "model": model_name}

    def predict(self, model_name: str, texts: List[str]) -> List:
        model = self._models.get(model_name)
        tokenizer = self._tokenizers.get(model_name)
        if model is None:
            raise RuntimeError(f"Model '{model_name}' not loaded.")
        model.eval()
        enc = tokenizer(texts, padding=True, truncation=True,
                        max_length=256, return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = model(**enc).logits
        preds = logits.argmax(-1).cpu().numpy()
        return self.label_encoder.inverse_transform(preds).tolist()

    def zero_shot_classify(self, texts: List[str], labels: List[str]) -> List[Dict]:
        from transformers import pipeline as hf_pipeline
        classifier = hf_pipeline("zero-shot-classification")
        results = []
        for text in texts:
            out = classifier(text[:512], candidate_labels=labels)
            results.append({"text": text[:100], "label": out["labels"][0],
                            "scores": dict(zip(out["labels"], out["scores"]))})
        return results
