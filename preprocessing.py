import os
import re
import json
import pandas as pd
import numpy as np
import spacy
from typing import Dict, Any, List, Optional
from bs4 import BeautifulSoup
import pypdf
import docx

class AdvancedTextPipeline:
    def __init__(self):
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            import os
            os.system("python -m spacy download en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm")
            
    def extract_pdf(self, file_path: str) -> str:
        text = ""
        with open(file_path, "rb") as f:
            reader = pypdf.PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text

    def extract_docx(self, file_path: str) -> str:
        doc = docx.Document(file_path)
        return "\n".join([p.text for p in doc.paragraphs])

    def clean_text(self, text: str) -> str:
        if not text:
            return ""
        text = BeautifulSoup(text, "html.parser").get_text()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'[^\w\s\.\,\?\!\-\:]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def process_nlp(self, text: str) -> Dict[str, Any]:
        cleaned = self.clean_text(text)
        doc = self.nlp(cleaned[:100000]) # Protect memory threshold
        
        tokens = [token.text for token in doc]
        lemmas = [token.lemma_.lower() for token in doc if not token.is_stop and not token.is_punct]
        entities = [{"text": ent.text, "label": ent.label_} for ent in doc.ents]
        
        # Simple rule-based sentiment via polarity tracking proxy
        pos_counts = doc.count_by(spacy.symbols.POS)
        pos_distribution = {doc.vocab.strings[k]: int(v) for k, v in pos_counts.items()}
        
        return {
            "cleaned_text": cleaned,
            "tokens": tokens,
            "lemmas": lemmas,
            "entities": entities,
            "pos_distribution": pos_distribution
        }

    def validate_record(self, record: Dict[str, Any]) -> bool:
        if "text" not in record or not record["text"]:
            return False
        if len(str(record["text"]).strip()) < 10:
            return False
        return True