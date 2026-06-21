import os
import re
import spacy
import nltk
from bs4 import BeautifulSoup
import pypdf
import docx
from typing import Dict, Any, List

# Download required NLTK data silently
for pkg in ["stopwords", "wordnet", "punkt", "punkt_tab", "averaged_perceptron_tagger"]:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize, sent_tokenize


class AdvancedTextPipeline:
    """Text extraction, cleaning, normalization, and NLP preprocessing pipeline."""

    def __init__(self):
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            os.system("python -m spacy download en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm")
        self.stop_words = set(stopwords.words("english"))
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()

    def clean_text(self, text: str) -> str:
        if not text:
            return ""
        text = BeautifulSoup(text, "html.parser").get_text()
        text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
        text = re.sub(r"[^\w\s\.\,\?\!\-\:\;]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def normalize_text(self, text: str) -> str:
        text = self.clean_text(text).lower()
        try:
            tokens = word_tokenize(text)
        except Exception:
            tokens = text.split()
        tokens = [t for t in tokens if t.isalpha() and t not in self.stop_words]
        lemmas = [self.lemmatizer.lemmatize(t) for t in tokens]
        stems = [self.stemmer.stem(t) for t in lemmas]
        return " ".join(stems)

    def extract_pdf(self, path: str) -> str:
        text = ""
        with open(path, "rb") as f:
            reader = pypdf.PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text

    def extract_docx(self, path: str) -> str:
        doc = docx.Document(path)
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

    def extract_file(self, path: str) -> str:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".pdf":
            return self.extract_pdf(path)
        elif ext == ".docx":
            return self.extract_docx(path)
        elif ext == ".txt":
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        raise ValueError(f"Unsupported file type: {ext}")

    def process_nlp(self, text: str) -> Dict[str, Any]:
        cleaned = self.clean_text(text)
        doc = self.nlp(cleaned[:100_000])

        try:
            sentences = sent_tokenize(cleaned)
        except Exception:
            sentences = [str(s) for s in doc.sents]

        tokens = [token.text for token in doc]
        lemmas = [token.lemma_.lower() for token in doc if not token.is_stop and not token.is_punct]
        entities = [{"text": ent.text, "label": ent.label_} for ent in doc.ents]
        pos_counts = doc.count_by(spacy.attrs.POS)
        pos_distribution = {doc.vocab.strings[k]: int(v) for k, v in pos_counts.items()}

        return {
            "cleaned_text": cleaned,
            "tokens": tokens,
            "lemmas": lemmas,
            "entities": entities,
            "pos_distribution": pos_distribution,
            "sentences": sentences,
        }

    def validate_record(self, record: Dict[str, Any]) -> bool:
        if "text" not in record or not record["text"]:
            return False
        return len(str(record["text"]).strip()) >= 10
