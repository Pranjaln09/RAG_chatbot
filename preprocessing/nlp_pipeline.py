import os
import re
import numpy as np
import spacy
import nltk
from typing import List, Dict, Any, Optional, Tuple

for pkg in ["stopwords", "wordnet", "punkt", "punkt_tab", "averaged_perceptron_tagger", "vader_lexicon"]:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

from nltk.tokenize import word_tokenize, sent_tokenize
from nltk import pos_tag as nltk_pos_tag
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation


class NLPPipeline:
    """Full NLP analysis: tokenization, POS, NER, sentiment, topics, keywords, summarization."""

    def __init__(self):
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            os.system("python -m spacy download en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm")
        self.vader = SentimentIntensityAnalyzer()
        self._hf_sentiment = None
        self._hf_summarizer = None

    def _load_hf_sentiment(self):
        if self._hf_sentiment is None:
            try:
                from transformers import pipeline as hf_pipeline
                self._hf_sentiment = hf_pipeline("sentiment-analysis", truncation=True, max_length=512)
            except Exception:
                self._hf_sentiment = False
        return self._hf_sentiment

    def _load_hf_summarizer(self):
        if self._hf_summarizer is None:
            try:
                from transformers import pipeline as hf_pipeline
                self._hf_summarizer = hf_pipeline("summarization", model="sshleifer/distilbart-cnn-12-6",
                                                   truncation=True)
            except Exception:
                self._hf_summarizer = False
        return self._hf_summarizer

    def tokenize(self, text: str) -> List[str]:
        try:
            return word_tokenize(text)
        except Exception:
            return text.split()

    def pos_tag(self, text: str) -> List[Tuple[str, str]]:
        try:
            tokens = word_tokenize(text)
            return nltk_pos_tag(tokens)
        except Exception:
            return [(t, "NN") for t in text.split()]

    def extract_entities(self, text: str) -> List[Dict[str, Any]]:
        doc = self.nlp(text[:50_000])
        return [{"text": ent.text, "label": ent.label_, "start": ent.start_char, "end": ent.end_char}
                for ent in doc.ents]

    def dependency_parse(self, text: str) -> List[Dict[str, str]]:
        doc = self.nlp(text[:50_000])
        return [{"token": token.text, "dep": token.dep_, "head": token.head.text}
                for token in doc]

    def get_sentiment(self, text: str) -> Dict[str, Any]:
        hf = self._load_hf_sentiment()
        if hf:
            try:
                result = hf(text[:512])[0]
                return {"label": result["label"], "score": round(result["score"], 4), "method": "transformers"}
            except Exception:
                pass
        scores = self.vader.polarity_scores(text)
        label = "POSITIVE" if scores["compound"] >= 0.05 else ("NEGATIVE" if scores["compound"] <= -0.05 else "NEUTRAL")
        return {"label": label, "score": round(abs(scores["compound"]), 4),
                "compound": scores["compound"], "method": "vader"}

    def extract_keywords(self, text: str, top_n: int = 10) -> List[str]:
        try:
            vec = TfidfVectorizer(stop_words="english", max_features=500)
            tfidf = vec.fit_transform([text])
            scores = dict(zip(vec.get_feature_names_out(), tfidf.toarray()[0]))
            return [w for w, _ in sorted(scores.items(), key=lambda x: -x[1])[:top_n]]
        except Exception:
            words = [w.lower() for w in text.split() if w.isalpha() and len(w) > 3]
            from collections import Counter
            return [w for w, _ in Counter(words).most_common(top_n)]

    def topic_modeling(self, docs: List[str], n_topics: int = 5) -> Dict[str, Any]:
        if not docs:
            return {"topics": [], "doc_topic_dist": []}
        try:
            vec = CountVectorizer(stop_words="english", max_features=1000, min_df=1)
            X = vec.fit_transform(docs)
            lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=20)
            doc_topic = lda.fit_transform(X)
            words = vec.get_feature_names_out()
            topics = []
            for topic_idx, topic in enumerate(lda.components_):
                top_words = [words[i] for i in topic.argsort()[:-11:-1]]
                topics.append({"id": topic_idx, "words": top_words})
            return {"topics": topics, "doc_topic_dist": doc_topic.tolist()}
        except Exception as e:
            return {"topics": [], "doc_topic_dist": [], "error": str(e)}

    def summarize(self, text: str, max_length: int = 150) -> str:
        hf = self._load_hf_summarizer()
        if hf and len(text) > 200:
            try:
                result = hf(text[:1024], max_length=max_length, min_length=30, do_sample=False)
                return result[0]["summary_text"]
            except Exception:
                pass
        try:
            sentences = sent_tokenize(text)
        except Exception:
            sentences = text.split(". ")
        return " ".join(sentences[:3])

    def ngram_analysis(self, text: str, n: int = 2, top_k: int = 20) -> List[tuple]:
        try:
            vec = CountVectorizer(ngram_range=(n, n), stop_words="english")
            X = vec.fit_transform([text])
            freq = X.toarray()[0]
            vocab = vec.get_feature_names_out()
            pairs = sorted(zip(vocab, freq), key=lambda x: -x[1])
            return [(w, int(f)) for w, f in pairs[:top_k]]
        except Exception:
            return []
