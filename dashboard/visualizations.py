import io
import base64
import numpy as np
import pandas as pd
from collections import Counter
from typing import List, Dict, Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

try:
    from wordcloud import WordCloud
    WORDCLOUD_AVAILABLE = True
except ImportError:
    WORDCLOUD_AVAILABLE = False


class Visualizer:
    """Create Plotly, Matplotlib, and Seaborn visualizations for the RAG dashboard."""

    # ── Word Cloud ────────────────────────────────────────────────────────

    def word_cloud(self, text: str, title: str = "Word Cloud") -> str:
        """Returns a base64-encoded PNG string."""
        if not WORDCLOUD_AVAILABLE or not text.strip():
            return ""
        wc = WordCloud(width=800, height=400, background_color="white",
                       max_words=200, colormap="viridis").generate(text)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(title, fontsize=14, fontweight="bold")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    # ── Word Frequency ─────────────────────────────────────────────────────

    def word_frequency_chart(self, word_freq: Dict[str, int], top_n: int = 30,
                             title: str = "Word Frequency") -> go.Figure:
        if not word_freq:
            return go.Figure().update_layout(title=title)
        items = sorted(word_freq.items(), key=lambda x: -x[1])[:top_n]
        words, counts = zip(*items)
        fig = px.bar(x=list(counts), y=list(words), orientation="h",
                     labels={"x": "Count", "y": "Word"}, title=title,
                     color=list(counts), color_continuous_scale="Viridis")
        fig.update_layout(yaxis={"categoryorder": "total ascending"},
                          height=max(300, top_n * 20), showlegend=False)
        return fig

    # ── Topic Distribution ─────────────────────────────────────────────────

    def topic_distribution(self, topics: Dict, title: str = "Distribution") -> go.Figure:
        if not topics:
            return go.Figure().update_layout(title=title)
        labels = list(topics.keys())
        values = list(topics.values())
        fig = px.pie(names=labels, values=values, title=title,
                     color_discrete_sequence=px.colors.qualitative.Set3)
        fig.update_traces(textinfo="label+percent", hole=0.3)
        return fig

    # ── Sentiment Distribution ─────────────────────────────────────────────

    def sentiment_distribution(self, sentiments: List[Dict],
                                title: str = "Sentiment Distribution") -> go.Figure:
        if not sentiments:
            return go.Figure().update_layout(title=title)
        counts: Counter = Counter(s.get("label", "UNKNOWN") for s in sentiments)
        color_map = {"POSITIVE": "#50fa7b", "NEGATIVE": "#ff5555", "NEUTRAL": "#f1fa8c"}
        colors = [color_map.get(lbl, "#8be9fd") for lbl in counts.keys()]
        fig = go.Figure(go.Bar(
            x=list(counts.keys()), y=list(counts.values()),
            marker_color=colors, text=list(counts.values()), textposition="outside"
        ))
        fig.update_layout(title=title, xaxis_title="Sentiment", yaxis_title="Count",
                          plot_bgcolor="rgba(0,0,0,0)")
        return fig

    # ── Length Distribution ────────────────────────────────────────────────

    def length_distribution(self, lengths: List[int],
                             title: str = "Document Length Distribution") -> go.Figure:
        if not lengths:
            return go.Figure().update_layout(title=title)
        fig = px.histogram(x=lengths, nbins=30, title=title,
                           labels={"x": "Character Length", "y": "Count"},
                           color_discrete_sequence=["#667eea"])
        fig.update_layout(bargap=0.1, plot_bgcolor="rgba(0,0,0,0)")
        return fig

    # ── Model Comparison ──────────────────────────────────────────────────

    def model_comparison_chart(self, comparison: Dict[str, Dict],
                                metric: str = "f1_macro") -> go.Figure:
        if not comparison:
            return go.Figure().update_layout(title="Model Comparison")
        models = list(comparison.keys())
        metrics_to_show = ["accuracy", "f1_macro", "precision", "recall"]
        fig = go.Figure()
        for m in metrics_to_show:
            values = [comparison[model].get(m, 0) for model in models]
            fig.add_trace(go.Bar(name=m, x=models, y=values))
        fig.update_layout(title="Model Performance Comparison",
                          barmode="group", yaxis=dict(range=[0, 1]),
                          xaxis_title="Model", yaxis_title="Score",
                          legend_title="Metric")
        return fig

    # ── Retrieval Analytics ───────────────────────────────────────────────

    def retrieval_analytics(self, metrics_history: List[Dict]) -> go.Figure:
        if not metrics_history:
            return go.Figure().update_layout(title="Retrieval Analytics")
        df = pd.DataFrame(metrics_history)
        fig = go.Figure()
        for col in df.select_dtypes(include=[np.number]).columns:
            fig.add_trace(go.Scatter(x=list(range(len(df))), y=df[col].tolist(),
                                     mode="lines+markers", name=col))
        fig.update_layout(title="Retrieval Metrics Over Time",
                          xaxis_title="Query Index", yaxis_title="Score",
                          yaxis=dict(range=[0, 1]))
        return fig

    # ── Confidence Gauge ──────────────────────────────────────────────────

    def confidence_gauge(self, confidence: float,
                         title: str = "Response Confidence") -> go.Figure:
        color = "#50fa7b" if confidence >= 0.7 else ("#f1fa8c" if confidence >= 0.4 else "#ff5555")
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(confidence * 100, 1),
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": title, "font": {"size": 16}},
            number={"suffix": "%", "font": {"size": 28}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 40], "color": "#2d2d3f"},
                    {"range": [40, 70], "color": "#3d3d5f"},
                    {"range": [70, 100], "color": "#4d4d7f"},
                ],
                "threshold": {"line": {"color": "white", "width": 2}, "value": 70},
            }
        ))
        fig.update_layout(height=280, margin=dict(t=50, b=20, l=20, r=20))
        return fig

    # ── Source Heatmap ────────────────────────────────────────────────────

    def source_heatmap(self, sources: List[Dict], top_n: int = 10) -> go.Figure:
        if not sources:
            return go.Figure().update_layout(title="Source Similarity Heatmap")
        seen, unique = set(), []
        for s in sources:
            name = s.get("metadata", {}).get("source", "unknown")
            if name not in seen:
                seen.add(name)
                unique.append({"source": name, "score": s.get("score", 0.5)})
        unique = unique[:top_n]
        df = pd.DataFrame(unique)
        fig = px.bar(df, x="score", y="source", orientation="h",
                     color="score", color_continuous_scale="Blues",
                     title="Source Relevance Scores",
                     labels={"score": "Relevance Score", "source": "Source"})
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        return fig

    # ── Embedding Similarity Matrix ───────────────────────────────────────

    def embedding_similarity_matrix(self, embeddings: np.ndarray,
                                    labels: List[str]) -> go.Figure:
        from sklearn.metrics.pairwise import cosine_similarity
        sim_matrix = cosine_similarity(embeddings)
        fig = px.imshow(sim_matrix, x=labels, y=labels,
                        color_continuous_scale="RdBu_r",
                        title="Embedding Cosine Similarity Matrix",
                        zmin=-1, zmax=1)
        fig.update_layout(height=max(400, len(labels) * 40))
        return fig

    # ── Session Analytics ─────────────────────────────────────────────────

    def session_analytics(self, session_stats: Dict) -> go.Figure:
        fig = make_subplots(rows=1, cols=3,
                            subplot_titles=["Total Queries", "Est. Tokens", "Buffer Size"],
                            specs=[[{"type": "indicator"}, {"type": "indicator"}, {"type": "indicator"}]])
        metrics = [
            ("total_queries", "Total Queries", 1, 1),
            ("total_tokens_est", "Est. Tokens", 1, 2),
            ("buffer_size", "Buffer Size", 1, 3),
        ]
        for key, label, row, col in metrics:
            fig.add_trace(go.Indicator(
                mode="number",
                value=session_stats.get(key, 0),
                title={"text": label},
                number={"font": {"size": 36}},
            ), row=row, col=col)
        fig.update_layout(height=200, margin=dict(t=60, b=20, l=20, r=20))
        return fig
