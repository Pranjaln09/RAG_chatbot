import streamlit as st
import pandas as pd
from preprocessing.pipeline import AdvancedTextPipeline
from vector_db.vector_engine import HybridVectorStore
from rag.orchestrator import AdvancedRAGEngine
from rag.memory import EphemeralMemoryManager

st.set_page_config(page_title="Enterprise AI Assistant Engine", layout="wide")

@st.cache_resource
def initialize_core_components():
    pipeline = AdvancedTextPipeline()
    store = HybridVectorStore()
    # Populate with architectural default mock payload document initialization
    store.add_documents([
        {"text": "Enterprise AI Orchestration engine baseline compliance standard requires rigorous MLOps integration and validation layers.", "metadata": {"source": "SecOps Guide v2"}},
        {"text": "Vector search optimizations achieve sub-millisecond latencies using normalized Inner Product structural arrangements.", "metadata": {"source": "DB Architecture"}}
    ])
    engine = AdvancedRAGEngine(store)
    memory = EphemeralMemoryManager()
    return pipeline, store, engine, memory

pipeline, store, engine, memory = initialize_core_components()

st.title("🎛️ Enterprise AI Conversational Cockpit & RAG Architecture")

st.sidebar.header("System Execution Topography")
provider_select = st.sidebar.selectbox("LLM Orchestrator Engine", ["ollama", "openai"])
model_select = st.sidebar.selectbox("Active Inference Endpoint", ["llama3", "mistral", "gpt-4o"])

tab_chat, tab_analytics, tab_ingest = st.tabs(["💬 Realtime Conversation", "📊 System Analytics", "📥 Data Lake Ingestion"])

with tab_chat:
    user_query = st.text_input("Dispatch Execution Query Target:", placeholder="Type clear, contextual engineering questions...")
    if user_query:
        with st.spinner("Processing retrieval layers & neural evaluations..."):
            pipeline_result = engine.execute_pipeline(user_query, provider=provider_select, model_name=model_select)
            
            st.markdown(f"### **System Generated Response:**")
            st.write(pipeline_result["answer"])
            
            st.metric(label="Calculated Response Matrix Confidence Score", value=f"{pipeline_result['confidence']:.4f}")
            
            with st.expander("Inspecting Verified Lineage & Structural Sourcing Documents"):
                for idx, src in enumerate(pipeline_result["sources"]):
                    st.markdown(f"**Source Document Block [{idx+1}]**")
                    st.caption(f"Metadata Footprint: {src['metadata']}")
                    st.info(src["text"])

with tab_analytics:
    st.subheader("Component Execution Distributions")
    # Architectural metric distribution simulation layout tracking
    mock_metric_df = pd.DataFrame({
        'Model Core Pipeline': ['Logistic Regression', 'XGBoost', 'BiLSTM', 'Transformer Core'],
        'F1-Score Profile Metric': [0.84, 0.91, 0.89, 0.95],
        'Inference Latency Profile (ms)': [12, 45, 110, 240]
    })
    st.table(mock_metric_df)

with tab_ingest:
    st.subheader("Document Pipeline Vector Insertion Factory")
    uploaded_file = st.file_uploader("Ingest enterprise assets into vector workspace", type=["txt", "pdf", "docx", "json"])
    if uploaded_file is not None:
        file_contents = uploaded_file.read().decode("utf-8", errors="ignore")
        store.add_documents([{"text": file_contents, "metadata": {"source": uploaded_file.name}}])
        st.success(f"Successfully processed structural chunks of {uploaded_file.name} to persistent Index structures.")