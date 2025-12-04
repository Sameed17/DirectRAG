"""
Streamlit App for Clinical RAG System
"""

import streamlit as st
from rag import query

st.set_page_config(
    page_title="Clinical RAG System",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 Clinical RAG System")
st.markdown("Ask questions about clinical notes using Retrieval-Augmented Generation")

# Sidebar for settings
with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Number of documents to retrieve", 3, 10, 5)
    alpha = st.slider("Dense vs Sparse weight (0=sparse only, 1=dense only)", 0.0, 1.0, 0.5, 0.1)

# Main query interface
query_text = st.text_input(
    "Enter your clinical question:",
    placeholder="e.g., What are the symptoms of heart failure?",
    key="query_input"
)

if st.button("Search", type="primary") or query_text:
    if query_text.strip():
        with st.spinner("Retrieving and generating answer..."):
            try:
                answer, contexts = query(
                    question=query_text,
                    top_k=top_k,
                    alpha=alpha
                )
                
                # Display answer
                st.markdown("### Answer")
                st.info(answer)
                
                # Display retrieved documents
                if contexts:
                    st.markdown("### Retrieved Documents")
                    for i, ctx in enumerate(contexts[:5], 1):
                        with st.expander(f"Document {i} - {ctx.get('record_id', 'unknown')}"):
                            chunk = ctx.get('retrieved_chunk', ctx.get('full_text', ''))
                            if chunk:
                                st.text(chunk[:500] + "..." if len(chunk) > 500 else chunk)
                            else:
                                st.text(ctx.get('full_text', '')[:500])
                            
                            st.caption(f"Disease Category: {ctx.get('disease_category', 'unknown')}")
                
            except Exception as e:
                st.error(f"Error: {str(e)}")
                st.exception(e)
    else:
        st.warning("Please enter a question.")




