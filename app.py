import os
import re

import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

MODEL = "openai/gpt-oss-20b"
NOT_FOUND = "This is not discussed in the video."
PROMPT = PromptTemplate.from_template("""Answer the question using only the transcript context below.
You may summarize or combine ideas from the context.
Do not add facts from your own knowledge.
If the context has nothing relevant to the question, reply exactly:
"This is not discussed in the video."

Context:
{context}

Question: {question}
Answer:""")


def clean(text):
    """Remove chapter headings and timestamps copied from YouTube."""
    text = re.sub(r"(?m)^Chapter \d+:.*$", "", text)
    text = re.sub(
        r"(?m)^\d+(?::\d\d){1,2}(?:\d+ hours?(?:, )?)?"
        r"(?:\d+ minutes?(?:, )?)?(?:\d+ seconds?)?", "", text)
    return " ".join(text.split())


@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


@st.cache_resource(show_spinner="Indexing transcript...", max_entries=3)
def build_index(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([text])
    return FAISS.from_documents(chunks, load_embeddings()), len(chunks)


def get_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY")


st.set_page_config(page_title="YouTube RAG Chatbot", page_icon="🎥")
st.title("🎥 YouTube RAG Chatbot")
st.caption("Ask questions and get answers from the video transcript.")

with st.sidebar:
    file = st.file_uploader("Upload transcript (.txt)", type="txt")
    threshold = st.slider("Distance threshold", 0.5, 2.0, 1.25, 0.05,
                          help="Lower is stricter.")
    api_key = get_key() or st.text_input("Groq API key", type="password")

if not file:
    st.info("Upload a transcript in the sidebar to start.")
    st.stop()

text = clean(file.getvalue().decode("utf-8", errors="ignore"))
if not text:
    st.error("The transcript file is empty.")
    st.stop()

store, n_chunks = build_index(text)
st.sidebar.success(f"Indexed {n_chunks} chunks")

# Start a fresh chat when the transcript changes
if st.session_state.get("transcript") != hash(text):
    st.session_state.transcript = hash(text)
    st.session_state.messages = []

for m in st.session_state.messages:
    st.chat_message(m["role"]).write(m["content"])

if question := st.chat_input("Ask about the video"):
    if not api_key:
        st.error("Add your Groq API key in the sidebar.")
        st.stop()

    st.chat_message("user").write(question)
    results = store.similarity_search_with_score(question, k=4)
    docs = [d for d, score in results if score <= threshold]

    with st.chat_message("assistant"):
        answer = NOT_FOUND
        if docs:
            chain = PROMPT | ChatGroq(model=MODEL, api_key=api_key, temperature=0) | StrOutputParser()
            try:
                with st.spinner("Thinking..."):
                    answer = chain.invoke({
                        "context": "\n\n".join(d.page_content for d in docs),
                        "question": question,
                    })
            except Exception as e:
                st.error(f"Model request failed: {e}")
                st.stop()
        st.write(answer)

        with st.expander(f"Retrieved chunks ({len(docs)} of {len(results)} sent to the LLM)"):
            for d, score in results:
                status = "✅ Sent" if score <= threshold else "🚫 Blocked"
                st.markdown(f"**{status}, distance {score:.2f}**")
                st.text(d.page_content[:300])

    st.session_state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]
