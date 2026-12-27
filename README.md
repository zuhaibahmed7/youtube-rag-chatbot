# 🎥 YouTube RAG Chatbot

Ask questions about a YouTube video and get answers based on its transcript. Built while learning Retrieval-Augmented Generation (RAG).

## Features

- Upload any video transcript as a `.txt` file
- Removes YouTube timestamps and chapter headings
- Answers from the retrieved transcript chunks
- Distance threshold that blocks weakly related chunks
- Shows which chunks were sent to the LLM or blocked

## How it works

1. **Indexing:** split the transcript into chunks (1000 characters, 200 overlap), embed them and store them in FAISS
2. **Retrieval:** find the 4 closest chunks and drop those above the threshold
3. **Augmentation:** add the remaining chunks to the prompt
4. **Generation:** the LLM answers from that context

If no chunk passes the threshold, the LLM is not called.

## Tech stack

| Part | Tool |
|---|---|
| UI | Streamlit |
| Framework | LangChain |
| Embeddings | all-MiniLM-L6-v2 |
| Vector store | FAISS |
| LLM | openai/gpt-oss-20b on Groq |

## Run locally

```bash
pip install -r requirements.txt
```

Set your [Groq API key](https://console.groq.com/keys) as `GROQ_API_KEY`, or enter it in the app sidebar. Then run:

```bash
streamlit run app.py
```

## Usage

1. On YouTube, open **Show transcript** and copy the text into a `.txt` file.
2. Upload the file in the sidebar.
3. Ask your questions.

## Limitations

- Works best with English transcripts
- The threshold may need adjusting for each video
- Summaries of a whole video are incomplete, since at most 4 chunks are used
- The model can still make mistakes, so check important answers

## Roadmap

- [ ] Timestamp citations
- [ ] Evaluation with Ragas
- [ ] Tracing with LangSmith
- [ ] Hybrid search and reranking
