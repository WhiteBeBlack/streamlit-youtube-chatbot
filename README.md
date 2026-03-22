# YouTube Video Chatbot

A RAG-based chatbot that lets you chat with any YouTube video using its transcript.

## Tech Stack
- LangChain
- HuggingFace (Qwen2.5-7B-Instruct + all-MiniLM-L6-v2)
- FAISS Vector Store
- yt-dlp
- Streamlit

## Setup

1. Clone the repository
2. Create a virtual environment and install dependencies
   pip install -r requirements.txt
3. Create a .env file and add your HuggingFace token
   HUGGINGFACEHUB_API_TOKEN=hf_your_token_here
4. Run the app
   streamlit run youtube-chatbot.py

## How It Works
1. Enter any YouTube video URL
2. The app fetches the transcript using yt-dlp
3. The transcript is chunked and stored in a FAISS vector store
4. Ask any question — the app retrieves relevant chunks and generates an answer using Qwen2.5