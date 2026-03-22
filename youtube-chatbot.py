import os
import re
import requests
import yt_dlp
import streamlit as st
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

st.set_page_config(page_title="YouTube RAG Chatbot", layout="centered")
st.title("YouTube Video Chatbot")
st.caption("Enter a YouTube URL to chat with the video content using AI.")

def extract_video_id(url: str):
    patterns = [
        r"(?:v=)([A-Za-z0-9_-]{11})",
        r"youtu\.be/([A-Za-z0-9_-]{11})",
        r"/live/([A-Za-z0-9_-]{11})",
        r"/shorts/([A-Za-z0-9_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None

def get_transcript(video_id: str):
    url = f"https://www.youtube.com/watch?v={video_id}"
    ydl_opts = {
        'skip_download': True,
        'writesubtitles': True,
        'writeautomaticsub': True,
        'subtitleslangs': ['en'],
        'subtitlesformat': 'json3',
        'quiet': True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        subtitles = info.get('subtitles') or {}
        auto_captions = info.get('automatic_captions') or {}
        en_subs = subtitles.get('en') or auto_captions.get('en', [])

        for sub in en_subs:
            if sub['ext'] == 'json3':
                data = requests.get(sub['url']).json()
                transcript = " ".join(
                    event['segs'][0]['utf8']
                    for event in data.get('events', [])
                    if event.get('segs')
                )
                return transcript
    return None

def build_chain(transcript: str):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([transcript])

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(chunks, embeddings)
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    llm = HuggingFaceEndpoint(
        repo_id="Qwen/Qwen2.5-7B-Instruct",
        task="text-generation",
        huggingfacehub_api_token=hf_token
    )
    model = ChatHuggingFace(llm=llm, temperature=0.2)

    prompt = PromptTemplate(
        template="""You are a helpful assistant.
Answer ONLY from the provided transcript context.
If the context is insufficient, say you don't know.

Context:
{context}

Question: {question}
""",
        input_variables=["context", "question"]
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        RunnableParallel({
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        })
        | prompt
        | model
        | StrOutputParser()
    )
    return chain

youtube_url = st.text_input("YouTube Video URL", placeholder="https://www.youtube.com/watch?v=...")
load_clicked = st.button("Load Video", type="primary", use_container_width=True)

if load_clicked:
    if not youtube_url.strip():
        st.error("Please enter a YouTube URL.")
    else:
        video_id = extract_video_id(youtube_url.strip())
        if not video_id:
            st.error("Could not extract video ID. Please check the URL.")
        else:
            with st.spinner("Fetching transcript and building knowledge base..."):
                try:
                    transcript = get_transcript(video_id)

                    if not transcript:
                        st.error("No English subtitles found for this video.")
                    else:
                        chain = build_chain(transcript)
                        st.session_state.chain = chain
                        st.session_state.video_id = video_id
                        st.session_state.chat_history = []
                        st.session_state.video_loaded = True
                        st.success(f"Video loaded successfully. {len(transcript.split())} words indexed.")

                except Exception as e:
                    st.error(f"An error occurred: {e}")

if st.session_state.get("video_loaded"):
    st.video(f"https://www.youtube.com/watch?v={st.session_state.video_id}")
    st.divider()
    st.subheader("Chat")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_question = st.chat_input("Ask a question about the video...")

    if user_question:
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Generating response..."):
                answer = st.session_state.chain.invoke(user_question)
                st.markdown(answer)

        st.session_state.chat_history.append({"role": "assistant", "content": answer})
