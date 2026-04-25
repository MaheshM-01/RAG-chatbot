import sys
import os

sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import streamlit as st
from src.rag.chain import RAGChain


import config

st.set_page_config(
    page_title=config.app_title,
    page_icon="🤖",
    layout='centered',
    initial_sidebar_state='collapsed'
)

# Premium UI CSS
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stChatMessage {
        border-radius: 15px;
        padding: 15px;
        margin-bottom: 10px;
        border: 1px solid #30363d;
    }
    .stChatMessage[data-testimonial="user"] {
        background-color: #161b22;
    }
    .stChatMessage[data-testimonial="assistant"] {
        background-color: #21262d;
    }
    h1 {
        color: #58a6ff;
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
    }
    .stCaption {
        color: #8b949e;
    }
    .stDivider {
        border-bottom: 1px solid #30363d;
    }
    /* Smooth animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .stChatMessage {
        animation: fadeIn 0.5s ease-out;
    }
    </style>
""", unsafe_allow_html=True)

#header
st.title("Machine Learning Assistant")
st.caption(
    'Ask anything about Machine Learning - '
    'Powered by Groq + ChromaDB + LangChain'
)
st.divider()

@st.cache_resource(show_spinner='Loading AI models...')
def get_chain():
    return RAGChain.build_rag_chain()

rag_chain = get_chain()

with st.sidebar:
    st.markdown('### ⚙️ Settings')
    st.info(f'**Model:** {config.llm_model}')
    st.info(f'**Top-K Chunks:** {config.top_k}')
    
    st.divider()
    st.markdown('### 📊 Knowledge Base')
    # Check if vectorstore exists
    if config.vectorstore_dir.exists():
        st.success('✅ Vector Store: Loaded')
    else:
        st.warning('⚠️ Vector Store: Not Found')
        
    if st.button('🗑️ Clear Chat'):
        st.session_state.messages =[]
        st.rerun()

if 'messages' not in st.session_state:
    st.session_state.messages=[]
    st.session_state.messages.append({
        "role": "assistant",
        "content": (
            "hi ! iam ur machine learning assistant"
            'ask me anything from the machine learning documents'
        )
    }
    )
for msg in st.session_state.messages:
    with st.chat_message(msg['role']):
        st.markdown(msg['content'])


if user_input:=st.chat_input('ask a question about machine learning'):

    st.session_state.messages.append({'role':'user','content': user_input})
    with st.chat_message('user'):
        st.markdown(user_input)
    
    with st.chat_message('assistant'):
        with st.spinner('thinking'):
            try:
                response = rag_chain.invoke(user_input)
                st.markdown(response)
                st.session_state.messages.append({
                    'role': "assistant",
                    'content': response
                })
            except Exception as e:
                err =f' error : {str(e)}'
                st.error(err)
                