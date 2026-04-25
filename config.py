import os
from dotenv import load_dotenv

from pathlib import Path
load_dotenv()

base_dir =Path(__file__).parent
data_dir=base_dir/'data'/'raw'
vectorstore_dir=base_dir/'vectorstore'/'chroma_db'

#embeddings model
embedding_model='all-MiniLM-L6-v2'

# llm api key
groq_api_key=os.getenv('groq_api_key')

#llm model 
llm_model='llama-3.1-8b-instant'
llm_temp=0.2

#chunks details
chunk_size=1000
chunk_overlap=200

#retriever settings
top_k=5
similarity_threshold=0.7

#chroma db settings
chroma_collection='rag_chatbot_docs'

# app configs
app_title=os.getenv('app_title','machine learning assistant')
