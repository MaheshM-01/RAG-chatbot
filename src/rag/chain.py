import sys
import os
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import config
from langchain_groq import ChatGroq

from langchain_groq import ChatGroq
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from src.rag.retriever import VectorStoreRetriever
from src.rag.prompts import get_rag_prompt
from src.utils.helpers import format_docs

class RAGChain:
    @staticmethod
    def build_rag_chain():
        print('Building RAG chain with Groq LLM...')
        
        retriever_obj = VectorStoreRetriever()
        retriever = retriever_obj.load_vectorstore()
        
        llm = ChatGroq(
            model=config.llm_model,
            temperature=config.llm_temp,
            groq_api_key=config.groq_api_key
        )

        prompt = get_rag_prompt()

        chain = (
            {
                "context": retriever | format_docs,
                "question": RunnablePassthrough()
            }
            | prompt
            | llm
            | StrOutputParser()
        )

        return chain
        

