
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import config

class VectorStoreRetriever:
    def __init__(self):
        self.vectorstore=None
        self.retriever=None
        self.embeddings=None

    def load_vectorstore(self):
        self.embeddings=HuggingFaceEmbeddings(
            model_name=config.embedding_model,
            model_kwargs={'device':'cpu'}
        )

        self.vectorstore=Chroma(
            persist_directory=str(config.vectorstore_dir),
            embedding_function=self.embeddings,
            collection_name=config.chroma_collection
        )
        
        self.retriever= self.vectorstore.as_retriever(
            search_type='similarity',
            search_kwargs={'k': config.top_k}
        )

        print(f' retriever loaded with {config.top_k}')
        return self.retriever

        