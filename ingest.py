import os
import sys

sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader


from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

import config
class ingestion:

    def __init__(self):
        self.raw_docs=None
        self.vectorstore=None
        self.chunks=None


    def ingest_documents(self):
        print(' RAG documents ingestion')

        print(f' loading the pdfs from {config.data_dir}')
        loader= DirectoryLoader(
            str(config.data_dir),
            glob="**/*.pdf",
            loader_cls=PyPDFLoader
        )

        self.raw_docs=loader.load()

        if not self.raw_docs:
            print('no pdf found add pdfs files to data/raw folder')
            return

        print(f' loaded {len(self.raw_docs)} pages from pdfs\n')

        splitter=RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=['\n\n','\n','','.',' ',]
        )

        self.chunks=splitter.split_documents(self.raw_docs)
        print(f' created {len(self.chunks)} chunks\n')


        print('embedding models')
        embeddings=HuggingFaceEmbeddings(
            model_name=config.embedding_model,
            model_kwargs={'device':"cpu"}
        )

        print('embedding model loaded')
        print(f' storing vectors to the chromadb')

        config.vectorstore_dir.mkdir(parents=True,exist_ok=True)

        self.vectorstore= Chroma.from_documents(
            documents=self.chunks,
            embedding=embeddings,
            persist_directory=str(config.vectorstore_dir),
            collection_name=config.chroma_collection
        )
        self.vectorstore.persist()

        print(f'{len(self.chunks)} chunks indexed into chromadb')
        print(f' loacation {config.vectorstore_dir}\n')



if __name__ =='__main__':
    ingestor=ingestion()
    ingestor.ingest_documents()

