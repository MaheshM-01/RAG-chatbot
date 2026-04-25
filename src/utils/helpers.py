from pathlib import Path

def get_all_pdf(directory: str)-> list[str]:
    pdf_dir=Path(directory)
    pdfs=list(pdf_dir.glob("**/*.pdf"))
    if not pdfs:
        print(f' not pdfs found in {directory}')
    return [str(p) for p in pdfs]

def format_docs(docs)-> str:
    """
    Join a list of LangChain Documents into a single context string.
    Used in the RAG chain to format retrieved chunks.
    """
    return"\n\n".join(doc.page_content for doc in docs)

def print_retrieval_debugs(docs)-> None:
    print(f'\n retrived {len(docs)} chunks:\n')
    for i , doc in enumerate(docs):
        print(f' chunk {i+1}')
        print(doc.page_content[:300])
        print(f'source: {doc.metadata.get("source","N/A")}')
        print(f' pages {doc.metadata.get("page","N/A")}\n')
        
