from langchain_community.document_loaders import PyPDFLoader, TextLoader
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore


def getVectorStore() -> InMemoryVectorStore:
    path = Path.cwd() / "data"
    documentsList = []
    chunks = []

    #Leer todos los archivos MD en la carpeta "data"
    for file in path.glob("*.md"):
        loader = TextLoader(str(file), encoding="utf-8")
        documentsList.extend(loader.load())


    #Chunking the documents into smaller pieces
    # print(f"Actual Data:\n{documents[0].page_content}\n")
    # print(f"Document Name: {file.name}\n")
    # print(f"Meta Data:\n{documents[0].metadata}\n")

    #print(documentsList)

    #Embeddings
    embeddingsOllama = OllamaEmbeddings(model="mxbai-embed-large")

    vector_store = InMemoryVectorStore(embedding=embeddingsOllama)



    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=50,separators=["\n\n", "\n", ". ", " ", ""])

    chunks = text_splitter.split_documents(documentsList)
    for i, c in enumerate(chunks):
        print(f"--- chunk {i} ---")
        print(c.page_content)
        
    vector_store.add_documents(documents=chunks)

    print(f"Vector Store Type: {type(vector_store)}")

    return vector_store
    # print(f"Actual Data:\n{chunks[1]}\n")
    # similar_docs = vector_store.similarity_search("Cual es el linkedin de thais?")

    # print(f"Similar Docs:\n{similar_docs[0].page_content}\n")


