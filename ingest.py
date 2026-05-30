import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

# Prevent library warning if both keys are set
if os.getenv("GOOGLE_API_KEY") and os.getenv("GEMINI_API_KEY"):
    os.environ.pop("GEMINI_API_KEY", None)

DATA_PATH = "data/"
DB_PATH = "vectordb/"

def load_documents():
    documents = []
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
        return documents
        
    for file in os.listdir(DATA_PATH):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(DATA_PATH, file))
            documents.extend(loader.load())
        elif file.endswith(".txt"):
            loader = TextLoader(os.path.join(DATA_PATH, file))
            documents.extend(loader.load())
    return documents

def main():
    docs = load_documents()
    
    if not docs:
        print(f"No documents found in {DATA_PATH}. Please add some .pdf or .txt files.")
        return

    print(f"Loaded {len(docs)} document pages/files.")

    splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    texts = splitter.split_documents(docs)

    print(f"Created {len(texts)} text chunks.")

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2")

    print("Creating embeddings and saving to VectorDB...")
    db = FAISS.from_documents(texts, embeddings)
    db.save_local(DB_PATH)

    print("✅ Documents embedded and stored in 'vectordb/'!")

if __name__ == "__main__":
    main()
