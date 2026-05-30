import os
import warnings
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import google.generativeai as genai

# Suppress warnings from libraries
warnings.filterwarnings("ignore")
os.environ["GRPC_VERBOSITY"] = "NONE"
os.environ["GLOG_minloglevel"] = "2"

load_dotenv()

# Prevent library warning if both keys are set
if os.getenv("GOOGLE_API_KEY") and os.getenv("GEMINI_API_KEY"):
    os.environ.pop("GEMINI_API_KEY", None)

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

DB_PATH = "vectordb/"

def load_db():
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2")
    if not os.path.exists(DB_PATH):
        print(f"Error: Vector database not found at {DB_PATH}. Please run 'python ingest.py' first.")
        return None
    db = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
    return db

def ask_question(db, query):
    docs = db.similarity_search(query, k=3)

    context = "\n".join([doc.page_content for doc in docs])

    prompt = f"""
    You are a helpful AI Assistant. 
    
    Use the following pieces of retrieved context to answer the question. 
    If you don't find the answer in the context, use your general knowledge to provide a helpful response, but mention that the specific information was not in the documents.

    Context:
    {context}

    Question:
    {query}
    
    Answer:
    """

    model = genai.GenerativeModel("gemini-flash-latest")
    response = model.generate_content(prompt)

    return response.text

def main():
    db = load_db()
    if db is None:
        return

    # Colorful Startup Box
    print("\033[1;36m" + "╔" + "═" * 30 + "╗")
    print("║ \033[1;32m   RAG ASSISTANT STARTED    \033[1;36m ║")
    print("╚" + "═" * 30 + "╝" + "\033[0m")
    print("\033[1;33mType 'exit' to quit\033[0m\n")

    while True:
        query = input("\033[1;34mYou: \033[0m")

        if query.lower() == "exit":
            break
            
        if not query.strip():
            continue

        print("\033[1;37mThinking...\033[0m")
        try:
            answer = ask_question(db, query)
            print(f"\n\033[1;32mBot:\033[0m {answer} \n")
        except Exception as e:
            print(f"\033[1;31mError: {e}\033[0m")

if __name__ == "__main__":
    main()
