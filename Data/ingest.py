import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

# Load environment variables
load_dotenv()

# Get OpenRouter API key
openrouter_key = os.getenv("OPENROUTER_API_KEY")

if not openrouter_key:
    raise ValueError("OPENROUTER_API_KEY not found in .env file")

# Paths
DATA_PATH = "."
DB_PATH = "./vectorstore"

def create_vector_db():
    print("Loading data files...")

    loader = DirectoryLoader(
        DATA_PATH,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )

    documents = loader.load()

    if not documents:
        raise ValueError("No .txt files found in the specified directory.")

    print(f"Loaded {len(documents)} document(s).")

    print("Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks.")

    print("Creating vector database...")

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=openrouter_key,
        base_url="https://openrouter.ai/api/v1"
    )

    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_PATH
    )

    db.persist()

    print("Vector database created successfully! 🎉")

if __name__ == "__main__":
    create_vector_db()