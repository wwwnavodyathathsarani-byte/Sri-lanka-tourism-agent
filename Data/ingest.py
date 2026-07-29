import os
from dotenv import load_dotenv

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma


# Load .env file from project root
load_dotenv(
    os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        ".env"
    )
)


# Current Data folder
DATA_PATH = os.path.dirname(os.path.abspath(__file__))

VECTOR_PATH = os.path.join(
    DATA_PATH,
    "vectorstore"
)


print("Loading documents from:", DATA_PATH)


# Load txt files
loader = DirectoryLoader(
    DATA_PATH,
    glob="*.txt",
    loader_cls=TextLoader
)

documents = loader.load()

print("Documents loaded:", len(documents))


# Split documents into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print("Chunks created:", len(chunks))


# Create embeddings
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)


# Create Chroma vector database
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=VECTOR_PATH
)

print("Vectorstore created successfully!")

