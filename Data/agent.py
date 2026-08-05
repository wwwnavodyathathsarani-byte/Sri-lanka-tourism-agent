import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY missing in .env file")


base_url = "https://openrouter.ai/api/v1" if api_key.startswith("sk-or-") else None


llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    api_key=api_key,
    base_url=base_url
)


embeddings = OpenAIEmbeddings(
    api_key=api_key,
    base_url=base_url
)


vectorstore = Chroma(
    persist_directory="vectorstore",
    embedding_function=embeddings
)


retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)


prompt = PromptTemplate(
    template="""
You are a Sri Lanka Tourism AI Assistant.

Use the following context to answer the question.

Context:
{context}

Question:
{question}

Answer:
""",
    input_variables=["context", "question"]
)


def get_rag_agent():

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={
            "prompt": prompt
        }
    )

    return qa