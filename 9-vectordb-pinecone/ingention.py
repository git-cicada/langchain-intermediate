"""
Install these packages first.
pipenv install langchain-openai langchain-pinecone langchain-hub

This excerise is about using Pinecone as a vector database with LangChain. We will store a Medium Blog Post in Pinecone db.

This file will take a medioum blog, convert to chunks and store it into vector database (Pinecone).
"""
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
import os

if __name__ == "__main__":
    # Load environment variables from .env file
    load_dotenv()
    index_name = os.getenv('INDEX_NAME')  # Replace with your Pinecone index name
    open_ai_key = os.getenv('OPENAI_API_KEY')  # Replace with your OpenAI API key

    # Load the text document
    loader = TextLoader("/Users/chinmaymac/GitHub/langchain-intermediate/9-vectordb-pinecone/medoumblog1.txt")
    documents = loader.load()

    # Split the text into chunks
    text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=0)
    docs = text_splitter.split_documents(documents)

    print(f"✅ Loaded {len(documents)} documents and split into {len(docs)} chunks.")
    # print(docs[1])

    # Create embeddings for the chunks model="text-embedding-3-large"
    embeddings = OpenAIEmbeddings(openai_api_key=open_ai_key)

    #Ingesting the chunks into Pinecone vector store
    print("Ingensting..")
    vector_store = PineconeVectorStore(embedding=embeddings, index_name=index_name)

    # # Add the chunks to the Pinecone vector store
    vector_store.add_documents(docs)
    print("Ingention finished.")

    # print("✅ Documents have been added to Pinecone vector store.")