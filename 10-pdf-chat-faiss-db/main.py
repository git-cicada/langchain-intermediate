"""
How to Load PDF in LangChain: https://python.langchain.com/docs/how_to/document_loader_pdf/
Facebook AI Similarity Search (FAISS): https://python.langchain.com/docs/integrations/vectorstores/faiss/
FAISS Doc:  https://faiss.ai/

pipend install langchain-openai langchain-community langchainhub faiss-cpu pypdf

NOTE: One good thing about FAISS is thet even we have a large vector, Faiss convert it into an object that fits to our RAM.
"""
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain import hub
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain

if __name__ == "__main__":
    # Load environment variables from .env file
    load_dotenv()
    open_ai_key = os.getenv('OPENAI_API_KEY')
    # Define the path to the PDF file
    pdf_file_path = "/Users/chinmaymac/GitHub/langchain-intermediate/10-pdf-chat-faiss-db/2210.03629v3.pdf"

    # Load the PDF document
    loader = PyPDFLoader(pdf_file_path)
    documents = loader.load()

    # Print the number of pages loaded and the first page content
    print(f"Number of pages loaded: {len(documents)}")
    print(f"First page content: {documents[0].page_content[:100]}...")  # Display first 100 characters of the first page content

    # Curently we dont have control over chunk size so we will use simialr text splitting and define the size there
    # Split the text into chunks
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=50, separator="\n")
    docs = text_splitter.split_documents(documents)

    print(f"✅ Loaded {len(documents)} documents and split into {len(docs)} chunks.")
    # print(docs[1])

    embeddings = OpenAIEmbeddings(openai_api_key=open_ai_key)
    vector_store = FAISS.from_documents(docs, embeddings) #This will be stored in our RAM
    #To persist the vector store to disk
    vector_store.save_local("faiss_vector_store_react")  # Save the vector store to disk
    print("✅ Documents have been added to FAISS vector store.")

    # To load the vector store from disk
    loaded_vector_store = FAISS.load_local("faiss_vector_store_react", embeddings, allow_dangerous_deserialization=True) # This flag is to address some security vunerability during depickling
    print("✅ Loaded vector store from disk.")

    # Retrieval System
    llm = ChatOpenAI(
        model="gpt-5",
        temperature=0,
        openai_api_key=os.getenv('OPENAI_API_KEY')
    )

    retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
    # Takes list of documents and formats everything into a single prompt and passes it to the LLM
    combine_documents_chain = create_stuff_documents_chain(llm, retrieval_qa_chat_prompt)
    # Run the combined doc chain with the vector store
    retrieval_chain = create_retrieval_chain(
        retriever=loaded_vector_store.as_retriever(),
        combine_docs_chain=combine_documents_chain
    )

    query = "How beneficial is the use of ReACT promptingc in the context of the document?"
    result = retrieval_chain.invoke(input={"input": query})
    # print("Retrieval Chain Result:")
    # print(result['context'])
    print()
    print("Answer:")
    print(result['answer'])