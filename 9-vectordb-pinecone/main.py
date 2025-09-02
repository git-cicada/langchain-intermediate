import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain import hub
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain

if __name__ == "__main__":
    load_dotenv()
    embeddings = OpenAIEmbeddings(
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        model="text-embedding-3-small"
    )
    llm = ChatOpenAI(
        model="gpt-4o",
        temperature=0,
        openai_api_key=os.getenv('OPENAI_API_KEY')
    )

    query = "How come North Korea able to do complex hacking while they dont have proper internet access and infrastructure and enginnering colleges?"
    # chain = PromptTemplate.from_template(template=query) | llm
    # result = chain.invoke(input={})
    # print(result.content)
    # print()

    # RETRIEVAL SYSTEM
    vector_store = PineconeVectorStore(embedding=embeddings, index_name=os.getenv('INDEX_NAME'))



    retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
    # Takes list of documents and formats everything into a single prompt and passes it to the LLM
    combine_documents_chain = create_stuff_documents_chain(llm, retrieval_qa_chat_prompt)
    # Run the combined doc chain with the vector store
    retrieval_chain = create_retrieval_chain(
        retriever=vector_store.as_retriever(),
        combine_docs_chain=combine_documents_chain
    )

    result = retrieval_chain.invoke(input={"input": query})
    print("Retrieval Chain Result:")
    print(result['context'])
    print()
    print("Answer:")
    print(result['answer'])
