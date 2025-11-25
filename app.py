import chainlit as cl
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import os

os.environ["GRPC_VERBOSITY"] = "NONE"
# Load environment variables
load_dotenv()

# Load PDF document
loader = PyPDFLoader("adab copy.pdf")
pages = loader.load_and_split()

# Convert pages to LangChain Documents
documentTXT = [Document(page_content=page.page_content) for page in pages]

# Initialize text splitter
text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=250)
splits = text_splitter.split_documents(documentTXT)

# Create vector store using Chroma and OpenAI embeddings
vectorstore = Chroma.from_documents(documents=splits, embedding=OpenAIEmbeddings())
retriever = vectorstore.as_retriever()

# Define prompt template
prompt = ChatPromptTemplate.from_messages([
    ("human", "You are an assistant for question-answering tasks. "
              "You can only make conversations based on the retrieved context. "
              "If a response cannot be formed strictly using the context, "
              "politely say you don’t have knowledge about that topic."
              "Use three sentences maximum and keep the answer concise."
              "Question: {question}"
              "Context: {context}"
              "Answer:")
])

# Format documents into a single string
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# Initialize LLM (using GPT-4o-mini)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=os.getenv("OPENAI_API_KEY"))

# Create RAG chain
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# Chainlit integration
@cl.on_message
async def main(message: cl.Message):
    # Extract the text content from the Message object
    user_input = message.content

    # Debug log to check the type and value of the input
    print(f"User input type: {type(user_input)}, value: {user_input}")

    # Ensure the input is a string
    if not isinstance(user_input, str):
        raise ValueError("Expected a string input, but got something else.")

    # Run the RAG chain with the user's question
    response = rag_chain.invoke(user_input)

    # Send the response back to the Chainlit interface
    await cl.Message(
        content=response,
    ).send()