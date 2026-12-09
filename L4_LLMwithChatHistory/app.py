from langchain_core.messages import AIMessage,HumanMessage
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()


# Store session details
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "store" not in st.session_state:
    st.session_state.store = {}

def get_session_history(session_id : str) -> InMemoryChatMessageHistory:
    if session_id not in st.session_state.store:
        st.session_state.store[session_id] = InMemoryChatMessageHistory()
    return st.session_state.store[session_id]

def generateResponse():
    prompt = ChatPromptTemplate.from_messages([
        ("system","""You are a helpful assistant for a bakery online delivery app called Sim's Bakery . 
            Please answer the query in 10-20 words only
            If the query is not related to bakery
            answer with something more appropriate and crispy without answering the query
            """),
        MessagesPlaceholder(variable_name="history"),
        ("human","{query}")
    ])
    
    llm = ChatGroq(model="openai/gpt-oss-20b")
    parser = StrOutputParser()
    chain = prompt | llm | parser

    # chaining history
    llm_with_history = RunnableWithMessageHistory(
    chain, 
    get_session_history,
    input_messages_key="query",
    history_messages_key="history")

    return llm_with_history

# Streamlit config
st.title("Sim's Bakery HelpDesk 🍰",text_alignment="center")
st.set_page_config(page_title="Sim's Bakery", page_icon="🍰")

session_id = st.text_input("Hi What is your name?").strip()
if query := st.chat_input(f"Hi {session_id}, How can I help you?"):
    output = generateResponse().invoke({"query":query},config={"configurable": {"session_id": session_id}})
    for msg in st.session_state.store[session_id].messages:
        if isinstance(msg,HumanMessage):
            with st.chat_message("user"):
                st.markdown(msg.content)
        if isinstance(msg,AIMessage):
            with st.chat_message("assistant"):
                st.markdown(msg.content)