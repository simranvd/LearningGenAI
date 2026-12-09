from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
import streamlit as st
from langchain_groq import ChatGroq
import os

load_dotenv()

# Model Generation
def generateModel(usage):
    llm = ChatGroq(model="openai/gpt-oss-20b")
    if usage==1:
        prompt = ChatPromptTemplate.from_messages([
            SystemMessage("You are a helpful translator please translate the question in hindi"),
            ("human","{question}") ])
    else:
        prompt = ChatPromptTemplate.from_template("""
        Answer the question below as a chatbot in 200 words
        Question: {question} """)

    chain = prompt | llm
    return chain

# Set page details and options
st.set_page_config(page_title="GROQ Model",page_icon="🦜")
st.title("GROQ Model using langchain 🦜",text_alignment="center")

options = ["English to Hindi Translator","Search Engine"]
selected_option = st.pills("Select options:", options, selection_mode="single",width="stretch",default=options[0])

# If Translator selected 
if selected_option == "English to Hindi Translator":
    input = st.chat_input("Translate English to hindi",submit_mode="disable")
    chain1 = generateModel(1)
    if input:
        output1 = chain1.invoke({"question":input})
        st.write(f"User: {input}")
        st.write(f"Chatbot: {output1.content}")

# If Search Selected
if selected_option == "Search Engine":
    chain1 = generateModel(2)
    input = st.chat_input("Tell me about Machine Learning")
    if input:
        st.write(f"User: {input}")
        output1 = chain1.invoke({"question":input})
        st.write(f"Chatbot: {output1.content}")