# Topic -> LLM -> [Detailed Summary] -> LLM -> 5 Lines string output

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# Detailed Summary

template1 = PromptTemplate(
    template = "Write detailed report on {topic}",
    input_variables=["topic"]
)

template2 = PromptTemplate(
    template = "Write 5 lines summary from the following text /n {text}",
    input_variables=["text"]
)

prompt1 = template1.invoke({"topic":"Dead Internet Theory"})

response1 = model.invoke(prompt1)

prompt2 = template2.invoke({"text":response1.content})

response2 = model.invoke(prompt2)

print(response2.content)