# Topic -> LLM -> [Detailed Summary] -> LLM -> 5 Lines string output

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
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

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser 

result = chain.invoke({"topic" : "Dead internet theory"})

print(result)