from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

template = PromptTemplate(
    template = "Generate detailed report on the following topic {topic}",
    input_variables=["topic"]
)

template2 = PromptTemplate(
    template = "generate short summary of important point from the following {text}",
    input_variables=['text']
) 

parser = StrOutputParser()

chain = template | model | parser | template2 | model | parser

print(chain.invoke({'topic':"Machine Learning"}))
