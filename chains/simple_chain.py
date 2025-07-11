from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

parser = StrOutputParser()

template = PromptTemplate(
    template="write 5 interesting facts about {topic}",
    input_variables=["topic"]
)

chain = template | model | parser 

print(chain.invoke({"topic" : "paris"}))

chain.get_graph().print_ascii()
