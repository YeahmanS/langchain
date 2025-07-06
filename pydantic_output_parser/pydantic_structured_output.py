from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv 
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

class Person(BaseModel) : 
    name : str
    age : int = Field(gt=18)

parser = PydanticOutputParser(pydantic_object=Person)

template = PromptTemplate(
    template = "generate random person from this {country} , {format_instructions}",
    input_variables=["country"],
    partial_variables={"format_instructions": parser.get_format_instructions() }
)

chain = template | model | parser 

print(chain.invoke({"country":"germany"}))