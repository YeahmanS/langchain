from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict
from dotenv import load_dotenv

load_dotenv()

class Person(TypedDict) :
    name : str
    age : float
    mobileNumber : int
    hobbies : list[str]

model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

structured_model = model.with_structured_output(Person) # type: ignore

response = structured_model.invoke("Generate random person from africa")

print(response)

