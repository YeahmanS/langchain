from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from pydantic import BaseModel , EmailStr , Field

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash",temperature = 2.0)

class Person(BaseModel) :
    name : str
    age : float | None = None
    PhoneNumber : int = Field(ge=0000000000,le=9999999999)
    email : EmailStr

person = Person(name="Yaman",age=18.0,PhoneNumber=1234567890,email="yaman@gmail.com")

json_person = person.model_dump_json()

print(json_person)

structured_model = model.with_structured_output(Person)

print(structured_model.invoke("Generate a real person information from mumbai"))



