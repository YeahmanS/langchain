from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from fastapi import FastAPI
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from enum import Enum

app = FastAPI()

load_dotenv()

origins = [
    '*'
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


model = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature = 0.0)

class SummaryLength(str ,Enum):
    small = "small"
    medium = "medium"
    large = "large"

class AvailableAnimals(str,Enum):
    cat = "cat"
    dog = "dog"

class UserInput(BaseModel):
    animal: AvailableAnimals
    length: SummaryLength

template = PromptTemplate.from_template("Write {length} summary on {animal}")


@app.post("/animals")
async def animals(request: UserInput):
    prompt = template.invoke({"length" : request.length ,"animal" : request.animal})
    response = model.invoke(prompt)
    return {"data": response.content }
