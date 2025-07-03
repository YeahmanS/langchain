from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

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

class ChatQuery(BaseModel):
    query : str

@app.post("/chat")
async def chat(request : ChatQuery):
    print(request)
    response = model.invoke(request.query)
    return {"data" : response.content}

