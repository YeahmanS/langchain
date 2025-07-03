from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import load_prompt
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

template = load_prompt("template.json")

chain = template | model

response = chain.invoke({"length": "short" ,"animal": "capybara" })

print(response.content)