from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import load_prompt
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

template = load_prompt("template.json")

prompt = template.invoke({"length": "short" ,"animal": "cat" })

print(model.invoke(prompt).content)
