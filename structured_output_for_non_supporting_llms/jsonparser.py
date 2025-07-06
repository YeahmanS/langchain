from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

parser = JsonOutputParser()

template = PromptTemplate(
    template = "Give me information of person from fictional country , /n {format_instruction}",
    input_variables= [],
    partial_variables= {"format_instruction":parser.get_format_instructions()}
    )
    


prompt = template.format()

print(prompt)

print(model.invoke(prompt))