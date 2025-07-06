from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

#JSON SCHEMA IS NOT SUPPORTED FOR GOOGLE APIS SO HERE I SHOULD USE OPEN AI OR PYDANTIC MODELS

json_schema ={
    "title": "scientist",
    "type": "object",
    "properties": {
        "name": {
            "type": "string",
            "description": "Name of some famous scientist"
        },
        "date_of_birth": {
            "type": "string",
            "format": "date-time",
            "description": "Their date of birth"
        },
        "field_of_study": {
            "type": "string",
            "description": "Their main field of study"
        },
        "Findings": {
            "type": "array",
            "items": {"type": "string"},
            "description": "List of their findings, famous research, or any contribution they are famous for"
        }
    },
    "required": ["name", "date_of_birth", "field_of_study", "Findings"]
}


struct_model = model.with_structured_output(json_schema)

print(struct_model.invoke("french scientist"))