from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain.output_parsers import StructuredOutputParser, ResponseSchema
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

schema = [
    ResponseSchema(name='fact_1',description="Fact 1 about the topic"),
    ResponseSchema(name='fact_2',description="Fact 2 about the topic"),
    ResponseSchema(name='fact_3',description="Fact 3 about the topic")

    ]

parser = StructuredOutputParser.from_response_schemas(schema)

template = PromptTemplate(
    template = "Give me information of {topic}, /n {format_instruction}",
    input_variables= ["topic"],
    partial_variables= {"format_instruction":parser.get_format_instructions()}
    )
    

prompt = template.invoke({"topic":"octopus"})

result = model.invoke(prompt)

final_result = parser.parse(result.content) # type: ignore

print(final_result)

chain = template | model | parser 

response = chain.invoke({"topic" : "gold fish"})

print(response)

