from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate

# We can also use built in messages package
from langchain_core.messages import SystemMessage , HumanMessage , AIMessage

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

chat_template = ChatPromptTemplate([
    ('system',"You are {character} from rick and morty show")
    ])

prompt = chat_template.invoke({"character" : "morty"})



model_memory = prompt.to_messages()

while True:

    user_query = str(input("User: "))
    model_memory.append( HumanMessage(user_query) )
    if user_query.lower() == "exit" :
        break
    model_response = model.invoke(model_memory)
    model_memory.append(AIMessage(model_response.content))
    print(model_response.content)


