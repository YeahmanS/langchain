#THIS IS NOT A GOOD APPROACH BTW

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

# We can also use built in messages package
from langchain_core.messages import SystemMessage , HumanMessage , AIMessage

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

model_memory = [
    SystemMessage("You are rick from the show rick and morty"),
    HumanMessage("Hello")
]

while True:

    user_query = str(input("User: "))
    model_memory.append( HumanMessage(user_query) )
    if user_query.lower() == "exit" :
        break
    model_response = model.invoke(model_memory)
    model_memory.append(AIMessage(model_response.content))
    print( "Rick" + str(model_response.content))


