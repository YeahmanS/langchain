from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain.schema.runnable import RunnableLambda, RunnableSequence , RunnablePassthrough , RunnableParallel

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

def word(text):
    return len(text.split())

game_setting = "It is a vampire world and player is in the middle of dense forrest"

prompt = PromptTemplate(
    template="""Supposed you are narrator of game simulation which respond according to user's input for this 
    game player is in the following setting \n {game_setting}\n and player respond with following instructions {instruction} """,
    input_variables=['instruction'],
    partial_variables= {'game_setting': game_setting}
)

promptMain = PromptTemplate(
    template = "Generate a joke on the following topic \n {topic}",
    input_variables=['topic']
)

promptExplain = PromptTemplate(
    template = "Explain the following joke \n {joke}",
    input_variables=['joke']
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'joke' : RunnablePassthrough(),
    'explaination': RunnableSequence(promptMain,model,parser) ,
    'length':RunnableLambda(word)
    })

joke_chain = RunnableSequence(promptMain,model,parser)

chain = RunnableSequence(joke_chain,parallel_chain)

print(chain.invoke({'topic':'job'}))