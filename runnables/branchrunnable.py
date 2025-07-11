from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain.schema.runnable import RunnableLambda, RunnableSequence , RunnablePassthrough , RunnableBranch

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

def word(text):
    return len(text.split())

game_setting = "It is a vampire world and player is in the middle of dense forrest"
sample_response = """

response : YOU WAKE UP IN A FOREST

user : climb a Tree

response : YOU CLIMB A TREE. \n MORE FOREST. 
"""

prompt = PromptTemplate(
    template="""Supposed you are narrator of game simulation which respond according to user's input for this 
    game player is in the following setting \n {game_setting}\n and player respond with following instructions {user_instruction} \n 
    take following scenario as example {sample_response}""",
    input_variables=['user_instruction'],
    partial_variables= {'game_setting': game_setting , 'sample_response': sample_response}
)

parser = StrOutputParser()

promptGreater = PromptTemplate(template="Ain't reading all that",input_variables=[])

input_template =  PromptTemplate(template="{instruction} ",input_variables=['instruction'])


branch_chain = RunnableBranch(
    ( lambda x: len(x['instruction'].split())<=20 , RunnableSequence(prompt,model,parser)), # type: ignore
    ( lambda x: len(x['instruction'].split())>20 , RunnableSequence(promptGreater,parser)), # type: ignore
    RunnablePassthrough()
)



chain = input_template | parser | branch_chain

respond = chain.invoke({'instruction':"move forward"})

print(respond)