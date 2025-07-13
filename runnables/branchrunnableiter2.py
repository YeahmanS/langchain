#this was chatgpt 

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain.schema.runnable import RunnableLambda, RunnableSequence, RunnablePassthrough, RunnableBranch

load_dotenv()

# Model
model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")
parser = StrOutputParser()

# Game setting and example
game_setting = "It is a vampire world and player is in the middle of dense forest"
sample_response = """
response : YOU WAKE UP IN A FOREST

user : climb a Tree

response : YOU CLIMB A TREE. \n MORE FOREST. 
"""

# Full prompt for shorter input
main_prompt = PromptTemplate(
    template="""Suppose you are narrator of a game simulation which responds to user's input.
    The player is in the following setting: \n{game_setting}\n
    The player says: {user_instruction}\n
    Here's a sample format to follow: \n{sample_response}""",
    input_variables=['user_instruction'],
    partial_variables={'game_setting': game_setting, 'sample_response': sample_response}
)

# Fallback for long input
long_input_prompt = PromptTemplate(template="Ain't reading all that", input_variables=[])

# Input mapping: extracts user_instruction from instruction
input_template = PromptTemplate(template="{instruction}", input_variables=['instruction'])

# Branching logic
branch_chain = RunnableBranch(
    (
        lambda x: len(x['instruction'].split()) <= 20, # type: ignore
        RunnableSequence(main_prompt, model, parser)
    ),
    (
        lambda x: len(x['instruction'].split()) > 20, # type: ignore
        RunnableSequence(long_input_prompt, parser)
    ),
    RunnablePassthrough()
)

# Full chain
chain = input_template | parser | branch_chain

# Run it
respond = chain.invoke({'instruction': "move forward"})
print(respond)
