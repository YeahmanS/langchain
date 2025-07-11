from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain.schema.runnable import RunnableSequence, RunnableParallel
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-2.0-flash')

promptTweet = PromptTemplate(
    template = "Generate a tweet on the following topic \n {topic}",
    input_variables=['topic']
)

promptLinkedin = PromptTemplate(
    template = "Generate a linkedIn on the following topic \n {topic}",
    input_variables=['topic']
)

parser = StrOutputParser()

chain = RunnableParallel({
    'Twitter' : RunnableSequence(promptTweet,model,parser),
    'LinkedIn' : RunnableSequence(promptLinkedin,model,parser)
    })

result = chain.invoke({'topic':'Langchain'})

print(result)