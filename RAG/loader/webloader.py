from langchain_community.document_loaders import WebBaseLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

parser = StrOutputParser()

template = PromptTemplate(
    template = " from the following job description i extracted from webpage generate resume for me \n {job_description}" ,
    input_variables=['job_description']
)


url = 'https://www.google.com/about/careers/applications/jobs/results/73675009016373958-software-engineering-intern-summer-2026'
url2 = 'https://internshala.com/internship/detail/machine-learning-developer-python-internship-in-gurgaon-at-warewe-consultancy-private-limited1751975211'
url3 = "https://careers.nomura.com/Nomura/job/Mumbai-Quants-400076/1263393300/"
url4 = 'https://www.naukri.com/job-listings-index-quant-research-analyst-msci-services-mumbai-0-to-2-years-040725021004?src=jobsearchDesk&sid=17524088105864327&xp=1&px=1&nignbevent_src=jobsearchDeskGNB'
loader = WebBaseLoader(url3 , header_template={
      'USER_AGENT': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/102.0.0.0 Safari/537.36',
  })

text = loader.load()

chain = template | model | parser 

respond = chain.invoke({'job_description':text})

print(respond)