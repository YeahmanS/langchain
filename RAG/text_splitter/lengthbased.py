from langchain.text_splitter import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader('HireMonkey Description.pdf')

docs = loader.load()

splitter = CharacterTextSplitter(
    chunk_size=250,
    chunk_overlap=50,
    separator=''
)

result = splitter.split_documents(docs)

print(type(result))

for results in result:
    print(results.page_content)
    print("--"*10)