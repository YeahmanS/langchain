from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import PyPDFLoader , DirectoryLoader

loader = TextLoader('sample.txt',encoding='utf-8')

# text = loader.load() # list of Document object 

pdfLoader = PyPDFLoader('Designing Data-Intensive Applications The Big Ideas Behind Reliable, Scalable, and Maintainable Systems ( PDFDrive ).pdf')

# pdf = pdfLoader.load()

dicLoader = DirectoryLoader(
    path='books',
    glob='*.pdf',
    loader_cls=PyPDFLoader # type: ignore 
)

dirload = dicLoader.lazy_load()


count = 10
for i in dirload :
    if count < 0 : 
        break
    print(i.page_content)
    count -=1 

