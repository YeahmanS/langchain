from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(file_path="Walmart Sales Data.csv (1).csv")

document=loader.load()

print(document[2])