from langchain_community.retrievers import WikipediaRetriever


retriever = WikipediaRetriever(top_k_results=2, lang="en") #type: ignore

query = "real life application of game theory"

docs=retriever.invoke(query)

[print(f" Title: {doc.metadata['title']} \n Summary : {doc.metadata['summary']} ") for doc in docs]