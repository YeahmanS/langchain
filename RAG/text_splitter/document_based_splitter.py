from langchain.text_splitter import RecursiveCharacterTextSplitter, Language

text = """
# Retrieval Augmented Generation

RAG is a technique that combines information retrieval with language generation, where a model retrieves relevant documents from a knowledge base and then uses them as context to generate accurate and grounded response 

## Benefit of using RAG

- use of up-to-date information
- better privacy 
- no limit of document size we can use larger documents than allowed in LLM context 

# Components of RAG

- Document loaders
- Text splitters
- Vector databases
- Retrievers
"""

splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.MARKDOWN,
    chunk_size=250,
    chunk_overlap = 0
)

chunks = splitter.split_text(text)

[print(chunk + "\nEOL\n") for chunk in chunks ]