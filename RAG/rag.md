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

## Document Loader 

**Document loaders** are component in langchain used to load data from various sources into a standardized format *(usually document object)*, which then can be used for chunking, embedding, retrieval and generation.

```{python}

Document{
    page_content = "The actual content of text",
    metadata = {"source":"filename_pdf", ....}
}

```

### Text Loaders

Text loaders is simple and popular document loader in langchain that read simple plain text `.txt` and converts them into langchain document object 

**use case**
- Ideal for loading chat logs, scraped text, transcripts, code snippets or any plain text data into langchain data 

**limitaiton**
- work only with `.txt` file

### pyPDFLoader

**PyPDLoader** is a document loader in LangChain used to load content from PDF files and convert each page into a document object 

It turn each page of pdf into a document object and returns list of them  

**limitation**
- It uses the PyPDF library under the hood which is not great for scanned PDFs or complex layouts

|USE CASE | Recommended Loaders |
|---------|---------------------|
|Simple clean PDFs | `PyPDFLoader` |
|PDFs with Table/Column | `PDFPlumberLoader`|
|Scanned PDF or Photos|`UnstructuredPDFLoader` or `AmazonTextractPDFLoader`|
|Need Layout and image data |`PyMuPDFLoader`|
|Want best structure extraction | `UnstructuredPDFLoader` |


### WebBaseLoader

WebBasedLoader is document loader in langchain which is used to load and extract content from web pages *(URLs)*

it uses beautifulSoup under the hood to parse HTML and scan visible text

**When to use**
- For blogs, News articles, or public websites where content is primarily web based and static

**Limitation**
- Doesn't handle JavaScript-heavy pages well (use **SelenuimURLLoader** for that)
- Loads only static content(what's in html not what loads after the page renders)

### CSV

CSVLoader is a document loader used to load CSV file into LangChain Document objects one per row by default

### Directory Loader 

It let us load multiple file in our application from director[folder] of files

|Glob Pattern|What it loads|
|------------|-------------|
|`**/*.txt`|All text file in all subfolder|
|`*.pdf`|All `.pdf` files in the root directory|
|`"data/*.csv"`|All .csvfiles in the data folder|
|`**/*`|All files (any type in all folders)|

`**` = **for recursive search through subfolders**


# Lazy loader 

It is used to free up memory usuage it load document on memory on demand 

## `load()`

- Eager loading basically it loads everyhting at once
- Returns a list of `Document` object
- loads all documents immediately into memory
- Best when :
  -  The number of documents is small

  - You want everything loaded upfront

## `lazy_load()`

- **lazy loading** loads on demand
- Returns A generair of `Document` objects 
- Documents are not all loaded at once they're fetched one at a time as needed 
- Best when : 

  - You're dealing with large set of documetns or lots of files
  - You want to dtream processing ( ex- chunking embedding) without using lots of memory 