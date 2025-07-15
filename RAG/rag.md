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


### Lazy loader 

It is used to free up memory usuage it load document on memory on demand 

#### `load()`

- Eager loading basically it loads everyhting at once
- Returns a list of `Document` object
- loads all documents immediately into memory
- Best when :
  -  The number of documents is small

  - You want everything loaded upfront

#### `lazy_load()`

- **lazy loading** loads on demand
- Returns A generair of `Document` objects 
- Documents are not all loaded at once they're fetched one at a time as needed 
- Best when : 

  - You're dealing with large set of documetns or lots of files
  - You want to dtream processing ( ex- chunking embedding) without using lots of memory 

## Text Splitter

It is process of breaking large chunks of text *like articles, PDF, HTML, Pages or Books* into smaller , managable pieces *(chunks)* that an LLM can handle effectively 

**Overcoming limitation of models** - Many embeddings models and language models have maximum input limit, splitting allow us to process documents that otherwise would exceed these limits

**Downstream Task** - Text splitting improves nearly every LLM powered task 

|Task|How text splitting helps|
|----|------------------------|
|Embedding|Short chunks yield more accurate vectors|
|Semantic Search|Search results point to focused info not noise|
|Summarization|Prevents hallucination and topic drift|

**Optimizing computational resources** Working with smaller chunks of text can be more memory efficient and allow for better parallelization of processing task 

### Overall types of text splitters

- Length Based
- Text Structure Based
- Document Structured Based
- Semantic Meaning Based

### Length Based 

![alt text](./Static/image.png)

for better understanding -(https://chunkviz.up.railway.app/)

What it basically does is split text based on chunk size you want to create larger the chunk size fewer the chunks we get it will return list  of document object 

### Text Structure Based

It split Documents based on their structure like first paragraph `"\n\n"` then lines `"\n"`  then sentences `"."` then words `" "` and at last words `""`

![step 1 explaining splitting algortihm](./Static/stepone.png)
![step 2 explaining splitting algortihm](./Static/steptwo.png)
![step 3 explaining splitting algortihm](./Static/stepthree.png)
![alt text](./Static/example.png)

It uses RecursiveCharacterTextSplitter for structurally chunking our document

### Document structure Based

It is just extension of previous text splitting technique where we extend this idea to different types of documents like `.md` , `.py`, `.js` files using special seperators like `##`, `###`, `\nclass` ,`\ndef`

The RecursiveCharacterTextSplitter  class already come with some predefined methods for certain types of documents which we can use as seperator

### Semantic meaning Based

It use LLMs to understand semantic meaning of sentences and split it based on that like following text 

`Farmers were working hard in the fields, preparing the soil and planting seeds for the next season. The sun was bright, and the air smelled of earth and fresh grass. The Indian Premier League (IPL) is the biggest cricket league in the world. People all over the world watch the matches and cheer for their favourite teams.` 

`Terrorism is a big danger to peace and safety. It causes harm to people and create fear in cities and villages. When such attacks happen, they leave behind pain and sadness. To fight terrorism, we need strong laws, alert security forces, and suppor from people who care about peace and safety.`

Should be splitted into following three text but other techniques will fail to do so 

1. `Farmers were working hard in the fields, preparing the soil and planting seeds for the next season. The sun was bright, and the air smelled of earth and fresh grass.`

2. ` The Indian Premier League (IPL) is the biggest cricket league in the world. People all over the world watch the matches and cheer for their favourite teams.` 

3. `Terrorism is a big danger to peace and safety. It causes harm to people and create fear in cities and villages. When such attacks happen, they leave behind pain and sadness. To fight terrorism, we need strong laws, alert security forces, and suppor from people who care about peace and safety.`


## Vector Stores

Vector store is a system that stores and retrieves vector embeddings of documents or text chunks for use in retrieval-augmented generation (RAG), semantic search, question answering, and more.

### Key features 

- **Storage** - Ensures that vectors and their associated metadata are retained whether *in-memory* for quick lookup or *on-disk* for durability and large scale use 

- **Similarity search** - Helps retrieve the vectors most similar to a query vector

- **Indexing** - Provides a data structure or method that enables fast similarity searches on high dimensional vectors *(**e.g.** approximate nearest neighbour search)*

- **CRUD operations** - Manage the lifecycle of data - adding vectors, reading them, updating, existing entries, removing outdated vectors 

### Use cases

- Semantic search
- RAG
- Recommender system
- Image/Multimedia Search


## Vector Store vs Vector Database 

**Vector Store**
- Typically refers to a lightweight library or service that focuses on storing vectors *(embeddings)* and similarity search
- May not include many traditional database features like transaction, rich query languages or role based access control
- Ideal for prototyping and small scale projects
- **Examples** : FAISS (Where we can store and can query vectors using similarity search, but we have to handle persistency and scaling on our own) 

**Vector databases**
- A fully fledged databases system designed to store and query vectors
- Offers additional "database like" features
  - distributed architecture for horizontal scaling 
  - Durablity and persistence (replication, backup/restore)
  - Meta Data handling like filters and schemas  
  - Potential for ACID or near ACID Gaurantees
  - Authentication and authorization and many more security feature
- Great for production environment with significant, large, datasets

#### Vector database is effectively a vector store with extra database features (e.g. clustering, scaling, security, meta data filtering and durability)

## Vector store in Langchain 

### Supported stores 

Langchain integrates with multiple vector stores (FAISS, Chroma, Pinecode ,Qdrant ,Weavite etc) giving you flexiblity in scale, features and deployment 

### Common interface

A uniform vector store API lets you swap out one backend (e.g. FAISS) for another (e.g. Pinecode) with minimal code change

### MetaData Handling

 Most vector stores in LangChain allow you to attach metadata (e.g. timestamps,authors) to each document, enabling filter based retrieval 

 ![alt text](./Static/chromadb.png)

## Retrievers in Langchain

A retriever is component in langchain which fetch relevant documents from data store in respond to user's query , In langchain there are multiple retrievers and all retrievers are runnables means you can integrate them with your chains

### Types of retrievers 
 It can be classified into broadly two categories 

  - **1.** Based on data source 
  
  - **2.** Based on search methadology

### Wikipedia Retriever

A Wikipedia Retriever is a retriever that queries the Wikipedia API to fetch relevant content for a given query.
#### How It Works
 1. You give it a query (eg. "Albert Einstein")
 2. It sends the query to Wikipedia's API
 3. It retrieves the most relevant articles
 4. It returns them as LangChain Document objects
ipl

### Vector Store Retriever

A Vector Store Retriever in LangChain is the most common type of retriever that lets you search and fetch documents from a vector store based on semantic similarity using vector embeddings.

#### How It Works
1. You store your documents in a vector store (like FAISS, Chroma, Weaviate)
2. Each document is converted into a dense vector using an embedding model
3. When the user enters a query:
   - It's also turned into a vector
   - The retriever compares the query vector with the stored vectors
   - It retrieves the top-k most similar ones

### Maximum marginal relevance (MMR)

`How can we pick results that are not only relevant to the query but also different from each other ?`

MMR is an information retrieval algorithm designed to reduce redundancy in the retrieved results while maintaining high relevance to query

#### Why MMR Retriever ?

In regular similarity search we may get document which are
- all very similar to each other 
- repeating same info 
- Lacking diverse perspective 

#### MMR Retriever avoids that by 
- Picking the most relevant document first
- Then picking the next most relevant and least similar to already selected docs 

#### This helps especially in RAG pipelines where:
- You want your context window to contain diverse but still relevant information
- Especially useful when documents are semantically overlapping

### Multi-Query Retriever

Sometimes a single query might not capture all the ways information is phrased in your documents.

*For example:*

`Query: "How can I stay healthy?"`

Could mean:

- What should I eat?
- How often should I exercise?
- How can I manage stress?

A simple similarity search might miss documents that talk about those things but don't use the word "healthy."

#### How It Works

1. Takes your original query
2. Uses an LLM (e.g., GPT-3.5) to generate multiple semantically different versions of that query
3. Performs retrieval for each sub-query
4. Combine and deduplicate the result

### Contextual Compression Retriever

The Contextual Compression Retriever in LangChain is an advanced retriever that improv keeping only the relevant retrieval quality by compressing documents after retrieval content based on the user's query.

`Query: "What is photosynthesis?" `

**Retrieved Document (by a traditional retriever):**

- `"The Grand Canyon is a famous natural site.
Photosynthesis is how plants convert light into energy.
Many tourists visit every year." `

**Problem:**

- The retriever returns the entire paragraph
- Only one sentence is actually relevant to the query
- The rest is irrelevant noise that wastes context window and may confuse the LLM

#### What compression retriever does ?

returns only the relevant part from the whole para : 
`Photosynthesis is how plants convert light into energy.`

#### How it works
1. Base Retriever (e.g. FAISS, CHROMA etc) retrieves N documents
2. A compressor (usually LLMs) is applied to each document
3. The compressor keeps only the parts relevant to the query
4. Irrelevant content is discarded

#### When to use 

- Your documents are long and contain mixed information
- You want to reduce context length for LLMs
- You need to improve answer accuracy in RAG pipeline