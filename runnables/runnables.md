# Runnables in Langchain

It is base abstract class on which most of langchain classes and components are built upon , it is helpful in connecting two or more components together as they extend same base abstract class.

On surface level there are **TWO** runnables types
 - Task specific runnable
 - runnable primitive

 ## Task Specific Runnable

These are core langchain components which have been converted to runnables so they can be used in pipelines. 

*Example*
- `ChatOpenAi` - used to connect with LLM 
- `PromptTemplate`- format prompt dynamically 
- `Retriever` -retrieve relevant document

## Runnable Primitive 

These are fundamental building block for structuring logic in AI workflow

**Purpose** - They help orchestrate execution by defining how different runnable interact *(sequentially, in parallel, conditional etc)*

### Main Primitive Runnables

- `RunnableSeqeunce` - runs in seqeunce to connect two or more runnabes we can also use `|` as syntax
- `RunnableParallel` - run multiple steps simultaneously.
- `RunnableMap` - Maps the same function across multiple functions
- `RunnableBranch` - It is used for conditional flow 
- `RunnableLambda` - Wrap custom python function and it into runnable
- `RunnablePassthrough` - Just forward input as output just as it is 
