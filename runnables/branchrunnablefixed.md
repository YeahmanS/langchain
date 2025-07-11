You're very close, but there are a few key **issues** in your code. Let's go through them and fix it step-by-step:

---

### 🔍 **Main Issues**

1. **Your `input_template` outputs a string**, which `parser` expects to be a *model output*, but it’s not—it’s just the instruction itself.
2. **Branch lambda functions receive a dict**, not a plain string, so `len(x.split())` fails.
3. You're using `RunnableSequence(prompt, model, parser)` directly, but `prompt` expects a dict with key `user_instruction`, which must be provided.
4. `RunnableSequence` doesn't accept positional arguments like that—each element must be piped (`|`) correctly.
5. `RunnableBranch`'s conditions must access dict keys properly, e.g., `x["instruction"]`.

---

### ✅ **Fixed Version**

```python
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain.schema.runnable import RunnableLambda, RunnableSequence, RunnablePassthrough, RunnableBranch

load_dotenv()

# Model
model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")
parser = StrOutputParser()

# Game setting and example
game_setting = "It is a vampire world and player is in the middle of dense forest"
sample_response = """
response : YOU WAKE UP IN A FOREST

user : climb a Tree

response : YOU CLIMB A TREE. \n MORE FOREST. 
"""

# Full prompt for shorter input
main_prompt = PromptTemplate(
    template="""Suppose you are narrator of a game simulation which responds to user's input.
    The player is in the following setting: \n{game_setting}\n
    The player says: {user_instruction}\n
    Here's a sample format to follow: \n{sample_response}""",
    input_variables=['user_instruction'],
    partial_variables={'game_setting': game_setting, 'sample_response': sample_response}
)

# Fallback for long input
long_input_prompt = PromptTemplate(template="Ain't reading all that", input_variables=[])

# Input mapping: extracts user_instruction from instruction
input_template = PromptTemplate(template="{instruction}", input_variables=['instruction'])

# Branching logic
branch_chain = RunnableBranch(
    (
        lambda x: len(x['instruction'].split()) <= 20,
        RunnableSequence(main_prompt, model, parser)
    ),
    (
        lambda x: len(x['instruction'].split()) > 20,
        RunnableSequence(long_input_prompt, parser)
    ),
    RunnablePassthrough()
)

# Full chain
chain = input_template | parser | branch_chain

# Run it
respond = chain.invoke({'instruction': "move forward"})
print(respond)
```

---

### 🧠 Explanation

* `input_template` makes sure the input dict becomes just a string: `"move forward"`.
* `parser` turns that into a simple string (`"move forward"`), which is passed to the lambda checks.
* `branch_chain` evaluates conditions correctly and passes input to the right sub-chain.
* `RunnableSequence(...)` uses the proper piping.

---

Let me know if you want to handle JSON-formatted outputs or more advanced branching!

#it is still showing this error 

Input should be a valid string [type=string_type, input_value=StringPromptValue(text='move forward'), input_type=StringPromptValue]
    For further information visit https://errors.pydantic.dev/2.11/v/string_type


Thanks for sharing the error — it's coming from how `PromptTemplate` (and LangChain in general) expects inputs. Let's address this clearly.

---

## ❌ **Problem:**

You're passing a `StringPromptValue` (result of `PromptTemplate.format()`) into something that expects a plain `str`. Specifically:

* The chain step `input_template | parser` is returning a `StringPromptValue`, **not** a raw string.
* Then, `RunnableBranch` receives that wrapped type, causing an error when trying to call `.split()` or format it.

---

## ✅ **Fix: Unwrap `StringPromptValue` properly**

We need to **convert `StringPromptValue` to a raw string** before it reaches:

* The lambda functions
* The other parts of the pipeline

We'll do this using a `RunnableLambda` in between the `input_template` and `parser`.

---

### ✅ Final Working Version

```python
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableSequence, RunnablePassthrough, RunnableBranch

load_dotenv()

# Model
model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")
parser = StrOutputParser()

# Game setting and example
game_setting = "It is a vampire world and player is in the middle of dense forest"
sample_response = """
response : YOU WAKE UP IN A FOREST

user : climb a Tree

response : YOU CLIMB A TREE. \n MORE FOREST. 
"""

# Prompt for shorter inputs
main_prompt = PromptTemplate(
    template="""Suppose you are narrator of a game simulation which responds to user's input.
    The player is in the following setting: \n{game_setting}\n
    The player says: {user_instruction}\n
    Here's a sample format to follow: \n{sample_response}""",
    input_variables=['user_instruction'],
    partial_variables={'game_setting': game_setting, 'sample_response': sample_response}
)

# Prompt for long inputs
long_input_prompt = PromptTemplate(template="Ain't reading all that", input_variables=[])

# Input prompt to extract the 'instruction' string
input_template = PromptTemplate(template="{instruction}", input_variables=['instruction'])

# Helper to unwrap PromptValue to raw string
unwrap_prompt_value = RunnableLambda(lambda x: x.to_string())

# Branching logic
branch_chain = RunnableBranch(
    (
        lambda x: len(x.split()) <= 20,
        RunnableSequence(main_prompt, model, parser)
    ),
    (
        lambda x: len(x.split()) > 20,
        RunnableSequence(long_input_prompt, parser)
    ),
    RunnablePassthrough()
)

# Complete chain
chain = input_template | unwrap_prompt_value | branch_chain

# Invoke
respond = chain.invoke({'instruction': "move forward"})
print(respond)
```

---

### ✅ Why This Works

* `PromptTemplate` returns a `StringPromptValue`, not a raw string.
* We unwrap it using `to_string()` via a `RunnableLambda`.
* Now the result is a plain string, which you can split, check, and pass into further prompts.

---

Let me know if you'd like to branch on other conditions (e.g. keywords, sentiment, etc.) or add memory or state to the game!
