from langchain_core.prompts import PromptTemplate

template = PromptTemplate.from_template("Write {length} summary on {animal}")

template.save("template.json")