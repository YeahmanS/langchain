from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv 
import matplotlib.pyplot as plt

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

query = [
    "Dog",
    "Cat",
    "Chicken",
    "Fox",
    "Tiger",
    "Car",
    "Truck",
    "Bike",
    "Aeroplane"
]

embed_query = embeddings.embed_documents(query, output_dimensionality=2)

embed_human_query = embeddings.embed_query("Puppy", output_dimensionality=2)

x = [i[0]*10 for i in embed_query]
y = [i[1]*10 for i in embed_query]

fig = plt.figure(figsize=(4,3),dpi=144)
ax = fig.add_subplot(111)

def plotWords(words,z,y):
    for w,xx,yy in zip(words,z,y):
        ax.annotate(w, xy=(xx,yy))
    ax.set_xlim(-1,1)
    ax.set_ylim(-1,1)
    plt.show()
    return 

ax.annotate("Puppy",xy=(embed_human_query[0],embed_human_query[1]))

plotWords(query,x,y)

print(embed_query)