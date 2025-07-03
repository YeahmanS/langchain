from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import numpy as np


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

embed_query = embeddings.embed_documents(query)

embed_human_query = embeddings.embed_query("Bicycle")

vectors = embed_query + [embed_human_query]
labels = query + ["Bicycle"]

np_vectors = np.array(vectors)

pca = PCA(n_components=2)
reduced = pca.fit_transform(np_vectors)

x = reduced[:, 0]
y = reduced[:, 1]

plt.figure(figsize=(7,5))
for label, x_coord, y_coord in zip(labels, x, y):
    plt.scatter(x_coord, y_coord)
    plt.annotate(label, (x_coord + 0.01, y_coord + 0.01))

plt.title("2D PCA Projection of Word Embeddings")
plt.grid(True)
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.show()