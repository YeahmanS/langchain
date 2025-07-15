from pinecone import Pinecone
import os
from dotenv import load_dotenv

load_dotenv()

PINECODE_API = os.getenv("PINECODE_API")

pc = Pinecone(api_key=PINECODE_API)

index_name = "cricket"

dense_index = pc.Index(index_name)

query = "Virat kohli"

results = dense_index.search(
    namespace="IPL",
    query={ "top_k":5, "inputs":{"text":query}}  # type: ignore
)

[print(result['_id'],result['_score'] ,result['fields'] ) for result in results['result']['hits'] ]

pc.delete_index(index_name)