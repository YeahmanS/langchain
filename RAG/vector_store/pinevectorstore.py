from pinecone import Pinecone
import os
from dotenv import load_dotenv

load_dotenv()

PINECODE_API = os.getenv("PINECODE_API")

pc = Pinecone(api_key=PINECODE_API)

index_name = "cricket"

if not pc.has_index(index_name):
    pc.create_index_for_model(
        name=index_name,
        cloud="aws",
        region="us-east-1",
        embed={"model" : "llama-text-embed-v2","field_map": {"text": "chunk_text"}} # type: ignore
    )

records = [
    
    {"_id":"1","chunk_text":"Virat Kohli is one of the most successful and consistent batsmen in IPL history. Known for his aggressive batting style and fitness, he has led the Royal Challengers Bangalore in multiple seasons.","team":"Royal Challengers Bangalore"},
    {"_id":"2","chunk_text":"Rohit Sharma is the most successful captain in IPL history, leading Mumbai Indians to five titles. He's known for his calm demeanor and ability to play big innings under pressure.","team":"Mumbai Indians"},
    {"_id":"3","chunk_text":"MS Dhoni, famously known as Captain Cool, has led Chennai Super Kings to multiple IPL titles. His finishing skills, wicketkeeping, and leadership are legendary.","team":"Chennai Super Kings"},
    {"_id":"4","chunk_text":"Jasprit Bumrah is considered one of the best fast bowlers in T20 cricket. Playing for Mumbai Indians, he is known for his yorkers and death-over expertise.","team":"Mumbai Indians"},
    {"_id":"5","chunk_text":"Ravindra Jadeja is a dynamic all-rounder who contributes with both bat and ball. Representing Chennai Super Kings, his quick fielding and match-winning performances make him a key player.","team":"Chennai Super Kings"},
]

dense_index = pc.Index(index_name)

dense_index.upsert_records("IPL", records)

import time
time.sleep(10)

stats = dense_index.describe_index_stats()
print(stats)