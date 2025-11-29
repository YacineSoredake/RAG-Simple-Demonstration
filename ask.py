import chromadb
import google.generativeai as genai
from dotenv import load_dotenv
import os

load_dotenv()
CHROMA_PATH = r'chroma_db'

chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(name='ragLLm')

user_query = input("cha khask ? > ")

results = collection.query(
    query_texts=[user_query],
    n_results=3
)

# merge documents
retrieved_docs = results.get("documents", [[]])[0]
retrieved_docs = "\n".join(retrieved_docs)

# if empty → answer "i dont know"
if not retrieved_docs.strip():
    print("\ni dont know\n")
    exit()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel("gemini-2.0-flash")

final_prompt = f"""
You MUST answer ONLY using the data below.
If the answer is not explicitly present, reply exactly: "i dont know".

--------- DATA ---------
{retrieved_docs}
------------------------

USER QUESTION:
{user_query}
"""

response = model.generate_content(
    contents=[
        {
            "role": "user",
            "parts": [
                {
                    "text": f"""
STRICT RULES:
1. You MUST answer ONLY using the information inside <DATA>.
2. If the answer is NOT inside <DATA>, you MUST respond EXACTLY: i dont know
3. You are NOT allowed to repeat or rephrase the user's question.
4. You are NOT allowed to guess or improvise.
5. You MUST check if the answer is explicitly present in the text.

<DATA>
{retrieved_docs}
</DATA>

<QUESTION>
{user_query}
</QUESTION>

Before answering, check:
- If the information exists in <DATA>, answer it.
- If NOT, output EXACTLY: i dont know
"""
                }
            ]
        }
    ]
)


print("\n\n-----------------\n\n")
print(response.text)
