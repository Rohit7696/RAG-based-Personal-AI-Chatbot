import google.generativeai as genai
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# STEP 1: Configure Gemini API Key
genai.configure(api_key="AIzaSyCFisibdmEYWGrYsp__5BmbaidiFzyaxdQ")

# STEP 2: Load data
with open("data.txt", "r") as f:
    text = f.read()

# STEP 3: Split into chunks 
# splitter
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
docs = splitter.split_text(text)

# STEP 4: Create embeddings
embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# STEP 5: Store in Chroma
db = Chroma.from_texts(docs, embedding)

# STEP 6: Query function
def ask_rag(query):
    # Convert query to embedding
    docs = db.similarity_search(query, k=3)

    # Extract context
    context = "\n".join([doc.page_content for doc in docs])

    # Prompt for Gemini
    prompt = f"""
You are an AI assistant that answers only based on the provided context.

Context:
{context}

Question:
{query}

Answer clearly:
"""

    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(prompt)

    return response.text

# STEP 7: Run the loop
while True:
    q = input("\nAsk about Rohit: ")
    if q.lower() == "exit":
        break
    print("\nAnswer:", ask_rag(q))
