from typing import TypedDict, Annotated
import os
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv 

load_dotenv()

embeddings = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLM-L6-v2" )

class State(TypedDict):
    topic : str
    messages : Annotated[list, add_messages]
    query_type : str
    retrieved_context : str

def build_retriever(pdf_path : str, topic:str):
    loader = PyPDFLoader(pdf_path)
    document = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size= 800, chunk_overlap = 100)
    chunks = splitter.split_documents(document)

    for chunk in chunks:
        chunk.metadata["topic"] = topic

    return chunks


concept_chunks = []
concept_chunks.extend(build_retriever("gen_ai_concept.pdf", "GEN AI"))
concept_chunks.extend(build_retriever("agentic_ai_concept.pdf",  "AGENTIC AI"))
concept_chunks.extend(build_retriever("mern_concept.pdf", "MERN STACK"))

practice_chunks = []
practice_chunks.extend(build_retriever("gen_ai_practice.pdf", "GEN AI"))
practice_chunks.extend(build_retriever("agentic_ai_practice.pdf", "AGENTIC AI"))
practice_chunks.extend(build_retriever("mern_practice.pdf", "MERN STACK"))

example_chunks = []
example_chunks.extend(build_retriever("gen_ai_example.pdf", "GEN AI"))
example_chunks.extend(build_retriever("agentic_ai_example.pdf", "AGENTIC AI"))
example_chunks.extend(build_retriever("mern_example.pdf", "MERN STACK"))

concept_vector_store = FAISS.from_documents(concept_chunks, embeddings)
concept_retriever = concept_vector_store.as_retriever(search_kwargs={"k":4})

practice_vector_store = FAISS.from_documents(practice_chunks, embeddings)
practice_retriever = practice_vector_store.as_retriever(search_kwargs={"k":4})

example_vector_store = FAISS.from_documents(example_chunks, embeddings)
example_retriever = example_vector_store.as_retriever(search_kwargs={"k":4})


llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.3)

def classifier_node(state: State) -> dict:
    last_message = state['messages'][-1].content

    prompt = (
        "You are a classifier for student queries. "
        "Read the latest message carefully and decide which single category it belongs to:\n\n"
        "1. concept → for requests asking for definitions, explanations, or theoretical descriptions of topics. "
        "Example: 'Explain Newton’s Third Law.'\n\n"
        "2. practice → for requests asking for exercises, problems, or sample questions to solve. "
        "Example: 'Give me sample calculus problems.'\n\n"
        "3. step → for requests asking for detailed worked examples, tutorials, or walkthrough solutions. "
        "Example: 'Show me how to solve a quadratic equation.'\n\n"
        "4. general → for greetings, casual talk, or anything not related to academic concepts, practice problems, or worked examples. "
        "Example: 'Hello, how are you?' or 'Tell me a joke.'\n\n"
        "Rules:\n"
        "- Always return exactly one word: concept, practice, step, or general.\n"
        "- Do not add extra text, punctuation, or explanation.\n"
        "- If the query mixes multiple intents, choose the dominant one.\n\n"
        f"Message: {last_message}\n\n"
        "Answer with only one word: concept, practice, step, or general."
    )

    response = llm.invoke(prompt)
    category = response.content.strip().lower()

    if "concept" in category:
        category = "concept"
    elif "practice" in category:
        category = "practice"
    elif "step" in category:
        category = "step"
    else:
        category = "general"

    print(f"[CLASSIFIER] query='{last_message}' -> query_type='{category}'")

    return {"query_type":category}


def concept_rag_node(state: State) -> dict:
    query = state["messages"][-1].content
    docs = concept_retriever.invoke(query, filter={"topic": state["topic"]})
    context = "\n\n".join([doc.page_content for doc in docs])
    print(f"[CONCEPT_RAG] topic='{state["topic"]}' retrieved {len(docs)} chunks")
    return {"retrieved_context": context}

def practice_rag_node(state: State) -> dict:
    query = state["messages"][-1].content
    docs =practice_retriever.invoke(query, filter={"topic": state["topic"]})
    context = "\n\n".join([doc.page_content for doc in docs])
    print(f"[PRACTICE_RAG] topic='{state["topic"]}' retrieved {len(docs)} chunks")
    return {"retrieved_context": context}

def example_rag_node(state: State) -> dict:
    query = state["messages"][-1].content
    docs = example_retriever.invoke(query, filter={"topic": state["topic"]})
    context = "\n\n".join([doc.page_content for doc in docs])
    print(f"[EXAMPLE_RAG] topic='{state["topic"]}' retrieved {len(docs)} chunks")
    return {"retrieved_context": context}

def general_rag_node(state: State) -> dict:
    print("[GENERAL_RAG] no retrieval needed")
    return {"retrieved_context": "NO_RETRIEVAL_NEEDED"}

def response_node(state: State) -> dict:
    query = state["messages"][-1].content
    topic = state["topic"]
    context = state["retrieved_context"]
    query_type = state["query_type"]

    history_text = "\n".join(
        f"{'Student' if m.type == 'human' else 'Assistant'}: {m.content}"
        for m in state["messages"][:-1]
    )

    if context == "NO_RETRIEVAL_NEEDED":
        prompt = (
            f"You are a friendly college assistant talking to a {topic} student. "
            f"Here is the conversation so far:\n{history_text}\n\n"
            f"Their question does not require retrieval from textbooks, problem banks, or tutorials. "
            f"Answer directly using your own general knowledge and conversational tone, "
            f"taking the conversation history into account.\n\n"
            f"Question: {query}\n\n"
            f"Give a clear, helpful, and friendly answer."
        )
    else:
        prompt = (
            f"You are a study assistant helping a {topic} student. "
            f"Here is the conversation so far:\n{history_text}\n\n"
            f"Their query type is '{query_type}'. Use the following retrieved context from study materials "
            f"to answer the question accurately.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Adapt your answer style based on the query type:\n"
            f"- If query_type is 'concept', give a clear explanation or definition.\n"
            f"- If query_type is 'practice', provide exercises or sample problems (with or without solutions).\n"
            f"- If query_type is 'step', walk through the solution step-by-step, showing reasoning clearly.\n\n"
            f"Give a structured, precise, and student-friendly answer."
        )

    response = llm.invoke(prompt)
    return {"messages": [("ai", response.content.strip())]}

def route_query(state: State):
    if state["query_type"]=="concept":
        route =  "concept_rag"
    elif state["query_type"]=="practice":
        route =  "practice_rag"
    elif state["query_type"]=="step":
        route =  "example_rag"
    else:
        route =  "general"

    print(f"[ROUTER] query_type='{state['query_type']}' -> routing to node '{route}'")
    return route

graph = StateGraph(State)

graph.add_node("classifier", classifier_node)
graph.add_node("concept_rag", concept_rag_node)
graph.add_node("practice_rag", practice_rag_node)
graph.add_node("example_rag", example_rag_node)
graph.add_node("general", general_rag_node)
graph.add_node("response", response_node)

graph.add_edge(START,"classifier")

graph.add_conditional_edges(
    "classifier", route_query
)

graph.add_edge("concept_rag", "response")
graph.add_edge("practice_rag", "response")
graph.add_edge("example_rag", "response")
graph.add_edge("general", "response")

graph.add_edge("response",END)

app = graph.compile()

TOPIC_MAP = {
    "1": "GEN AI",
    "2": "AGENTIC AI",
    "3": "MERN STACK"
}

if __name__ == "__main__":
    print("Welcome to the College Study Assistant!\n")
    print("Which topic would you like to study today?")
    print("1. Gen ai")
    print("2. Agentic ai")
    print("3. MERN Stack")

    choice = input("\nEnter 1, 2 or 3: ")
    student_topic = TOPIC_MAP.get(choice, "GEN AI")

    print(f"\nGreat! Your chosen topic is set as: {student_topic}.")
    print("Now you can ask your questions, and I'll tailor answers to this topic.\n")

    while True:
        user_query = input("You: ")
        if user_query.lower() in ["exit", "quit"]:
            break
        result = app.invoke({
            "topic": student_topic,
            "messages": [("human", user_query)]
        })
        print(f"Assistant : {result['messages'][-1].content}")