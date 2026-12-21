import os
import ast
import operator
import json
import gradio as gr

from groq import Groq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# API connection
client = Groq(api_key=os.environ["GROQ_API_KEY"])
MODEL = "openai/gpt-oss-20b"

vectorstore = None

# Chatbot
def chatbot(question):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are SmartStudy AI. Explain concepts in simple English."
            },
            {"role": "user", "content": question}
        ]
    )
    return response.choices[0].message.content


# Calculator
def calculator(expression):
    operations = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod
    }

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value

        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            return operations[type(node.op)](
                evaluate(node.left),
                evaluate(node.right)
            )

        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            value = evaluate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value

        raise ValueError("Invalid calculation")

    return evaluate(ast.parse(expression, mode="eval").body)


# Summarizer
def summarizer(text):
    return chatbot("Summarize this text in simple bullet points:\n" + text)


# PDF upload and RAG
def upload_pdf(file):
    global vectorstore

    if file is None:
        return "Please upload a PDF."

    loader = PyPDFLoader(file)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        return "No readable text found in PDF."

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)

    return f"PDF processed successfully! {len(chunks)} chunks created."


def pdf_chat(question):
    if vectorstore is None:
        return "Upload a PDF first."

    docs = vectorstore.similarity_search(question, k=3)

    context = "\n".join(doc.page_content for doc in docs)

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "Answer only using the provided PDF context. Say if the answer is unavailable."
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}"
            }
        ]
    )

    return response.choices[0].message.content


# AI Agent
def ai_agent(question):
    prompt = """
    Select one tool:
    calculator, summarizer, pdf_search, chatbot.

    Return only JSON:
    {"tool":"chatbot","input":"Explain Python"}
    """

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": question}
        ],
        temperature=0
    )

    try:
        content = response.choices[0].message.content.strip()
        content = content.replace("```json", "").replace("```", "").strip()
        result = json.loads(content)

        tool = result["tool"]
        data = result["input"]

        if tool == "calculator":
            return str(calculator(data))

        elif tool == "summarizer":
            return summarizer(data)

        elif tool == "pdf_search":
            return pdf_chat(data)

        elif tool == "chatbot":
            return chatbot(data)

        return "Unknown tool."

    except Exception as e:
        return f"Agent error: {e}"


# Web application
with gr.Blocks(theme=gr.themes.Soft()) as demo:

    gr.Markdown("# 🎓 SmartStudy AI")
    gr.Markdown("Your Personal Generative AI Study Assistant")

    with gr.Tab("AI Chat"):
        q = gr.Textbox(label="Ask a Question")
        b = gr.Button("Ask AI")
        out = gr.Textbox(label="Answer")
        b.click(chatbot, q, out)

    with gr.Tab("PDF Assistant"):
        file = gr.File(label="Upload PDF", file_types=[".pdf"], type="filepath")
        upload = gr.Button("Process PDF")
        status = gr.Textbox(label="Status")
        upload.click(upload_pdf, file, status)

        pdf_q = gr.Textbox(label="Ask your PDF")
        pdf_b = gr.Button("Get Answer")
        pdf_out = gr.Textbox(label="PDF Answer")
        pdf_b.click(pdf_chat, pdf_q, pdf_out)

    with gr.Tab("AI Agent"):
        agent_q = gr.Textbox(label="Ask AI Agent")
        agent_b = gr.Button("Run Agent")
        agent_out = gr.Textbox(label="Agent Answer")
        agent_b.click(ai_agent, agent_q, agent_out)

    with gr.Tab("Study Tools"):
        math_q = gr.Textbox(label="Calculator Expression")
        math_b = gr.Button("Calculate")
        math_out = gr.Textbox(label="Result")
        math_b.click(
            lambda x: str(calculator(x)),
            math_q,
            math_out
        )

        summary_q = gr.Textbox(label="Text to Summarize")
        summary_b = gr.Button("Summarize")
        summary_out = gr.Textbox(label="Summary")
        summary_b.click(summarizer, summary_q, summary_out)


demo.launch()
