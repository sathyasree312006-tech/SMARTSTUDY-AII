
import os
import ast
import operator
import tempfile
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

st.set_page_config(page_title="SmartStudy AI", page_icon="📚")

st.title("📚 SmartStudy AI")
st.caption("Your personal AI-powered study assistant")

api_key = os.environ.get("GROQ_API_KEY")

if not api_key:
    st.error("Please configure GROQ_API_KEY in Streamlit Secrets.")
    st.stop()

client = Groq(api_key=api_key)
MODEL = "openai/gpt-oss-20b"

def chatbot(question):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are SmartStudy AI. Explain in simple English with examples."},
            {"role": "user", "content": question}
        ],
        temperature=0.5
    )
    return response.choices[0].message.content

def calculator(expression):
    allowed = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod
    }

    def calculate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in allowed:
            return allowed[type(node.op)](
                calculate(node.left), calculate(node.right)
            )
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            value = calculate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        raise ValueError("Invalid expression")

    return calculate(ast.parse(expression, mode="eval").body)

def summarizer(text):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "Summarize the given text in simple English using bullet points."},
            {"role": "user", "content": text}
        ],
        temperature=0.3
    )
    return response.choices[0].message.content

def build_pdf_index(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp:
        temp.write(uploaded_file.getvalue())
        path = temp.name

    try:
        reader = PdfReader(path)
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(pages)

        if not text.strip():
            raise ValueError("No readable text found in this PDF.")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=50
        )
        chunks = splitter.split_text(text)

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        return FAISS.from_texts(chunks, embeddings)
    finally:
        os.remove(path)

def ask_pdf(question, index):
    docs = index.similarity_search(question, k=3)
    context = "\n\n".join(doc.page_content for doc in docs)

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "Answer only using the provided PDF context. If unavailable, say so."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
        ],
        temperature=0.2
    )
    return response.choices[0].message.content

def ai_agent(question):
    q = question.lower()

    if any(word in q for word in ["calculate", "multiply", "plus", "minus", "divide"]):
        expression = q.replace("calculate", "").strip()
        expression = expression.replace("multiplied by", "*").replace("multiply", "*")
        expression = expression.replace("divided by", "/").replace("divide", "/")
        expression = expression.replace("plus", "+").replace("minus", "-")
        return str(calculator(expression))

    if "summarize" in q or "summary" in q:
        return summarizer(question)

    if "pdf" in q:
        return "Please upload your PDF in the PDF Assistant tab first."

    return chatbot(question)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "💬 AI Chat", "📄 PDF Assistant", "📝 Summarizer",
    "🧮 Calculator", "🤖 AI Agent"
])

with tab1:
    question = st.text_input("Ask SmartStudy AI")
    if st.button("Get Answer", key="chat"):
        if question:
            with st.spinner("Thinking..."):
                st.write(chatbot(question))

with tab2:
    uploaded_pdf = st.file_uploader("Upload a PDF", type=["pdf"])
    if uploaded_pdf:
        if st.button("Process PDF"):
            with st.spinner("Processing PDF..."):
                try:
                    st.session_state.pdf_index = build_pdf_index(uploaded_pdf)
                    st.success("PDF processed successfully!")
                except Exception as e:
                    st.error(str(e))

    pdf_question = st.text_input("Ask a question from your PDF")
    if st.button("Ask PDF", key="pdf"):
        if pdf_question and "pdf_index" in st.session_state:
            with st.spinner("Searching PDF..."):
                st.write(ask_pdf(pdf_question, st.session_state.pdf_index))
        else:
            st.warning("Upload and process a PDF first.")

with tab3:
    text_input = st.text_area("Paste text to summarize")
    if st.button("Summarize"):
        if text_input:
            with st.spinner("Summarizing..."):
                st.write(summarizer(text_input))

with tab4:
    expression = st.text_input("Enter calculation (example: 250 * 4)")
    if st.button("Calculate"):
        try:
            st.success(f"Answer: {calculator(expression)}")
        except Exception as e:
            st.error(str(e))

with tab5:
    agent_question = st.text_input("Give a task to SmartStudy AI Agent")
    if st.button("Run Agent"):
        if agent_question:
            with st.spinner("Agent is working..."):
                try:
                    st.write(ai_agent(agent_question))
                except Exception as e:
                    st.error(str(e))
