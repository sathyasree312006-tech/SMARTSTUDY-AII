# SMARTSTUDY-AII
Generative AI based personal study assistant using LLM, RAG, Tools and AI Agents.
# SmartStudy AI 📚

SmartStudy AI is a Generative AI based personal study assistant
that helps students learn concepts, summarize notes, and ask
questions from PDF documents.

## Features

1. AI Chatbot – Answers educational questions.
2. PDF Assistant – Uses RAG to answer questions from uploaded PDFs.
3. Text Summarizer – Converts long text into short notes.
4. Calculator – Performs mathematical calculations.
5. AI Agent – Selects the appropriate tool based on the user's request.

## Technologies Used

- Python
- Groq API
- Large Language Model (LLM)
- LangChain
- Hugging Face Embeddings
- FAISS Vector Database
- Gradio
- PyPDF

## Architecture

User → Gradio Interface → AI Agent

AI Agent selects the required tool:

- Chatbot → LLM API
- PDF Assistant → RAG → FAISS → LLM
- Calculator → Calculation Tool
- Summarizer → LLM

## Installation

Install the required libraries:

pip install -r requirements.txt

## API Configuration

Set your Groq API key as an environment variable:

GROQ_API_KEY=your_api_key

Never upload your actual API key to GitHub.

## Run the Application

python app.py

## Demo Video
https://drive.google.com/file/d/17lvqrz7Zai3NKcN4MFR4rGv4TTX_3o1n/view?usp=drivesdk

## Project Objective

The main objective of SmartStudy AI is to make learning easier
using Generative AI, Retrieval-Augmented Generation, tools,
and AI agents.
