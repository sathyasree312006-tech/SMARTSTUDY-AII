flowchart TD
    A[User] --> B[Gradio Interface]
    B --> C[AI Agent]
    C --> D[LLM API - Groq]
    C --> E[PDF Assistant - RAG]
    C --> F[Calculator Tool]
    C --> G[Text Summarizer]
    E --> H[PDF Upload]
    H --> I[Text Extraction]
    I --> J[Text Chunking]
    J --> K[Hugging Face Embeddings]
    K --> L[FAISS Vector Database]
    L --> D
    D --> M[AI Response]
    F --> M
    G --> M
    M --> B
