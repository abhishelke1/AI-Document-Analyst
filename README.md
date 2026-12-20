# 🤖 AI Document Analyst

An intelligent document analysis application that allows you to upload PDF documents and chat with them using AI. The application uses a RAG (Retrieval-Augmented Generation) pipeline to provide accurate, context-aware answers based on your document's content.

## ✨ Features

- **📄 PDF Upload**: Easily upload any PDF document for analysis
- **🔍 RAG Pipeline**: Uses LangChain and ChromaDB to intelligently index and retrieve relevant information
- **🤖 AI-Powered**: Sends the question and retrieved passages to Llama 3 via Hugging Face for an answer
- **💬 Interactive Chat**: Clean and modern chat interface built with Streamlit
- **🚀 Local Embeddings**: Uses HuggingFace's sentence-transformers for fast, local text embeddings
- **💾 Vector Storage**: ChromaDB for efficient similarity search

## 📋 Prerequisites

Before you begin, ensure you have the following installed:

- **Python 3.10 or higher** ([Download Python](https://www.python.org/downloads/))
- **pip** (Python package manager, comes with Python)
- **Hugging Face access token** with permission to use inference and access to the [configured Llama 3 model](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)

## 🛠️ Installation

Follow these steps to set up the project on your local machine:

### Step 1: Clone or Download the Repository

```bash
# If using Git
git clone https://github.com/abhishelke1/AI-Document-Analyst.git
cd AI-Document-Analyst

# Or download and extract the ZIP file, then navigate to the folder
```

### Step 2: Create a Virtual Environment (Recommended)

Creating a virtual environment helps keep your project dependencies isolated:

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

Install all required Python packages:

```bash
python -m pip install -r requirements.txt
```

This will install:
- `streamlit` - Web application framework
- `langchain` - LLM orchestration framework
- `langchain-community` - Community integrations
- `langchain-huggingface` - HuggingFace embeddings
- `chromadb` - Vector database
- `pypdf` - PDF processing
- `sentence-transformers` - Text embedding models

### Step 4: Configure Hugging Face

Create a token in [Hugging Face settings](https://huggingface.co/settings/tokens). In the project root, create a folder named `.streamlit` and save this line in `.streamlit/secrets.toml`. Replace the placeholder with your own token.

```toml
HUGGINGFACEHUB_API_TOKEN = "your-token-here"
```

Git ignores this local file. Restart Streamlit after creating it. PDF indexing runs locally, so successful indexing alone does not verify the token. Ask a question about a sample PDF to check inference. Use a document you can share with the hosted model.

## 🚀 How to Run

### Start the Application

Run the following command in your terminal (make sure you're in the project directory and your virtual environment is activated):

```bash
streamlit run app.py
```

**Alternative command** (if `streamlit` command is not found):

```bash
python -m streamlit run app.py
```

### Access the Application

- The application will automatically open in your default web browser
- If it doesn't open automatically, navigate to: `http://localhost:8501`
- You should see the "🤗 AI Document Analyst" interface

## 📖 How to Use

### Step 1: Upload a PDF Document

1. Look at the **left sidebar** titled "📂 Document Center"
2. Click the **"Browse files"** button
3. Select a PDF file from your computer
4. The application will automatically process the document

### Step 2: Wait for Processing

- You'll see a spinner with the message "🧠 Processing document... (Splitting & Embedding)"
- The sidebar will show status updates
- Once complete, you'll see "✅ Indexed X chunks" in the sidebar

### Step 3: Ask Questions

1. Type your question in the **chat input box** at the bottom of the screen
2. Press **Enter** or click the send button
3. The AI will analyze the document and provide an answer based on the content
4. Continue the conversation by asking follow-up questions

### Example Questions

- "What is the main topic of this document?"
- "Summarize the key points from section 3"
- "What does the document say about [specific topic]?"
- "Are there any recommendations mentioned?"

## 📁 Project Structure

```
AI-Document-Analyst/
├── .streamlit/
│   └── secrets.toml          # Local Hugging Face token (ignored by Git)
├── app.py                    # Main application file
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── chroma_db/               # Vector database storage (auto-created)
```

## 🔧 Tech Stack

| Component | Technology |
|-----------|-----------|
| **Frontend Framework** | Streamlit |
| **LLM Orchestration** | LangChain |
| **Language Model** | Llama 3 8B Instruct via Hugging Face |
| **Embeddings** | HuggingFace `all-MiniLM-L6-v2` (local) |
| **Vector Store** | ChromaDB |
| **PDF Processing** | PyPDF |
| **Programming Language** | Python 3.10+ |

## ⚙️ Configuration

### Customizing the LLM

The `HuggingFaceEndpoint` in `app.py` uses these settings. Check that the selected model is available through your inference provider before changing it.

```python
repo_id = "meta-llama/Meta-Llama-3-8B-Instruct"
llm = HuggingFaceEndpoint(
    repo_id=repo_id,
    max_new_tokens=512,
    temperature=0.3,
    huggingfacehub_api_token=hf_token,
)
```

### Adjusting Chunk Size

Modify document chunking in `app.py`:

```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,      # Increase for longer chunks
    chunk_overlap=200     # Overlap between chunks
)
```

### Changing Retrieval Settings

Adjust how many relevant chunks to retrieve in `app.py`:

```python
retriever = st.session_state.vector_db.as_retriever(
    search_kwargs={"k": 5}  # Number of chunks to retrieve
)
```

## 🐛 Troubleshooting

### Issue: "streamlit: command not found"

**Solution**: Use the full Python module path:
```bash
python -m streamlit run app.py
```

### Issue: "No module named 'streamlit'" or dependency errors

**Solution**: Ensure all dependencies are installed:
```bash
python -m pip install -r requirements.txt --upgrade
```

### Issue: Application starts but no response from AI

1. If the app reports a missing token, check the spelling of `HUGGINGFACEHUB_API_TOKEN` in `.streamlit/secrets.toml` and restart Streamlit from the repository root.
2. For authorization errors, confirm that your token allows inference and your account has access to the model.
3. If the provider cannot serve the model, check the configured `repo_id` and provider availability.

### Issue: PDF processing fails

**Solution**: 
1. Ensure the PDF is not corrupted
2. Try a different PDF file
3. Check that the PDF is not password-protected
4. Verify you have enough disk space for the vector database

### Issue: Slow processing

**Solution**: 
- First-time run downloads the embedding model (~80MB), which may take time
- Large PDFs take longer to process
- Subsequent runs will be faster as the model is cached

### Issue: Port 8501 already in use

**Solution**: Use a different port:
```bash
streamlit run app.py --server.port 8502
```

## 🔒 Security Notes

- **API Keys**: Never commit your API keys to version control
- The repository excludes `.streamlit/secrets.toml` through `.gitignore`
- For production deployment, use environment variables or secure secret management

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is open source and available under the MIT License.

## 🆘 Support

If you encounter any issues or have questions:

1. Check the **Troubleshooting** section above
2. Review the terminal output for error messages
3. Ensure all prerequisites are installed correctly
4. Verify your Python version: `python --version`

## 🎯 Future Enhancements

- [ ] Support for multiple document formats (DOCX, TXT, etc.)
- [ ] Document comparison features
- [ ] Export chat history
- [ ] Multi-language support
- [ ] Custom embedding models
- [ ] Document summarization
- [ ] Citation tracking for answers

---

**Built with ❤️ using Python, Streamlit, and LangChain**
