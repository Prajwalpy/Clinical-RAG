# C.E.R.A - Clinical Equipment Retrieval Assistant

Professional RAG-based medical device knowledge base for ventilator manuals with device-aware retrieval and multi-device comparison support.

## Features

- 🎯 **Device-Aware Retrieval**: Intelligently identifies and retrieves from specific ventilator manuals
- 🔀 **Multi-Device Comparisons**: Compare specifications and procedures across devices
- 📚 **Citation Tracking**: All responses include source references with page numbers
- ✅ **Response Validation**: Built-in quality checks to prevent hallucinations
- 📊 **Query Analytics**: Track usage patterns and retrieval statistics
- 🎨 **Professional UI**: Clean, accessible, responsive design

## Supported Devices

- Medtronic PB980
- Hamilton G5
- Maquet Servo-U
- Dräger Evita 4

## Setup

### Prerequisites

- Python 3.9+
- Google Gemini API key
- LlamaParse API key

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd clinical-rag
```

2. Create virtual environment:
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
# or
source .venv/bin/activate  # Linux/Mac
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Create `.env` file:
```env
GOOGLE_API_KEY=your_google_api_key_here
LLAMA_CLOUD_API_KEY=your_llama_cloud_api_key_here
```

5. Add PDF manuals to `./manuals/` directory

6. Run the application:
```bash
streamlit run app.py
```

## Project Structure

```
clinical-rag/
├── app.py              # Entry point
├── frontend.py         # Streamlit UI
├── backend.py          # RAG engine
├── requirements.txt    # Dependencies
├── .env               # API keys (not in git)
├── .gitignore         # Git ignore rules
├── manuals/           # PDF device manuals
├── chroma_db/         # Vector database (auto-generated)
└── query_logs.jsonl   # Query logs (auto-generated)
```

## Usage

### Simple Queries
- "What are the alarm settings on PB980?"
- "Explain PEEP configuration for Hamilton G5"

### Device Comparisons
- "Compare ventilation modes between PB980 and Hamilton G5"
- "What are the differences in alarm systems across all devices?"

### Troubleshooting
- "How to resolve high pressure alarm on Servo-U?"
- "Troubleshooting steps for Evita 4 connectivity issues"

## API Keys

### Google Gemini API
1. Visit https://makersuite.google.com/app/apikey
2. Create API key
3. Add to `.env` as `GOOGLE_API_KEY`

### LlamaParse API
1. Visit https://cloud.llamaindex.ai
2. Create API key
3. Add to `.env` as `LLAMA_CLOUD_API_KEY`

## Troubleshooting

### Initialization Failed
- Check API keys in `.env` file
- Verify PDF files exist in `./manuals/`
- Try deleting `./chroma_db/` to rebuild index

### Slow Response Times
- First query initializes embeddings (slower)
- Subsequent queries use cached embeddings (faster)
- Check network connectivity

### Incorrect Responses
- Ensure PDF manuals are complete and readable
- Check query logs in `query_logs.jsonl` for patterns
- Report persistent issues with query examples

## Security

- Never commit `.env` file
- Keep `query_logs.jsonl` private (may contain sensitive queries)
- Regularly review API key usage
- Use environment-specific API keys for dev/prod

## License

[Add your license here]

## Support

For issues, questions, or contributions, contact your system administrator.
