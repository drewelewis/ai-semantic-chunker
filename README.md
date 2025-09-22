# AI Semantic Chunker

A comprehensive semantic chunking system that processes PDF documents and indexes them into Azure AI Search using Semantic Kernel and Azure OpenAI embeddings. This system automatically categorizes content into specialized indexes for improved search and retrieval.

## 🎯 Overview

This project processes large PDF documents (like the Fannie Mae Selling Guide) and breaks them down into semantically meaningful chunks. The content is automatically categorized and indexed into two specialized Azure AI Search indexes:

- **Doing Business Index**: Content related to seller/servicer approval, contracts, compliance, and business requirements
- **Loan Origination Index**: Content related to loan applications, eligibility, underwriting, and borrower requirements

## 🏗️ Architecture

```
PDF Document → Text Extraction → Semantic Chunking → Content Categorization → Dual Index Storage
     ↓              ↓                    ↓                    ↓                    ↓
Fannie Mae     pypdf Library    Semantic Kernel    AI Classification    Azure AI Search
 Guide                                                                    + OpenAI Embeddings
```

## 📁 Project Structure

```
ai-semantic-chunker/
├── documents/
│   └── Fanny_and_Freddie_Selling-Guide_09-03-25_highlighting.pdf
├── azure_semantic_chunker.py          # Main chunking class with Azure integration
├── main_azure_chunker.py              # Primary processing script
├── test_search.py                     # Search testing and validation
├── pdf_reader.py                      # Basic PDF text extraction
├── semantic_chunker.py                # Original SK chunker (standalone)
├── main_semantic.py                   # Original semantic processing
├── index_config_doing_business.json   # Azure Search index schema
├── index_config_loan_origination.json # Azure Search index schema
├── install_azure_packages.bat         # Package installation script
├── requirements.txt                   # Python dependencies
├── .env                              # Environment configuration
└── README.md                         # This file
```

## 🔧 Prerequisites

- Python 3.8+
- Azure OpenAI Service with:
  - GPT-4 deployment for text processing
  - text-embedding-3-small deployment for embeddings
- Azure AI Search Service with:
  - Standard tier or higher (for vector search)
  - API key authentication

## ⚙️ Configuration

### Environment Variables (.env)

```bash
# Azure OpenAI Configuration
OPENAI_BASE=https://your-instance.openai.azure.com/
OPENAI_KEY=your-openai-api-key
OPENAI_API_VERSION=2024-08-01-preview
OPENAI_MODEL_DEPLOYMENT_NAME=gpt-4o-2
OPENAI_EMBEDDING_DEPLOYMENT_NAME=text-embedding-3-small
OPENAI_EMBEDDING_MODEL_API_VERSION=2024-02-01

# Azure AI Search Configuration
AI_SEARCH_ENDPOINT=https://your-search-service.search.windows.net
AI_SEARCH_KEY=your-search-api-key
AI_SEARCH_INDEX_NAME_DOING_BUSINESS=ai-chunking-index-doing-business
AI_SEARCH_INDEX_NAME_LOAN_ORIGINATION=ai-chunking-index-loan-origination
AI_SEARCH_EMBEDDING_DIMENSION=1536

# Azure Resource Group (optional)
RESOURCE_GROUP=your-resource-group
```

## 🚀 Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd ai-semantic-chunker
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   
   Or use the provided batch file (Windows):
   ```bash
   install_azure_packages.bat
   ```

3. **Configure environment**
   - Copy `.env.example` to `.env` (if provided)
   - Update `.env` with your Azure credentials and endpoints

## 📖 Usage

### Primary Processing Pipeline

1. **Extract and Process PDF**
   ```bash
   python main_azure_chunker.py
   ```
   
   This script will:
   - Extract text from your PDF document
   - Perform semantic chunking with token optimization
   - Categorize content into appropriate indexes
   - Create Azure AI Search indexes if they don't exist
   - Generate embeddings using Azure OpenAI
   - Upload chunks to the respective indexes

### Search and Testing

2. **Test Search Functionality**
   ```bash
   python test_search.py
   ```
   
   This provides:
   - Pre-defined test queries
   - Interactive search mode
   - Hybrid search (text + vector) across both indexes
   - Detailed result analysis

### Basic PDF Reading

3. **Simple PDF Extraction**
   ```bash
   python pdf_reader.py
   ```
   
   For basic text extraction without semantic processing.

## 🔍 Key Features

### Intelligent Content Categorization

The system automatically analyzes content and routes it to appropriate indexes based on:

- **Keyword Analysis**: Identifies domain-specific terms
- **Document Structure**: Understands Fannie Mae guide organization
- **Content Context**: Analyzes surrounding text for context clues

### Chunking Strategy: Structure-Aware Rule-Based Approach

**Important Note**: This system uses **"Intelligent Structure-Based Chunking"** rather than true semantic chunking. Here's what that means:

#### Current Approach ✅ (Structure-Aware Rule-Based)
- **Document Structure Recognition**: Uses regex patterns to identify Parts, Chapters, Sections
- **Token-Aware Splitting**: Respects model token limits (default: 512 tokens)
- **Hierarchical Preservation**: Maintains document organization and page references
- **Keyword-Based Categorization**: Routes content using domain-specific term matching
- **Overlap Management**: Maintains context with configurable overlap between chunks

```python
# Example: Current chunking approach
patterns = {
    'part': r'Part [A-Z]+[0-9]*,\s*(.+?)(?=\n)',
    'chapter': r'Chapter [A-Z]+[0-9]+-[0-9]+,\s*(.+?)(?=\n)',
    'section': r'Section [A-Z]+[0-9]+-[0-9]+\.[0-9]+,\s*(.+?)(?=\n)'
}
# Splits based on document structure, not semantic meaning
```

#### What True Semantic Chunking Would Look Like ❌ (Not Implemented)
- **Embedding-Based Similarity**: Group content by semantic meaning using vector similarity
- **Topic Boundary Detection**: Use LLM analysis to identify where topics change
- **Coherence Scoring**: Group sentences based on semantic coherence rather than structure
- **Cross-Section Grouping**: Combine related content across document boundaries

```python
# Example: True semantic chunking (not implemented)
async def semantic_chunk_by_similarity(text, threshold=0.8):
    sentences = split_sentences(text)
    embeddings = [await get_embedding(sent) for sent in sentences]
    
    # Group by semantic similarity, not document structure
    chunks = group_by_similarity(sentences, embeddings, threshold)
```

#### Why Structure-Based Chunking is Better for This Use Case

**Advantages for Regulatory Documents**:
- ✅ **Preserves Legal Structure**: Regulatory documents rely on hierarchical organization
- ✅ **User Expectations**: Users expect to find content in specific sections
- ✅ **Fast Processing**: No LLM calls needed for chunking decisions
- ✅ **Cost Effective**: Minimal API usage during processing
- ✅ **Reliable**: Consistent results across document versions
- ✅ **Searchable Structure**: Users can filter by Part, Chapter, Section

**When True Semantic Chunking Would Be Better**:
- ❌ Unstructured documents (novels, research papers, articles)
- ❌ Cross-topic content analysis needs
- ❌ When document structure doesn't reflect content organization
- ❌ Narrative or conversational content

#### Chunking Configuration Options

The system provides multiple chunking strategies:

1. **Structure-Based Chunking** (Primary)
   ```python
   chunks = await chunker.chunk_and_categorize_content(text, max_tokens=512)
   ```

2. **Token-Based Chunking** (Fallback)
   ```python
   chunks = chunker.chunk_by_token_limit(text, max_tokens=512, overlap_tokens=50)
   ```

3. **Section-Based Chunking** (Alternative)
   ```python
   sections = chunker.split_by_sections(text)
   ```

### Hybrid Search Capabilities

- **Vector Search**: Semantic similarity using embeddings
- **Text Search**: Traditional keyword-based search
- **Combined Results**: Hybrid ranking for optimal relevance
- **Faceted Search**: Filter by category, page, section, etc.

## 📊 Index Schemas

### Common Fields (Both Indexes)

| Field | Type | Description |
|-------|------|-------------|
| `id` | String | Unique chunk identifier |
| `content` | String | Main text content |
| `title` | String | Section/chapter title |
| `section` | String | Hierarchical section info |
| `page_number` | Integer | Source page number |
| `chunk_number` | Integer | Chunk sequence within section |
| `token_count` | Integer | Number of tokens in chunk |
| `chunk_type` | String | full_section or sub_chunk |
| `content_vector` | Vector | 1536-dimensional embedding |
| `created_date` | DateTime | Processing timestamp |
| `document_name` | String | Source document name |
| `category` | String | Index category |

### Semantic Search Configuration

Both indexes include:
- **Vector Search**: HNSW algorithm with cosine similarity
- **Semantic Search**: Microsoft's semantic ranking
- **Faceted Navigation**: Multi-dimensional filtering
- **Auto-complete**: Suggested search completions

## 🎯 Content Categories

### Doing Business Index
Captures content related to:
- Seller/Servicer approval and qualification
- Contractual obligations and representations
- Compliance requirements and legal frameworks
- Third-party arrangements and servicing
- Financial reporting and eligibility maintenance

### Loan Origination Index
Captures content related to:
- Loan application requirements and documentation
- Borrower and property eligibility criteria
- Underwriting processes and Desktop Underwriter
- Income assessment and employment verification
- Loan types and amortization structures

## 🔧 Customization

### Understanding Chunking Approaches: Technical Comparison

| Aspect | Current System (Structure-Based) | True Semantic Chunking | Simple Fixed Chunking |
|--------|----------------------------------|------------------------|----------------------|
| **Method** | Regex + Document Structure | Embeddings + Similarity | Fixed Size/Sentence Count |
| **LLM Required** | No (only for embeddings) | Yes (for boundary detection) | No |
| **Processing Speed** | Fast | Slow | Very Fast |
| **Cost** | Low | High | Very Low |
| **Accuracy for Structured Docs** | Excellent | Good | Poor |
| **Accuracy for Unstructured Docs** | Poor | Excellent | Fair |
| **Maintains Document Logic** | Yes | No | No |
| **Cross-Topic Grouping** | No | Yes | No |

### Current Implementation Details

**Chunking Pipeline**:
```
PDF Text → Structure Detection → Section Splitting → Token Validation → Category Assignment → Index Routing
```

**No LLM Required For**:
- Text splitting and chunking
- Content categorization
- Index routing decisions
- Document structure analysis

**LLM Only Used For**:
- Generating embeddings for vector search
- Potential future enhancements

### Alternative Implementations Available

#### 1. Pure Rule-Based (No LLM Dependencies)
```python
# Minimal dependencies version
def simple_structure_chunk(text, max_chars=2000):
    sections = re.split(r'(Part|Chapter|Section)', text)
    return [section[:max_chars] for section in sections if section.strip()]
```

#### 2. True Semantic Chunking (High LLM Usage)
```python
# Would require significant LLM calls
async def true_semantic_chunk(text, similarity_threshold=0.8):
    sentences = nltk.sent_tokenize(text)
    embeddings = [await get_embedding(sent) for sent in sentences]
    # Group by semantic similarity rather than structure
    return group_by_semantic_similarity(sentences, embeddings, threshold)
```

#### 3. Hybrid Approach (Best of Both)
```python
# Combines structure awareness with semantic validation
async def hybrid_chunk(text):
    # First split by structure
    structural_chunks = split_by_document_structure(text)
    # Then validate semantic coherence within chunks
    validated_chunks = await validate_semantic_coherence(structural_chunks)
    return validated_chunks
```

### Adjusting Chunk Size
```python
# In main_azure_chunker.py
chunks = await chunker.chunk_and_categorize_content(
    extracted_text, 
    max_tokens=512  # Adjust as needed
)
```

### Modifying Categorization Logic
Update the `_determine_category()` method in `azure_semantic_chunker.py` to adjust how content is classified between indexes.

### Adding New Fields
Modify the JSON schema files:
- `index_config_doing_business.json`
- `index_config_loan_origination.json`

## 📈 Performance Considerations

- **Batch Processing**: Chunks are processed in batches for efficiency
- **Rate Limiting**: Built-in handling for Azure API limits
- **Memory Management**: Streaming processing for large documents
- **Error Recovery**: Robust error handling with detailed logging

## 🧪 Testing Queries

The system comes with pre-configured test queries:

1. "seller servicer approval requirements"
2. "loan to value ratio LTV requirements"
3. "borrower income documentation requirements"
4. "property eligibility criteria"
5. "representations and warranties"

## 📝 Output Files

The processing generates several output files:

- `extracted_text.txt` - Raw extracted PDF text
- `chunks_doing_business.json` - Doing business chunks
- `chunks_loan_origination.json` - Loan origination chunks
- `chunks_all.json` - Combined chunks with metadata

## 🐛 Troubleshooting

### Common Issues

1. **Azure Authentication Errors**
   - Verify API keys and endpoints in `.env`
   - Check Azure service availability

2. **Index Creation Failures**
   - Ensure Azure AI Search has sufficient permissions
   - Verify index names don't conflict with existing indexes

3. **Embedding Generation Errors**
   - Check Azure OpenAI deployment status
   - Verify embedding model deployment name

4. **Large Document Processing**
   - Monitor memory usage for very large PDFs
   - Consider processing in smaller batches

### Debug Mode

Enable detailed logging by modifying the print statements in the chunker classes or adding Python logging configuration.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -am 'Add new feature'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Create a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Azure OpenAI for powerful language models and embeddings
- Azure AI Search for enterprise-grade search capabilities
- Semantic Kernel for orchestrating AI workflows
- pypdf for reliable PDF text extraction

## 📞 Support

For issues and questions:
1. Check the troubleshooting section above
2. Review Azure service status and quotas
3. Examine output logs for specific error messages
4. Create an issue in the repository with detailed error information
