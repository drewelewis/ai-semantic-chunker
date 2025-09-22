import os
import json
import asyncio
import re
from typing import List, Dict, Any, Optional
from datetime import datetime
import tiktoken
from dotenv import load_dotenv

# Azure AI Search imports
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.models import VectorizedQuery
from azure.core.credentials import AzureKeyCredential

# Azure OpenAI imports
from openai import AzureOpenAI

# Load environment variables
load_dotenv()

class AzureSemanticChunker:
    """
    A class to perform semantic chunking and indexing using Azure AI Search and Azure OpenAI.
    """
    
    def __init__(self):
        """Initialize the Azure Semantic Chunker with environment variables."""
        # Azure OpenAI configuration
        self.azure_endpoint = os.getenv("OPENAI_BASE")
        self.api_key = os.getenv("OPENAI_KEY")
        self.api_version = os.getenv("OPENAI_API_VERSION")
        self.deployment_name = os.getenv("OPENAI_MODEL_DEPLOYMENT_NAME")
        self.embedding_deployment_name = os.getenv("OPENAI_EMBEDDING_DEPLOYMENT_NAME")
        
        # Azure AI Search configuration
        self.search_endpoint = os.getenv("AI_SEARCH_ENDPOINT")
        self.search_key = os.getenv("AI_SEARCH_KEY")
        self.index_name_doing_business = os.getenv("AI_SEARCH_INDEX_NAME_DOING_BUSINESS")
        self.index_name_loan_origination = os.getenv("AI_SEARCH_INDEX_NAME_LOAN_ORIGINATION")
        self.embedding_dimension = int(os.getenv("AI_SEARCH_EMBEDDING_DIMENSION", "1536"))
        
        # Initialize clients
        self.openai_client = None
        self.search_index_client = None
        self.search_clients = {}
        
        # Tokenizer
        self.encoding = tiktoken.encoding_for_model("gpt-4")
        
        self._validate_config()
    
    def _validate_config(self):
        """Validate that all required environment variables are set."""
        required_vars = [
            "OPENAI_BASE", "OPENAI_KEY", "OPENAI_API_VERSION",
            "OPENAI_MODEL_DEPLOYMENT_NAME", "OPENAI_EMBEDDING_DEPLOYMENT_NAME",
            "AI_SEARCH_ENDPOINT", "AI_SEARCH_KEY",
            "AI_SEARCH_INDEX_NAME_DOING_BUSINESS", "AI_SEARCH_INDEX_NAME_LOAN_ORIGINATION"
        ]
        
        missing_vars = [var for var in required_vars if not os.getenv(var)]
        if missing_vars:
            raise ValueError(f"Missing required environment variables: {', '.join(missing_vars)}")
    
    async def initialize(self):
        """Initialize Azure OpenAI and Azure AI Search clients."""
        print("Initializing Azure OpenAI and Azure AI Search clients...")
        
        # Initialize Azure OpenAI client
        self.openai_client = AzureOpenAI(
            azure_endpoint=self.azure_endpoint,
            api_key=self.api_key,
            api_version=self.api_version
        )
        
        # Initialize Azure AI Search clients
        credential = AzureKeyCredential(self.search_key)
        self.search_index_client = SearchIndexClient(
            endpoint=self.search_endpoint,
            credential=credential
        )
        
        # Initialize search clients for each index
        self.search_clients['doing_business'] = SearchClient(
            endpoint=self.search_endpoint,
            index_name=self.index_name_doing_business,
            credential=credential
        )
        
        self.search_clients['loan_origination'] = SearchClient(
            endpoint=self.search_endpoint,
            index_name=self.index_name_loan_origination,
            credential=credential
        )
        
        print("Azure clients initialized successfully!")
    
    def count_tokens(self, text: str) -> int:
        """Count the number of tokens in a text string."""
        return len(self.encoding.encode(text))
    
    def split_by_sections(self, text: str) -> List[Dict[str, Any]]:
        """Split text by document sections based on patterns in the Fannie Mae guide."""
        sections = []
        
        # Patterns to identify different sections
        patterns = {
            'part': r'Part [A-Z]+[0-9]*,\s*(.+?)(?=\n)',
            'subpart': r'Subpart [A-Z]+[0-9]+,\s*(.+?)(?=\n)',
            'chapter': r'Chapter [A-Z]+[0-9]+-[0-9]+,\s*(.+?)(?=\n)',
            'section': r'Section [A-Z]+[0-9]+-[0-9]+\.[0-9]+,\s*(.+?)(?=\n)',
            'subsection': r'[A-Z]+[0-9]+-[0-9]+\.[0-9]+-[0-9]+,\s*(.+?)(?=\n|\([0-9]+/[0-9]+/[0-9]+\))',
            'page': r'--- Page ([0-9]+) ---'
        }
        
        lines = text.split('\n')
        current_section = {
            'content': '',
            'section_type': 'unknown',
            'section_title': 'Unknown Section',
            'page_number': 1,
            'part': '',
            'subpart': '',
            'chapter': '',
            'section': ''
        }
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Check for page markers
            page_match = re.search(patterns['page'], line)
            if page_match:
                current_section['page_number'] = int(page_match.group(1))
                continue
            
            # Check for different section types
            section_found = False
            for section_type, pattern in patterns.items():
                if section_type == 'page':
                    continue
                
                match = re.search(pattern, line, re.IGNORECASE)
                if match:
                    # Save current section if it has content
                    if current_section['content'].strip():
                        sections.append(current_section.copy())
                    
                    # Start new section
                    current_section = {
                        'content': line + '\n',
                        'section_type': section_type,
                        'section_title': match.group(1) if match.groups() else line,
                        'page_number': current_section['page_number'],
                        'part': current_section.get('part', ''),
                        'subpart': current_section.get('subpart', ''),
                        'chapter': current_section.get('chapter', ''),
                        'section': current_section.get('section', '')
                    }
                    
                    # Update hierarchical structure
                    if section_type == 'part':
                        current_section['part'] = match.group(1) if match.groups() else line
                    elif section_type == 'subpart':
                        current_section['subpart'] = match.group(1) if match.groups() else line
                    elif section_type == 'chapter':
                        current_section['chapter'] = match.group(1) if match.groups() else line
                    elif section_type == 'section':
                        current_section['section'] = match.group(1) if match.groups() else line
                    
                    section_found = True
                    break
            
            if not section_found:
                current_section['content'] += line + '\n'
        
        # Add the last section
        if current_section['content'].strip():
            sections.append(current_section)
        
        return sections
    
    def chunk_by_token_limit(self, text: str, max_tokens: int = 512, overlap_tokens: int = 50) -> List[str]:
        """Chunk text by token limit with overlap."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = []
        current_tokens = 0
        
        for sentence in sentences:
            sentence_tokens = self.count_tokens(sentence)
            
            if current_tokens + sentence_tokens > max_tokens and current_chunk:
                chunks.append(' '.join(current_chunk))
                
                # Create overlap
                overlap_sentences = []
                overlap_token_count = 0
                for i in range(len(current_chunk) - 1, -1, -1):
                    sent_tokens = self.count_tokens(current_chunk[i])
                    if overlap_token_count + sent_tokens <= overlap_tokens:
                        overlap_sentences.insert(0, current_chunk[i])
                        overlap_token_count += sent_tokens
                    else:
                        break
                
                current_chunk = overlap_sentences
                current_tokens = overlap_token_count
            
            current_chunk.append(sentence)
            current_tokens += sentence_tokens
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks
    
    async def get_embedding(self, text: str) -> List[float]:
        """Get embedding for text using Azure OpenAI."""
        try:
            response = self.openai_client.embeddings.create(
                model=self.embedding_deployment_name,
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"Error getting embedding: {e}")
            return [0.0] * self.embedding_dimension
    
    async def chunk_and_categorize_content(self, text: str, max_tokens: int = 512) -> List[Dict[str, Any]]:
        """Chunk content and categorize it for appropriate indexing."""
        sections = self.split_by_sections(text)
        all_chunks = []
        
        for section in sections:
            section_content = section['content']
            
            # Determine category based on content
            category = self._determine_category(section)
            
            # If section is too large, chunk it
            if self.count_tokens(section_content) > max_tokens:
                text_chunks = self.chunk_by_token_limit(section_content, max_tokens)
                for i, chunk in enumerate(text_chunks):
                    chunk_data = {
                        'content': chunk,
                        'title': section['section_title'],
                        'section': f"{section['section_type']}: {section['section_title']}",
                        'page_number': section['page_number'],
                        'chunk_number': i + 1,
                        'token_count': self.count_tokens(chunk),
                        'chunk_type': 'sub_chunk',
                        'category': category,
                        'part': section.get('part', ''),
                        'subpart': section.get('subpart', ''),
                        'chapter': section.get('chapter', ''),
                        'section_name': section.get('section', '')
                    }
                    all_chunks.append(chunk_data)
            else:
                chunk_data = {
                    'content': section_content,
                    'title': section['section_title'],
                    'section': f"{section['section_type']}: {section['section_title']}",
                    'page_number': section['page_number'],
                    'chunk_number': 1,
                    'token_count': self.count_tokens(section_content),
                    'chunk_type': 'full_section',
                    'category': category,
                    'part': section.get('part', ''),
                    'subpart': section.get('subpart', ''),
                    'chapter': section.get('chapter', ''),
                    'section_name': section.get('section', '')
                }
                all_chunks.append(chunk_data)
        
        return all_chunks
    
    def _determine_category(self, section: Dict[str, Any]) -> str:
        """Determine which category/index a section belongs to."""
        content = section['content'].lower()
        title = section['section_title'].lower()
        
        # Keywords for "doing business" category
        doing_business_keywords = [
            'approval', 'qualification', 'contract', 'eligibility', 'seller', 'servicer',
            'lender', 'application', 'representations', 'warranties', 'breach',
            'compliance', 'requirements', 'laws', 'third-party', 'lending functions',
            'servicing arrangements', 'fidelity bond', 'errors and omissions',
            'maintaining', 'financial statements', 'reports'
        ]
        
        # Keywords for "loan origination" category
        loan_origination_keywords = [
            'loan application', 'package', 'documentation', 'mortgage eligibility',
            'occupancy', 'ltv', 'cltv', 'hcltv', 'subordinate financing', 'loan purpose',
            'purchase transactions', 'refinance', 'amortization', 'borrower eligibility',
            'property eligibility', 'underwriting', 'desktop underwriter', 'income assessment',
            'employment', 'self-employment', 'credit', 'assets', 'liabilities'
        ]
        
        # Check content for keywords
        doing_business_score = sum(1 for keyword in doing_business_keywords 
                                 if keyword in content or keyword in title)
        loan_origination_score = sum(1 for keyword in loan_origination_keywords 
                                   if keyword in content or keyword in title)
        
        # Also check part/subpart structure
        part_info = section.get('part', '').lower()
        if 'part a' in part_info or 'doing business' in part_info:
            doing_business_score += 3
        elif 'part b' in part_info or 'origination' in part_info:
            loan_origination_score += 3
        
        return 'doing_business' if doing_business_score >= loan_origination_score else 'loan_origination'
    
    async def create_indexes(self):
        """Create the Azure AI Search indexes if they don't exist."""
        print("Creating Azure AI Search indexes...")
        
        # Load index configurations
        with open('index_config_doing_business.json', 'r') as f:
            doing_business_config = json.load(f)
        
        with open('index_config_loan_origination.json', 'r') as f:
            loan_origination_config = json.load(f)
        
        try:
            # Create doing business index
            self.search_index_client.create_index(doing_business_config)
            print(f"Created index: {self.index_name_doing_business}")
        except Exception as e:
            if "already exists" in str(e).lower():
                print(f"Index {self.index_name_doing_business} already exists")
            else:
                print(f"Error creating doing business index: {e}")
        
        try:
            # Create loan origination index
            self.search_index_client.create_index(loan_origination_config)
            print(f"Created index: {self.index_name_loan_origination}")
        except Exception as e:
            if "already exists" in str(e).lower():
                print(f"Index {self.index_name_loan_origination} already exists")
            else:
                print(f"Error creating loan origination index: {e}")
    
    async def index_chunks(self, chunks: List[Dict[str, Any]], document_name: str = "Fannie Mae Selling Guide"):
        """Index chunks into appropriate Azure AI Search indexes."""
        print(f"Indexing {len(chunks)} chunks...")
        
        doing_business_docs = []
        loan_origination_docs = []
        
        for i, chunk in enumerate(chunks):
            # Get embedding for the chunk
            embedding = await self.get_embedding(chunk['content'])
            
            # Create document for indexing
            doc = {
                'id': f"{chunk['category']}_{i}_{chunk['page_number']}_{chunk['chunk_number']}",
                'content': chunk['content'],
                'title': chunk['title'],
                'section': chunk['section'],
                'page_number': chunk['page_number'],
                'chunk_number': chunk['chunk_number'],
                'token_count': chunk['token_count'],
                'chunk_type': chunk['chunk_type'],
                'content_vector': embedding,
                'created_date': datetime.utcnow().isoformat() + 'Z',
                'document_name': document_name,
                'category': chunk['category']
            }
            
            # Route to appropriate index
            if chunk['category'] == 'doing_business':
                doing_business_docs.append(doc)
            else:
                loan_origination_docs.append(doc)
            
            if i % 10 == 0:
                print(f"Processed {i+1}/{len(chunks)} chunks...")
        
        # Upload to indexes
        if doing_business_docs:
            try:
                result = self.search_clients['doing_business'].upload_documents(doing_business_docs)
                print(f"Uploaded {len(doing_business_docs)} documents to doing business index")
            except Exception as e:
                print(f"Error uploading to doing business index: {e}")
        
        if loan_origination_docs:
            try:
                result = self.search_clients['loan_origination'].upload_documents(loan_origination_docs)
                print(f"Uploaded {len(loan_origination_docs)} documents to loan origination index")
            except Exception as e:
                print(f"Error uploading to loan origination index: {e}")
        
        print("Indexing complete!")
    
    def print_chunk_summary(self, chunks: List[Dict[str, Any]]):
        """Print a summary of the chunks and their categorization."""
        doing_business_count = sum(1 for chunk in chunks if chunk['category'] == 'doing_business')
        loan_origination_count = sum(1 for chunk in chunks if chunk['category'] == 'loan_origination')
        total_tokens = sum(chunk['token_count'] for chunk in chunks)
        
        print(f"\n{'='*60}")
        print(f"SEMANTIC CHUNKING SUMMARY")
        print(f"{'='*60}")
        print(f"Total chunks: {len(chunks)}")
        print(f"Doing Business chunks: {doing_business_count}")
        print(f"Loan Origination chunks: {loan_origination_count}")
        print(f"Total tokens: {total_tokens}")
        print(f"Average tokens per chunk: {total_tokens/len(chunks):.1f}")
        print(f"{'='*60}")
        
        # Show sample chunks from each category
        print(f"\nSAMPLE CHUNKS:")
        print(f"{'='*60}")
        
        for category in ['doing_business', 'loan_origination']:
            category_chunks = [c for c in chunks if c['category'] == category]
            if category_chunks:
                sample = category_chunks[0]
                print(f"\n{category.upper()} SAMPLE:")
                print(f"Title: {sample['title']}")
                print(f"Section: {sample['section']}")
                print(f"Page: {sample['page_number']}")
                print(f"Tokens: {sample['token_count']}")
                print(f"Content preview: {sample['content'][:200]}...")