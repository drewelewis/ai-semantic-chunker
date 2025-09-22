import os
import asyncio
from typing import List, Dict, Any
from semantic_kernel import Kernel
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion
from semantic_kernel.core_plugins.text_memory_plugin import TextMemoryPlugin
from semantic_kernel.memory.semantic_text_memory import SemanticTextMemory
from semantic_kernel.connectors.memory.azure_cognitive_search import AzureCognitiveSearchMemoryStore
from semantic_kernel.connectors.ai.open_ai import OpenAITextEmbedding
import tiktoken

class SemanticChunker:
    """
    A class to perform semantic chunking of text using Semantic Kernel.
    """
    
    def __init__(self, api_key: str = None, model: str = "gpt-3.5-turbo", embedding_model: str = "text-embedding-ada-002"):
        """
        Initialize the SemanticChunker.
        
        Args:
            api_key (str): OpenAI API key. If None, will try to get from environment variable OPENAI_API_KEY
            model (str): The OpenAI model to use for text processing
            embedding_model (str): The OpenAI embedding model to use
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable or pass api_key parameter.")
        
        self.model = model
        self.embedding_model = embedding_model
        self.kernel = None
        self.memory = None
        self.encoding = tiktoken.encoding_for_model("gpt-3.5-turbo")
        
    async def initialize(self):
        """Initialize the Semantic Kernel and memory components."""
        # Create kernel
        self.kernel = Kernel()
        
        # Add OpenAI chat completion service
        chat_service = OpenAIChatCompletion(
            ai_model_id=self.model,
            api_key=self.api_key,
            service_id="chat"
        )
        self.kernel.add_service(chat_service)
        
        # Add OpenAI text embedding service
        embedding_service = OpenAITextEmbedding(
            ai_model_id=self.embedding_model,
            api_key=self.api_key,
            service_id="embedding"
        )
        self.kernel.add_service(embedding_service)
        
        # Create semantic text memory
        self.memory = SemanticTextMemory(
            storage=AzureCognitiveSearchMemoryStore("localhost"),  # You can replace with other memory stores
            embeddings_generator=embedding_service
        )
        
        print("Semantic Kernel initialized successfully!")
    
    def count_tokens(self, text: str) -> int:
        """Count the number of tokens in a text string."""
        return len(self.encoding.encode(text))
    
    def split_by_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        import re
        # Simple sentence splitting - you might want to use more sophisticated methods
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def split_by_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs."""
        paragraphs = text.split('\n\n')
        return [p.strip() for p in paragraphs if p.strip()]
    
    def chunk_by_token_limit(self, text: str, max_tokens: int = 512, overlap_tokens: int = 50) -> List[str]:
        """
        Chunk text by token limit with overlap.
        
        Args:
            text (str): Text to chunk
            max_tokens (int): Maximum tokens per chunk
            overlap_tokens (int): Number of tokens to overlap between chunks
            
        Returns:
            List[str]: List of text chunks
        """
        sentences = self.split_by_sentences(text)
        chunks = []
        current_chunk = []
        current_tokens = 0
        
        for sentence in sentences:
            sentence_tokens = self.count_tokens(sentence)
            
            # If adding this sentence would exceed the limit, save current chunk
            if current_tokens + sentence_tokens > max_tokens and current_chunk:
                chunks.append(' '.join(current_chunk))
                
                # Create overlap by keeping last few sentences
                overlap_sentences = []
                overlap_tokens = 0
                for i in range(len(current_chunk) - 1, -1, -1):
                    sent_tokens = self.count_tokens(current_chunk[i])
                    if overlap_tokens + sent_tokens <= overlap_tokens:
                        overlap_sentences.insert(0, current_chunk[i])
                        overlap_tokens += sent_tokens
                    else:
                        break
                
                current_chunk = overlap_sentences
                current_tokens = overlap_tokens
            
            current_chunk.append(sentence)
            current_tokens += sentence_tokens
        
        # Add the last chunk if it has content
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks
    
    async def semantic_chunk_by_similarity(self, text: str, similarity_threshold: float = 0.8, max_tokens: int = 512) -> List[Dict[str, Any]]:
        """
        Perform semantic chunking based on content similarity.
        
        Args:
            text (str): Text to chunk
            similarity_threshold (float): Similarity threshold for grouping content
            max_tokens (int): Maximum tokens per chunk
            
        Returns:
            List[Dict[str, Any]]: List of semantic chunks with metadata
        """
        if not self.memory:
            await self.initialize()
        
        # First, split into smaller segments
        segments = self.split_by_paragraphs(text)
        if not segments:
            segments = self.split_by_sentences(text)
        
        chunks = []
        current_chunk = []
        current_tokens = 0
        chunk_id = 0
        
        for i, segment in enumerate(segments):
            segment_tokens = self.count_tokens(segment)
            
            # If segment is too large, split it further
            if segment_tokens > max_tokens:
                sub_chunks = self.chunk_by_token_limit(segment, max_tokens)
                for sub_chunk in sub_chunks:
                    chunks.append({
                        'id': chunk_id,
                        'content': sub_chunk,
                        'tokens': self.count_tokens(sub_chunk),
                        'type': 'large_segment_split'
                    })
                    chunk_id += 1
                continue
            
            # If adding this segment would exceed token limit
            if current_tokens + segment_tokens > max_tokens and current_chunk:
                # Save current chunk
                chunk_content = '\n\n'.join(current_chunk)
                chunks.append({
                    'id': chunk_id,
                    'content': chunk_content,
                    'tokens': current_tokens,
                    'type': 'semantic_group'
                })
                chunk_id += 1
                
                # Start new chunk
                current_chunk = [segment]
                current_tokens = segment_tokens
            else:
                # Add to current chunk
                current_chunk.append(segment)
                current_tokens += segment_tokens
        
        # Add final chunk
        if current_chunk:
            chunk_content = '\n\n'.join(current_chunk)
            chunks.append({
                'id': chunk_id,
                'content': chunk_content,
                'tokens': current_tokens,
                'type': 'semantic_group'
            })
        
        return chunks
    
    async def chunk_text(self, text: str, method: str = "semantic", **kwargs) -> List[Dict[str, Any]]:
        """
        Chunk text using the specified method.
        
        Args:
            text (str): Text to chunk
            method (str): Chunking method - "semantic", "token", "paragraph", "sentence"
            **kwargs: Additional arguments for specific methods
            
        Returns:
            List[Dict[str, Any]]: List of chunks with metadata
        """
        if method == "semantic":
            return await self.semantic_chunk_by_similarity(text, **kwargs)
        elif method == "token":
            max_tokens = kwargs.get("max_tokens", 512)
            overlap_tokens = kwargs.get("overlap_tokens", 50)
            raw_chunks = self.chunk_by_token_limit(text, max_tokens, overlap_tokens)
            return [
                {
                    'id': i,
                    'content': chunk,
                    'tokens': self.count_tokens(chunk),
                    'type': 'token_based'
                }
                for i, chunk in enumerate(raw_chunks)
            ]
        elif method == "paragraph":
            paragraphs = self.split_by_paragraphs(text)
            return [
                {
                    'id': i,
                    'content': para,
                    'tokens': self.count_tokens(para),
                    'type': 'paragraph'
                }
                for i, para in enumerate(paragraphs)
            ]
        elif method == "sentence":
            sentences = self.split_by_sentences(text)
            return [
                {
                    'id': i,
                    'content': sent,
                    'tokens': self.count_tokens(sent),
                    'type': 'sentence'
                }
                for i, sent in enumerate(sentences)
            ]
        else:
            raise ValueError(f"Unknown chunking method: {method}")
    
    def print_chunk_summary(self, chunks: List[Dict[str, Any]]):
        """Print a summary of the chunks."""
        total_chunks = len(chunks)
        total_tokens = sum(chunk['tokens'] for chunk in chunks)
        avg_tokens = total_tokens / total_chunks if total_chunks > 0 else 0
        
        print(f"\n{'='*60}")
        print(f"CHUNK SUMMARY")
        print(f"{'='*60}")
        print(f"Total chunks: {total_chunks}")
        print(f"Total tokens: {total_tokens}")
        print(f"Average tokens per chunk: {avg_tokens:.1f}")
        print(f"{'='*60}")
        
        for i, chunk in enumerate(chunks):
            print(f"\nChunk {i+1} (ID: {chunk['id']}, Type: {chunk['type']}, Tokens: {chunk['tokens']}):")
            print(f"{chunk['content'][:200]}...")
            if i >= 4:  # Only show first 5 chunks in summary
                print(f"\n... and {total_chunks - 5} more chunks")
                break