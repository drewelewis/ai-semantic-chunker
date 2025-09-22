import os
import asyncio
from pypdf import PdfReader
from semantic_chunker import SemanticChunker

async def main():
    """Main function to demonstrate PDF reading and semantic chunking."""
    
    # Path to your PDF file
    pdf_path = "documents/Fanny_and_Freddie_Selling-Guide_09-03-25_highlighting.pdf"
    
    # Check if file exists
    if not os.path.exists(pdf_path):
        print(f"File not found: {pdf_path}")
        return
    
    print(f"Reading PDF file: {pdf_path}")
    
    # Read the PDF
    extracted_text = read_pdf(pdf_path)
    
    if not extracted_text:
        print("Failed to extract text from PDF")
        return
    
    print(f"\nExtracted {len(extracted_text)} characters from PDF")
    
    # Check if OpenAI API key is available
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("\n" + "="*60)
        print("WARNING: OPENAI_API_KEY not found in environment variables")
        print("Please set your OpenAI API key to use semantic chunking.")
        print("You can set it by creating a .env file or setting the environment variable.")
        print("="*60)
        
        # Fallback to simple token-based chunking without API
        print("\nFalling back to simple token-based chunking...")
        simple_chunker = SemanticChunker()
        
        # Simple chunking without API calls
        chunks = simple_chunker.chunk_by_token_limit(extracted_text, max_tokens=512, overlap_tokens=50)
        simple_chunks = [
            {
                'id': i,
                'content': chunk,
                'tokens': simple_chunker.count_tokens(chunk),
                'type': 'token_based'
            }
            for i, chunk in enumerate(chunks)
        ]
        
        print_simple_chunk_summary(simple_chunks)
        save_chunks_to_file(simple_chunks, "chunks_simple.txt")
        return
    
    try:
        # Initialize semantic chunker
        print("\nInitializing Semantic Chunker...")
        chunker = SemanticChunker(api_key=api_key)
        await chunker.initialize()
        
        print("Semantic Kernel initialized successfully!")
        
        # Perform semantic chunking
        print("\nPerforming semantic chunking...")
        semantic_chunks = await chunker.chunk_text(
            extracted_text, 
            method="semantic",
            max_tokens=512,
            similarity_threshold=0.8
        )
        
        # Display results
        chunker.print_chunk_summary(semantic_chunks)
        
        # Save chunks to file
        save_chunks_to_file(semantic_chunks, "chunks_semantic.txt")
        
        # Also try token-based chunking for comparison
        print("\n" + "="*60)
        print("TOKEN-BASED CHUNKING (for comparison)")
        print("="*60)
        
        token_chunks = await chunker.chunk_text(
            extracted_text,
            method="token",
            max_tokens=512,
            overlap_tokens=50
        )
        
        chunker.print_chunk_summary(token_chunks)
        save_chunks_to_file(token_chunks, "chunks_token.txt")
        
    except Exception as e:
        print(f"Error during semantic chunking: {e}")
        print("This might be due to API connectivity or configuration issues.")

def read_pdf(file_path):
    """
    Read a PDF file and extract text from all pages.
    
    Args:
        file_path (str): Path to the PDF file
        
    Returns:
        str: Extracted text from all pages
    """
    try:
        # Create a PDF reader object
        reader = PdfReader(file_path)
        
        # Get the number of pages
        num_pages = len(reader.pages)
        print(f"PDF has {num_pages} pages")
        
        # Extract text from all pages
        text = ""
        for page_num, page in enumerate(reader.pages, 1):
            page_text = page.extract_text()
            text += f"\n--- Page {page_num} ---\n"
            text += page_text
            print(f"Processed page {page_num}")
        
        return text
    
    except Exception as e:
        print(f"Error reading PDF: {e}")
        return None

def save_chunks_to_file(chunks, filename):
    """Save chunks to a text file."""
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("SEMANTIC CHUNKS\n")
            f.write("="*60 + "\n\n")
            
            for i, chunk in enumerate(chunks):
                f.write(f"CHUNK {i+1}\n")
                f.write(f"ID: {chunk['id']}\n")
                f.write(f"Type: {chunk['type']}\n")
                f.write(f"Tokens: {chunk['tokens']}\n")
                f.write("-" * 40 + "\n")
                f.write(chunk['content'])
                f.write("\n\n" + "="*60 + "\n\n")
        
        print(f"Chunks saved to: {filename}")
    
    except Exception as e:
        print(f"Error saving chunks to file: {e}")

def print_simple_chunk_summary(chunks):
    """Print a summary of chunks without semantic kernel dependency."""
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

if __name__ == "__main__":
    asyncio.run(main())