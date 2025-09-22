import os
import asyncio
from pypdf import PdfReader
from azure_semantic_chunker import AzureSemanticChunker

async def main():
    """Main function to demonstrate PDF reading and Azure semantic chunking."""
    
    print("="*60)
    print("AZURE SEMANTIC CHUNKING WITH DUAL INDEXES")
    print("="*60)
    
    # Path to your PDF file
    pdf_path = "documents/Fanny_and_Freddie_Selling-Guide_09-03-25_highlighting.pdf"
    
    # Check if file exists
    if not os.path.exists(pdf_path):
        print(f"File not found: {pdf_path}")
        return
    
    print(f"Reading PDF file: {pdf_path}")
    
    # Read the PDF (use existing extracted text if available)
    extracted_text_file = "extracted_text.txt"
    if os.path.exists(extracted_text_file):
        print("Using previously extracted text...")
        with open(extracted_text_file, 'r', encoding='utf-8') as f:
            extracted_text = f.read()
    else:
        print("Extracting text from PDF...")
        extracted_text = read_pdf(pdf_path)
        if not extracted_text:
            print("Failed to extract text from PDF")
            return
        
        # Save extracted text
        with open(extracted_text_file, 'w', encoding='utf-8') as f:
            f.write(extracted_text)
    
    print(f"Extracted {len(extracted_text)} characters from PDF")
    
    try:
        # Initialize Azure semantic chunker
        print("\nInitializing Azure Semantic Chunker...")
        chunker = AzureSemanticChunker()
        await chunker.initialize()
        
        # Create indexes
        print("\nCreating/Verifying Azure AI Search indexes...")
        await chunker.create_indexes()
        
        # Perform semantic chunking and categorization
        print("\nPerforming semantic chunking and categorization...")
        chunks = await chunker.chunk_and_categorize_content(
            extracted_text, 
            max_tokens=512
        )
        
        # Display summary
        chunker.print_chunk_summary(chunks)
        
        # Index the chunks
        print(f"\nIndexing chunks to Azure AI Search...")
        await chunker.index_chunks(chunks, "Fannie Mae Selling Guide")
        
        # Save chunks to JSON for inspection
        print(f"\nSaving chunks to JSON files...")
        save_chunks_to_json(chunks)
        
        print(f"\n{'='*60}")
        print("PROCESSING COMPLETE!")
        print(f"{'='*60}")
        print(f"✓ Created/verified indexes:")
        print(f"  - {chunker.index_name_doing_business}")
        print(f"  - {chunker.index_name_loan_origination}")
        print(f"✓ Processed {len(chunks)} semantic chunks")
        print(f"✓ Indexed chunks with embeddings")
        print(f"✓ Saved chunks to JSON files")
        
    except Exception as e:
        print(f"Error during processing: {e}")
        import traceback
        traceback.print_exc()

def read_pdf(file_path):
    """Read a PDF file and extract text from all pages."""
    try:
        reader = PdfReader(file_path)
        num_pages = len(reader.pages)
        print(f"PDF has {num_pages} pages")
        
        text = ""
        for page_num, page in enumerate(reader.pages, 1):
            page_text = page.extract_text()
            text += f"\n--- Page {page_num} ---\n"
            text += page_text
            if page_num % 100 == 0:
                print(f"Processed page {page_num}")
        
        return text
    
    except Exception as e:
        print(f"Error reading PDF: {e}")
        return None

def save_chunks_to_json(chunks):
    """Save chunks to JSON files separated by category."""
    import json
    
    doing_business_chunks = [chunk for chunk in chunks if chunk['category'] == 'doing_business']
    loan_origination_chunks = [chunk for chunk in chunks if chunk['category'] == 'loan_origination']
    
    # Save doing business chunks
    with open('chunks_doing_business.json', 'w', encoding='utf-8') as f:
        json.dump(doing_business_chunks, f, indent=2, ensure_ascii=False)
    
    # Save loan origination chunks
    with open('chunks_loan_origination.json', 'w', encoding='utf-8') as f:
        json.dump(loan_origination_chunks, f, indent=2, ensure_ascii=False)
    
    # Save combined chunks
    with open('chunks_all.json', 'w', encoding='utf-8') as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
    
    print(f"Saved {len(doing_business_chunks)} doing business chunks to chunks_doing_business.json")
    print(f"Saved {len(loan_origination_chunks)} loan origination chunks to chunks_loan_origination.json")
    print(f"Saved {len(chunks)} total chunks to chunks_all.json")

if __name__ == "__main__":
    asyncio.run(main())