import os
from pypdf import PdfReader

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

def main():
    # Path to your PDF file
    pdf_path = "documents/Fanny_and_Freddie_Selling-Guide_09-03-25_highlighting.pdf"
    
    # Check if file exists
    if not os.path.exists(pdf_path):
        print(f"File not found: {pdf_path}")
        return
    
    print(f"Reading PDF file: {pdf_path}")
    
    # Read the PDF
    extracted_text = read_pdf(pdf_path)
    
    if extracted_text:
        print("\n" + "="*50)
        print("EXTRACTED TEXT:")
        print("="*50)
        print(extracted_text[:1000])  # Print first 1000 characters
        print("\n... (truncated)")
        
        # Optionally save to a text file
        output_file = "extracted_text.txt"
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(extracted_text)
        print(f"\nFull text saved to: {output_file}")
    else:
        print("Failed to extract text from PDF")

if __name__ == "__main__":
    main()