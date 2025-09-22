@echo off
echo Installing required packages for Azure Semantic Chunker...
pip install azure-search-documents azure-identity python-dotenv requests tiktoken semantic-kernel openai
echo Installation complete!
pause