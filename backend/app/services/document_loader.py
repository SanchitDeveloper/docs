from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    CSVLoader,
    WebBaseLoader
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from typing import List, Optional
import tempfile
import os
from pathlib import Path

class DocumentLoaderService:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
    
    async def load_from_file(self, file_path: str, file_extension: str) -> str:
        """Load and extract text from uploaded files"""
        try:
            if file_extension == "pdf":
                loader = PyPDFLoader(file_path)
            elif file_extension == "docx":
                loader = Docx2txtLoader(file_path)
            elif file_extension == "txt":
                loader = TextLoader(file_path)
            elif file_extension == "csv":
                loader = CSVLoader(file_path)
            else:
                raise ValueError(f"Unsupported file extension: {file_extension}")
            
            documents = loader.load()
            text = "\n\n".join([doc.page_content for doc in documents])
            return text
        except Exception as e:
            raise Exception(f"Error loading file: {str(e)}")
    
    async def load_from_url(self, url: str) -> str:
        """Load and extract text from URL"""
        try:
            loader = WebBaseLoader(url)
            documents = loader.load()
            text = "\n\n".join([doc.page_content for doc in documents])
            return text
        except Exception as e:
            raise Exception(f"Error loading URL: {str(e)}")
    
    def split_text(self, text: str) -> List[str]:
        """Split text into chunks for processing"""
        chunks = self.text_splitter.split_text(text)
        return chunks
    
    async def process_input(self, input_text: Optional[str] = None, 
                          file_path: Optional[str] = None,
                          file_extension: Optional[str] = None,
                          url: Optional[str] = None) -> str:
        """Process input from various sources"""
        if input_text:
            return input_text
        elif file_path and file_extension:
            return await self.load_from_file(file_path, file_extension)
        elif url:
            return await self.load_from_url(url)
        else:
            raise ValueError("No valid input provided")
