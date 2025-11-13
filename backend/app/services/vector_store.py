from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from typing import List, Optional
import os
from app.core.config import settings

class VectorStoreService:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings(openai_api_key=settings.OPENAI_API_KEY)
        self.vector_store_path = settings.VECTOR_STORE_PATH
        self.vector_store: Optional[FAISS] = None
        self._initialize_vector_store()
    
    def _initialize_vector_store(self):
        """Initialize or load existing vector store"""
        try:
            if os.path.exists(self.vector_store_path):
                self.vector_store = FAISS.load_local(
                    self.vector_store_path, 
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
            else:
                # Create empty vector store with dummy document
                self.vector_store = FAISS.from_texts(
                    ["Initial document"], 
                    self.embeddings
                )
                os.makedirs(os.path.dirname(self.vector_store_path), exist_ok=True)
                self.vector_store.save_local(self.vector_store_path)
        except Exception as e:
            print(f"Error initializing vector store: {e}")
            self.vector_store = FAISS.from_texts(
                ["Initial document"], 
                self.embeddings
            )
    
    async def add_documents(self, texts: List[str], metadatas: Optional[List[dict]] = None):
        """Add documents to vector store"""
        try:
            if self.vector_store is None:
                self._initialize_vector_store()
            
            self.vector_store.add_texts(texts, metadatas=metadatas)
            self.vector_store.save_local(self.vector_store_path)
        except Exception as e:
            raise Exception(f"Error adding documents to vector store: {str(e)}")
    
    async def similarity_search(self, query: str, k: int = 3) -> List[str]:
        """Search for similar documents"""
        try:
            if self.vector_store is None:
                return []
            
            docs = self.vector_store.similarity_search(query, k=k)
            return [doc.page_content for doc in docs]
        except Exception as e:
            print(f"Error in similarity search: {e}")
            return []
    
    async def get_relevant_context(self, requirement: str) -> str:
        """Get relevant context from past projects"""
        similar_docs = await self.similarity_search(requirement, k=3)
        context = "\n\n".join(similar_docs)
        return context
