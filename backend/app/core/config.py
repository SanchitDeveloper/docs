from pydantic_settings import BaseSettings
from typing import List
import os

class Settings(BaseSettings):
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-4"
    VECTOR_STORE_PATH: str = "./data/vector_store"
    HISTORY_DB_PATH: str = "./data/history/proposals.db"
    MAX_FILE_SIZE_MB: int = 10
    ALLOWED_EXTENSIONS: List[str] = ["pdf", "docx", "txt", "csv"]
    
    class Config:
        env_file = ".env"
        case_sensitive = True

settings = Settings()
