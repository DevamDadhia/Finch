import os
from dotenv import load_dotenv

load_dotenv(override=True)

DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "postgres")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

required = [DB_USER, DB_PASSWORD, DB_HOST]

if not all(required):
    raise ValueError("Missing database credentials in .env")