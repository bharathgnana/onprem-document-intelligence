from sqlalchemy import create_engine, text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from app.config import settings
import logging

logger = logging.getLogger(__name__)

# Synchronous engine (for existing code)
engine = create_engine(
    settings.DATABASE_URL,
    connect_args={"check_same_thread": False} if "sqlite" in settings.DATABASE_URL else {}
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Async engine for async operations (acronym service, etc.)
def _get_async_url(url: str) -> str:
    """Convert sync database URL to async URL"""
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+asyncpg://", 1)
    elif url.startswith("sqlite://"):
        return url.replace("sqlite://", "sqlite+aiosqlite://", 1)
    return url

try:
    async_engine = create_async_engine(
        _get_async_url(settings.DATABASE_URL),
        echo=False,
    )
    async_session = async_sessionmaker(
        async_engine, 
        class_=AsyncSession, 
        expire_on_commit=False
    )
    logger.info("Async database engine initialized")
except Exception as e:
    logger.warning(f"Could not create async engine (asyncpg may not be installed): {e}")
    async_engine = None
    async_session = None

Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def init_db():
    """Initialize database with tables and pgvector extension"""
    import app.models
    
    # Create pgvector extension if using PostgreSQL
    if "postgresql" in settings.DATABASE_URL:
        try:
            with engine.connect() as conn:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                conn.commit()
                logger.info("pgvector extension created/verified")
        except Exception as e:
            logger.warning(f"Could not create pgvector extension: {e}")
    
    # Create all tables
    Base.metadata.create_all(bind=engine)
    
    # Initialize pgvector service tables
    try:
        from app.pgvector_service import pgvector_service
        pgvector_service.initialize()
        logger.info("PGVector service tables initialized")
    except Exception as e:
        logger.warning(f"Could not initialize pgvector service: {e}")