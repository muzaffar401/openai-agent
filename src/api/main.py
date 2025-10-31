import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
from agents import set_default_openai_api

from .routers.research import router as research_router
from .routers.assistant import router as assistant_router
from .routers.chat import router as chat_router
from .utils.logging import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    logger.info("Starting OpenAI Agents Streaming API application...")
    
    # Load environment variables
    load_dotenv(override=True)
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.error("OPENAI_API_KEY not set; please define it in your .env file")
    else:
        set_default_openai_api(api_key)
        logger.info("OpenAI API key configured")
    
    logger.info("OpenAI Agents Streaming API startup complete")
    
    yield
    
    logger.info("OpenAI Agents Streaming API shutdown complete")


# Create FastAPI application
app = FastAPI(
    title="OpenAI Agents Streaming API",
    description="This project demonstrates the OpenAI Agents SDK with streaming endpoints for each agent. Streaming events include agent updates, raw responses, and run items.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Add CORS middleware for browser compatibility
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include agent routers - each agent gets its own dedicated endpoints
app.include_router(research_router)      # /research/* endpoints
app.include_router(assistant_router)     # /assistant/* endpoints  
app.include_router(chat_router)         # /chat/* endpoints

# Mount static files for chat interface
static_dir = Path(__file__).parent.parent.parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

@app.get("/", response_class=HTMLResponse)
async def root():
    """Root endpoint - serves chat interface."""
    chat_interface_path = static_dir / "index.html"
    if chat_interface_path.exists():
        return chat_interface_path.read_text(encoding="utf-8")
    else:
        return HTMLResponse(content="""
        <!DOCTYPE html>
        <html>
        <head><title>OpenAI Agents API</title></head>
        <body>
            <h1>Welcome to the OpenAI Agents Streaming API</h1>
            <p>Chat interface not found. Please ensure static/index.html exists.</p>
            <p><a href="/docs">API Documentation</a></p>
        </body>
        </html>
        """, status_code=200)

@app.get("/api", response_model=dict)
async def api_info():
    """API information endpoint."""
    return {
        "message": "Welcome to the OpenAI Agents Streaming API",
        "version": "1.0.0",
        "architecture": "Dedicated routers per agent",
        "features": [
            "Per-agent dedicated endpoints",
            "Streaming events for agent updates, raw responses, and run items",
            "Simple and scalable",
            "OpenAI Agents SDK"
        ],
        "api_docs": "/docs",
        "chat_interface": "/"
    }

@app.get("/health")
async def health_check():
    """Simple health check endpoint."""
    return {
        "status": "healthy",
        "version": "1.0.0",
    }

if __name__ == "__main__":
    import uvicorn
    
    logger.info("Starting OpenAI Agents Streaming API with uvicorn...")
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
