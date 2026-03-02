"""
PDF Chat System - FastAPI Application
A RAG chatbot for uploaded PDF documents
"""

import os
import logging
import tempfile
import shutil
import uuid
import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, Optional, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from src.pdf_processor import PDFProcessor
from src.text_chunker import TextChunker
from src.vector_db import VectorDatabase
from src.retriever import SemanticRetriever
from src.gemini_client import GeminiClient
from src.config import Config
from src.web_search import AgricultureWebSearch

# Load environment variables
load_dotenv()

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global variables for components (PDF-only system)
# Note: vector_db and retriever are not initialized globally - only created for uploaded documents
gemini_client: Optional[GeminiClient] = None
web_search: Optional[AgricultureWebSearch] = None
system_initialized = False

# Global variables for single active temporary database
# Only one active session at a time
active_temp_database: Optional[Dict[str, Any]] = None
TEMP_SESSION_ID = "active_session"  # Constant session ID


# Pydantic models
class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000, description="User query about uploaded PDF documents")


class ChatResponse(BaseModel):
    response: str = Field(..., description="AI-generated response")


class SystemStatus(BaseModel):
    status: str = Field(..., description="Overall system status")
    components: Dict[str, Any] = Field(..., description="Status of individual components")
    statistics: Dict[str, Any] = Field(default={}, description="System statistics")


class UploadResponse(BaseModel):
    files_processed: int = Field(..., description="Number of PDF files successfully processed")
    total_chunks: int = Field(..., description="Total number of text chunks created")
    processing_errors: List[str] = Field(default=[], description="List of processing errors for failed files")
    database_status: str = Field(..., description="Status of the temporary database")
    index_stats: Dict[str, Any] = Field(default={}, description="Statistics about the created index")
    source_files: List[str] = Field(default=[], description="List of successfully processed source files")





async def initialize_system():
    """Initialize core system components for PDF-only chat system."""
    global gemini_client, web_search, system_initialized

    try:
        logger.info("Initializing PDF Chat System...")

        # Validate configuration first with error handling
        try:
            config_validation = Config.validate_config()
            if not config_validation['valid']:
                logger.error("Configuration validation failed:")
                for issue in config_validation['issues']:
                    logger.error(f"  - {issue}")
                raise ValueError("Invalid configuration")

            # Log warnings
            for warning in config_validation['warnings']:
                logger.warning(warning)
        except Exception as e:
            logger.error(f"Error during configuration validation: {e}")
            raise ValueError(f"Configuration validation error: {e}")

        # Initialize Gemini client with error handling
        try:
            logger.info("Initializing Gemini client...")
            if not Config.GOOGLE_API_KEY:
                raise ValueError("Google API key not configured")

            gemini_client = GeminiClient(
                api_key=Config.GOOGLE_API_KEY,
                model_name=Config.GEMINI_MODEL,
                fallback_models=Config.GEMINI_FALLBACK_MODELS
            )

            # Validate Gemini connection
            if not gemini_client.validate_api_key():
                raise ValueError("Failed to validate Google API key")
        except Exception as e:
            logger.error(f"Error initializing Gemini client: {e}")
            raise ValueError(f"Gemini client initialization failed: {e}")

        # Initialize Web Search component
        try:
            logger.info("Initializing web search component...")
            web_search = AgricultureWebSearch()
            logger.info("Web search component initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing web search component: {e}")
            raise ValueError(f"Web search initialization failed: {e}")

        system_initialized = True
        logger.info("PDF Chat System initialization completed successfully")

        # Try to load existing temporary database if available
        database_loaded = await load_existing_temp_database()
        if database_loaded:
            logger.info("System ready - existing database loaded and available for chat")
        else:
            logger.info("System ready for PDF uploads - no existing database found")

    except Exception as e:
        logger.error(f"System initialization failed: {e}")
        system_initialized = False
        raise


# Removed: status_callback() function - not needed in PDF-only system


def validate_pdf_file(file: UploadFile) -> Dict[str, Any]:
    """
    Validate uploaded PDF file.

    Args:
        file (UploadFile): Uploaded file to validate

    Returns:
        Dict[str, Any]: Validation result with 'valid' boolean and 'error' message if invalid
    """
    # Check file extension
    if not file.filename or not file.filename.lower().endswith('.pdf'):
        return {"valid": False, "error": f"File '{file.filename}' is not a PDF file"}

    # Check MIME type
    if file.content_type and not file.content_type.lower().startswith('application/pdf'):
        return {"valid": False, "error": f"File '{file.filename}' has invalid MIME type: {file.content_type}"}

    # Check file size (10MB limit)
    max_size = 10 * 1024 * 1024  # 10MB in bytes
    if hasattr(file, 'size') and file.size and file.size > max_size:
        return {"valid": False, "error": f"File '{file.filename}' exceeds 10MB size limit"}

    return {"valid": True, "error": None}


def get_temp_db_path() -> str:
    """Get the path for the single temporary database."""
    return "data/temp_uploads/active_session"


async def clear_active_temp_database():
    """
    Clear the currently active temporary database.
    """
    global active_temp_database

    if active_temp_database is not None:
        try:
            # Remove from memory
            active_temp_database = None

            # Remove files
            db_path = get_temp_db_path()
            if Path(db_path).exists():
                shutil.rmtree(db_path)
                logger.info("Cleared active temporary database")
        except Exception as e:
            logger.error(f"Error clearing active temporary database: {e}")


async def load_existing_temp_database():
    """
    Load existing temporary database if it exists on disk.
    This allows the system to persist data across server restarts.
    """
    global active_temp_database

    try:
        db_path = get_temp_db_path()
        index_name = "temp_index_active"

        # Check if database files exist
        index_path = Path(db_path) / f"{index_name}.faiss"
        metadata_path = Path(db_path) / f"{index_name}_metadata.pkl"
        info_path = Path(db_path) / f"{index_name}_info.pkl"

        if all(path.exists() for path in [index_path, metadata_path, info_path]):
            logger.info("Found existing temporary database, loading...")

            # Create vector database instance
            temp_vector_db = VectorDatabase(
                model_name=Config.EMBEDDING_MODEL,
                db_path=db_path,
                api_key=Config.GOOGLE_API_KEY
            )

            # Load the existing index
            if temp_vector_db.load_index(index_name):
                # Create retriever
                temp_retriever = SemanticRetriever(temp_vector_db)

                # Get index stats
                index_stats = temp_vector_db.get_index_stats()

                # Restore active_temp_database
                active_temp_database = {
                    "vector_db": temp_vector_db,
                    "retriever": temp_retriever,
                    "created_at": datetime.now(),  # Use current time as reload time
                    "path": db_path,
                    "files_processed": index_stats.get("total_chunks", 0),
                    "total_chunks": index_stats.get("total_chunks", 0),
                    "source_files": ["Previously uploaded files"]  # Generic placeholder
                }

                logger.info(f"Successfully loaded existing database with {index_stats.get('total_vectors', 0)} vectors")
                return True
            else:
                logger.warning("Failed to load existing database index")
                return False
        else:
            logger.info("No existing temporary database found")
            return False

    except Exception as e:
        logger.error(f"Error loading existing temporary database: {e}")
        return False


def combine_pdf_contents(pdf_contents: List[Dict[str, str]]) -> str:
    """
    Combine content from multiple PDFs into a single document.

    Args:
        pdf_contents: List of dicts with 'filename' and 'content' keys

    Returns:
        str: Combined markdown content with source file markers
    """
    combined_content = []

    for pdf_info in pdf_contents:
        filename = pdf_info['filename']
        content = pdf_info['content']

        # Add source file marker
        combined_content.append(f"\n\n# Source: {filename}\n\n")
        combined_content.append(content)
        combined_content.append(f"\n\n--- End of {filename} ---\n\n")

    return "".join(combined_content)


async def process_uploaded_pdfs_combined(files: List[UploadFile]) -> Dict[str, Any]:
    """
    Process uploaded PDF files with combined document approach.

    Args:
        files (List[UploadFile]): List of uploaded PDF files

    Returns:
        Dict[str, Any]: Processing results
    """
    temp_dir = Path(get_temp_db_path())
    temp_dir.mkdir(parents=True, exist_ok=True)

    pdf_processor = PDFProcessor()

    pdf_contents = []
    processing_errors = []
    files_processed = 0
    processed_filenames = []

    # Step 1: Extract content from all PDFs
    for file in files:
        try:
            # Save uploaded file temporarily
            temp_file_path = temp_dir / f"temp_{file.filename}"

            with open(temp_file_path, "wb") as temp_file:
                content = await file.read()
                temp_file.write(content)

            # Process PDF
            try:
                markdown_content = pdf_processor.process_pdf(str(temp_file_path))

                if markdown_content and len(markdown_content.strip()) >= 100:
                    pdf_contents.append({
                        'filename': file.filename,
                        'content': markdown_content
                    })
                    files_processed += 1
                    processed_filenames.append(file.filename)
                    logger.info(f"Successfully extracted content from {file.filename}: {len(markdown_content)} characters")
                else:
                    processing_errors.append(f"File '{file.filename}': Insufficient content extracted")

            except Exception as e:
                processing_errors.append(f"File '{file.filename}': {str(e)}")
                logger.error(f"Error processing {file.filename}: {e}")

            # Clean up temporary file
            if temp_file_path.exists():
                temp_file_path.unlink()

        except Exception as e:
            processing_errors.append(f"File '{file.filename}': Failed to save/read file - {str(e)}")
            logger.error(f"Error handling file {file.filename}: {e}")

    # Step 2: Combine all content and chunk as single document
    all_chunks = []
    if pdf_contents:
        try:
            # Combine all PDF contents into single document
            combined_content = combine_pdf_contents(pdf_contents)
            logger.info(f"Combined content from {len(pdf_contents)} files: {len(combined_content)} characters")

            # Chunk the combined content
            chunking_config = Config.get_chunking_config()
            chunker = TextChunker(
                chunk_size=chunking_config['chunk_size'],
                overlap_size=chunking_config['overlap_size']
            )

            chunks = chunker.split_text_into_chunks(combined_content)

            # Add metadata to chunks
            for i, chunk in enumerate(chunks):
                # Extract source files mentioned in this chunk
                chunk_text = chunk['text']
                source_files = []
                for pdf_info in pdf_contents:
                    if pdf_info['filename'] in chunk_text or any(word in chunk_text for word in pdf_info['content'].split()[:10]):
                        source_files.append(pdf_info['filename'])

                # If no specific source detected, assume it could be from any file
                if not source_files:
                    source_files = processed_filenames

                chunk['source_files'] = source_files
                chunk['chunk_type'] = 'combined'
                chunk['total_source_files'] = len(processed_filenames)

            all_chunks = chunks
            logger.info(f"Created {len(chunks)} chunks from combined content")

        except Exception as e:
            processing_errors.append(f"Error combining and chunking content: {str(e)}")
            logger.error(f"Error in combined processing: {e}")

    return {
        "all_chunks": all_chunks,
        "files_processed": files_processed,
        "processing_errors": processing_errors,
        "processed_filenames": processed_filenames
    }





# Removed: process_pdf_if_needed() function - not needed in PDF-only system
# The system now only works with user-uploaded PDFs via /upload-pdfs endpoint


async def periodic_cleanup():
    """Periodic cleanup task for temporary database."""
    while True:
        try:
            # For single session model, we don't need periodic cleanup
            # The active session is managed manually
            await asyncio.sleep(3600)  # Sleep for 1 hour
        except Exception as e:
            logger.error(f"Error in periodic cleanup: {e}")
            await asyncio.sleep(3600)  # Continue running even if there's an error


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan."""
    # Startup - only initialize core components, no automatic PDF processing
    await initialize_system()
    # Removed: await process_pdf_if_needed() - PDF-only system requires user uploads

    # Start periodic cleanup task
    cleanup_task = asyncio.create_task(periodic_cleanup())

    yield

    # Shutdown
    logger.info("Shutting down PDF Chat System")

    # Cancel cleanup task
    cleanup_task.cancel()
    try:
        await cleanup_task
    except asyncio.CancelledError:
        pass

    # Note: Removed automatic database cleanup on shutdown to preserve data
    # Database will only be cleared when new files are uploaded
    logger.info("Server shutdown complete - database preserved")


# Create FastAPI app
app = FastAPI(
    title="PDF Chat System",
    description="A Retrieval-Augmented Generation chatbot for uploaded PDF documents. Upload your PDFs and chat with their content.",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Custom OpenAPI schema to fix file upload rendering in Swagger UI
# FastAPI 0.104+ generates OpenAPI 3.1.0 which uses contentMediaType,
# but Swagger UI needs format:binary to show file upload buttons
def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    from fastapi.openapi.utils import get_openapi
    openapi_schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    # Patch file upload schemas to use format: binary
    for schema_name, schema in openapi_schema.get("components", {}).get("schemas", {}).items():
        for prop_name, prop in schema.get("properties", {}).items():
            # Fix array of files (like List[UploadFile])
            if prop.get("type") == "array" and "items" in prop:
                items = prop["items"]
                if items.get("contentMediaType"):
                    items.pop("contentMediaType", None)
                    items["format"] = "binary"
            # Fix single file uploads (like UploadFile)
            elif prop.get("contentMediaType"):
                prop.pop("contentMediaType", None)
                prop["format"] = "binary"
    app.openapi_schema = openapi_schema
    return openapi_schema

app.openapi = custom_openapi



@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Chat with your uploaded PDF documents. Requires PDFs to be uploaded first via /upload-pdfs endpoint.
    """
    global active_temp_database
    print(active_temp_database)

    try:
        # Check if vector database is available (required for PDF-only system)
        if active_temp_database is None:
            logger.info("Chat request received but no knowledge base available")
            raise HTTPException(
                status_code=404,
                detail="No knowledge base available, please create one first"
            )

        # Component availability check (gemini_client is always required)
        if not gemini_client:
            logger.error("Chat request received but Gemini client not available")
            raise HTTPException(
                status_code=503,
                detail="AI service is not available. Please try again later."
            )

        # Input validation
        if not request.query or not request.query.strip():
            logger.warning("Empty query received")
            raise HTTPException(
                status_code=400,
                detail="Query cannot be empty"
            )

    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        logger.error(f"Unexpected error in initial chat validation: {e}")
        raise HTTPException(
            status_code=500,
            detail="Internal server error during request validation"
        )
    
    # Main processing with comprehensive error handling
    try:
        logger.info(f"Processing chat request: '{request.query[:50]}...'")

        # Use hardcoded values for top_k and temperature
        top_k = 3  # Hardcoded default value
        temperature = 0.3  # Hardcoded default value

        # Use uploaded documents database (PDF-only system)
        logger.info("Using uploaded documents database for chat query")
        temp_retriever = active_temp_database["retriever"]

        # Create context using temporary retriever
        try:
            context_data = temp_retriever.create_context_for_llm(
                query=request.query,
                top_k=top_k
            )
        except Exception as e:
            logger.error(f"Error during context retrieval from uploaded documents: {e}")
            raise HTTPException(
                status_code=500,
                detail="Error retrieving relevant information from uploaded documents. Please try again."
            )

        # Check if context was found in uploaded documents
        if not context_data or context_data.get('num_sources', 0) == 0:
            logger.info("No relevant context found in uploaded documents")

            # Try web search for agriculture-related queries
            if web_search and web_search.is_agriculture_related(request.query):
                logger.info("Query identified as agriculture-related, attempting web search")

                try:
                    search_results = web_search.search_agriculture_info(request.query, max_results=5)

                    if search_results['success'] and search_results['formatted_content']:
                        logger.info("Web search successful, generating response from web content")

                        # Generate response using web search content
                        web_response = gemini_client.generate_web_search_response(
                            query=request.query,
                            web_search_content=search_results['formatted_content'],
                            temperature=temperature
                        )

                        if web_response and web_response.get('success', False):
                            logger.info("Successfully generated response from web search")
                            return ChatResponse(
                                response=web_response['response']
                            )
                        else:
                            logger.warning("Failed to generate response from web search results")
                    else:
                        logger.warning(f"Web search failed: {search_results.get('error', 'Unknown error')}")

                except Exception as e:
                    logger.error(f"Error during web search: {e}")

                # If web search fails or query is agriculture-related but no good results
                return ChatResponse(
                    response="I don't have information about that agriculture topic at the moment. Please try rephrasing your question or ask about topics covered in the uploaded documents."
                )
            else:
                # Non-agriculture query or web search not available
                return ChatResponse(
                    response="Sorry, I don't have information on this topic in the uploaded documents."
                )
        
        # Generate response using Gemini with comprehensive error handling
        try:
            logger.info("Generating response using Gemini")
            gemini_response = gemini_client.generate_response(
                query=request.query,
                context=context_data['context'],
                temperature=temperature
            )

            # Check if response generation was successful
            if not gemini_response or not gemini_response.get('success', False):
                error_msg = gemini_response.get('error', 'Unknown error') if gemini_response else 'No response received'
                logger.warning(f"Gemini generation failed: {error_msg}")
                return ChatResponse(
                    response="Sorry, I couldn't generate a response at the moment. Please try again."
                )

            # Validate response content
            if not gemini_response.get('response') or not gemini_response['response'].strip():
                logger.warning("Gemini returned empty response")
                return ChatResponse(
                    response="Sorry, I couldn't generate a meaningful response. Please try rephrasing your question."
                )

            # Check if the response indicates lack of information and try web search for agriculture queries
            response_text = gemini_response['response'].lower()

            # Enhanced indicators for insufficient information
            no_info_indicators = [
                "i don't have information",
                "i don't have details",
                "i couldn't find information",
                "that information isn't available",
                "sorry, i don't have",
                "no information available",
                "i don't have enough information",
                "limited information available",
                "insufficient information",
                "i cannot provide complete information",
                "i don't have comprehensive information"
            ]

            # Indicators for incomplete or fragmented responses
            incomplete_response_indicators = [
                "i know that",
                "i can tell you that",
                "what i know is",
                "from what i understand",
                "based on limited information",
                "i only know",
                "the only information i have",
                "i can only say",
                "partial information",
                "some information"
            ]

            # Check for direct "no info" indicators
            has_no_info = any(indicator in response_text for indicator in no_info_indicators)

            # Check for incomplete response patterns
            has_incomplete_info = any(indicator in response_text for indicator in incomplete_response_indicators)

            # Additional check: if response is very short for a "what is" question, it might be incomplete
            is_definition_query = any(phrase in request.query.lower() for phrase in ['what is', 'what are', 'define', 'explain'])
            is_short_response = len(gemini_response['response'].split()) < 30

            # Evaluate response completeness using the new scoring system
            completeness_eval = gemini_client.evaluate_response_completeness(request.query, gemini_response['response'])
            logger.info(f"Response completeness evaluation: score={completeness_eval['completeness_score']}, complete={completeness_eval['is_complete']}")

            if completeness_eval['issues']:
                logger.info(f"Response completeness issues: {completeness_eval['issues']}")

            # Trigger web search if any condition is met
            should_trigger_web_search = (
                has_no_info or
                has_incomplete_info or
                (is_definition_query and is_short_response) or
                not completeness_eval['is_complete']
            )

            if should_trigger_web_search:
                logger.info("Response indicates lack of information, checking for agriculture web search fallback")

                # Try web search for agriculture-related queries
                if web_search and web_search.is_agriculture_related(request.query):
                    logger.info("Query identified as agriculture-related, attempting web search fallback")

                    try:
                        search_results = web_search.search_agriculture_info(request.query, max_results=5)

                        if search_results['success'] and search_results['formatted_content']:
                            logger.info("Web search successful, generating response from web content")

                            # Generate response using web search content
                            web_response = gemini_client.generate_web_search_response(
                                query=request.query,
                                web_search_content=search_results['formatted_content'],
                                temperature=temperature
                            )

                            if web_response and web_response.get('success', False):
                                logger.info("Successfully generated response from web search fallback")
                                return ChatResponse(
                                    response=web_response['response']
                                )
                            else:
                                logger.warning("Failed to generate response from web search results")
                        else:
                            logger.warning(f"Web search failed: {search_results.get('error', 'Unknown error')}")

                    except Exception as e:
                        logger.error(f"Error during web search fallback: {e}")

                # If web search fails or query is not agriculture-related, return original response
                logger.info("Returning original response (no web search fallback available)")

            # Return the original response (either successful or no fallback needed)

        except ConnectionError as e:
            logger.error(f"Network connection error during Gemini API call: {e}")
            raise HTTPException(
                status_code=503,
                detail="Service temporarily unavailable. Please try again later."
            )
        except TimeoutError as e:
            logger.error(f"Timeout error during Gemini API call: {e}")
            raise HTTPException(
                status_code=504,
                detail="Request timeout. Please try again."
            )
        except Exception as e:
            logger.error(f"Unexpected error during response generation: {e}")
            return ChatResponse(
                response="Sorry, I encountered an error while processing your question. Please try again."
            )
        
        # Successful response
        return ChatResponse(
            response=gemini_response['response']
        )

    except HTTPException:
        # Re-raise HTTP exceptions (they're already handled)
        raise
    except ValueError as e:
        logger.error(f"Validation error in chat processing: {e}")
        raise HTTPException(
            status_code=400,
            detail="Invalid request data"
        )
    except ConnectionError as e:
        logger.error(f"Connection error in chat processing: {e}")
        raise HTTPException(
            status_code=503,
            detail="Service temporarily unavailable"
        )
    except TimeoutError as e:
        logger.error(f"Timeout error in chat processing: {e}")
        raise HTTPException(
            status_code=504,
            detail="Request timeout"
        )
    except Exception as e:
        logger.error(f"Unexpected error processing chat request: {e}")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred. Please try again."
        )


@app.post("/upload-pdfs", response_model=UploadResponse)
async def upload_pdfs(
    files: List[UploadFile] = File(..., description="PDF files to upload and process")
):
    """
    Upload multiple PDF files and process them into a single temporary vector database.
    Replaces any existing temporary database.
    """
    global active_temp_database

    try:
        # Validate number of files
        if len(files) > 5:
            raise HTTPException(
                status_code=400,
                detail="Maximum 5 files allowed per upload"
            )

        if len(files) == 0:
            raise HTTPException(
                status_code=400,
                detail="At least one file must be uploaded"
            )

        # Validate each file
        validation_errors = []
        for file in files:
            validation_result = validate_pdf_file(file)
            if not validation_result["valid"]:
                validation_errors.append(validation_result["error"])

        if validation_errors:
            raise HTTPException(
                status_code=400,
                detail=f"File validation failed: {'; '.join(validation_errors)}"
            )

        # Clear any existing temporary database
        await clear_active_temp_database()

        # Process uploaded PDFs with combined approach
        try:
            processing_result = await process_uploaded_pdfs_combined(files)

            if processing_result["files_processed"] == 0:
                raise HTTPException(
                    status_code=400,
                    detail=f"No files could be processed. Errors: {'; '.join(processing_result['processing_errors'])}"
                )

            # Create temporary vector database
            temp_db_path = get_temp_db_path()
            temp_vector_db = VectorDatabase(
                model_name=Config.EMBEDDING_MODEL,
                db_path=temp_db_path,
                api_key=Config.GOOGLE_API_KEY
            )

            # Build index from combined chunks
            chunks = processing_result["all_chunks"]
            build_success = temp_vector_db.build_index(chunks)

            if not build_success:
                raise HTTPException(
                    status_code=500,
                    detail="Failed to build vector index from uploaded files"
                )

            # Save the temporary index
            temp_vector_db.save_index("temp_index_active")

            # Create temporary retriever
            temp_retriever = SemanticRetriever(temp_vector_db)

            # Store in global variable
            active_temp_database = {
                "vector_db": temp_vector_db,
                "retriever": temp_retriever,
                "created_at": datetime.now(),
                "path": temp_db_path,
                "files_processed": processing_result["files_processed"],
                "total_chunks": len(chunks),
                "source_files": processing_result["processed_filenames"]
            }

            # Get index statistics
            index_stats = temp_vector_db.get_index_stats()

            logger.info(f"Successfully created temporary database with {len(chunks)} chunks from {processing_result['files_processed']} files")

            return UploadResponse(
                files_processed=processing_result["files_processed"],
                total_chunks=len(chunks),
                processing_errors=processing_result["processing_errors"],
                database_status="active",
                index_stats=index_stats,
                source_files=processing_result["processed_filenames"]
            )

        except HTTPException:
            # Re-raise HTTP exceptions
            raise
        except Exception as e:
            logger.error(f"Error processing uploaded files: {e}")
            raise HTTPException(
                status_code=500,
                detail=f"Error processing uploaded files: {str(e)}"
            )

    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        logger.error(f"Unexpected error in upload endpoint: {e}")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during file upload"
        )



if __name__ == "__main__":
    import uvicorn

    # Get API configuration
    api_config = Config.get_api_config()

    # Run the application
    uvicorn.run(
        "main:app",
        host=api_config['host'],
        port=api_config['port'],
        reload=api_config['reload'],
        log_level="info"
    )
