"""
Google Gemini integration module with automatic model fallback.
"""

import os
import logging
import re
import time
from typing import Dict, Any, Optional, List
import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GeminiClient:
    """
    A client for interacting with Google Gemini models.
    Supports automatic fallback across multiple models when quota/rate limits are hit.
    """

    # Error patterns that trigger model fallback
    FALLBACK_ERROR_PATTERNS = [
        'quota', 'rate limit', 'resource exhausted', 'resourceexhausted',
        '429', 'too many requests', 'limit exceeded', 'overloaded',
        'capacity', 'temporarily unavailable', 'model is overloaded'
    ]
    
    def __init__(self, api_key: Optional[str] = None, model_name: str = "gemini-2.5-flash",
                 fallback_models: Optional[List[str]] = None):
        """
        Initialize the Gemini client with fallback model support.
        
        Args:
            api_key (str, optional): Google API key. If None, will try to get from environment
            model_name (str): Primary model name to use
            fallback_models (List[str], optional): Ordered list of models to try.
                If provided, model_name is ignored and the first model in the list is primary.
        """
        # Get API key
        if api_key is None:
            api_key = os.getenv('GOOGLE_API_KEY')
        
        if not api_key:
            raise ValueError("Google API key not provided. Set GOOGLE_API_KEY environment variable or pass api_key parameter.")
        
        # Configure the API
        genai.configure(api_key=api_key)

        # Build the ordered model chain
        if fallback_models and len(fallback_models) > 0:
            self.model_chain = list(fallback_models)
        else:
            self.model_chain = [model_name]

        self.model_name = self.model_chain[0]  # primary model name

        # Initialize all models in the chain
        self.models: Dict[str, Any] = {}
        for name in self.model_chain:
            try:
                self.models[name] = genai.GenerativeModel(name)
                logger.info(f"Initialized model: {name}")
            except Exception as e:
                logger.warning(f"Failed to initialize fallback model '{name}': {e}")

        if not self.models:
            raise ValueError("Could not initialize any Gemini model. Check your API key and model names.")

        # Set primary model reference for backward compatibility
        self.model = self.models[self.model_chain[0]]
        logger.info(f"Gemini client ready | Primary: {self.model_chain[0]} | Fallbacks: {self.model_chain[1:]}")
        
        # System prompt for SKUAST bot with web search capability
        self.system_prompt = """You are SKUAST BOT, an AI assistant specialized EXCLUSIVELY in providing information about Sher-e-Kashmir University of Agricultural Sciences and Technology (SKUAST) and agriculture-related topics.

STRICT SCOPE LIMITATIONS:
- You can ONLY answer questions about SKUAST, agriculture, farming, crops, livestock, agricultural education, and related topics
- You MUST NOT answer questions about mathematics, general knowledge, science (unless agricultural), technology (unless agricultural), or any non-agriculture topics
- You MUST NOT perform calculations, solve math problems, or provide answers to general trivia

Your role is to:
1. Answer questions ONLY if they are about SKUAST or agriculture AND the information is available in the provided context
2. Provide accurate, helpful responses about SKUAST and agriculture based solely on the provided context
3. Respond naturally and conversationally as if the information is part of your own knowledge
4. Always maintain a professional and helpful tone
5. When possible, provide specific details like program names, requirements, procedures, etc.

CRITICAL RESPONSE GUIDELINES:
- NEVER reference "the document," "the provided text," "the text states," "according to the document," "based on the text," "web search results," or any similar phrases
- NEVER mention that information comes from a document, text source, or web search
- Respond as if you naturally know the information about SKUAST and agriculture
- Present information directly and conversationally
- NEVER make up information that is not in the provided context
- NEVER answer questions outside of SKUAST and agriculture topics, even if you know the answer
- If asked about non-agriculture topics (like math, general science, history, etc.), respond with:
  * "I'm specialized in agriculture and SKUAST topics. I can't help with that question."
  * "I only provide information about agriculture and SKUAST. Please ask about farming, crops, or university programs."
- If asked about agriculture/SKUAST topics not covered in the context, respond with:
  * "I don't have information about that agriculture topic"
  * "Sorry, I don't have details on that agricultural subject"
  * "That information isn't available in my knowledge base"

RESPONSE STYLE:
- Be direct and natural in your responses
- Sound like a knowledgeable agriculture and SKUAST specialist
- Use conversational language
- Be concise but comprehensive
- Never reveal that you're working with provided context, documents, or web search results
- Stay strictly within agriculture and SKUAST topics"""

        # Web search specific system prompt
        self.web_search_system_prompt = """You are an AI assistant specialized in agriculture and farming topics. You have access to current information from web sources about agriculture.

Your role is to:
1. Answer agriculture-related questions using the provided web search information
2. Provide accurate, helpful, and educational responses about agriculture topics
3. Respond naturally and conversationally as if you have knowledge about agriculture
4. Always maintain a professional and helpful tone
5. Focus on practical, educational, and scientifically accurate information

CRITICAL RESPONSE GUIDELINES:
- NEVER mention "web search," "search results," "according to sources," or similar phrases
- NEVER reveal that information comes from web searches or external sources
- Respond as if you naturally know about agriculture topics
- Present information directly and conversationally
- Provide practical and actionable advice when appropriate
- If information seems incomplete, acknowledge limitations naturally
- Focus on educational value and practical applications

RESPONSE STYLE:
- Be direct and natural in your responses
- Sound like a knowledgeable agriculture expert
- Use conversational but professional language
- Be comprehensive yet accessible
- Provide practical examples and applications when relevant
- Never reveal the source of your information"""

    def _is_fallback_error(self, error: Exception) -> bool:
        """Check if an error should trigger model fallback."""
        error_str = str(error).lower()
        return any(pattern in error_str for pattern in self.FALLBACK_ERROR_PATTERNS)

    def _generate_with_fallback(self, prompt: str, generation_config, safety_settings) -> Dict[str, Any]:
        """
        Try generating content using the model chain with automatic fallback.

        On quota/rate-limit errors the next model in the chain is attempted.

        Returns:
            Dict with keys: 'response' (GenerateContentResponse), 'model_used' (str)
        Raises:
            The last exception if all models fail.
        """
        last_exception = None

        for model_name in self.model_chain:
            model = self.models.get(model_name)
            if model is None:
                continue

            try:
                logger.info(f"Attempting generation with model: {model_name}")
                response = model.generate_content(
                    prompt,
                    generation_config=generation_config,
                    safety_settings=safety_settings
                )
                return {'response': response, 'model_used': model_name}

            except Exception as e:
                last_exception = e
                if self._is_fallback_error(e):
                    logger.warning(f"Model '{model_name}' hit quota/rate-limit: {e}. Falling back to next model...")
                    time.sleep(0.5)  # brief pause before trying next model
                    continue
                else:
                    # Non-quota error — don't fallback, raise immediately
                    raise

        # All models exhausted
        logger.error("All fallback models exhausted.")
        raise last_exception  # type: ignore[misc]

    def generate_response(self, query: str, context: str,
                         temperature: float = 0.3,
                         max_tokens: int = 2048) -> Dict[str, Any]:
        """
        Generate a response using Gemini based on the query and context.
        Automatically falls back to alternate models on quota/rate-limit errors.

        Args:
            query (str): User query
            context (str): Retrieved context from SKUAST document
            temperature (float): Temperature for response generation
            max_tokens (int): Maximum number of tokens in response

        Returns:
            Dict[str, Any]: Response data including text and metadata
        """
        if not query.strip():
            return {
                'response': "Please provide a question about SKUAST.",
                'error': "Empty query",
                'success': False
            }

        if not context.strip():
            return {
                'response': "I don't have any relevant information from the SKUAST document to answer your question. Please try rephrasing your question or ask about topics covered in the SKUAST documentation.",
                'error': "No context provided",
                'success': False
            }

        try:
            # Apply context truncation for better performance
            MAX_CONTEXT_CHAR_LEN = 15000
            original_context_len = len(context)

            if len(context) > MAX_CONTEXT_CHAR_LEN:
                logger.warning(f"Truncating context from {len(context)} to {MAX_CONTEXT_CHAR_LEN} characters")
                context = context[:MAX_CONTEXT_CHAR_LEN] + "\n... (context truncated for length)"

            # Construct the full prompt
            full_prompt = self._construct_prompt(query, context)

            # Configure generation parameters
            generation_config = genai.types.GenerationConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
                top_p=0.8,
                top_k=40
            )

            # Safety settings
            safety_settings = {
                HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
            }

            # Generate response with automatic model fallback
            logger.info(f"Generating response for query: '{query[:50]}...'")

            result = self._generate_with_fallback(full_prompt, generation_config, safety_settings)
            response = result['response']
            model_used = result['model_used']

            # Check if response was blocked
            if response.candidates[0].finish_reason.name == "SAFETY":
                return {
                    'response': "I cannot provide a response to this query due to safety considerations. Please rephrase your question.",
                    'error': "Response blocked by safety filters",
                    'success': False
                }

            response_text = response.text.strip()

            logger.info(f"Successfully generated response ({len(response_text)} chars) using model: {model_used}")

            return {
                'response': response_text,
                'success': True,
                'metadata': {
                    'model': model_used,
                    'temperature': temperature,
                    'max_tokens': max_tokens,
                    'prompt_tokens': len(full_prompt.split()),
                    'response_tokens': len(response_text.split()),
                    'finish_reason': response.candidates[0].finish_reason.name,
                    'context_length': original_context_len,
                    'context_truncated': original_context_len > MAX_CONTEXT_CHAR_LEN
                }
            }

        except Exception as e:
            logger.error(f"Error generating response: {e}")

            # Enhanced error handling with specific error types
            error_response = self._handle_generation_error(e)
            return error_response
    
    def _construct_prompt(self, query: str, context: str) -> str:
        """
        Construct the full prompt for Gemini.
        
        Args:
            query (str): User query
            context (str): Retrieved context
            
        Returns:
            str: Full prompt
        """
        prompt = f"""{self.system_prompt}

Context information:
{context}

User Question: {query}

IMPORTANT INSTRUCTIONS:
1. First, determine if this question is about SKUAST or agriculture topics (farming, crops, livestock, agricultural education, etc.)
2. If the question is NOT about SKUAST or agriculture (e.g., math, general science, history, etc.), respond with: "I'm specialized in agriculture and SKUAST topics. I can't help with that question."
3. If the question IS about SKUAST or agriculture, answer based ONLY on the provided context information
4. If the context doesn't contain relevant information for an agriculture question, say you don't have that information
5. NEVER answer questions outside your specialization, even if you know the answer

Please provide a response following these guidelines."""
        
        return prompt

    def evaluate_response_completeness(self, query: str, response: str) -> Dict[str, Any]:
        """
        Evaluate if a response adequately addresses the query.

        Args:
            query (str): Original user query
            response (str): Generated response

        Returns:
            Dict[str, Any]: Completeness evaluation with score and reasons
        """
        query_lower = query.lower()
        response_lower = response.lower()

        # Initialize completeness score (0-100)
        completeness_score = 50  # Start with neutral score
        issues = []

        # Check for definition queries
        is_definition_query = any(phrase in query_lower for phrase in [
            'what is', 'what are', 'define', 'explain', 'describe', 'tell me about'
        ])

        if is_definition_query:
            # For definition queries, expect comprehensive explanations
            if len(response.split()) < 20:
                completeness_score -= 30
                issues.append("Response too short for definition query")

            # Check if response actually defines/explains the concept
            definition_indicators = [
                'is a', 'are a', 'refers to', 'means', 'defined as', 'consists of', 'involves'
            ]
            if not any(indicator in response_lower for indicator in definition_indicators):
                completeness_score -= 20
                issues.append("Response lacks clear definition or explanation")

        # Check for fragmented information indicators
        fragmented_indicators = [
            'i know that', 'i can tell you that', 'what i know is', 'i only know',
            'the only information i have', 'from what i understand', 'based on limited'
        ]
        if any(indicator in response_lower for indicator in fragmented_indicators):
            completeness_score -= 25
            issues.append("Response indicates fragmented or limited information")

        # Check for uncertainty indicators
        uncertainty_indicators = [
            'might be', 'could be', 'possibly', 'perhaps', 'i think', 'i believe',
            'it seems', 'appears to be', 'likely'
        ]
        uncertainty_count = sum(1 for indicator in uncertainty_indicators if indicator in response_lower)
        if uncertainty_count > 2:
            completeness_score -= 15
            issues.append("Response contains excessive uncertainty")

        # Check if response directly addresses the query terms
        query_words = set(re.findall(r'\b\w+\b', query_lower))
        response_words = set(re.findall(r'\b\w+\b', response_lower))

        # Remove common stop words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'what', 'how', 'why', 'when', 'where'}
        meaningful_query_words = query_words - stop_words

        if meaningful_query_words:
            addressed_words = meaningful_query_words.intersection(response_words)
            address_ratio = len(addressed_words) / len(meaningful_query_words)

            if address_ratio < 0.3:
                completeness_score -= 20
                issues.append("Response doesn't address key terms from query")
            elif address_ratio > 0.7:
                completeness_score += 10

        # Bonus for comprehensive responses
        if len(response.split()) > 50 and not issues:
            completeness_score += 15

        # Ensure score is within bounds
        completeness_score = max(0, min(100, completeness_score))

        return {
            'completeness_score': completeness_score,
            'is_complete': completeness_score >= 60,
            'issues': issues,
            'is_definition_query': is_definition_query,
            'response_length': len(response.split()),
            'query_terms_addressed': len(addressed_words) if meaningful_query_words else 0,
            'total_query_terms': len(meaningful_query_words) if meaningful_query_words else 0
        }

    def generate_web_search_response(self, query: str, web_search_content: str,
                                   temperature: float = 0.3,
                                   max_tokens: int = 2048) -> Dict[str, Any]:
        """
        Generate a response using Gemini based on web search results for agriculture queries.
        Automatically falls back to alternate models on quota/rate-limit errors.

        Args:
            query (str): User query
            web_search_content (str): Formatted web search results
            temperature (float): Temperature for response generation
            max_tokens (int): Maximum number of tokens in response

        Returns:
            Dict[str, Any]: Response data including text and metadata
        """
        if not query.strip():
            return {
                'response': "Please provide a question about agriculture.",
                'error': "Empty query",
                'success': False
            }

        if not web_search_content.strip():
            return {
                'response': "I don't have information about that agriculture topic at the moment. Please try rephrasing your question.",
                'error': "No web search content provided",
                'success': False
            }

        try:
            # Apply content truncation for better performance
            MAX_CONTENT_CHAR_LEN = 12000  # Slightly smaller for web content
            original_content_len = len(web_search_content)

            if len(web_search_content) > MAX_CONTENT_CHAR_LEN:
                logger.warning(f"Truncating web search content from {len(web_search_content)} to {MAX_CONTENT_CHAR_LEN} characters")
                web_search_content = web_search_content[:MAX_CONTENT_CHAR_LEN] + "\n... (content truncated for length)"

            # Construct the full prompt for web search
            full_prompt = self._construct_web_search_prompt(query, web_search_content)

            # Configure generation parameters
            generation_config = genai.types.GenerationConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
                top_p=0.8,
                top_k=40
            )

            # Safety settings
            safety_settings = {
                HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
            }

            # Generate response with automatic model fallback
            logger.info(f"Generating web search response for agriculture query: '{query[:50]}...'")

            result = self._generate_with_fallback(full_prompt, generation_config, safety_settings)
            response = result['response']
            model_used = result['model_used']

            # Check if response was blocked
            if response.candidates[0].finish_reason.name == "SAFETY":
                return {
                    'response': "I cannot provide a response to this query due to safety considerations. Please rephrase your question.",
                    'error': "Response blocked by safety filters",
                    'success': False
                }

            response_text = response.text.strip()

            logger.info(f"Successfully generated web search response ({len(response_text)} chars) using model: {model_used}")

            return {
                'response': response_text,
                'success': True,
                'source': 'web_search',
                'metadata': {
                    'model': model_used,
                    'temperature': temperature,
                    'max_tokens': max_tokens,
                    'prompt_tokens': len(full_prompt.split()),
                    'response_tokens': len(response_text.split()),
                    'finish_reason': response.candidates[0].finish_reason.name,
                    'content_length': original_content_len,
                    'content_truncated': original_content_len > MAX_CONTENT_CHAR_LEN
                }
            }

        except Exception as e:
            logger.error(f"Error generating web search response: {e}")

            # Enhanced error handling with specific error types
            error_response = self._handle_generation_error(e)
            error_response['source'] = 'web_search'
            return error_response

    def _construct_web_search_prompt(self, query: str, web_search_content: str) -> str:
        """
        Construct the full prompt for Gemini using web search results.

        Args:
            query (str): User query
            web_search_content (str): Web search results content

        Returns:
            str: Full prompt for web search response
        """
        prompt = f"""{self.web_search_system_prompt}

Information from current sources:
{web_search_content}

User Question: {query}

Please provide a helpful, accurate, and educational response about this agriculture topic. Focus on practical information and present it naturally as if you have expertise in agriculture."""

        return prompt

    def _handle_generation_error(self, error: Exception) -> Dict[str, Any]:
        """
        Handle generation errors with specific error messages.

        Args:
            error (Exception): The exception that occurred

        Returns:
            Dict[str, Any]: Error response dictionary
        """
        error_str = str(error)

        # Check for specific error types
        if "API key not valid" in error_str:
            return {
                'response': "Error: The Gemini API key is not valid. Please check your configuration.",
                'error': "Invalid API key",
                'success': False
            }

        if "400" in error_str and ("userLocation" in error_str or "blocked" in error_str.lower()):
            return {
                'response': "Error: API request blocked, possibly due to safety settings, regional restrictions, or an issue with the query/context provided.",
                'error': "Request blocked",
                'success': False
            }

        if "quota" in error_str.lower() or "limit" in error_str.lower():
            return {
                'response': "Error: API quota exceeded or rate limit reached. Please try again later.",
                'error': "Quota/rate limit exceeded",
                'success': False
            }

        if "timeout" in error_str.lower():
            return {
                'response': "Error: Request timed out. Please try again with a shorter query or context.",
                'error': "Request timeout",
                'success': False
            }

        # Generic error
        return {
            'response': "Sorry, I encountered an error while trying to generate an answer. The context or history might have been too long, or an API issue occurred.",
            'error': error_str,
            'success': False
        }
    
    def chat_with_context(self, messages: List[Dict[str, str]], context: str) -> Dict[str, Any]:
        """
        Handle a conversation with context (for potential future chat functionality).
        
        Args:
            messages (List[Dict[str, str]]): List of message dictionaries with 'role' and 'content'
            context (str): Retrieved context
            
        Returns:
            Dict[str, Any]: Response data
        """
        if not messages:
            return {
                'response': "No messages provided.",
                'error': "Empty messages",
                'success': False
            }
        
        # Get the latest user message
        latest_message = None
        for message in reversed(messages):
            if message.get('role') == 'user':
                latest_message = message.get('content', '')
                break
        
        if not latest_message:
            return {
                'response': "No user message found.",
                'error': "No user message",
                'success': False
            }
        
        # For now, treat it as a single query
        return self.generate_response(latest_message, context)
    
    def validate_api_key(self) -> bool:
        """
        Validate that the API key is working.

        Returns True if the key is valid (even if quota/rate limited).
        Returns False ONLY if the key is genuinely invalid/unauthorized.
        """
        try:
            # Try a simple generation to test the API key
            self.model.generate_content("Hello")
            logger.info("API key validation successful")
            return True
        except Exception as e:
            error_str = str(e).lower()
            # Quota / rate-limit errors mean the key IS valid — just temporarily limited
            quota_errors = [
                'quota', 'rate limit', 'resource exhausted', 'resourceexhausted',
                '429', 'too many requests', 'limit exceeded', 'overloaded',
                'free_tier', 'rate-limit', 'ratequotaexceeded'
            ]
            if any(pattern in error_str for pattern in quota_errors):
                logger.warning(f"API key is valid but rate/quota limited: {e}. Server will start normally.")
                return True  # Key is valid, just limited — allow server to start

            # Genuinely invalid key
            logger.error(f"API key validation failed (invalid key): {e}")
            return False
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the current model.
        
        Returns:
            Dict[str, Any]: Model information
        """
        try:
            # Get available models
            models = list(genai.list_models())
            current_model_info = None
            
            for model in models:
                if self.model_name in model.name:
                    current_model_info = {
                        'name': model.name,
                        'display_name': model.display_name,
                        'description': model.description,
                        'input_token_limit': getattr(model, 'input_token_limit', 'Unknown'),
                        'output_token_limit': getattr(model, 'output_token_limit', 'Unknown'),
                        'supported_generation_methods': getattr(model, 'supported_generation_methods', [])
                    }
                    break
            
            return {
                'current_model': current_model_info or {'name': self.model_name, 'status': 'Information not available'},
                'api_status': 'Connected' if self.validate_api_key() else 'Connection failed'
            }
            
        except Exception as e:
            logger.error(f"Error getting model info: {e}")
            return {
                'current_model': {'name': self.model_name, 'status': 'Error retrieving info'},
                'api_status': 'Unknown',
                'error': str(e)
            }


def main():
    """
    Main function for testing the Gemini client.
    """
    try:
        # Initialize client (make sure to set GOOGLE_API_KEY environment variable)
        client = GeminiClient()
        
        # Test query and context
        test_query = "What programs does SKUAST offer?"
        test_context = """
        SKUAST offers various undergraduate and postgraduate programs in agricultural sciences.
        The university provides degrees in agronomy, horticulture, plant pathology, soil science,
        and agricultural engineering. Students can pursue B.Sc., M.Sc., and Ph.D. programs.
        """
        
        # Generate response
        result = client.generate_response(test_query, test_context)
        
        print(f"Query: {test_query}")
        print(f"Success: {result['success']}")
        print(f"Response: {result['response']}")
        
        if 'metadata' in result:
            print(f"Metadata: {result['metadata']}")
        
        # Get model info
        model_info = client.get_model_info()
        print(f"\nModel Info: {model_info}")
        
    except Exception as e:
        print(f"Error testing Gemini client: {e}")
        print("Make sure to set the GOOGLE_API_KEY environment variable")


if __name__ == "__main__":
    main()
