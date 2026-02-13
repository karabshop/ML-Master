import os
import random
from typing import List, Dict, Union, Optional, Any
from openai import OpenAI
import time
import logging
logger = logging.getLogger("ml-master")


def get_retry_delay(attempt: int, base_delay: float = 3.0, max_delay: float = 60.0) -> float:
    """
    Calculate exponential backoff delay with jitter.
    
    Args:
        attempt: Current attempt number (1-indexed)
        base_delay: Base delay in seconds
        max_delay: Maximum delay in seconds
        
    Returns:
        Delay in seconds with random jitter
    """
    # Exponential backoff: base_delay * 2^(attempt-1)
    delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
    # Add random jitter (±25%)
    jitter = delay * 0.25 * (2 * random.random() - 1)
    return delay + jitter


def is_retryable_error(error: Exception) -> bool:
    """
    Check if an error is retryable (rate limits, temporary failures).
    """
    error_str = str(error).lower()
    # Retryable errors: rate limits, server errors, timeouts
    retryable_patterns = [
        "rate limit", "rate_limit", "429",
        "500", "502", "503", "504",
        "timeout", "timed out",
        "connection", "temporarily",
        "overloaded", "capacity"
    ]
    return any(pattern in error_str for pattern in retryable_patterns)


class LLM:
    """
    Encapsulate the VLLM-based LLM class to invoke the self-hosted VLLM model via the OpenAI SDK.
    """
    
    def __init__(
        self, 
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "dummy-key",
        model_name: str = "default-model",
        temperature: float = 0.7,
        max_tokens: int = 16384,
        stop_tokens: Optional[Union[str, List[str]]] = None,
        retry_time: int = 30,  # Increased from 20 for better resilience
        delay_time: int = 5,   # Increased base delay for exponential backoff
    ):
        """
        Initialize the VLLM LLM class.
        
        Args:
            base_url: The URL of the VLLM service.
            api_key: API key (generally not important when self-hosted).
            model_name: Name of the model (generally not important when self-hosted).
            temperature: Temperature parameter to control output randomness.
            max_tokens: Maximum number of tokens to generate.
            stop_tokens: List of tokens that signal the end of generation.
        """
        self.base_url = base_url
        self.api_key = api_key
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.stop_tokens = stop_tokens
        self.retry_time = retry_time
        self.delay_time = delay_time
        
        # initalize OpenAI client
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )
    
    def generate(
        self, 
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop_tokens: Optional[Union[str, List[str]]] = None,
        stream: bool = False,
        **kwargs
    ) -> Union[str, Any]:
        """
        Generate text
        
        Args:
            messages: List of conversation messages or a string prompt
            temperature: Overrides the default temperature parameter
            max_tokens: Overrides the default maximum number of tokens
            stop_tokens: Overrides the default stop sequences
            stream: Whether to use streaming output
            **kwargs: Additional parameters passed to the OpenAI API
            
        Returns:
            If stream=False, returns the generated text  
            If stream=True, returns the streaming response object
        """
        
        # use function parameters or default values
        temp = temperature if temperature is not None else self.temperature
        tokens = max_tokens if max_tokens is not None else self.max_tokens
        stops = stop_tokens if stop_tokens is not None else self.stop_tokens
        
        # Convert string prompt to messages format if needed
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        elif not isinstance(messages, list):
            messages = [{"role": "user", "content": str(messages)}]
        
        # create request parameters
        params = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temp,
            "max_tokens": tokens,
            "stream": stream,
            **kwargs
        }
        
        # Only add extra_body for DeepSeek models that support reasoning
        if "deepseek" in self.model_name.lower():
            params["extra_body"] = {
                "chat_template_kwargs": {"thinking": True},
                "separate_reasoning": True
            }
        
        # add stop_tokens
        if stops is not None:
            params["stop"] = stops
            
        attempt = 0
        last_error = None
        while attempt < self.retry_time:
            try:
                if  "gpt-5" in self.model_name:
                    response = self.client.responses.create(
                        model=self.model_name,
                        instructions=params["messages"][0]["content"],
                        input=params["messages"][1]["content"],
                        reasoning={ "effort": "medium" },
                        text={ "verbosity": "medium" },
                    )
                    return response.output_text
                else:
                    response = self.client.chat.completions.create(**params)
                    return response.choices[0].message
            except Exception as e:
                attempt += 1
                last_error = e
                
                # Calculate delay with exponential backoff
                delay = get_retry_delay(attempt, self.delay_time)
                
                # Check if error is retryable or 403 (permission) - for 403, retry more aggressively
                error_str = str(e)
                is_403 = "403" in error_str
                is_retryable = is_retryable_error(e) or is_403
                
                if is_403:
                    logger.warning(f"LLM call got 403 error (attempt {attempt}/{self.retry_time}), retrying in {delay:.1f}s: {e}")
                else:
                    logger.warning(f"LLM call failed (attempt {attempt}/{self.retry_time}), retrying in {delay:.1f}s: {e}")
                
                if attempt >= self.retry_time:
                    logger.error(f"LLM call retry limit reached after {attempt} attempts")
                    raise last_error
                    
                # For non-retryable errors (like invalid request), fail faster
                if not is_retryable and attempt >= 3:
                    logger.error(f"Non-retryable error after {attempt} attempts, stopping retry")
                    raise last_error
                    
                time.sleep(delay)

    def stream_generate(
        self, 
        messages: Union[str, List[Dict[str, str]]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop_tokens: Optional[Union[str, List[str]]] = None,
        delay_time:int = 1,
        **kwargs
    ) -> Union[str, Any]:
        """
        Generate text
        
        Args:
            messages: List of conversation messages or a string prompt
            temperature: Overrides the default temperature parameter
            max_tokens: Overrides the default maximum number of tokens
            stop_tokens: Overrides the default stop sequences
            stream: Whether to use streaming output
            **kwargs: Additional parameters passed to the OpenAI API
            
        Returns:
            If stream=False, returns the generated text  
            If stream=True, returns the streaming response object
        """
        # use function parameters or default values
        temp = temperature if temperature is not None else self.temperature
        tokens = max_tokens if max_tokens is not None else self.max_tokens
        stops = stop_tokens if stop_tokens is not None else self.stop_tokens
        stream = True
        
        # Convert string prompt to messages format if needed
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        elif not isinstance(messages, list):
            messages = [{"role": "user", "content": str(messages)}]
        
        # create request parameters
        params = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temp,
            "max_tokens": tokens,
            "stream": stream,
            **kwargs
        }
        
        # Only add extra_body for DeepSeek models that support reasoning
        if "deepseek" in self.model_name.lower():
            params["extra_body"] = {
                "chat_template_kwargs": {"thinking": True},
                "separate_reasoning": True
            }
        
        # add stop_tokens
        if stops is not None:
            params["stop"] = stops
        attempt = 0
        last_error = None
        while attempt < self.retry_time:
            try:
                if  "gpt-5" in self.model_name:
                    response = self.client.responses.create(
                        model=self.model_name,
                        instructions=params["messages"][0]["content"],
                        input=params["messages"][1]["content"],
                        reasoning={ "effort": "medium" },
                        text={ "verbosity": "medium" },
                        stream=True
                    )
                    full_text = ""
                    for chunk in response:
                        if chunk.type=="response.output_text.delta":
                            full_text += chunk.delta
                    return full_text
                else:
                    response = self.client.chat.completions.create(**params)

                    full_text = ""
                    for chunk in response:
                        if chunk.choices and chunk.choices[0].delta.content is not None:
                            full_text += chunk.choices[0].delta.content
                    return full_text
            except Exception as e:
                attempt += 1
                last_error = e
                
                # Calculate delay with exponential backoff
                delay = get_retry_delay(attempt, self.delay_time)
                
                # Check if error is retryable or 403 (permission)
                error_str = str(e)
                is_403 = "403" in error_str
                is_retryable = is_retryable_error(e) or is_403
                
                if is_403:
                    logger.warning(f"LLM stream call got 403 error (attempt {attempt}/{self.retry_time}), retrying in {delay:.1f}s: {e}")
                else:
                    logger.warning(f"LLM stream call failed (attempt {attempt}/{self.retry_time}), retrying in {delay:.1f}s: {e}")
                
                if attempt >= self.retry_time:
                    logger.error(f"LLM stream call retry limit reached after {attempt} attempts")
                    raise last_error
                    
                # For non-retryable errors (like invalid request), fail faster
                if not is_retryable and attempt >= 3:
                    logger.error(f"Non-retryable error after {attempt} attempts, stopping retry")
                    raise last_error
                    
                time.sleep(delay)
                
    
    def complete(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop_tokens: Optional[Union[str, List[str]]] = None,
        stream: bool = False,
        **kwargs
    ) -> Union[str, Any]:
        """
        Text Completion

        Args:
            prompt: Text prompt
            temperature: Overrides the default temperature parameter
            max_tokens: Overrides the default maximum number of tokens
            stop_tokens: Overrides the default stop tokens
            stream: Whether to use streaming output
            **kwargs: Additional parameters passed to the OpenAI API

        Returns:
            If stream=False, returns the generated text  
            If stream=True, returns a streaming response object
        """

        # use function parameters or default values
        temp = temperature if temperature is not None else self.temperature
        tokens = max_tokens if max_tokens is not None else self.max_tokens
        stops = stop_tokens if stop_tokens is not None else self.stop_tokens
        
        # create request parameters
        params = {
            "model": self.model_name,
            "prompt": prompt,
            "temperature": temp,
            "max_tokens": tokens,
            "stream": stream,
            **kwargs
        }
        
        # add stop_tokens
        if stops is not None:
            params["stop"] = stops
            
        response = self.client.completions.create(**params)
        
        if stream:
            return response
        
        return response.choices[0].text
    
    def stream_complete(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop_tokens: Optional[Union[str, List[str]]] = None,
        **kwargs
    ) -> Union[str, Any]:
        """
        Text Completion

        Args:
            prompt: Text prompt
            temperature: Overrides the default temperature parameter
            max_tokens: Overrides the default maximum number of tokens
            stop_tokens: Overrides the default stop tokens
            stream: Whether to use streaming output
            **kwargs: Additional parameters passed to the OpenAI API

        Returns:
            If stream=False, returns the generated text  
            If stream=True, returns a streaming response object
        """

        # use function parameters or default values
        temp = temperature if temperature is not None else self.temperature
        tokens = max_tokens if max_tokens is not None else self.max_tokens
        stops = stop_tokens if stop_tokens is not None else self.stop_tokens
        stream = True
        # create request parameters
        params = {
            "model": self.model_name,
            "prompt": prompt,
            "temperature": temp,
            "max_tokens": tokens,
            "stream": stream,
            **kwargs
        }
        
        # add stop_tokens
        if stops is not None:
            params["stop"] = stops
        
        attempt = 0
        while attempt < self.retry_time:
            try:
                response = self.client.completions.create(**params)
                
                full_text = ""
                for chunk in response:
                    if chunk.choices and chunk.choices[0].text is not None:
                        full_text += chunk.choices[0].text
                return full_text
            except Exception as e:
                attempt += 1
                logger.warning(f"calling llm failed, retrying {attempt}/retry, error message: {e}")
                if attempt >= self.retry_time:
                    logger.error("LLM call retry limit reached, throwing exception")
                    raise e
                time.sleep(self.delay_time)
    