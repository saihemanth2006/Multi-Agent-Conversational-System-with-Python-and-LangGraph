"""
Base Agent Interface for the Multi-Agent Conversational System.

Defines the abstract contract that all specialized agents must implement.
This guarantees the Orchestrator can treat all agents uniformly, enabling
easy addition or removal of agents with minimal changes to the core loop.

The BaseAgent provides:
  - A common constructor for name, system prompt, and model configuration
  - An abstract process() method that all agents must implement
  - A shared _call_llm() helper with retry logic and structured logging
"""

import json
import os
from abc import ABC, abstractmethod

import google.generativeai as genai
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from src.state import WorkflowState
from src.utils.logger import get_logger


class BaseAgent(ABC):
    """
    Abstract base class for all specialized agents.
    
    All agents inherit from this class, ensuring a uniform interface
    for the Orchestrator. Each agent receives the shared WorkflowState,
    performs its specialized task via an LLM API call, mutates the state,
    and returns it.
    
    Attributes:
        name: Human-readable agent identifier (e.g., 'Researcher').
        system_prompt: The behavioral foundation defining the agent's role,
                       constraints, input format, and expected output format.
        model_name: The Gemini model variant to use for this agent.
        logger: Structured logger for observability.
    """

    def __init__(self, name: str, system_prompt: str, model_name: str = None):
        """
        Initialize a new agent.
        
        Args:
            name: Agent identifier used in logs and history tracking.
            system_prompt: System-level instructions that define the agent's
                           persona and constrain its behavior.
            model_name: Gemini model name. Defaults to MODEL_NAME env var
                        or 'gemini-2.0-flash'.
        """
        self.name = name
        self.system_prompt = system_prompt
        self.model_name = model_name or os.getenv("MODEL_NAME", "gemini-2.0-flash")
        self.logger = get_logger(f"agent.{name}")

        # Configure the Gemini API client
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY environment variable is required. "
                "Set it in your .env file or export it in your shell."
            )
        genai.configure(api_key=api_key)

    @abstractmethod
    def process(self, state: WorkflowState) -> WorkflowState:
        """
        Process the current workflow state and return the updated state.
        
        All agents must implement this method. It takes the current state,
        calls the LLM with a role-specific prompt, mutates the relevant
        state fields, and returns the updated state.
        
        Args:
            state: The current WorkflowState containing all shared data.
        
        Returns:
            The mutated WorkflowState with updated fields.
        """
        pass

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=4, max=60),
        retry=retry_if_exception_type((Exception,)),
        reraise=True,
    )
    def _call_llm(self, user_message: str, json_mode: bool = False) -> str:
        """
        Make an LLM API call with automatic retry logic.
        
        Uses tenacity for exponential backoff retries on API failures,
        rate limits, or transient errors. Logs both the input payload
        and the output response for full observability.
        
        Args:
            user_message: The user-facing prompt constructed from the
                          current WorkflowState.
            json_mode: If True, instructs the model to return valid JSON.
                       Used by the Critic for structured output.
        
        Returns:
            The LLM's text response.
        
        Raises:
            Exception: Re-raised after 3 failed attempts.
        """
        self.logger.debug(
            "LLM Request to %s | Payload preview: %.300s",
            self.model_name,
            user_message,
        )

        # Build the generative model with system instructions
        model = genai.GenerativeModel(
            model_name=self.model_name,
            system_instruction=self.system_prompt,
        )

        # Configure generation parameters
        generation_config = {}
        if json_mode:
            generation_config["response_mime_type"] = "application/json"

        try:
            response = model.generate_content(
                user_message,
                generation_config=generation_config if generation_config else None,
            )
            result = response.text
        except Exception as e:
            self.logger.error(
                "LLM call failed for agent '%s': %s", self.name, str(e)
            )
            raise

        self.logger.debug(
            "LLM Response from %s | Preview: %.300s",
            self.model_name,
            result,
        )

        return result

    def _parse_json_response(self, response: str) -> dict:
        """
        Safely parse a JSON response from the LLM.
        
        Handles cases where the LLM wraps JSON in markdown code blocks
        or includes extraneous text around the JSON object.
        
        Args:
            response: Raw text response from the LLM.
        
        Returns:
            Parsed dictionary from the JSON response.
        
        Raises:
            json.JSONDecodeError: If the response cannot be parsed as JSON.
        """
        # Strip markdown code fences if present
        cleaned = response.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        if cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            self.logger.warning(
                "Failed to parse JSON from agent '%s'. Raw response: %.200s",
                self.name,
                response,
            )
            raise
