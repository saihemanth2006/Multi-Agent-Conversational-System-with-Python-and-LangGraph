#!/usr/bin/env python3
"""
Multi-Agent Conversational System - End-to-End Demonstration.

This script demonstrates the complete multi-agent workflow:
  1. A Researcher agent gathers facts and structures information.
  2. A Writer agent drafts polished content based on research.
  3. A Critic agent reviews and provides feedback.
  4. The Orchestrator manages revision cycles until approval.

Usage:
    python example.py              # Run with real LLM API calls
    python example.py --mock       # Run with mock agents (no API needed)
    
    Or via Docker:
    docker compose up --build
    
Environment Variables (loaded from .env):
    GOOGLE_API_KEY  - Required (unless --mock). Your Google Gemini API key.
    MODEL_NAME      - Optional. Defaults to 'gemini-2.0-flash'.
    LOG_LEVEL       - Optional. Defaults to 'INFO'.
    MAX_ITERATIONS  - Optional. Defaults to 3.
"""

import os
import sys

# Load environment variables from .env file BEFORE any other imports
from dotenv import load_dotenv
load_dotenv()

# Now import the system components
from src.utils.logger import setup_logging, get_logger
from src.state import WorkflowState
from src.agents.base_agent import BaseAgent
from src.orchestrator import Orchestrator


# ============================================================================
# Mock Agents for demonstration without API calls
# ============================================================================

class MockResearcherAgent(BaseAgent):
    """Mock Researcher agent that returns realistic hardcoded research."""

    def __init__(self, **kwargs):
        self.name = "Researcher"
        self.system_prompt = "Research specialist"
        self.model_name = "mock-model"
        self.logger = get_logger(f"agent.{self.name}")

    def process(self, state: WorkflowState) -> WorkflowState:
        self.logger.info("=" * 60)
        self.logger.info("RESEARCHER AGENT - Starting research phase")
        self.logger.info("Task: %.100s...", state.user_task)
        self.logger.info("=" * 60)

        state.research_notes = """## Research Brief: LangChain vs LlamaIndex

### Task Requirements Summary
- 500-word blog post comparing LangChain and LlamaIndex
- Must include pros and cons for each framework
- Target audience: technical readers familiar with LLMs but new to these frameworks

### Key Findings

## LangChain Overview
- Open-source framework for building applications powered by LLMs
- Created by Harrison Chase, launched in October 2022
- Focuses on "chaining" together different components (prompts, LLMs, tools, memory)
- Supports multiple LLM providers (OpenAI, Anthropic, Google, Hugging Face)
- Core abstractions: Chains, Agents, Tools, Memory, Callbacks
- Large ecosystem with LangSmith (observability) and LangServe (deployment)

## LlamaIndex Overview
- Open-source data framework for LLM applications (formerly GPT Index)
- Created by Jerry Liu, launched in November 2022
- Specializes in connecting LLMs with external data sources (RAG pipelines)
- Excellent at data ingestion, indexing, and retrieval
- Core abstractions: Documents, Nodes, Indices, Query Engines, Retrievers
- Supports 160+ data connectors via LlamaHub

## Comparative Analysis

### LangChain Pros
- Extremely flexible and general-purpose
- Rich agent and tool ecosystem
- Excellent for complex multi-step workflows
- Strong community and extensive documentation
- LangGraph for stateful, multi-actor applications

### LangChain Cons
- Steep learning curve due to many abstractions
- Can be over-engineered for simple tasks
- Rapid API changes can break existing code
- Higher complexity for straightforward RAG

### LlamaIndex Pros
- Purpose-built for RAG (Retrieval-Augmented Generation)
- Simple, intuitive API for data ingestion
- 160+ pre-built data connectors
- Excellent for knowledge base and document Q&A applications
- Lower learning curve for data-focused tasks

### LlamaIndex Cons
- Less flexible for non-RAG use cases
- Smaller agent/tool ecosystem compared to LangChain
- Less suitable for complex multi-step workflows
- Fewer deployment and observability tools

### When to Use Which
- LangChain: Complex agent workflows, multi-tool orchestration, general LLM apps
- LlamaIndex: Document Q&A, knowledge bases, data-heavy RAG pipelines
- Both can be used together (LlamaIndex as a data tool within LangChain)
"""
        state.status = "researching"
        state.agent_history.append(self.name)
        self.logger.info("Research completed - %d characters of notes produced", len(state.research_notes))
        return state


class MockWriterAgent(BaseAgent):
    """Mock Writer agent that returns a realistic draft."""

    def __init__(self, **kwargs):
        self.name = "Writer"
        self.system_prompt = "Professional writer"
        self.model_name = "mock-model"
        self.logger = get_logger(f"agent.{self.name}")

    def process(self, state: WorkflowState) -> WorkflowState:
        is_revision = len(state.critic_feedback) > 0
        cycle_label = "REVISION" if is_revision else "INITIAL DRAFT"
        self.logger.info("=" * 60)
        self.logger.info("WRITER AGENT - %s (Iteration %d)", cycle_label, state.iteration_count + 1)
        self.logger.info("=" * 60)

        if is_revision:
            state.current_draft = """# LangChain vs LlamaIndex: Choosing the Right Framework for Your LLM Application

The world of Large Language Models (LLMs) has exploded beyond simple chatbots. Today, developers need robust frameworks to build production-ready AI applications. Two names dominate the conversation: **LangChain** and **LlamaIndex**. While both empower you to build with LLMs, they approach the problem from fundamentally different angles. Understanding their strengths is key to choosing the right tool for your next project.

## What is LangChain?

LangChain, created by Harrison Chase in late 2022, is a general-purpose orchestration framework for LLM-powered applications. Think of it as the Swiss Army knife of the AI world. Its core philosophy revolves around "chaining" components together -- prompts, models, tools, and memory -- to create complex, multi-step workflows.

LangChain truly shines when you need to build sophisticated AI agents that can reason, use tools (like web search or code execution), and maintain conversational memory. Its ecosystem includes LangGraph for stateful multi-actor applications, LangSmith for observability, and LangServe for deployment.

## What is LlamaIndex?

LlamaIndex (formerly GPT Index), created by Jerry Liu, takes a laser-focused approach: it is purpose-built for Retrieval-Augmented Generation (RAG). If your application needs to connect an LLM to your private data -- documents, databases, APIs -- LlamaIndex is designed to make that process seamless.

With over 160 pre-built data connectors via LlamaHub, LlamaIndex excels at ingesting, indexing, and querying data. Its abstractions (Documents, Nodes, Indices, Query Engines) are optimized for building knowledge bases and document Q&A systems with minimal boilerplate.

## Pros and Cons

### LangChain

| Pros | Cons |
|------|------|
| Extremely flexible and general-purpose | Steep learning curve with many abstractions |
| Rich ecosystem of agents, tools, and integrations | Can be over-engineered for simple use cases |
| Excellent for complex multi-step workflows | Rapid API changes may break existing code |
| Strong community support and documentation | Higher complexity for straightforward RAG |

### LlamaIndex

| Pros | Cons |
|------|------|
| Purpose-built for RAG with an intuitive API | Less flexible for non-RAG use cases |
| 160+ pre-built data connectors | Smaller agent and tool ecosystem |
| Low learning curve for data-focused tasks | Less suitable for complex multi-step workflows |
| Optimized for document Q&A and knowledge bases | Fewer deployment and observability tools |

## The Verdict: It's Not Either/Or

The best choice depends on your use case. If you're building a complex AI agent that needs to reason across multiple tools and data sources, **LangChain** provides the flexibility and orchestration power you need. If your primary goal is connecting an LLM to your organization's data for a Q&A or search application, **LlamaIndex** will get you there faster and more elegantly.

Here's the secret many experienced developers know: these frameworks are not mutually exclusive. You can use LlamaIndex as a powerful data retrieval tool *within* a LangChain agent, combining the best of both worlds. Start with the framework that best matches your core requirement, and expand from there.

The LLM ecosystem is evolving rapidly, and both frameworks continue to innovate. Whichever you choose, you're building on a solid foundation for the future of AI-powered applications.
"""
        else:
            state.current_draft = """# LangChain vs LlamaIndex: Choosing the Right Framework

The LLM ecosystem has grown rapidly, and two frameworks stand out: LangChain and LlamaIndex. Both help developers build AI applications, but they serve different purposes.

## What is LangChain?

LangChain is a general-purpose framework for building LLM applications. Created by Harrison Chase in 2022, it focuses on chaining components together to create complex workflows. It supports agents, tools, and memory.

## What is LlamaIndex?

LlamaIndex, formerly GPT Index, specializes in connecting LLMs with external data. Created by Jerry Liu, it excels at data ingestion, indexing, and retrieval for RAG applications.

## Key Differences

LangChain is the Swiss Army knife -- flexible and general-purpose. LlamaIndex is the precision tool -- focused and optimized for data retrieval.

Both frameworks support multiple LLM providers and have active communities. The choice depends on your specific use case.

The LLM ecosystem continues to evolve, and both frameworks are solid choices for building AI applications.
"""
        state.status = "writing"
        state.agent_history.append(self.name)
        self.logger.info("Draft completed - %d characters produced", len(state.current_draft))
        return state


class MockCriticAgent(BaseAgent):
    """Mock Critic agent that rejects first draft and approves revision."""

    def __init__(self, **kwargs):
        self.name = "Critic"
        self.system_prompt = "Critical reviewer"
        self.model_name = "mock-model"
        self._call_count = 0
        self.logger = get_logger(f"agent.{self.name}")

    def process(self, state: WorkflowState) -> WorkflowState:
        self._call_count += 1
        self.logger.info("=" * 60)
        self.logger.info("CRITIC AGENT - Reviewing draft (Iteration %d of %d)",
                        state.iteration_count + 1, state.max_iterations)
        self.logger.info("=" * 60)

        state.iteration_count += 1
        state.agent_history.append(self.name)

        if self._call_count == 1:
            # First review: reject with specific feedback
            state.status = "reviewing"
            state.critic_feedback = [
                "The blog post is significantly shorter than the required 500 words. Please expand all sections.",
                "Missing dedicated 'Pros and Cons' sections for each framework as required by the task.",
                "The draft lacks specific examples, data points, and technical details from the research notes.",
                "Add a comparison table or structured format for the pros and cons section.",
            ]
            self.logger.info("[REVISION] Revision requested - %d feedback items", len(state.critic_feedback))
            for i, fb in enumerate(state.critic_feedback, 1):
                self.logger.info("  Feedback %d: %s", i, fb)
        else:
            # Second review: approve
            state.status = "complete"
            state.final_output = state.current_draft
            state.critic_feedback = [
                "The revised draft meets the 500-word requirement with comprehensive coverage.",
                "Pros and cons are clearly structured in table format for both frameworks.",
                "Good use of specific details like '160+ data connectors' and framework creator names.",
                "The conclusion effectively explains that the frameworks can be used together.",
            ]
            self.logger.info("[APPROVED] Draft approved - Workflow complete")
            for fb in state.critic_feedback:
                self.logger.info("  Positive note: %s", fb)

        return state


# ============================================================================
# Main entry point
# ============================================================================

def main():
    """Run the multi-agent system on a sample task."""
    
    # -- Step 1: Initialize Logging ------------------------------------------
    setup_logging()
    logger = get_logger("example")
    
    # -- Step 2: Determine run mode ------------------------------------------
    use_mock = "--mock" in sys.argv or os.getenv("USE_MOCK", "").lower() == "true"
    
    if use_mock:
        logger.info("Running in MOCK mode (no API calls)")
        researcher = MockResearcherAgent()
        writer = MockWriterAgent()
        critic = MockCriticAgent()
    else:
        # Validate API Key
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            logger.error(
                "GOOGLE_API_KEY is not set. Please create a .env file with your API key. "
                "See .env.example for reference. Or run with --mock flag."
            )
            sys.exit(1)
        
        logger.info("API key found. Initializing multi-agent system with live LLM...")
        
        # Import real agents only when needed
        from src.agents.researcher import ResearcherAgent
        from src.agents.writer import WriterAgent
        from src.agents.critic import CriticAgent
        
        model_name = os.getenv("MODEL_NAME", "gemini-2.0-flash")
        researcher = ResearcherAgent(model_name=model_name)
        writer = WriterAgent(model_name=model_name)
        critic = CriticAgent(model_name=model_name)
    
    logger.info("Agents initialized: %s", [researcher.name, writer.name, critic.name])
    
    # -- Step 3: Create the Orchestrator -------------------------------------
    orchestrator = Orchestrator(
        researcher=researcher,
        writer=writer,
        critic=critic,
    )
    
    # -- Step 4: Define the Complex Task -------------------------------------
    task = (
        "Write a 500-word blog post explaining the difference between "
        "LangChain and LlamaIndex. It must include a section on pros and "
        "cons for each framework. The blog post should be informative, "
        "engaging, and suitable for a technical audience familiar with "
        "large language models but new to these specific frameworks."
    )
    
    logger.info("Task defined: %s", task)
    
    # -- Step 5: Execute the Workflow ----------------------------------------
    print("\n" + "=" * 70)
    print("  MULTI-AGENT CONVERSATIONAL SYSTEM")
    if use_mock:
        print("  Mode: MOCK (demonstration without API calls)")
    else:
        print("  Mode: LIVE (using Google Gemini API)")
    print("  Starting collaborative workflow...")
    print("=" * 70 + "\n")
    
    result = orchestrator.run(task)
    
    # -- Step 6: Display the Final Result ------------------------------------
    print("\n" + "=" * 70)
    print("  FINAL CONSOLIDATED OUTPUT")
    print("=" * 70 + "\n")
    
    if result.final_output:
        print(result.final_output)
    else:
        print("[WARNING] No final output was produced.")
        if result.current_draft:
            print("\nLast draft available:")
            print(result.current_draft)
    
    # -- Step 7: Display Workflow Summary ------------------------------------
    print("\n" + "=" * 70)
    print("  WORKFLOW SUMMARY")
    print("=" * 70)
    print(f"  Status:          {result.status}")
    print(f"  Iterations:      {result.iteration_count}")
    print(f"  Agent sequence:  {' -> '.join(result.agent_history)}")
    print(f"  Output length:   {len(result.final_output) if result.final_output else 0} characters")
    
    if result.critic_feedback:
        print(f"\n  Final Critic Feedback:")
        for i, fb in enumerate(result.critic_feedback, 1):
            print(f"    {i}. {fb}")
    
    print("=" * 70 + "\n")
    
    return result


if __name__ == "__main__":
    main()
