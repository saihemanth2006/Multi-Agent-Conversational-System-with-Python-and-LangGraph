"""
Orchestrator - LangGraph-Powered Workflow Controller.

The Orchestrator is the central control layer that manages the multi-agent
workflow using LangGraph's StateGraph. It defines the deterministic routing
sequence, handles state transitions, and enforces safeguards like maximum
iteration limits to prevent infinite loops.

Architecture:
    START → Researcher → Writer → Critic → Router
                                              ├─ (approved) → END
                                              └─ (needs revision) → Writer → Critic → Router → ...

The routing is fully deterministic: the Critic's structured JSON output
determines whether to loop back to the Writer or terminate the workflow.
"""

import os
from typing import Literal

from langgraph.graph import StateGraph, START, END

from src.state import GraphState, WorkflowState
from src.agents.base_agent import BaseAgent
from src.utils.logger import get_logger


class Orchestrator:
    """
    Central workflow manager using LangGraph StateGraph.
    
    The Orchestrator receives agent instances, constructs a state graph
    with deterministic routing, and manages the full lifecycle of a
    collaborative writing task.
    
    Attributes:
        researcher: The ResearcherAgent instance for fact-finding.
        writer: The WriterAgent instance for content drafting.
        critic: The CriticAgent instance for review and feedback.
        logger: Structured logger for observability.
        graph: The compiled LangGraph StateGraph.
    """

    def __init__(self, researcher: BaseAgent, writer: BaseAgent, critic: BaseAgent):
        """
        Initialize the Orchestrator with the agent team.
        
        Args:
            researcher: Agent responsible for research and fact-finding.
            writer: Agent responsible for drafting content.
            critic: Agent responsible for reviewing and providing feedback.
        """
        self.researcher = researcher
        self.writer = writer
        self.critic = critic
        self.logger = get_logger("orchestrator")
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """
        Construct and compile the LangGraph StateGraph.
        
        Defines the workflow as a directed graph with:
        - Nodes: researcher, writer, critic (agent execution)
        - Edges: deterministic routing between agents
        - Conditional edge: critic → (writer or END) based on approval
        
        Returns:
            Compiled StateGraph ready for invocation.
        """
        self.logger.info("Building LangGraph workflow...")

        workflow = StateGraph(GraphState)

        # Register agent nodes
        workflow.add_node("researcher", self._researcher_node)
        workflow.add_node("writer", self._writer_node)
        workflow.add_node("critic", self._critic_node)

        # Define deterministic edges
        workflow.add_edge(START, "researcher")       # Always start with research
        workflow.add_edge("researcher", "writer")    # Research -> Writing
        workflow.add_edge("writer", "critic")        # Writing -> Review

        # Conditional edge: Critic decides whether to loop or terminate
        workflow.add_conditional_edges(
            "critic",
            self._route_after_critic,
            {
                "revise": "writer",   # Loop back for revision
                "complete": END,      # Workflow finished
            },
        )

        compiled = workflow.compile()
        self.logger.info("LangGraph workflow compiled successfully")
        return compiled

    def _researcher_node(self, state: GraphState) -> dict:
        """
        LangGraph node wrapper for the Researcher agent.
        
        Converts GraphState to WorkflowState, invokes the agent,
        and returns the state updates as a partial dict.
        """
        self.logger.info("[ORCHESTRATOR] Routing to RESEARCHER agent")
        old_status = state["status"]

        ws = WorkflowState.from_dict(state)
        ws = self.researcher.process(ws)

        self.logger.info(
            "[ORCHESTRATOR] State transition: '%s' -> '%s'",
            old_status, ws.status,
        )

        return {
            "research_notes": ws.research_notes,
            "status": ws.status,
            "agent_history": ws.agent_history,
        }

    def _writer_node(self, state: GraphState) -> dict:
        """
        LangGraph node wrapper for the Writer agent.
        
        Converts GraphState to WorkflowState, invokes the agent,
        and returns the state updates as a partial dict.
        """
        self.logger.info("[ORCHESTRATOR] Routing to WRITER agent")
        old_status = state["status"]

        ws = WorkflowState.from_dict(state)
        ws = self.writer.process(ws)

        self.logger.info(
            "[ORCHESTRATOR] State transition: '%s' -> '%s'",
            old_status, ws.status,
        )

        return {
            "current_draft": ws.current_draft,
            "status": ws.status,
            "agent_history": ws.agent_history,
        }

    def _critic_node(self, state: GraphState) -> dict:
        """
        LangGraph node wrapper for the Critic agent.
        
        Converts GraphState to WorkflowState, invokes the agent,
        and returns the state updates as a partial dict.
        """
        self.logger.info("[ORCHESTRATOR] Routing to CRITIC agent")
        old_status = state["status"]

        ws = WorkflowState.from_dict(state)
        ws = self.critic.process(ws)

        self.logger.info(
            "[ORCHESTRATOR] State transition: '%s' -> '%s'",
            old_status, ws.status,
        )

        result = {
            "critic_feedback": ws.critic_feedback,
            "status": ws.status,
            "agent_history": ws.agent_history,
            "iteration_count": ws.iteration_count,
        }

        # If approved, include final output
        if ws.final_output:
            result["final_output"] = ws.final_output

        return result

    def _route_after_critic(self, state: GraphState) -> Literal["revise", "complete"]:
        """
        Routing function for the conditional edge after the Critic.
        
        Determines whether to loop back to the Writer for revision
        or terminate the workflow. Implements the maximum iteration
        safeguard to prevent infinite loops.
        
        Args:
            state: Current GraphState after Critic processing.
        
        Returns:
            "revise" to loop back to Writer, or "complete" to end.
        """
        status = state["status"]
        iteration_count = state["iteration_count"]
        max_iterations = state["max_iterations"]

        if status == "complete":
            self.logger.info(
                "[ORCHESTRATOR] Critic APPROVED the draft - terminating workflow"
            )
            return "complete"

        if iteration_count >= max_iterations:
            self.logger.warning(
                "[ORCHESTRATOR] Maximum iterations (%d) reached - "
                "force-terminating workflow with current draft",
                max_iterations,
            )
            return "complete"

        self.logger.info(
            "[ORCHESTRATOR] Critic requested REVISION - "
            "routing back to Writer (iteration %d/%d)",
            iteration_count, max_iterations,
        )
        return "revise"

    def run(self, user_task: str) -> WorkflowState:
        """
        Execute the full multi-agent workflow for a given task.
        
        This is the main entry point. It initializes the shared state,
        invokes the LangGraph workflow, and returns the final result.
        
        Args:
            user_task: A high-level task description from the user.
                       No further manual input is required.
        
        Returns:
            The completed WorkflowState containing the final_output
            and the full history of agent interactions.
        """
        max_iterations = int(os.getenv("MAX_ITERATIONS", "3"))

        self.logger.info("=" * 70)
        self.logger.info("ORCHESTRATOR - Starting multi-agent workflow")
        self.logger.info("Task: %s", user_task)
        self.logger.info("Max iterations: %d", max_iterations)
        self.logger.info("=" * 70)

        # Initialize the shared state
        initial_state: GraphState = {
            "user_task": user_task,
            "research_notes": "",
            "current_draft": "",
            "critic_feedback": [],
            "final_output": "",
            "agent_history": [],
            "status": "pending",
            "iteration_count": 0,
            "max_iterations": max_iterations,
        }

        # Execute the LangGraph workflow
        try:
            final_state = self.graph.invoke(initial_state)
        except Exception as e:
            self.logger.error("Workflow failed with error: %s", str(e))
            raise

        # Convert the final graph state back to WorkflowState
        result = WorkflowState.from_dict(final_state)

        # Ensure final_output is set even on force-termination
        if not result.final_output and result.current_draft:
            result.final_output = result.current_draft
            result.status = "complete"
            self.logger.warning(
                "Final output was not set by Critic - "
                "using current draft as final output"
            )

        self.logger.info("=" * 70)
        self.logger.info("ORCHESTRATOR - Workflow completed")
        self.logger.info("Status: %s", result.status)
        self.logger.info("Total iterations: %d", result.iteration_count)
        self.logger.info("Agents involved: %s", " -> ".join(result.agent_history))
        self.logger.info(
            "Final output length: %d characters",
            len(result.final_output) if result.final_output else 0,
        )
        self.logger.info("=" * 70)

        return result
