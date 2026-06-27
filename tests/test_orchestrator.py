"""
Test Suite for the Multi-Agent Conversational System.

Tests the orchestration logic, state management, and agent routing
using MockAgent instances that return hardcoded responses instead of
making real API calls. This enables rapid testing without incurring
LLM API costs.
"""

import json
import pytest
from unittest.mock import patch, MagicMock

from src.state import WorkflowState, GraphState
from src.agents.base_agent import BaseAgent
from src.orchestrator import Orchestrator


# ─── Mock Agent Implementation ────────────────────────────────────────────


class MockResearcher(BaseAgent):
    """Mock Researcher that returns hardcoded research notes."""

    def __init__(self):
        # Skip the real __init__ to avoid API key requirement
        self.name = "Researcher"
        self.system_prompt = "Mock researcher prompt"
        self.model_name = "mock-model"

        import logging
        self.logger = logging.getLogger(f"agent.{self.name}")

    def process(self, state: WorkflowState) -> WorkflowState:
        state.research_notes = (
            "## Research Notes\n"
            "- LangChain: Framework for building LLM applications with chains and agents.\n"
            "- LlamaIndex: Framework focused on data ingestion and retrieval for LLMs.\n"
            "- Both support multiple LLM providers.\n"
            "- Key difference: LangChain is general-purpose, LlamaIndex is data-focused."
        )
        state.status = "researching"
        state.agent_history.append(self.name)
        return state


class MockWriter(BaseAgent):
    """Mock Writer that returns a hardcoded draft."""

    def __init__(self):
        self.name = "Writer"
        self.system_prompt = "Mock writer prompt"
        self.model_name = "mock-model"

        import logging
        self.logger = logging.getLogger(f"agent.{self.name}")

    def process(self, state: WorkflowState) -> WorkflowState:
        if state.critic_feedback:
            # Simulate revision
            state.current_draft = (
                "# LangChain vs LlamaIndex: A Comprehensive Guide\n\n"
                "REVISED: This draft addresses all critic feedback.\n"
                "Both frameworks serve different purposes in the LLM ecosystem.\n\n"
                "## Pros and Cons\n"
                "### LangChain Pros: Flexible, extensive tooling\n"
                "### LangChain Cons: Steep learning curve\n"
                "### LlamaIndex Pros: Easy data integration\n"
                "### LlamaIndex Cons: Less flexible for non-RAG tasks"
            )
        else:
            state.current_draft = (
                "# LangChain vs LlamaIndex\n\n"
                "Both frameworks serve different purposes in the LLM ecosystem.\n"
                "LangChain focuses on building chains and agents.\n"
                "LlamaIndex focuses on data ingestion and retrieval."
            )
        state.status = "writing"
        state.agent_history.append(self.name)
        return state


class MockCriticApprove(BaseAgent):
    """Mock Critic that always approves the draft."""

    def __init__(self):
        self.name = "Critic"
        self.system_prompt = "Mock critic prompt"
        self.model_name = "mock-model"

        import logging
        self.logger = logging.getLogger(f"agent.{self.name}")

    def process(self, state: WorkflowState) -> WorkflowState:
        state.status = "complete"
        state.final_output = state.current_draft
        state.critic_feedback = ["Well-structured and comprehensive draft."]
        state.iteration_count += 1
        state.agent_history.append(self.name)
        return state


class MockCriticReject(BaseAgent):
    """Mock Critic that rejects the first draft but approves the revision."""

    def __init__(self):
        self.name = "Critic"
        self.system_prompt = "Mock critic prompt"
        self.model_name = "mock-model"
        self._call_count = 0

        import logging
        self.logger = logging.getLogger(f"agent.{self.name}")

    def process(self, state: WorkflowState) -> WorkflowState:
        self._call_count += 1
        state.iteration_count += 1
        state.agent_history.append(self.name)

        if self._call_count == 1:
            # First review: reject
            state.status = "reviewing"
            state.critic_feedback = [
                "Missing pros and cons section for each framework.",
                "Draft is too short — needs more detail.",
            ]
        else:
            # Second review: approve
            state.status = "complete"
            state.final_output = state.current_draft
            state.critic_feedback = ["Revision addresses all feedback."]

        return state


# ─── Test Cases ────────────────────────────────────────────────────────────


class TestWorkflowState:
    """Tests for the WorkflowState dataclass."""

    def test_default_values(self):
        state = WorkflowState(user_task="Test task")
        assert state.user_task == "Test task"
        assert state.research_notes == ""
        assert state.current_draft == ""
        assert state.critic_feedback == []
        assert state.final_output is None
        assert state.agent_history == []
        assert state.status == "pending"
        assert state.iteration_count == 0
        assert state.max_iterations == 3

    def test_to_dict(self):
        state = WorkflowState(user_task="Test", research_notes="Notes")
        d = state.to_dict()
        assert d["user_task"] == "Test"
        assert d["research_notes"] == "Notes"
        assert isinstance(d["critic_feedback"], list)

    def test_from_dict(self):
        data = {
            "user_task": "Test",
            "research_notes": "Notes",
            "current_draft": "Draft",
            "critic_feedback": ["Fix this"],
            "final_output": None,
            "agent_history": ["Researcher"],
            "status": "writing",
            "iteration_count": 1,
            "max_iterations": 3,
        }
        state = WorkflowState.from_dict(data)
        assert state.user_task == "Test"
        assert state.critic_feedback == ["Fix this"]
        assert state.agent_history == ["Researcher"]

    def test_roundtrip_conversion(self):
        original = WorkflowState(
            user_task="Task",
            research_notes="Notes",
            current_draft="Draft",
            critic_feedback=["Fix A", "Fix B"],
            agent_history=["Researcher", "Writer"],
            status="reviewing",
            iteration_count=2,
        )
        converted = WorkflowState.from_dict(original.to_dict())
        assert converted.user_task == original.user_task
        assert converted.critic_feedback == original.critic_feedback
        assert converted.iteration_count == original.iteration_count


class TestOrchestratorRouting:
    """Tests for Orchestrator routing logic using MockAgents."""

    def test_happy_path_immediate_approval(self):
        """Test: Researcher → Writer → Critic (approves) → END."""
        orchestrator = Orchestrator(
            researcher=MockResearcher(),
            writer=MockWriter(),
            critic=MockCriticApprove(),
        )
        result = orchestrator.run("Write about LangChain vs LlamaIndex")

        assert result.status == "complete"
        assert result.final_output is not None
        assert len(result.final_output) > 0
        assert result.iteration_count == 1
        assert "Researcher" in result.agent_history
        assert "Writer" in result.agent_history
        assert "Critic" in result.agent_history

    def test_revision_cycle(self):
        """Test: Researcher → Writer → Critic (rejects) → Writer → Critic (approves) → END."""
        orchestrator = Orchestrator(
            researcher=MockResearcher(),
            writer=MockWriter(),
            critic=MockCriticReject(),
        )
        result = orchestrator.run("Write about LangChain vs LlamaIndex")

        assert result.status == "complete"
        assert result.final_output is not None
        assert result.iteration_count == 2
        # Should have: Researcher, Writer, Critic, Writer, Critic
        assert result.agent_history.count("Writer") == 2
        assert result.agent_history.count("Critic") == 2

    def test_agent_history_order(self):
        """Test that agent history records the correct execution order."""
        orchestrator = Orchestrator(
            researcher=MockResearcher(),
            writer=MockWriter(),
            critic=MockCriticApprove(),
        )
        result = orchestrator.run("Test task")

        assert result.agent_history[0] == "Researcher"
        assert result.agent_history[1] == "Writer"
        assert result.agent_history[2] == "Critic"

    def test_research_notes_populated(self):
        """Test that the Researcher populates research_notes."""
        orchestrator = Orchestrator(
            researcher=MockResearcher(),
            writer=MockWriter(),
            critic=MockCriticApprove(),
        )
        result = orchestrator.run("Test task")

        assert len(result.research_notes) > 0
        assert "LangChain" in result.research_notes

    def test_max_iterations_safeguard(self):
        """Test that the orchestrator stops at max_iterations."""

        class AlwaysRejectCritic(BaseAgent):
            def __init__(self):
                self.name = "Critic"
                self.system_prompt = "Mock"
                self.model_name = "mock"
                import logging
                self.logger = logging.getLogger(f"agent.{self.name}")

            def process(self, state: WorkflowState) -> WorkflowState:
                state.status = "reviewing"
                state.critic_feedback = ["Not good enough."]
                state.iteration_count += 1
                state.agent_history.append(self.name)
                return state

        orchestrator = Orchestrator(
            researcher=MockResearcher(),
            writer=MockWriter(),
            critic=AlwaysRejectCritic(),
        )
        result = orchestrator.run("Test task")

        # Should terminate at max_iterations (default 3)
        assert result.iteration_count <= result.max_iterations
        # Should still have a final output (from force-termination)
        assert result.final_output is not None


class TestMockAgents:
    """Tests for individual MockAgent behavior."""

    def test_researcher_updates_state(self):
        agent = MockResearcher()
        state = WorkflowState(user_task="Test")
        result = agent.process(state)

        assert result.research_notes != ""
        assert result.status == "researching"
        assert "Researcher" in result.agent_history

    def test_writer_initial_draft(self):
        agent = MockWriter()
        state = WorkflowState(user_task="Test", research_notes="Some notes")
        result = agent.process(state)

        assert result.current_draft != ""
        assert result.status == "writing"

    def test_writer_revision(self):
        agent = MockWriter()
        state = WorkflowState(
            user_task="Test",
            research_notes="Notes",
            critic_feedback=["Add pros and cons"],
        )
        result = agent.process(state)

        assert "REVISED" in result.current_draft

    def test_critic_approve(self):
        agent = MockCriticApprove()
        state = WorkflowState(
            user_task="Test",
            current_draft="Some draft content",
        )
        result = agent.process(state)

        assert result.status == "complete"
        assert result.final_output == "Some draft content"

    def test_critic_reject_then_approve(self):
        agent = MockCriticReject()
        state = WorkflowState(
            user_task="Test",
            current_draft="Draft v1",
        )

        # First call: reject
        result = agent.process(state)
        assert result.status == "reviewing"
        assert len(result.critic_feedback) > 0
        assert result.final_output is None

        # Second call: approve
        result.current_draft = "Draft v2"
        result = agent.process(result)
        assert result.status == "complete"
        assert result.final_output == "Draft v2"
