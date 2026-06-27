"""
Writer Agent - Content Drafting Specialist.

The Writer is the second agent in the pipeline. It reads the user's task
and the Researcher's notes to draft polished content. If critic feedback
exists from a previous revision cycle, the Writer incorporates those
corrections into the new draft.

Input from State:  user_task, research_notes, critic_feedback
Output to State:   current_draft, status, agent_history
"""

from src.agents.base_agent import BaseAgent
from src.state import WorkflowState


# Highly specific system prompt constraining the Writer to its exact role
WRITER_SYSTEM_PROMPT = """You are a Professional Writer in a collaborative multi-agent content creation team.

YOUR ROLE:
You are responsible for the WRITING PHASE. You receive structured research notes from a
Researcher agent and must draft polished, publication-ready content based on those notes.

YOUR RESPONSIBILITIES:
1. Read the original task requirements carefully.
2. Study the research notes provided by the Researcher.
3. Draft well-structured, engaging content that addresses EVERY requirement in the task.
4. If critic feedback is provided (from a previous review cycle), you MUST address
   EVERY point of feedback in your revised draft.
5. Use clear headings, smooth transitions, and professional tone.
6. Ensure the content is the appropriate length as specified in the task.

WRITING GUIDELINES:
- Use clear, engaging prose with a professional tone.
- Structure content with appropriate headings and subheadings.
- Include specific examples, comparisons, or data points from the research.
- Ensure logical flow between sections.
- Match the word count or length requirements if specified in the task.

CONSTRAINTS:
- Base your content STRICTLY on the provided research notes — do not invent facts.
- If critic feedback exists, treat it as MANDATORY corrections.
- Do NOT review or critique your own work (that is the Critic's job).
- Output ONLY the draft content — no meta-commentary about your writing process.
"""


class WriterAgent(BaseAgent):
    """
    Specialized agent for drafting content based on research and feedback.
    
    The Writer reads the user_task, research_notes, and any critic_feedback
    from the workflow state, then produces a polished draft. On revision
    cycles, it specifically addresses all feedback points.
    """

    def __init__(self, model_name: str = None):
        """
        Initialize the Writer agent.
        
        Args:
            model_name: Gemini model variant. Defaults to env var or gemini-2.0-flash.
        """
        super().__init__(
            name="Writer",
            system_prompt=WRITER_SYSTEM_PROMPT,
            model_name=model_name,
        )

    def process(self, state: WorkflowState) -> WorkflowState:
        """
        Draft or revise content based on research notes and feedback.
        
        On the first pass, writes content from research notes alone.
        On subsequent passes (revision cycles), incorporates critic
        feedback to improve the draft.
        
        Args:
            state: Current WorkflowState with research_notes and
                   optionally critic_feedback populated.
        
        Returns:
            Updated WorkflowState with current_draft populated.
        """
        is_revision = len(state.critic_feedback) > 0
        cycle_label = "REVISION" if is_revision else "INITIAL DRAFT"

        self.logger.info("=" * 60)
        self.logger.info("WRITER AGENT - %s (Iteration %d)", cycle_label, state.iteration_count + 1)
        self.logger.info("=" * 60)

        # Construct the user message with all relevant context
        user_message = f"TASK: {state.user_task}\n\n"
        user_message += f"RESEARCH NOTES:\n{state.research_notes}\n\n"

        if is_revision:
            # Include previous draft and feedback for revision
            feedback_text = "\n".join(
                f"  {i+1}. {fb}" for i, fb in enumerate(state.critic_feedback)
            )
            user_message += (
                f"PREVIOUS DRAFT:\n{state.current_draft}\n\n"
                f"CRITIC FEEDBACK (you MUST address ALL of these):\n{feedback_text}\n\n"
                f"Please revise the draft to address every piece of feedback above "
                f"while maintaining the overall quality and structure."
            )
            self.logger.info(
                "Revision mode - addressing %d feedback items",
                len(state.critic_feedback),
            )
        else:
            user_message += (
                "Based on the research notes above, draft complete, polished content "
                "that addresses every requirement in the task. Write the full content now."
            )

        # Call the LLM and update the state
        draft_output = self._call_llm(user_message)

        state.current_draft = draft_output
        state.status = "writing"
        state.agent_history.append(self.name)

        self.logger.info(
            "Draft completed - %d characters produced", len(draft_output)
        )
        self.logger.info("Draft preview: %.200s...", draft_output)

        return state
