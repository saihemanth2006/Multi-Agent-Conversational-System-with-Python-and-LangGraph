"""
Critic Agent - Review and Refinement Specialist.

The Critic is the third agent in the pipeline. It evaluates the Writer's
draft against the original task requirements and produces structured JSON
feedback. The Critic either approves the draft or provides specific,
actionable feedback for the Writer to address in a revision cycle.

Input from State:  user_task, current_draft
Output to State:   critic_feedback, status, final_output, agent_history, iteration_count
"""

import json

from src.agents.base_agent import BaseAgent
from src.state import WorkflowState


# Highly specific system prompt constraining the Critic to review only
CRITIC_SYSTEM_PROMPT = """You are a Critical Reviewer in a collaborative multi-agent content creation team.

YOUR ROLE:
You are responsible for the REVIEW PHASE ONLY. You do NOT write content.
Your job is to evaluate a draft against the original task requirements and provide
structured, actionable feedback.

YOUR RESPONSIBILITIES:
1. Read the original task requirements carefully.
2. Evaluate the draft against EVERY requirement in the task.
3. Check for: completeness, accuracy, structure, clarity, and tone.
4. If the draft is satisfactory, APPROVE it.
5. If the draft has issues, provide SPECIFIC, ACTIONABLE feedback.

EVALUATION CRITERIA:
- Does the draft address ALL requirements from the original task?
- Is the content accurate and well-supported?
- Is the structure clear with appropriate headings and flow?
- Is the tone professional and appropriate?
- Is the length appropriate for the task?
- Are there any factual errors, logical gaps, or missing sections?

OUTPUT FORMAT (MANDATORY — you MUST return valid JSON):
{
    "approved": true/false,
    "feedback": [
        "Specific feedback item 1",
        "Specific feedback item 2"
    ]
}

RULES:
- If approved is true, feedback should contain brief positive notes about the draft quality.
- If approved is false, feedback MUST contain specific, actionable items the Writer must fix.
- Each feedback item should be a self-contained, clear instruction.
- Do NOT rewrite the content yourself — only provide review feedback.
- Be thorough but fair — approve drafts that genuinely meet the requirements.
- You MUST respond with ONLY the JSON object, nothing else.
"""


class CriticAgent(BaseAgent):
    """
    Specialized agent for reviewing drafts and providing structured feedback.
    
    The Critic reads the user_task and current_draft, evaluates quality
    and completeness, then returns a structured JSON response indicating
    approval or specific feedback items for revision.
    """

    def __init__(self, model_name: str = None):
        """
        Initialize the Critic agent.
        
        Args:
            model_name: Gemini model variant. Defaults to env var or gemini-2.0-flash.
        """
        super().__init__(
            name="Critic",
            system_prompt=CRITIC_SYSTEM_PROMPT,
            model_name=model_name,
        )

    def process(self, state: WorkflowState) -> WorkflowState:
        """
        Review the current draft and provide structured feedback.
        
        Evaluates the draft against the original task requirements.
        If approved, sets status to 'complete' and copies the draft
        to final_output. If rejected, appends feedback to the state
        for the Writer to address in the next revision cycle.
        
        Args:
            state: Current WorkflowState with current_draft populated.
        
        Returns:
            Updated WorkflowState with critic_feedback and potentially
            final_output and status changes.
        """
        self.logger.info("=" * 60)
        self.logger.info(
            "CRITIC AGENT - Reviewing draft (Iteration %d of %d)",
            state.iteration_count + 1,
            state.max_iterations,
        )
        self.logger.info("=" * 60)

        # Construct the user message for review
        user_message = (
            f"Please review the following draft against the original task requirements.\n\n"
            f"ORIGINAL TASK: {state.user_task}\n\n"
            f"DRAFT TO REVIEW:\n{state.current_draft}\n\n"
            f"Evaluate whether this draft fully addresses all requirements of the task. "
            f"Respond with a JSON object containing 'approved' (boolean) and 'feedback' (list of strings)."
        )

        # Call the LLM with JSON mode for structured output
        raw_response = self._call_llm(user_message, json_mode=True)

        # Parse the structured JSON response
        try:
            review = self._parse_json_response(raw_response)
        except json.JSONDecodeError:
            # Fallback: if JSON parsing fails, treat as a revision request
            self.logger.warning(
                "JSON parsing failed - treating response as revision request"
            )
            review = {
                "approved": False,
                "feedback": [
                    "Previous review response was malformed. "
                    "Please revise the draft to ensure all task requirements are met."
                ],
            }

        approved = review.get("approved", False)
        feedback_items = review.get("feedback", [])

        # Ensure feedback is always a list of strings
        if isinstance(feedback_items, str):
            feedback_items = [feedback_items]

        # Update the state based on the review outcome
        state.iteration_count += 1
        state.agent_history.append(self.name)

        if approved:
            state.status = "complete"
            state.final_output = state.current_draft
            state.critic_feedback = feedback_items  # Store positive feedback too
            self.logger.info("[APPROVED] Draft approved - Workflow complete")
            for fb in feedback_items:
                self.logger.info("  Positive note: %s", fb)
        else:
            state.status = "reviewing"
            state.critic_feedback = feedback_items  # Replace with latest feedback
            self.logger.info(
                "[REVISION] Revision requested - %d feedback items", len(feedback_items)
            )
            for i, fb in enumerate(feedback_items, 1):
                self.logger.info("  Feedback %d: %s", i, fb)

        return state
