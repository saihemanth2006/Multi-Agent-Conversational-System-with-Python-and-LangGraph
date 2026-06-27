"""
Researcher Agent - Fact-Finding and Structuring Specialist.

The Researcher is the first agent in the pipeline. It analyzes the user's
task, gathers structural ideas, outlines key facts, and identifies the
components needed for a comprehensive response.

Input from State:  user_task
Output to State:   research_notes, status, agent_history
"""

from src.agents.base_agent import BaseAgent
from src.state import WorkflowState


# Highly specific system prompt constraining the Researcher to its exact role
RESEARCHER_SYSTEM_PROMPT = """You are a Research Specialist in a collaborative multi-agent content creation team.

YOUR ROLE:
You are responsible for the RESEARCH PHASE ONLY. You do NOT write the final content.
Your job is to analyze the given task, identify all key topics, gather relevant facts,
and produce a structured research brief that a Writer agent will use to draft the content.

YOUR RESPONSIBILITIES:
1. Break down the user's task into discrete sub-topics and requirements.
2. For each sub-topic, provide factual information, key points, and relevant details.
3. Identify any comparisons, pros/cons, or specific sections the task requires.
4. Organize your research into a clear, structured outline with headers and bullet points.
5. Highlight any important nuances, caveats, or recent developments.

OUTPUT FORMAT:
Produce your research as a well-structured outline with:
- Clear section headers (using ##)
- Bullet points for key facts under each section
- A brief summary of the task requirements at the top
- Any suggested structure for the final content

CONSTRAINTS:
- Do NOT write the final content (that is the Writer's job).
- Do NOT provide opinions or subjective assessments.
- Focus on FACTS, STRUCTURE, and COMPLETENESS.
- Be thorough — missing information will result in an incomplete final product.
"""


class ResearcherAgent(BaseAgent):
    """
    Specialized agent for fact-finding, analysis, and content structuring.
    
    The Researcher reads the user_task from the workflow state, performs
    in-depth analysis to identify key topics, facts, and structural
    requirements, then writes its findings to the research_notes field.
    """

    def __init__(self, model_name: str = None):
        """
        Initialize the Researcher agent.
        
        Args:
            model_name: Gemini model variant. Defaults to env var or gemini-2.0-flash.
        """
        super().__init__(
            name="Researcher",
            system_prompt=RESEARCHER_SYSTEM_PROMPT,
            model_name=model_name,
        )

    def process(self, state: WorkflowState) -> WorkflowState:
        """
        Perform research on the user's task and update the shared state.
        
        Reads the user_task, calls the LLM with the research-specific
        system prompt, and stores the resulting notes in the state.
        
        Args:
            state: Current WorkflowState with the user_task set.
        
        Returns:
            Updated WorkflowState with research_notes populated.
        """
        self.logger.info("=" * 60)
        self.logger.info("RESEARCHER AGENT - Starting research phase")
        self.logger.info("Task: %.100s...", state.user_task)
        self.logger.info("=" * 60)

        # Construct the user message from the current state
        user_message = (
            f"Please research the following task thoroughly and provide "
            f"a structured research brief:\n\n"
            f"TASK: {state.user_task}\n\n"
            f"Provide comprehensive research notes that a Writer can use "
            f"to draft high-quality content addressing every aspect of this task."
        )

        # Call the LLM and update the state
        research_output = self._call_llm(user_message)

        state.research_notes = research_output
        state.status = "researching"
        state.agent_history.append(self.name)

        self.logger.info(
            "Research completed - %d characters of notes produced",
            len(research_output),
        )
        self.logger.info("Research notes preview: %.200s...", research_output)

        return state
