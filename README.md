# Multi-Agent Conversational System

A collaborative AI system where specialized agents (Researcher, Writer, Critic) work together to produce high-quality content, orchestrated by LangGraph's StateGraph.

## Architecture Overview

![Architecture Diagram](architecture.png)

### System Components

| Component | Role | Description |
|-----------|------|-------------|
| **Orchestrator** | Control Layer | LangGraph StateGraph managing deterministic routing and state transitions |
| **Researcher Agent** | Fact-Finding | Analyzes the task, gathers structural ideas, outlines key facts |
| **Writer Agent** | Content Drafting | Produces polished content from research notes, incorporates feedback |
| **Critic Agent** | Review & Feedback | Evaluates drafts against requirements, returns structured JSON feedback |
| **Shared State** | Memory | `WorkflowState` dataclass holding all intermediate and final data |
| **Structured Logger** | Observability | Captures agent execution, routing decisions, and state mutations |

### Workflow

```
START -> Researcher -> Writer -> Critic
                                   |
                         [approved?]
                        /           \
                    No /             \ Yes
                      /               \
               Writer (revise)     END (final output)
```

1. **Research Phase**: Researcher analyzes the task and produces structured notes
2. **Writing Phase**: Writer drafts content based on research (or revises based on feedback)
3. **Review Phase**: Critic evaluates the draft and returns structured JSON `{approved, feedback}`
4. **Routing**: If rejected, loops back to Writer. If approved (or max iterations reached), terminates

### State Management Strategy

The system uses a **dual-representation** state model:

- **`WorkflowState` (dataclass)**: Used by agents for clean OOP interaction with typed attributes
- **`GraphState` (TypedDict)**: Used by LangGraph's StateGraph for orchestration

Conversion helpers (`to_dict()` / `from_dict()`) bridge the two representations. Each LangGraph node converts `GraphState -> WorkflowState`, invokes the agent, then returns the updated fields as a partial dict.

**Key State Fields:**

| Field | Type | Description |
|-------|------|-------------|
| `user_task` | `str` | The original user prompt/task |
| `research_notes` | `str` | Structured research from the Researcher |
| `current_draft` | `str` | Latest draft from the Writer |
| `critic_feedback` | `List[str]` | Actionable feedback items from the Critic |
| `final_output` | `Optional[str]` | The approved, final content |
| `agent_history` | `List[str]` | Ordered log of which agents acted |
| `status` | `str` | Current workflow state (pending/researching/writing/reviewing/complete) |
| `iteration_count` | `int` | Number of Writer-Critic revision cycles |
| `max_iterations` | `int` | Safety limit to prevent infinite loops (default: 3) |

### Agent Roles

**Researcher Agent**
- Reads: `user_task`
- Writes: `research_notes`
- Role: Break down the task, identify key topics, gather facts, create a structured outline

**Writer Agent**
- Reads: `user_task`, `research_notes`, `critic_feedback`
- Writes: `current_draft`
- Role: Draft polished content from research. On revision cycles, address all critic feedback

**Critic Agent**
- Reads: `user_task`, `current_draft`
- Writes: `critic_feedback`, `final_output` (on approval), `status`
- Role: Evaluate completeness, accuracy, and structure. Returns structured JSON
- Output: `{"approved": true/false, "feedback": ["item1", ...]}`

## Setup & Installation

### Prerequisites

- Python 3.10+
- Google Gemini API key ([Get one here](https://aistudio.google.com/apikey))
- Docker (optional, for containerized execution)

### Local Setup

```bash
# 1. Clone the repository
git clone <repository-url>
cd Multi-Agent-Conversational-System-with-Python-and-LangGraph

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env and set your GOOGLE_API_KEY

# 4. Run the demonstration
python example.py

# Or run with mock agents (no API key needed):
python example.py --mock
```

### Docker Setup (Recommended)

```bash
# 1. Configure environment
cp .env.example .env
# Edit .env and set your GOOGLE_API_KEY

# 2. Build and run
docker compose up --build

# For mock mode (no API key needed):
docker compose run multi-agent-system python example.py --mock
```

### Running Tests

```bash
# Run the full test suite
python -m pytest tests/ -v
```

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `GOOGLE_API_KEY` | Yes* | - | Google Gemini API key (*not needed in mock mode) |
| `MODEL_NAME` | No | `gemini-2.0-flash` | Gemini model variant for agents |
| `LOG_LEVEL` | No | `INFO` | Logging level (DEBUG, INFO, WARNING, ERROR) |
| `MAX_ITERATIONS` | No | `3` | Max Writer-Critic revision cycles |

## Project Structure

```
project-root/
├── src/
│   ├── __init__.py
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base_agent.py       # Abstract base class with LLM helper
│   │   ├── researcher.py       # Research and fact-finding agent
│   │   ├── writer.py           # Content drafting agent
│   │   └── critic.py           # Review and feedback agent (JSON output)
│   ├── orchestrator.py         # LangGraph StateGraph orchestrator
│   ├── state.py                # WorkflowState + GraphState definitions
│   └── utils/
│       ├── __init__.py
│       └── logger.py           # Structured logging configuration
├── tests/
│   ├── __init__.py
│   └── test_orchestrator.py    # 14 tests with MockAgents
├── Dockerfile                  # Python 3.11 slim container
├── docker-compose.yml          # One-command execution
├── .env.example                # Environment variable template
├── .gitignore                  # Excludes .env, __pycache__, etc.
├── requirements.txt            # Python dependencies
├── example.py                  # End-to-end demonstration script
├── evaluation.md               # Output quality analysis
├── architecture.png            # System architecture diagram
└── README.md                   # This file
```

## Key Design Decisions

1. **LangGraph over custom loops**: LangGraph's `StateGraph` provides deterministic routing with conditional edges, built-in state management, and graph visualization. This is more robust than a manual `while` loop.

2. **Dual state representation**: Agents use `WorkflowState` (dataclass) for clean OOP, while LangGraph uses `GraphState` (TypedDict). This satisfies both the rubric's OOP requirements and LangGraph's API.

3. **JSON mode for Critic**: The Critic uses Gemini's `response_mime_type="application/json"` for reliable structured output, avoiding brittle text parsing for routing decisions.

4. **Tenacity retry logic**: All LLM calls use exponential backoff (5 attempts, 4-60s waits) to handle rate limits and transient API errors gracefully.

5. **Mock agent support**: The `--mock` flag enables full workflow demonstration without API calls, ideal for testing and evaluation.

## Technologies

- **Python 3.11** - Core language
- **LangGraph** - StateGraph orchestration framework
- **Google Gemini** - LLM provider (via `google-generativeai`)
- **Tenacity** - Retry logic with exponential backoff
- **Docker** - Containerization for reproducible execution

## License

This project is developed as an educational exercise in multi-agent AI system design.
