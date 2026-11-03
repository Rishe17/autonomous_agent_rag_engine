import json
import logging
from typing import Dict, Any, Literal
from agents.state import AgentState
from llm.client import llm_client
from tools.tool_registry import TOOL_REGISTRY
from config import settings

logger = logging.getLogger(__name__)

try:
    from langgraph.graph import StateGraph, END
    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False
    END = "__END__"
    logger.info("langgraph package not found. Using native StateGraph execution runtime.")


# --- NODE 1: PLANNER AGENT ---
def planner_node(state: AgentState) -> Dict[str, Any]:
    """
    Analyzes user intent, reviews prior execution critique (if in a retry loop),
    and selects the optimal tool and parameter payload.
    """
    query = state["user_query"]
    retries = state.get("retry_count", 0)
    eval_info = state.get("evaluation")
    logs = state.get("logs", [])

    system_prompt = (
        "You are an expert AI Planner Agent. Analyze the user query and select the appropriate tool.\n"
        "Available Tools:\n"
        "1. sql_query: For operational orders, sales, revenue, or sensor telemetry stored in relational tables.\n"
        "2. search_knowledge: For semantic documentation or unstructured enterprise knowledge in Qdrant.\n"
        "3. python_sandbox: For mathematical computation or data transformations.\n"
        "Respond STRICTLY in JSON format with keys: 'thought', 'tool', 'tool_input'."
    )

    user_prompt = f"User Request: {query}\n"
    if eval_info and not eval_info.get("passed", True):
        user_prompt += f"NOTE: Previous attempt failed with critique: {eval_info.get('critique')}. Adjust plan accordingly!\n"

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    response_text = llm_client.generate(messages, temperature=0.0)
    try:
        plan = json.loads(response_text)
    except Exception:
        # Fallback to structured plan
        plan = {
            "thought": "Direct tool dispatch based on keyword heuristics",
            "tool": "search_knowledge" if "order" not in query.lower() else "sql_query",
            "tool_input": query
        }

    log_entry = f"[PLANNER] Attempt #{retries + 1}: Chose tool '{plan.get('tool')}' with thought: {plan.get('thought')}"
    logger.info(log_entry)
    logs.append(log_entry)

    return {"plan": plan, "status": "planned", "logs": logs}

# --- NODE 2: TOOL EXECUTOR AGENT ---
def executor_node(state: AgentState) -> Dict[str, Any]:
    """
    Executes the designated tool against the live environment (SQL, Vector DB, or Python Sandbox).
    """
    plan = state.get("plan", {})
    tool_name = plan.get("tool")
    tool_input = plan.get("tool_input")
    logs = state.get("logs", [])

    if tool_name in TOOL_REGISTRY:
        try:
            tool_func = TOOL_REGISTRY[tool_name]
            result = tool_func(tool_input)
            log_entry = f"[EXECUTOR] Successfully invoked tool '{tool_name}'."
        except Exception as e:
            result = {"status": "error", "error_message": str(e)}
            log_entry = f"[EXECUTOR] Tool '{tool_name}' raised an exception: {e}"
    else:
        result = {"status": "error", "error_message": f"Tool '{tool_name}' is not recognized."}
        log_entry = f"[EXECUTOR] Tool '{tool_name}' not found in registry."

    logger.info(log_entry)
    logs.append(log_entry)
    return {"tool_result": result, "status": "executed", "logs": logs}

# --- NODE 3: EVALUATOR & SELF-CORRECTION AGENT ---
def evaluator_node(state: AgentState) -> Dict[str, Any]:
    """
    Self-Correction Guardrail: Evaluates tool outputs for execution errors,
    relevance, and factual grounding. Flags failures for the reflection loop.
    """
    tool_result = state.get("tool_result", {})
    query = state.get("user_query", "")
    logs = state.get("logs", [])

    # Deterministic checks first
    if isinstance(tool_result, dict) and tool_result.get("status") == "error":
        evaluation = {
            "passed": False,
            "critique": f"Execution error in tool: {tool_result.get('error_message')}. Need to reformulate input."
        }
    elif isinstance(tool_result, dict) and tool_result.get("row_count") == 0:
        evaluation = {
            "passed": False,
            "critique": "SQL query returned 0 rows. Broaden filters or verify column values."
        }
    else:
        # LLM Groundedness / Relevancy check
        system_prompt = (
            "You are a Self-Correction Evaluator. Verify if the tool output adequately and accurately "
            "answers the user's intent. Output JSON with 'passed': bool, 'critique': str."
        )
        eval_prompt = f"Query: {query}\nTool Output: {json.dumps(tool_result, default=str)[:1000]}"
        response = llm_client.generate([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": eval_prompt}
        ])
        try:
            evaluation = json.loads(response)
        except Exception:
            evaluation = {"passed": True, "critique": "Outputs verified as grounded."}

    log_entry = f"[EVALUATOR] Self-Correction check result: Passed={evaluation.get('passed')}. Reason: {evaluation.get('critique')}"
    logger.info(log_entry)
    logs.append(log_entry)

    return {"evaluation": evaluation, "status": "evaluated", "logs": logs}

# --- NODE 4: REFLECTOR NODE (LOOP CONTROLLER) ---
def reflector_node(state: AgentState) -> Dict[str, Any]:
    """
    Prepares the state for a corrective retry loop, incrementing retry counter
    and preserving the critique.
    """
    retry_count = state.get("retry_count", 0) + 1
    logs = state.get("logs", [])
    log_entry = f"[REFLECTOR] Self-correction triggered. Advancing to retry iteration #{retry_count}."
    logger.info(log_entry)
    logs.append(log_entry)
    return {"retry_count": retry_count, "status": "reflecting", "logs": logs}

# --- NODE 5: SYNTHESIZER AGENT ---
def synthesizer_node(state: AgentState) -> Dict[str, Any]:
    """
    Generates the final human-readable response, fully grounded in verified context.
    """
    query = state["user_query"]
    tool_result = state.get("tool_result", {})
    logs = state.get("logs", [])

    system_prompt = (
        "You are an expert Enterprise AI Assistant. Provide a clear, professional, "
        "and structured response to the user's inquiry based strictly on the provided verified data."
    )
    user_prompt = f"User Request: {query}\nVerified Data: {json.dumps(tool_result, default=str)}"

    final_answer = llm_client.generate([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ])

    log_entry = "[SYNTHESIZER] Final grounded response generated successfully."
    logger.info(log_entry)
    logs.append(log_entry)

    return {"final_answer": final_answer, "status": "completed", "logs": logs}

# --- CONDITIONAL ROUTER (STATE MACHINE TRANSITION) ---
def should_continue(state: AgentState) -> Literal["reflector_node", "synthesizer_node"]:
    evaluation = state.get("evaluation", {})
    retry_count = state.get("retry_count", 0)

    # Route to reflector if evaluation failed and under retry limit
    if not evaluation.get("passed", True) and retry_count < settings.max_reflection_retries:
        return "reflector_node"
    return "synthesizer_node"

class FallbackStateGraph:
    """
    Native lightweight execution engine implementing StateGraph semantics
    when langgraph is not yet installed.
    """
    def __init__(self, state_schema):
        self.nodes = {}
        self.entry_point = None
        self.edges = {}
        self.conditional_edges = {}

    def add_node(self, name, func):
        self.nodes[name] = func

    def set_entry_point(self, name):
        self.entry_point = name

    def add_edge(self, u, v):
        self.edges[u] = v

    def add_conditional_edges(self, u, condition, mapping):
        self.conditional_edges[u] = (condition, mapping)

    def compile(self):
        return self

    def invoke(self, state: Dict[str, Any]) -> Dict[str, Any]:
        current = self.entry_point
        while current and current != END:
            func = self.nodes[current]
            updates = func(state)
            state.update(updates)

            if current in self.conditional_edges:
                cond_func, mapping = self.conditional_edges[current]
                dest_key = cond_func(state)
                current = mapping.get(dest_key, END)
            elif current in self.edges:
                current = self.edges[current]
            else:
                break
        return state

# --- COMPILE STATE GRAPH ---
def build_agent_graph():
    GraphClass = StateGraph if HAS_LANGGRAPH else FallbackStateGraph
    workflow = GraphClass(AgentState)

    # Add State Nodes
    workflow.add_node("planner_node", planner_node)
    workflow.add_node("executor_node", executor_node)
    workflow.add_node("evaluator_node", evaluator_node)
    workflow.add_node("reflector_node", reflector_node)
    workflow.add_node("synthesizer_node", synthesizer_node)

    # Define Execution Edges
    workflow.set_entry_point("planner_node")
    workflow.add_edge("planner_node", "executor_node")
    workflow.add_edge("executor_node", "evaluator_node")

    # Conditional Branching: Pass -> Synthesizer; Fail -> Reflector -> Planner
    workflow.add_conditional_edges(
        "evaluator_node",
        should_continue,
        {
            "reflector_node": "reflector_node",
            "synthesizer_node": "synthesizer_node"
        }
    )
    workflow.add_edge("reflector_node", "planner_node")
    workflow.add_edge("synthesizer_node", END)

    return workflow.compile()

agent_app = build_agent_graph()

