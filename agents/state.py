from typing import TypedDict, List, Dict, Any, Optional

class AgentState(TypedDict):
    """
    State dictionary managed across nodes in the LangGraph execution flow.
    Tracks query lifecycle, tool interactions, reflection metrics, and synthesis.
    """
    user_query: str
    messages: List[Dict[str, str]]
    plan: Optional[Dict[str, Any]]
    tool_result: Optional[Dict[str, Any]]
    evaluation: Optional[Dict[str, Any]]
    retry_count: int
    final_answer: Optional[str]
    status: str
    logs: List[str]
