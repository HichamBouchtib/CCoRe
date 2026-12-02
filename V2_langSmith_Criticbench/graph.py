"""LangGraph wiring for CriticBench CCoRe.

Pipeline (Full CCoRe):
  Generation
  → TaskGraph generation
  → DeepMonologue questions
  → tool calling / answers
  → optional refinement
  → voting / deterministic selection
  → dependency-aware TaskGraph execution
  → Critique synthesis
  → Correction

Controlled conditions flip flags on State rather than duplicating the graph.
"""
from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from GraphFlow.wiseragents_creation import create_wiseragents
from GraphFlow.TG_generation import generate_task_graphs
from state import State
from GraphFlow.generate_interv_qsts import generate_questions
from tools.searchweb_tool import search_web
from tools.searchwikipedia_tool import search_wikipedia
from GraphFlow.generate_Interv_anwrs import generate_answers
from GraphFlow.ConditionalEdges.should_search import should_search
from GraphFlow.human_feedback import human_feedback
from GraphFlow.ConditionalEdges.should_continue import should_continue
from GraphFlow.correction_response import Correction_response
from GraphFlow.tool_calling import tool_calling
from GraphFlow.user_query import user_query
from GraphFlow.Initialize_state import initialize_state
from GraphFlow.generation_response import Generation_response
from GraphFlow.critique_response import Critique_response
from GraphFlow.maybe_refine import maybe_refine_task_graphs
from GraphFlow.select_taskgraph import select_taskgraph
from GraphFlow.execute_taskgraph import execute_selected_taskgraph

builder = StateGraph(State)

builder.add_node("initialize_state", initialize_state)
builder.add_node("create_wiseragents", create_wiseragents)
builder.add_node("human_feedback", human_feedback)
builder.add_node("user_query", user_query)
builder.add_node("G_response", Generation_response)
builder.add_node("generate_TG", generate_task_graphs)
builder.add_node("generate_questions", generate_questions)
builder.add_node("tool_calling", tool_calling)
builder.add_node("generate_answers", generate_answers)
builder.add_node("TG_refining", maybe_refine_task_graphs)
builder.add_node("select_TG", select_taskgraph)
builder.add_node("execute_TG", execute_selected_taskgraph)
builder.add_node("Q_response", Critique_response)
builder.add_node("search_web", search_web)
builder.add_node("search_wikipedia", search_wikipedia)
builder.add_node("C_response", Correction_response)

builder.set_entry_point("initialize_state")
builder.add_edge("initialize_state", "create_wiseragents")
builder.add_edge("create_wiseragents", "user_query")
builder.add_edge("user_query", "G_response")
builder.add_edge("G_response", "generate_TG")
builder.add_edge("generate_TG", "generate_questions")
builder.add_edge("generate_questions", "tool_calling")
builder.add_conditional_edges(
    "tool_calling", should_search, ["search_web", "search_wikipedia", "generate_answers"]
)
builder.add_edge("search_web", "generate_answers")
builder.add_edge("search_wikipedia", "generate_answers")
builder.add_edge("generate_answers", "TG_refining")
builder.add_edge("TG_refining", "select_TG")
builder.add_edge("select_TG", "execute_TG")
builder.add_edge("execute_TG", "Q_response")
builder.add_edge("Q_response", "C_response")
builder.add_edge("C_response", END)

memory = MemorySaver()
graph = builder.compile().with_config(run_name="DeepMonologue")
