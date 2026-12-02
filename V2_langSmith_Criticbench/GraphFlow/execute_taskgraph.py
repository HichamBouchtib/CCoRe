"""Dependency-aware TaskGraph execution.

Uses TaskGraph.tasks and TaskGraph.orders (from/to/condition). The selected
TaskGraph causally affects downstream evidence via real per-node execution —
graphs are not merely stringified into the final critique/correction prompt.
"""
from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Set, Tuple

from langchain_core.messages import HumanMessage, SystemMessage

from llm import llm
from state import State
from TG.task_graph import TaskGraph

try:
    from experiments.accounting import LEDGER, tracked_invoke
except ImportError:  # pragma: no cover
    LEDGER = None

    def tracked_invoke(llm_obj, messages, *, stage: str, ledger=None):
        return llm_obj.invoke(messages)


class CyclicTaskGraphError(ValueError):
    pass


class InvalidTaskGraphError(ValueError):
    pass


NODE_PROMPT = """You are executing one node of a TaskGraph verification plan.

Original question:
{question}

Benchmark candidate response under review (do NOT simply copy it):
{candidate_response}

Task name: {task_name}
Task description: {task_description}

Predecessor outputs:
{predecessor_outputs}

Permitted retrieval context:
{retrieval_context}

Execute ONLY this task. Return a concise factual result for this node.
Do not answer the original question as a final answer unless this task explicitly requires it.
"""


def validate_taskgraph(tg: TaskGraph) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]]]:
    """Validate node IDs and build adjacency / reverse-adjacency."""
    if tg is None:
        raise InvalidTaskGraphError("TaskGraph is None")
    tasks = tg.tasks or {}
    orders = tg.orders or []
    task_ids = set(tasks.keys())

    for order in orders:
        frm = order.get("from", "")
        to = order.get("to", "")
        for node in (frm, to):
            if node in ("", "Start", "End"):
                continue
            if node not in task_ids:
                raise InvalidTaskGraphError(
                    f"Order references unknown task node '{node}'. Known: {sorted(task_ids)}"
                )

    successors: Dict[str, Set[str]] = defaultdict(set)
    predecessors: Dict[str, Set[str]] = defaultdict(set)
    for order in orders:
        frm = order.get("from", "")
        to = order.get("to", "")
        if frm in ("", "Start") or to in ("", "End"):
            # Treat Start/End as structural markers; only link real tasks.
            if frm in ("", "Start") and to in task_ids:
                predecessors.setdefault(to, set())
            if to in ("", "End") and frm in task_ids:
                successors.setdefault(frm, set())
            if frm in task_ids and to in task_ids:
                successors[frm].add(to)
                predecessors[to].add(frm)
            continue
        if frm in task_ids and to in task_ids:
            successors[frm].add(to)
            predecessors[to].add(frm)

    for tid in task_ids:
        successors.setdefault(tid, set())
        predecessors.setdefault(tid, set())

    return successors, predecessors


def detect_cycle(successors: Dict[str, Set[str]]) -> Optional[List[str]]:
    """Return a cycle path if present (unconditional dependency cycles)."""
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {n: WHITE for n in successors}
    parent: Dict[str, Optional[str]] = {n: None for n in successors}

    def dfs(u: str) -> Optional[List[str]]:
        color[u] = GRAY
        for v in successors.get(u, ()):
            if color.get(v, WHITE) == WHITE:
                parent[v] = u
                cyc = dfs(v)
                if cyc:
                    return cyc
            elif color.get(v) == GRAY:
                # reconstruct cycle
                path = [v, u]
                cur = u
                while cur != v and parent.get(cur) is not None:
                    cur = parent[cur]
                    path.append(cur)
                path.reverse()
                return path
        color[u] = BLACK
        return None

    for n in successors:
        if color[n] == WHITE:
            cyc = dfs(n)
            if cyc:
                return cyc
    return None


def topological_layers(
    task_ids: Set[str], predecessors: Dict[str, Set[str]], successors: Dict[str, Set[str]]
) -> List[str]:
    """Kahn topological order; raises if residual cycle remains."""
    indeg = {n: len(predecessors.get(n, ())) for n in task_ids}
    q = deque(sorted([n for n, d in indeg.items() if d == 0]))
    order: List[str] = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in sorted(successors.get(u, ())):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) != len(task_ids):
        raise CyclicTaskGraphError(
            "TaskGraph has a cycle (or unresolved conditional loop). "
            "Unconditional cycles are not supported."
        )
    return order


def _serialize_pred_outputs(outputs: Dict[str, Any], preds: Set[str]) -> str:
    if not preds:
        return "(none)"
    lines = []
    for p in sorted(preds):
        lines.append(f"- {p}: {outputs.get(p, '(missing)')}")
    return "\n".join(lines)


def execute_taskgraph(
    tg: TaskGraph,
    *,
    question: str,
    candidate_response: str = "",
    retrieval_context: str = "",
    llm_client=None,
    stage: str = "task_execution",
) -> Dict[str, Any]:
    """Execute a TaskGraph dependency-by-dependency and return a structured result."""
    t0 = time.perf_counter()
    client = llm_client or llm
    successors, predecessors = validate_taskgraph(tg)
    task_ids = set((tg.tasks or {}).keys())
    cycle = detect_cycle(successors)
    if cycle:
        raise CyclicTaskGraphError(f"Cyclic TaskGraph detected: {' -> '.join(cycle)}")

    exec_order = topological_layers(task_ids, predecessors, successors)
    node_outputs: Dict[str, Any] = {}
    node_inputs: Dict[str, Any] = {}
    retrieval_calls: List[Dict[str, Any]] = []
    llm_calls = 0

    for node in exec_order:
        preds = predecessors.get(node, set())
        # Enforce predecessor completion
        unfinished = [p for p in preds if p not in node_outputs]
        if unfinished:
            raise RuntimeError(
                f"Task '{node}' cannot execute before predecessors complete: {unfinished}"
            )

        pred_text = _serialize_pred_outputs(node_outputs, preds)
        prompt = NODE_PROMPT.format(
            question=question,
            candidate_response=candidate_response or "(none)",
            task_name=node,
            task_description=(tg.tasks or {}).get(node, ""),
            predecessor_outputs=pred_text,
            retrieval_context=retrieval_context or "(none)",
        )
        node_inputs[node] = {
            "question": question,
            "candidate_response": candidate_response,
            "task_name": node,
            "task_description": (tg.tasks or {}).get(node, ""),
            "predecessor_outputs": {p: node_outputs[p] for p in sorted(preds)},
            "retrieval_context": retrieval_context,
        }
        messages = [
            SystemMessage(content=prompt),
            HumanMessage(content=f"Execute task: {node}"),
        ]
        response = tracked_invoke(client, messages, stage=stage, ledger=LEDGER)
        content = getattr(response, "content", str(response))
        node_outputs[node] = content
        llm_calls += 1

    terminals = [n for n in exec_order if not successors.get(n)]
    if not terminals and exec_order:
        terminals = [exec_order[-1]]

    result = {
        "selected_taskgraph": tg.to_json() if hasattr(tg, "to_json") else tg,
        "execution_order": exec_order,
        "per_node_inputs": node_inputs,
        "per_node_outputs": node_outputs,
        "terminal_outputs": {n: node_outputs[n] for n in terminals},
        "retrieval_tool_calls": retrieval_calls,
        "token_usage": LEDGER.aggregate() if LEDGER is not None else {},
        "llm_call_count": llm_calls,
        "latency": time.perf_counter() - t0,
    }
    return result


def execute_selected_taskgraph(state: State) -> State:
    """LangGraph node: run dependency-aware execution after plan selection."""
    tg = state.get("tg_chosen")
    if tg is None:
        state["execution_trace"] = {"error": "no_tg_chosen"}
        state["task_outputs"] = {}
        return state

    retrieval = ""
    ctx = state.get("context")
    if ctx is not None:
        try:
            retrieval = str(getattr(ctx, "web_results", "") or getattr(ctx, "wikipedia_results", "") or "")
        except Exception:
            retrieval = ""

    try:
        result = execute_taskgraph(
            tg,
            question=state.get("query", ""),
            candidate_response=state.get("candidate_response") or "",
            retrieval_context=retrieval,
        )
        state["execution_trace"] = result
        state["task_outputs"] = result.get("per_node_outputs", {})
    except Exception as e:
        state["execution_trace"] = {"error": str(e)}
        state["task_outputs"] = {}
        state["error"] = f"taskgraph_execution_failed: {e}"
    return state
