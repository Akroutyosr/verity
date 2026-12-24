"""Minimal Streamlit demo client for the Verity FastAPI service."""
from __future__ import annotations

import os
import threading
import time
import uuid
from typing import Any

import pandas as pd
import requests
import streamlit as st

from verity.analytics.charts import choose_chart

API_URL = os.getenv("VERITY_API_URL", "http://localhost:8000").rstrip("/")
REQUEST_TIMEOUT_S = float(os.getenv("VERITY_UI_TIMEOUT_S", "180"))

APP_CSS = """
<style>
  :root {
    --verity-ink: #17232b;
    --verity-paper: #f3f6f2;
    --verity-panel: #ffffff;
    --verity-line: #d5ded8;
    --verity-green: #0b6b53;
    --verity-amber: #9a5b00;
  }
  .stApp { background: linear-gradient(180deg, #eef3ee 0%, #f8faf7 46%, #ffffff 100%); }
  .block-container { max-width: 940px; padding-top: 2rem; padding-bottom: 5rem; }
  h1, h2, h3 { color: var(--verity-ink); letter-spacing: -0.02em; }
  [data-testid="stSidebar"] { background: #111c22; }
  [data-testid="stSidebar"] * { color: #e7efea; }
  [data-testid="stSidebar"] .stButton button {
    width: 100%; background: #1c2d35; color: #edf5f0; border: 1px solid #35505b;
    text-align: left; justify-content: flex-start;
  }
  [data-testid="stSidebar"] .stButton button:hover { border-color: #8fc9b6; color: #ffffff; }
  .verity-kicker {
    color: var(--verity-green); font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.76rem; letter-spacing: 0.14em; text-transform: uppercase; margin-bottom: 0.35rem;
  }
  .verity-meta { color: #3d5058; max-width: 68ch; }
  .verity-receipt {
    border-left: 3px solid var(--verity-green); padding: 0.25rem 0 0.25rem 0.75rem;
    color: #4a5d63; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.78rem;
  }
  [data-testid="stChatMessage"] {
    background: var(--verity-panel); border: 1px solid var(--verity-line);
    border-radius: 0.75rem; padding: 0.35rem 0.7rem;
  }
</style>
"""

def first_paragraph(answer: str) -> str:
    """Return only the API answer's summary paragraph (table and SQL stay in receipts)."""
    return str(answer or "").strip().split("\n\n", 1)[0].strip()


def _chart_payload(spec: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(spec, dict) or spec.get("kind") not in {"line", "bar"}:
        return None
    x = spec.get("x")
    y = spec.get("y")
    data = spec.get("data") or []
    if not x or not y or not isinstance(data, list) or not data:
        return None
    frame = pd.DataFrame(data)
    if x not in frame.columns or y not in frame.columns:
        return None
    return {
        "kind": spec["kind"],
        "x": str(x),
        "y": str(y),
        "frame": frame,
    }


def build_analysis_charts(response: dict[str, Any]) -> list[dict[str, Any]]:
    analysis = response.get("analysis")
    if not isinstance(analysis, dict):
        return []
    charts: list[dict[str, Any]] = []
    for spec in analysis.get("charts") or []:
        payload = _chart_payload(spec)
        if payload is not None:
            charts.append(payload)
    return charts


def build_chart_spec(
    response: dict[str, Any],
) -> dict[str, Any] | None:
    """Prefer API analysis charts; retain display-row fallback for older responses."""
    analysis_charts = build_analysis_charts(response)
    if analysis_charts:
        return analysis_charts[0]
    rows = response.get("display_rows") or []
    columns = list(response.get("columns") or [])
    if len(columns) != 2:
        if not rows or len(rows[0]) != 2:
            return None
        columns = list(rows[0].keys())
    if len(columns) != 2 or not rows:
        return None
    spec = choose_chart(columns, rows)
    if spec is None:
        return None
    return _chart_payload(spec)


def _post_with_progress(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    # The API exposes no per-stage progress; show elapsed wait time until the response.
    result: dict[str, Any] = {}
    placeholder = st.empty()
    placeholder.markdown("Working... 0.0s")

    def worker() -> None:
        try:
            response = requests.post(
                f"{API_URL}{path}", json=payload, timeout=REQUEST_TIMEOUT_S
            )
            result["status_code"] = response.status_code
            try:
                result["body"] = response.json()
            except ValueError:
                result["body"] = None
        except requests.Timeout:
            result["error"] = (
                "The request timed out. Check that the API is running, then retry."
            )
        except requests.RequestException:
            result["error"] = (
                f"Could not reach the API at {API_URL}. Check that it is running, then retry."
            )
        except Exception:  # noqa: BLE001 - never expose a traceback to the user
            result["error"] = "The request failed unexpectedly. Retry or check the API log."

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    started = time.monotonic()
    while thread.is_alive():
        placeholder.markdown(f"Working... {time.monotonic() - started:.1f}s")
        thread.join(timeout=0.2)
    placeholder.empty()
    if "error" in result:
        return {"status": "error", "message": result["error"]}
    status_code = result.get("status_code")
    if not status_code or status_code >= 400:
        return {
            "status": "error",
            "message": f"The API returned HTTP {status_code or 'without a status'}.",
        }
    body = result.get("body")
    if not isinstance(body, dict):
        return {"status": "error", "message": "The API returned an unreadable response."}
    return body


def _metadata_request() -> dict[str, Any] | None:
    try:
        response = requests.get(f"{API_URL}/meta", timeout=REQUEST_TIMEOUT_S)
        if response.status_code >= 400:
            st.error(
                f"Could not load dataset metadata: the API returned HTTP {response.status_code}."
            )
            return None
        body = response.json()
        if not isinstance(body, dict):
            st.error("Could not load dataset metadata: the API returned an unreadable response.")
            return None
        return body
    except requests.Timeout:
        st.error("Could not load dataset metadata: the request timed out.")
    except requests.RequestException:
        st.error(
            f"Could not reach the Verity API at {API_URL}. Check that it is running, then retry."
        )
    except ValueError:
        st.error("Could not load dataset metadata: the API returned an unreadable response.")
    return None


def _path_label(response: dict[str, Any]) -> str:
    if response.get("repairs"):
        return "repaired"
    return str(response.get("sql_path") or "unknown")


def _apply_response_state(response: dict[str, Any]) -> None:
    if response.get("thread_id"):
        st.session_state.thread_id = str(response["thread_id"])
    st.session_state.awaiting_clarification = response.get("status") == "needs_input"


def _request_and_store(
    action: str,
    *,
    question: str | None = None,
    answer: str | None = None,
    thread_id: str | None = None,
    append_user_text: str | None = None,
    replace_index: int | None = None,
) -> None:
    current_thread = thread_id or st.session_state.thread_id
    retry_spec: dict[str, Any]
    if action == "ask":
        payload = {"question": question, "thread_id": current_thread}
        retry_spec = {"action": "ask", "question": question, "thread_id": current_thread}
        response = _post_with_progress("/ask", payload)
    else:
        payload = {"answer": answer, "thread_id": current_thread}
        retry_spec = {"action": "resume", "answer": answer, "thread_id": current_thread}
        response = _post_with_progress("/resume", payload)
    _apply_response_state(response)
    assistant_entry = {"role": "assistant", "response": response, "retry": retry_spec}
    if replace_index is not None:
        st.session_state.messages[replace_index] = assistant_entry
    else:
        if append_user_text is not None:
            st.session_state.messages.append({"role": "user", "text": append_user_text})
        st.session_state.messages.append(assistant_entry)
    st.rerun()


def _retry_entry(entry: dict[str, Any], index: int) -> None:
    spec = entry.get("retry") or {}
    action = spec.get("action")
    if action not in {"ask", "resume"}:
        return
    _request_and_store(
        action,
        question=spec.get("question"),
        answer=spec.get("answer"),
        thread_id=spec.get("thread_id"),
        replace_index=index,
    )


def _render_receipts(response: dict[str, Any]) -> None:
    receipts = response.get("receipts") or {}
    sql = response.get("sql") or receipts.get("sql") or ""
    executed_sql = response.get("executed_sql") or receipts.get("executed_sql") or ""
    repairs = response.get("repairs") or receipts.get("repairs") or []
    rows_count = len(response.get("rows") or [])
    row_cap = response.get("row_cap", receipts.get("row_cap"))
    timings = response.get("timings") or {}
    with st.expander("SQL receipts"):
        st.markdown(
            f"<div class=\"verity-receipt\">path used: {_path_label(response)}"
            f" &middot; rows: {rows_count}</div>",
            unsafe_allow_html=True,
        )
        st.markdown("**Clean SQL**")
        st.code(str(sql) if sql else "(none)", language="sql")
        st.markdown("**Executed SQL**")
        st.code(str(executed_sql) if executed_sql else "(none)", language="sql")
        st.markdown(f"**Row cap:** {row_cap if row_cap is not None else 'not reported'}")
        st.markdown("**Repairs**")
        if repairs:
            st.json(repairs)
        else:
            st.caption("No repairs.")
        st.markdown("**Timings**")
        st.json(timings)


def _render_analysis(response: dict[str, Any]) -> None:
    analysis = response.get("analysis")
    if not isinstance(analysis, dict):
        return
    facts = [fact for fact in (analysis.get("facts") or []) if isinstance(fact, dict)]
    if facts:
        st.markdown("**Key findings**")
        for fact in facts:
            label = str(fact.get("label") or fact.get("id") or "")
            unit = str(fact.get("unit") or "").strip()
            suffix = f" [{unit}]" if unit and unit not in label else ""
            st.markdown(f"- {label}{suffix}")
    notes = [str(note) for note in (analysis.get("notes") or []) if str(note).strip()]
    for note in notes:
        st.info(note)
    for chart in build_analysis_charts(response):
        frame = chart["frame"].set_index(chart["x"])[[chart["y"]]]
        if chart["kind"] == "line":
            st.line_chart(frame)
        else:
            st.bar_chart(frame)


def _render_answer(response: dict[str, Any], index: int) -> None:
    summary = first_paragraph(response.get("answer", ""))
    if summary:
        st.markdown(summary)
    _render_analysis(response)
    display_rows = response.get("display_rows") or []
    if len(display_rows) > 1:
        st.dataframe(pd.DataFrame(display_rows))
    _render_receipts(response)


def _render_assistant_response(entry: dict[str, Any], index: int) -> None:
    response = entry.get("response") or {}
    status = response.get("status")
    if status == "answer":
        _render_answer(response, index)
        return
    if status == "needs_input":
        st.markdown(str(response.get("question") or "Could you clarify your request?"))
        options = [str(option) for option in (response.get("options") or [])]
        if options:
            for option_index, option in enumerate(options):
                if st.button(option, key=f"clarify_{index}_{option_index}"):
                    _request_and_store(
                        "resume",
                        answer=option,
                        thread_id=st.session_state.thread_id,
                        append_user_text=option,
                    )
        else:
            st.caption("Answer in the chat input to continue this question.")
        return
    if status == "refused":
        st.warning(str(response.get("reason") or "This request was refused."))
        return
    message = str(response.get("message") or "The request failed.")
    st.error(message)
    if entry.get("retry") and st.button("Retry", key=f"retry_{index}"):
        _retry_entry(entry, index)


def _init_state() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = uuid.uuid4().hex
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "awaiting_clarification" not in st.session_state:
        st.session_state.awaiting_clarification = False
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None


def _reset_conversation() -> None:
    st.session_state.thread_id = uuid.uuid4().hex
    st.session_state.messages = []
    st.session_state.awaiting_clarification = False
    st.session_state.pending_question = None


def _render_sidebar(meta: dict[str, Any]) -> None:
    with st.sidebar:
        st.markdown("### Dataset")
        st.markdown(f"**{meta.get('dataset', '')}**")
        st.caption(str(meta.get("description") or ""))

        metrics = meta.get("metrics") or []
        dimensions = meta.get("dimensions") or []
        with st.expander(f"Metrics ({len(metrics)})"):
            for metric in metrics:
                unit = str(metric.get("unit") or "").strip()
                suffix = f" [{unit}]" if unit else ""
                st.markdown(
                    f"**{metric.get('name', '')}**{suffix}  \n"
                    f"{metric.get('description', '')}"
                )
        with st.expander(f"Dimensions ({len(dimensions)})"):
            for dimension in dimensions:
                st.markdown(f"- `{dimension}`")

        ex_index = 0
        example_questions = meta.get("example_questions") or []
        if example_questions:
            st.markdown("### Try a question")
            for question in example_questions:
                if st.button(str(question), key=f"example_{ex_index}"):
                    _reset_conversation()
                    st.session_state.pending_question = str(question)
                    st.rerun()
                ex_index += 1

        st.markdown("### Conversation")
        st.code(st.session_state.thread_id, language=None)
        if st.button("New conversation", key="new_conversation"):
            _reset_conversation()
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="Verity", layout="centered")
    st.markdown(APP_CSS, unsafe_allow_html=True)
    _init_state()

    st.markdown('<div class="verity-kicker">Verified analytics</div>', unsafe_allow_html=True)
    st.title("Verity")

    meta = st.session_state.get("meta")
    if meta is None:
        meta = _metadata_request()
        if meta is None:
            if st.button("Retry loading dataset metadata"):
                st.rerun()
            st.stop()
        st.session_state.meta = meta

    description = str(meta.get("description") or "")
    st.markdown(
        f'<div class="verity-meta"><strong>{meta.get("dataset", "")}</strong> — {description}</div>',
        unsafe_allow_html=True,
    )

    pending_question = st.session_state.pending_question
    if pending_question:
        st.session_state.pending_question = None
        _request_and_store(
            "ask",
            question=pending_question,
            thread_id=st.session_state.thread_id,
            append_user_text=pending_question,
        )

    _render_sidebar(meta)

    if not st.session_state.messages:
        st.markdown(
            "Ask a question about this dataset, or pick one of the examples in the sidebar. "
            "Every answer includes its SQL receipts."
        )

    for index, entry in enumerate(st.session_state.messages):
        role = entry.get("role")
        if role == "user":
            with st.chat_message("user"):
                st.markdown(str(entry.get("text") or ""))
        else:
            with st.chat_message("assistant"):
                _render_assistant_response(entry, index)

    awaiting = bool(st.session_state.awaiting_clarification)
    placeholder = "Answer the clarification..." if awaiting else "Ask a question about this dataset"
    prompt = st.chat_input(placeholder)
    if prompt:
        if awaiting:
            _request_and_store(
                "resume",
                answer=prompt,
                thread_id=st.session_state.thread_id,
                append_user_text=prompt,
            )
        else:
            _request_and_store(
                "ask",
                question=prompt,
                thread_id=st.session_state.thread_id,
                append_user_text=prompt,
            )


if __name__ == "__main__":
    main()
