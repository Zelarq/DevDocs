"""Streamlit developer interface for DevDocs (calls FastAPI backend only)."""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

API_BASE_URL = os.getenv("DEVDOCS_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="DevDocs — Local Developer Intelligence",
    page_icon="📘",
    layout="wide",
)


def _raise_with_detail(resp: httpx.Response) -> None:
    if resp.is_error:
        try:
            detail = resp.json().get("detail")
        except Exception:
            detail = resp.text
        raise RuntimeError(detail or f"HTTP {resp.status_code}")


def _post(path: str, json_body: dict[str, Any]) -> dict[str, Any]:
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(f"{API_BASE_URL}{path}", json=json_body)
        _raise_with_detail(resp)
        return resp.json()


def _get(path: str) -> dict[str, Any]:
    with httpx.Client(timeout=30.0) as client:
        resp = client.get(f"{API_BASE_URL}{path}")
        _raise_with_detail(resp)
        return resp.json()


def _render_rag_result(data: dict[str, Any]) -> None:
    label = data.get("uncertainty_label", "unknown")
    if label == "grounded":
        st.success("Grounded in indexed documentation")
    elif label == "insufficient_evidence":
        st.warning("Insufficient evidence in indexed documentation")
    else:
        st.info(f"Verification: {label}")

    st.markdown("### Answer")
    st.markdown(data.get("answer", ""))

    timings = data.get("timings", {})
    st.caption(
        f"Retrieval: {timings.get('retrieval_seconds', 0):.2f}s | "
        f"Generation: {timings.get('generation_seconds', 0):.2f}s | "
        f"Total: {timings.get('total_seconds', 0):.2f}s"
    )

    citations = data.get("citations", [])
    if citations and label != "insufficient_evidence":
        st.markdown("### Sources")
        for c in citations:
            loc = c.get("source_url") or c.get("file_path") or "local"
            sec = c.get("section_heading") or "root"
            st.markdown(
                f"- **[{c['citation_id']}]** {c['document_title']} "
                f"(`{sec}`) — `{loc}`"
            )

    hits = data.get("retrieved_hits", [])
    if hits:
        with st.expander(f"Retrieved Chunks ({len(hits)})"):
            for idx, h in enumerate(hits, start=1):
                st.markdown(f"**[S{idx}] {h['chunk_id']}**")
                st.code(h["text"], language="markdown")


st.sidebar.title("DevDocs")
page = st.sidebar.radio(
    "Navigation",
    [
        "Documentation Search",
        "Debug Assistant",
        "GitHub Explorer",
        "Chat History",
        "System Settings",
    ],
)

if page == "Documentation Search":
    st.title("Documentation Search")
    try:
        kb_health = _get("/health")
        st.caption(f"Knowledge Base: {kb_health.get('qdrant_vectors', 0)} indexed chunks")
    except Exception:
        pass

    question = st.text_area(
        "Ask a technical question about your indexed docs or repos",
        placeholder="e.g. How does the resume PDF slot work?",
        height=90,
    )

    with st.expander("Optional Filters & Session", expanded=False):
        f_col1, f_col2, f_col3, f_col4 = st.columns(4)
        q_fw = f_col1.text_input("Framework")
        q_ver = f_col2.text_input("Version")
        q_sess = f_col3.text_input("Session ID", value="default")
        q_multihop = f_col4.checkbox("Multi-Hop", value=False)

    if st.button("Search & Answer", type="primary") and question.strip():
        with st.spinner("Retrieving and generating answer..."):
            try:
                res = _post(
                    "/ask",
                    {
                        "question": question.strip(),
                        "session_id": q_sess.strip() or None,
                        "framework": q_fw.strip() or None,
                        "framework_version": q_ver.strip() or None,
                        "multi_hop": q_multihop,
                    },
                )
                _render_rag_result(res)
            except Exception as exc:
                st.error(f"Query failed: {exc}")

    st.divider()
    with st.expander("Add Documentation (Upload File or Static URL)", expanded=False):
        tab_file, tab_url = st.tabs(["Upload File", "Index URL"])
        with tab_file:
            uploaded = st.file_uploader(
                "PDF, HTML, or Markdown",
                type=["pdf", "html", "htm", "md", "markdown", "txt"],
            )
            if uploaded is not None:
                st.info(f"Selected `{uploaded.name}` — click **Index Uploaded File** to add it.")
            if st.button("Index Uploaded File", type="primary") and uploaded is not None:
                with st.spinner(f"Indexing {uploaded.name}..."):
                    try:
                        with httpx.Client(timeout=300.0) as client:
                            resp = client.post(
                                f"{API_BASE_URL}/ingest/file",
                                files={"file": (uploaded.name, uploaded.getvalue())},
                                data={
                                    "framework": st.session_state.get("fw_file", ""),
                                    "framework_version": st.session_state.get("ver_file", ""),
                                },
                            )
                            _raise_with_detail(resp)
                            res_json = resp.json()
                            st.success(
                                f"Indexed `{res_json.get('document_title')}` "
                                f"({res_json.get('chunks_indexed', 0)} chunks)."
                            )
                    except Exception as exc:
                        st.error(f"Upload failed: {exc}")
            c1, c2 = st.columns(2)
            c1.text_input("Framework (optional)", key="fw_file")
            c2.text_input("Version (optional)", key="ver_file")

        with tab_url:
            doc_url = st.text_input("Static Documentation URL")
            c1, c2 = st.columns(2)
            fw_url = c1.text_input("Framework (optional)", key="fw_url")
            ver_url = c2.text_input("Version (optional)", key="ver_url")
            if st.button("Index URL") and doc_url.strip():
                try:
                    res = _post(
                        "/ingest/url",
                        {
                            "url": doc_url.strip(),
                            "framework": fw_url.strip() or None,
                            "framework_version": ver_url.strip() or None,
                        },
                    )
                    st.success("URL indexed.")
                    st.json(res)
                except Exception as exc:
                    st.error(f"URL ingestion failed: {exc}")

elif page == "Debug Assistant":
    st.title("Error Intelligence & Debug Assistant")
    err_text = st.text_area("Paste Exception, Traceback, or HTTP Error", height=160)
    with st.expander("Optional Filter", expanded=False):
        err_fw = st.text_input("Framework (optional)")
    if st.button("Analyze Error", type="primary") and err_text.strip():
        with st.spinner("Analyzing error..."):
            try:
                res = _post(
                    "/debug",
                    {"error_text": err_text.strip(), "framework": err_fw.strip() or None},
                )
                with st.expander("Parsed Error Details", expanded=False):
                    st.json(res["parsed_error"])
                _render_rag_result(res["analysis"])
            except Exception as exc:
                st.error(f"Debug analysis failed: {exc}")

elif page == "GitHub Explorer":
    st.title("GitHub Repository Explorer")
    repo_url = st.text_input(
        "Public GitHub Repository URL",
        placeholder="https://github.com/owner/repo",
    )
    if st.button("Index Repository", type="primary") and repo_url.strip():
        with st.spinner("Fetching and indexing repository..."):
            try:
                res = _post("/ingest/github", {"repo_url": repo_url.strip()})
                st.success(
                    f"Indexed {res['files_processed']} files ({res['total_chunks_indexed']} chunks)."
                )
            except Exception as exc:
                st.error(f"Repository indexing failed: {exc}")

    st.divider()
    repo_q = st.text_input("Ask a question about the indexed repository")
    if st.button("Ask Repository") and repo_q.strip():
        with st.spinner("Searching repository..."):
            try:
                res = _post("/ask", {"question": repo_q.strip()})
                _render_rag_result(res)
            except Exception as exc:
                st.error(f"Repository query failed: {exc}")

elif page == "Chat History":
    st.title("Conversational Session History")
    try:
        sessions = _get("/sessions").get("sessions", [])
    except Exception as exc:
        sessions = []
        st.error(f"Failed to load sessions: {exc}")

    if sessions:
        selected = st.selectbox("Select Session", sessions)
        if selected:
            history = _get(f"/sessions/{selected}").get("turns", [])
            for turn in history:
                with st.chat_message(turn["role"]):
                    st.markdown(turn["content"])
            if st.button("Clear Selected Session"):
                with httpx.Client(timeout=15.0) as client:
                    client.delete(f"{API_BASE_URL}/sessions/{selected}")
                st.rerun()
    else:
        st.info("No conversation sessions recorded yet.")

elif page == "System Settings":
    st.title("System Status & Settings")
    try:
        health = _get("/health")
        st.json(health)
    except Exception as exc:
        st.error(f"Backend unreachable at {API_BASE_URL}: {exc}")
