#!/usr/bin/env python3
"""
Streamlit UI for the Employee Progress RAG
==========================================
Talks to the FastAPI backend (api.py).

Run (2 terminals)
-----------------
    1)  uvicorn api:app --port 8000
    2)  streamlit run streamlit_app.py

Optional: set API_URL in your .env or environment if the API is not on http://localhost:8000
"""
from __future__ import annotations

import os
import uuid

import pandas as pd
import requests
import streamlit as st

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

API_URL_DEFAULT = os.getenv("API_URL", "http://localhost:8000")
EXAMPLES = [
    "How is Haris Rizvi doing?",
    "Remaining tickets of Sana Malik",
    "Which Marketing employees have overdue tickets?",
    "Who is the Engineering manager?",
    "Compare Engineering, Marketing and HR overall",
    "Who should I give a new urgent ticket to?",
]

st.set_page_config(page_title="Team Progress Assistant", page_icon="📈", layout="wide")

st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {background: linear-gradient(120deg, #4f46e5 0%, #06b6d4 100%); padding: 1.5rem 2rem;
       border-radius: 18px; margin-bottom: 1.2rem;}
.hero h1 {margin: 0; font-size: 1.9rem; color: #ffffff; padding: 0;}
.hero p {margin: .35rem 0 0 0; color: rgba(255,255,255,.92); font-size: 1rem;}
.pill {display: inline-block; padding: .15rem .7rem; border-radius: 999px; font-size: .78rem; font-weight: 600;}
.pill-ok {background: #dcfce7; color: #166534;}
.pill-bad {background: #fee2e2; color: #991b1b;}
.emp-name {font-size: 1.3rem; font-weight: 700; margin: 0;}
.emp-sub {opacity: .7; font-size: .92rem; margin: 0 0 .4rem 0;}
.dept-title {font-weight: 700; margin: 0;}
.dept-sub {opacity: .7; font-size: .85rem; margin: 0 0 .3rem 0;}
</style>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# API helpers
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=10, show_spinner=False)
def get_health(api_url: str) -> dict | None:
    try:
        r = requests.get(f"{api_url}/health", timeout=3)
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        return None


@st.cache_data(ttl=60, show_spinner=False)
def get_employees(api_url: str) -> list[dict]:
    r = requests.get(f"{api_url}/employees", timeout=15)
    r.raise_for_status()
    return r.json()


def ask_api(question: str) -> tuple[str, int | None]:
    """Returns (answer_text, elapsed_ms). Never raises: errors become readable text."""
    try:
        r = requests.post(
            f"{st.session_state.api_url}/ask",
            json={"question": question, "session_id": st.session_state.session_id},
            timeout=180,
        )
        if r.status_code == 200:
            data = r.json()
            return data["answer"], data.get("elapsed_ms")
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        return f"⚠️ The API returned an error ({r.status_code}): {detail}", None
    except requests.ConnectionError:
        return (f"⚠️ I can't reach the API at `{st.session_state.api_url}`. "
                "Start it with `uvicorn api:app --port 8000` and try again."), None
    except requests.Timeout:
        return "⚠️ The request took too long. Please try again.", None
    except requests.RequestException as e:
        return f"⚠️ Request failed: {e}", None


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Session state + sidebar
# --------------------------------------------------------------------------- #
st.session_state.setdefault("messages", [])
st.session_state.setdefault("session_id", uuid.uuid4().hex[:12])

with st.sidebar:
    st.markdown("## 📈 Team Progress")
    page = st.radio("Navigate", ["💬 Assistant", "📊 Dashboard"], label_visibility="collapsed")
    st.divider()

    api_url = st.text_input("API URL", value=API_URL_DEFAULT, key="api_url").rstrip("/")
    health = get_health(api_url)
    if health:
        st.markdown('<span class="pill pill-ok">● API connected</span>', unsafe_allow_html=True)
        st.caption(f"{health['employees']} employees indexed  \nLLM: `{health['llm_model']}`")
    else:
        st.markdown('<span class="pill pill-bad">● API not reachable</span>', unsafe_allow_html=True)
        st.caption("Start it with `uvicorn api:app --port 8000`")

    if page == "💬 Assistant":
        st.divider()
        st.markdown("**Try asking**")
        for i, q in enumerate(EXAMPLES):
            if st.button(q, key=f"side_ex_{i}"):
                st.session_state.pending = q
        st.divider()
        if st.button("🗑️ Clear chat"):
            st.session_state.messages = []
            st.session_state.session_id = uuid.uuid4().hex[:12]   # also forget the follow-up memory
            st.rerun()


# --------------------------------------------------------------------------- #
# Page 1: chat assistant
# --------------------------------------------------------------------------- #
def page_chat() -> None:
    hero("💬 Ask about your team", "Get ticket progress for any employee or department in plain English.")

    prompt = st.chat_input("Ask e.g. “How is Haris Rizvi doing?”")
    if st.session_state.get("pending"):
        prompt = st.session_state.pop("pending")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})

    if not st.session_state.messages:
        with st.container(border=True):
            st.markdown("#### 👋 Hi! What would you like to know?")
            st.caption("I answer from your ticket data: completed, in progress, remaining and overdue tickets.")
            cols = st.columns(2)
            for i, q in enumerate(EXAMPLES):
                if cols[i % 2].button(q, key=f"main_ex_{i}"):
                    st.session_state.pending = q
                    st.rerun()

    for m in st.session_state.messages:
        with st.chat_message(m["role"], avatar="🧑‍💼" if m["role"] == "user" else "🤖"):
            st.markdown(m["content"])
            if m.get("elapsed_ms"):
                st.caption(f"⏱ {m['elapsed_ms'] / 1000:.1f}s")

    # answer the newest question (if the last message is from the user)
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Looking through the tickets..."):
                answer, ms = ask_api(st.session_state.messages[-1]["content"])
            st.markdown(answer)
            if ms:
                st.caption(f"⏱ {ms / 1000:.1f}s")
        st.session_state.messages.append({"role": "assistant", "content": answer, "elapsed_ms": ms})


# --------------------------------------------------------------------------- #
# Page 2: dashboard (numbers come straight from the API, no LLM needed)
# --------------------------------------------------------------------------- #
def page_dashboard() -> None:
    hero("📊 Team dashboard", "Exact ticket numbers for every department and employee.")
    if not health:
        st.error(f"Cannot reach the API at {api_url}. Start it and refresh this page.")
        return
    df = pd.DataFrame(get_employees(api_url))
    if df.empty:
        st.warning("No employees found in the index.")
        return

    # ---- KPI row
    tot, done, over = int(df.total.sum()), int(df.done.sum()), int(df.overdue.sum())
    k = st.columns(5)
    k[0].metric("Employees", len(df))
    k[1].metric("Tickets", tot)
    k[2].metric("Completed", done)
    k[3].metric("Remaining", tot - done)
    k[4].metric("Overdue", over)
    st.progress(done / tot if tot else 0.0, text=f"Overall completion: {done * 100 / tot:.1f}%")

    # ---- departments
    st.subheader("Departments")
    dep = (df.groupby("department")
             .agg(manager=("manager", "first"), employees=("employee_id", "count"), total=("total", "sum"),
                  done=("done", "sum"), remaining=("remaining", "sum"), overdue=("overdue", "sum"))
             .reset_index())
    dep["completion"] = (dep.done * 100 / dep.total).round(1)
    left, right = st.columns([3, 2])
    with left:
        chart = dep.set_index("department")[["done", "remaining"]].rename(columns={"done": "Done", "remaining": "Remaining"})
        st.bar_chart(chart)
    with right:
        for _, d in dep.iterrows():
            with st.container(border=True):
                st.markdown(f'<p class="dept-title">{d.department}</p>'
                            f'<p class="dept-sub">Manager: {d.manager} · {d.employees} employees · {d.overdue} overdue</p>',
                            unsafe_allow_html=True)
                st.progress(float(d.completion) / 100, text=f"{d.completion}% complete")

    # ---- employee table
    st.subheader("Employees")
    f1, f2 = st.columns([1, 2])
    dept_choice = f1.selectbox("Department", ["All"] + sorted(df.department.unique()))
    search = f2.text_input("Search by name or role", placeholder="e.g. Sana or DevOps")
    view = df if dept_choice == "All" else df[df.department == dept_choice]
    if search:
        s = search.lower()
        view = view[view.employee_name.str.lower().str.contains(s) | view.role.str.lower().str.contains(s)]
    view = view.sort_values("completion_percent")

    table = view[["employee_name", "employee_id", "department", "role", "total", "done", "in_progress",
                  "in_review", "to_do", "remaining", "overdue", "completion_percent"]].rename(columns={
        "employee_name": "Name", "employee_id": "ID", "department": "Department", "role": "Role",
        "total": "Total", "done": "Done", "in_progress": "In progress", "in_review": "In review",
        "to_do": "To do", "remaining": "Remaining", "overdue": "Overdue", "completion_percent": "Completion"})
    st.caption("Sorted by completion, lowest first (people who may need help are at the top).")
    st.dataframe(
        table, hide_index=True,
        column_config={"Completion": st.column_config.ProgressColumn(
            "Completion", min_value=0, max_value=100, format="%.0f%%")},
    )

    # ---- one employee
    st.subheader("Employee details")
    if view.empty:
        st.info("No employee matches your filter.")
        return
    name = st.selectbox("Choose an employee", view.employee_name.tolist())
    e = view[view.employee_name == name].iloc[0]
    with st.container(border=True):
        st.markdown(f'<p class="emp-name">{e.employee_name}</p>'
                    f'<p class="emp-sub">{e.role} · {e.department} · {e.employee_id} · Manager: {e.manager}</p>',
                    unsafe_allow_html=True)
        c = st.columns(6)
        c[0].metric("Total", int(e.total))
        c[1].metric("Done", int(e.done))
        c[2].metric("In progress", int(e.in_progress))
        c[3].metric("In review", int(e.in_review))
        c[4].metric("To do", int(e.to_do))
        c[5].metric("Overdue", int(e.overdue))
        st.progress(float(e.completion_percent) / 100, text=f"{e.completion_percent}% complete · "
                                                            f"{int(e.sp_done)} of {int(e.sp_total)} story points done")
        if st.button(f"✨ Get AI summary and ticket list for {e.employee_name}", key="ai_summary"):
            with st.spinner("Asking the assistant..."):
                answer, _ = ask_api(f"How is {e.employee_name} doing? List the remaining tickets.")
            st.markdown(answer)


if page == "💬 Assistant":
    page_chat()
else:
    page_dashboard()
