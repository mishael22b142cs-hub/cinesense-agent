"""Streamlit chat UI for the CineSense Agent (see steps3_agent.py for the tool-calling loop)."""
import contextlib
import io

import streamlit as st

from steps3_agent import run_agent

st.set_page_config(page_title="CineSense Agent", page_icon="🎬")
st.title("🎬 CineSense Agent")
st.caption(
    "A movie assistant over the TMDB 5000 dataset (mostly Hollywood movies up to 2017). "
    "Ask about a movie, get recommendations, or predict a hypothetical movie's rating."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("trace"):
            with st.expander("Agent trace (debug)"):
                st.code(msg["trace"])

MAX_HISTORY_TURNS = 6  # last N user/assistant messages sent back to the model, to bound token usage

if question := st.chat_input("Recommend 3 movies like The Dark Knight..."):
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[-MAX_HISTORY_TURNS:]
    ]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                answer = run_agent(question, history=history) or "Sorry, I couldn't come up with an answer."
        st.markdown(answer)
        trace = buf.getvalue()
        if trace:
            with st.expander("Agent trace (debug)"):
                st.code(trace)
    st.session_state.messages.append({"role": "assistant", "content": answer, "trace": trace})
