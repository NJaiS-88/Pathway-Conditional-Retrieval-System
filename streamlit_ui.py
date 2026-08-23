import streamlit as st
from pathway import app, TOPIC_MAP

TOPIC_LABELS = {
    "GEN AI": "Gen AI",
    "AGENTIC AI": "Agentic AI",
    "MERN STACK": "MERN Stack",
}

st.set_page_config(page_title="Study Assistant", layout="centered")

st.markdown(
    """
    <style>
    .block-container { max-width: 760px; padding-top: 2.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Study Assistant")

if "topic" not in st.session_state:
    st.session_state.topic = None
if "messages" not in st.session_state:
    st.session_state.messages = []

if st.session_state.topic is None:
    st.subheader("Choose a topic")
    choice = st.radio(
        "Topic",
        list(TOPIC_LABELS.values()),
        index=None,
        label_visibility="collapsed",
    )
    if choice:
        internal_topic = next(k for k, v in TOPIC_LABELS.items() if v == choice)
        st.session_state.topic = internal_topic
        st.session_state.topic_label = choice
        st.rerun()
    st.stop()

with st.sidebar:
    st.markdown("**Topic**")
    st.write(st.session_state.topic_label)
    if st.button("Change topic"):
        st.session_state.topic = None
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_query = st.chat_input("Ask a question")

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    # Build full history for the graph, not just the current turn
    history = [
        ("human" if m["role"] == "user" else "ai", m["content"])
        for m in st.session_state.messages
    ]

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = app.invoke({
                "topic": st.session_state.topic,
                "messages": history,   # <-- full history instead of just [("human", user_query)]
            })
            answer = result["messages"][-1].content
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})