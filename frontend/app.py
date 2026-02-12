"""
Streamlit frontend for Enterprise RAG Assistant.

Provides an interactive UI for:
- Document querying with citations
- Role-based access demonstration
- Agent workflow visualization
- Document ingestion
"""

import streamlit as st
import requests
import time
from typing import Optional

# Configuration
API_URL = "http://localhost:8000"

# Page configuration
st.set_page_config(
    page_title="Enterprise RAG Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_api_health() -> dict:
    """Check API health status."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        return response.json()
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


def query_api(
    query: str,
    user_id: str,
    session_id: str,
    use_agents: bool = True,
) -> dict:
    """Send query to RAG API."""
    try:
        response = requests.post(
            f"{API_URL}/query",
            json={
                "query": query,
                "session_id": session_id,
                "use_agents": use_agents,
            },
            headers={"X-User-ID": user_id},
            timeout=60,
        )
        return response.json()
    except Exception as e:
        return {"error": str(e)}


def get_users() -> list:
    """Get list of demo users."""
    return [
        {"id": "student_001", "name": "Alice (Student)", "role": "student"},
        {"id": "staff_001", "name": "Bob (Staff)", "role": "staff"},
        {"id": "admin_001", "name": "Carol (Admin)", "role": "admin"},
    ]


def main():
    # Sidebar
    with st.sidebar:
        st.title("🤖 RAG Assistant")
        st.markdown("---")

        # User selection
        st.subheader("👤 User Context")
        users = get_users()
        selected_user = st.selectbox(
            "Select User (Role Demo)",
            options=users,
            format_func=lambda x: x["name"],
        )

        st.caption(f"Role: **{selected_user['role'].upper()}**")

        # Access level info
        access_info = {
            "student": "📚 Public documents only",
            "staff": "📋 Public + Internal documents",
            "admin": "🔐 All documents (including confidential)",
        }
        st.info(access_info.get(selected_user["role"], ""))

        st.markdown("---")

        # Settings
        st.subheader("⚙️ Settings")
        use_agents = st.toggle("Use Agentic Workflow", value=True)
        show_citations = st.toggle("Show Citations", value=True)
        show_agent_details = st.toggle("Show Agent Details", value=False)

        st.markdown("---")

        # API Status
        st.subheader("📊 System Status")
        health = get_api_health()
        if health.get("status") == "healthy":
            st.success("API: Connected")
            st.caption(f"Documents: {health.get('vector_store_documents', 0)}")
        else:
            st.error("API: Disconnected")
            st.caption("Start the API server to use the assistant")

    # Main content
    st.title("Enterprise Knowledge Assistant")
    st.markdown(
        "Ask questions about your organization's documents. "
        "Answers are generated from your knowledge base with citations."
    )

    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"session_{int(time.time())}"

    # Chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            # Show citations if available
            if message.get("citations") and show_citations:
                with st.expander("📚 Sources"):
                    for citation in message["citations"]:
                        st.markdown(
                            f"- **{citation.get('source', 'Unknown')}** "
                            f"(relevance: {citation.get('relevance_score', 0):.2f})"
                        )
                        st.caption(citation.get("excerpt", ""))

            # Show agent details if available
            if message.get("agent_workflow") and show_agent_details:
                with st.expander("🤖 Agent Workflow"):
                    for agent in message["agent_workflow"]:
                        status_icon = "✅" if agent["status"] == "success" else "❌"
                        st.markdown(
                            f"{status_icon} **{agent['agent']}** "
                            f"({agent['execution_time_ms']:.0f}ms)"
                        )
                        st.caption(agent.get("reasoning", ""))

    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Display user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = query_api(
                    query=prompt,
                    user_id=selected_user["id"],
                    session_id=st.session_state.session_id,
                    use_agents=use_agents,
                )

            if "error" in response:
                st.error(f"Error: {response['error']}")
                assistant_message = {
                    "role": "assistant",
                    "content": f"Sorry, I encountered an error: {response['error']}",
                }
            else:
                st.markdown(response.get("response", "No response generated."))

                # Show metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric(
                        "Confidence",
                        f"{response.get('confidence', 0):.0%}",
                    )
                with col2:
                    st.metric(
                        "Documents",
                        response.get("documents_retrieved", 0),
                    )
                with col3:
                    st.metric(
                        "Time",
                        f"{response.get('processing_time_ms', 0):.0f}ms",
                    )

                assistant_message = {
                    "role": "assistant",
                    "content": response.get("response", ""),
                    "citations": response.get("citations", []),
                    "agent_workflow": response.get("agent_workflow"),
                }

                # Show citations
                if response.get("citations") and show_citations:
                    with st.expander("📚 Sources"):
                        for citation in response["citations"]:
                            st.markdown(
                                f"- **{citation.get('source', 'Unknown')}** "
                                f"(relevance: {citation.get('relevance_score', 0):.2f})"
                            )
                            st.caption(citation.get("excerpt", ""))

                # Show agent workflow
                if response.get("agent_workflow") and show_agent_details:
                    with st.expander("🤖 Agent Workflow"):
                        for agent in response["agent_workflow"]:
                            status_icon = "✅" if agent["status"] == "success" else "❌"
                            st.markdown(
                                f"{status_icon} **{agent['agent']}** "
                                f"({agent['execution_time_ms']:.0f}ms)"
                            )
                            st.caption(agent.get("reasoning", ""))

            st.session_state.messages.append(assistant_message)

    # Footer
    st.markdown("---")
    st.caption(
        "Enterprise RAG Assistant | Powered by LangChain + FastAPI + Streamlit"
    )


if __name__ == "__main__":
    main()
