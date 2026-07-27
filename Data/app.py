import streamlit as st
from agent import get_rag_agent


# ==============================
# Page Configuration
# ==============================

st.set_page_config(
    page_title="Sri Lanka Tourism Advisory AI Agent",
    page_icon="🌴",
    layout="wide"
)


# ==============================
# Sidebar
# ==============================

with st.sidebar:

    st.markdown("# 🏖️ Sri Lanka AI Guide")

    selected_agent_name = st.selectbox(
        "🤖 Select AI Assistant:",
        [
            "🌴 Travel & Attractions Guide",
            "🚆 Transport & Route Advisory",
            "🛡️ Visa, Safety & Emergency"
        ]
    )


    st.markdown("---")

    st.markdown("### 🔍 About This App")

    st.info(
        "This AI agent provides Sri Lanka travel information "
        "using Retrieval Augmented Generation (RAG) technology."
    )


    st.markdown("---")

    st.markdown("### 💡 Suggestions")


    if "Travel" in selected_agent_name:

        suggestions = [
            "What are the top attractions in Kandy?",
            "Best beaches in Sri Lanka?"
        ]


    elif "Transport" in selected_agent_name:

        suggestions = [
            "How to travel from Colombo to Ella?",
            "Is PickMe available in Kandy?"
        ]


    else:

        suggestions = [
            "How to apply for a tourist visa?",
            "What are emergency numbers in Sri Lanka?"
        ]


    for sug in suggestions:
        st.code(sug)



# ==============================
# Agent Selection
# ==============================


if "Travel" in selected_agent_name:
    agent_type = "travel"

elif "Transport" in selected_agent_name:
    agent_type = "transport"

else:
    agent_type = "safety"



# ==============================
# Load RAG Agent
# ==============================

@st.cache_resource
def load_agent():

    return get_rag_agent()



agent = load_agent()



# ==============================
# Main UI
# ==============================


st.image(
    "https://images.unsplash.com/photo-1580910527739-556eb89f9d65?w=1600",
    use_container_width=True
)


st.title("🌴 Sri Lanka Tourism Advisory AI Agent")

st.write(
    f"**Active Assistant:** {selected_agent_name}"
)



# ==============================
# Chat Memory
# ==============================


if "messages" not in st.session_state:

    st.session_state.messages = []



for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])




# ==============================
# Chat Input
# ==============================


if prompt := st.chat_input(
    "Ask about attractions, transport, visa, safety..."
):


    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )


    with st.chat_message("user"):

        st.markdown(prompt)



    with st.chat_message("assistant"):


        with st.spinner(
            "Searching tourism knowledge base..."
        ):


            response = agent.invoke(
                {
                    "query": prompt
                }
            )


            if isinstance(response, dict):

                answer = response.get(
                    "result",
                    "Sorry, I could not find an answer."
                )

            else:

                answer = str(response)



            st.markdown(answer)



    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )