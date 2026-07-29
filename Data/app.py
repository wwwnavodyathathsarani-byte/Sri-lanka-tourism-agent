import streamlit as st
from agent import get_rag_agent
from PIL import Image
import os

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Sri Lanka Travel Advisory AI",
    page_icon="🌴",
    layout="wide",
    initial_sidebar_state="expanded"
)


# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
<style>

.main-title {
    font-size: 45px;
    font-weight: bold;
    color: #008080;
    text-align: center;
}

.sub-title {
    font-size: 20px;
    text-align: center;
    color: gray;
}

.stTextInput > div > div > input {
    font-size: 18px;
}

</style>
""", unsafe_allow_html=True)


# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:

    st.markdown("# 🏖️ Sri Lanka AI Guide")

    logo_path = "static/logo.png"

    if os.path.exists(logo_path):
        st.image(
            logo_path,
            width=150
        )
    else:
        st.warning("Logo image not found")

    st.markdown("---")
    

    st.markdown("---")

    st.markdown("""
    ### About

    This AI assistant provides:

    🌴 Tourist attractions  
    🛂 Visa information  
    🏨 Travel guidance  
    🚗 Transportation tips  
    🌦️ Weather advice  
    ⚠️ Safety information  

    """)

    st.markdown("---")

    st.info(
        "Ask anything about travelling in Sri Lanka!"
    )


# -----------------------------
# Main Header
# -----------------------------

st.markdown(
    '<p class="main-title">🇱🇰 Sri Lanka Travel Advisory AI</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="sub-title">Your intelligent travel companion for exploring Sri Lanka</p>',
    unsafe_allow_html=True
)


# -----------------------------
# Banner Image
# -----------------------------

banner_path = "static/banner.jpg"

if os.path.exists(banner_path):

    banner = Image.open(banner_path)

    st.image(
        banner,
        width="stretch"
    )

else:

    st.image(
        "https://images.unsplash.com/photo-1552423814-25860473121b?q=80&w=1600&auto=format&fit=crop",
        width="stretch"
    )


# -----------------------------
# Load Agent
# -----------------------------

@st.cache_resource
def load_agent():

    return get_rag_agent()


try:

    qa_agent = load_agent()

except Exception as e:

    st.error("Agent loading failed!")
    st.exception(e)

    st.stop()



# -----------------------------
# Chat Section
# -----------------------------

st.markdown("---")

st.subheader("💬 Ask your travel question")


user_question = st.text_input(
    "Enter your question:",
    placeholder="Example: What are the best places to visit in Kandy?"
)



if user_question:

    with st.spinner("Searching travel information..."):

        try:

            # For RetrievalQA chain
            response = qa_agent.invoke(
                {
                    "query": user_question
                }
            )

            if isinstance(response, dict):

                answer = response.get(
                    "result",
                    response
                )

            else:

                answer = response


            st.success("Answer")

            st.write(answer)


        except Exception as e:

            st.error("Error while generating answer")

            st.exception(e)



# -----------------------------
# Footer
# -----------------------------

st.markdown("---")

st.caption(
    "🌴 Sri Lanka Travel Advisory AI | Powered by LangChain + Chroma + Streamlit"
)