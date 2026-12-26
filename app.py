import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="CineScope AI",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.title("🎬 CineScope AI")

    st.write(
        "Turn any movie paragraph into structured "
        "and useful information."
    )

    st.divider()

    st.subheader("✨ What I Extract")

    st.write("🎞️ Movie Title")
    st.write("📅 Release Year")
    st.write("🎭 Genre")
    st.write("🎬 Director")
    st.write("⭐ Main Cast")
    st.write("👤 Characters")
    st.write("🌍 Language & Country")
    st.write("📖 Plot Summary")
    st.write("⚔️ Main Conflict")
    st.write("💡 Themes")
    st.write("📍 Setting")
    st.write("🔥 Key Events")
    st.write("🏆 Awards")

    st.divider()

    st.caption("Powered by LangChain + Groq")


# =========================================================
# MODEL
# =========================================================

model = ChatGroq(
    model="openai/gpt-oss-120b"
)


# =========================================================
# PROMPT
# =========================================================

prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        You are an expert movie information extraction assistant.

        Analyze the given movie paragraph and extract useful and important
        information.

        Return the information in this format:

        Movie Title:
        Release Year:
        Genre:
        Director:
        Main Cast:
        Main Characters:
        Language:
        Country:
        Plot Summary:
        Main Conflict:
        Important Themes:
        Setting:
        Key Events:
        Awards/Recognition:

        Important Details:
        List 3-5 important facts from the paragraph.

        If information is not mentioned in the paragraph, write
        "Not mentioned".

        Do not guess or invent information.
        """
    ),

    (
        "human",
        "{movie_paragraph}"
    )
])


# =========================================================
# HEADER
# =========================================================

st.title("🎬 CineScope AI")

st.subheader("Movie Information Extractor")

st.write(
    "Paste a movie description below and let AI discover "
    "the important details hidden inside it."
)

st.divider()


# =========================================================
# EXAMPLE MOVIE
# =========================================================

if "movie_text" not in st.session_state:
    st.session_state.movie_text = ""


col1, col2 = st.columns([3, 1])

with col1:
    st.write("### 🎥 Movie Description")

with col2:
    if st.button("🎞️ Try Example", use_container_width=True):

        st.session_state.movie_text = """
        Inception is a 2010 science-fiction action film directed by
        Christopher Nolan. The movie stars Leonardo DiCaprio as Dom Cobb,
        a skilled thief who enters people's dreams to steal information.
        Cobb is offered a chance to have his criminal record erased if he
        can successfully plant an idea inside someone's mind.

        The film explores dreams, memory, reality, guilt, and the relationship
        between perception and reality.
        """


# =========================================================
# TEXT AREA
# =========================================================

movie_paragraph = st.text_area(
    "Paste your movie paragraph here:",
    value=st.session_state.movie_text,
    height=250,
    placeholder=(
        "Example: Inception is a science-fiction movie directed "
        "by Christopher Nolan..."
    )
)


# =========================================================
# CHARACTER COUNT
# =========================================================

word_count = len(movie_paragraph.split())

st.caption(
    f"📝 Words: {word_count}"
)


# =========================================================
# BUTTON
# =========================================================

extract = st.button(
    "🔍 Analyze Movie",
    type="primary",
    use_container_width=True
)


# =========================================================
# ANALYSIS
# =========================================================

if extract:

    if not movie_paragraph.strip():

        st.warning(
            "⚠️ Please enter a movie paragraph first."
        )

    else:

        with st.status(
            "🎬 Analyzing movie...",
            expanded=True
        ) as status:

            st.write("🔎 Reading movie description...")
            
            final_prompt = prompt.invoke(
                {
                    "movie_paragraph": movie_paragraph
                }
            )

            st.write("🧠 Extracting important information...")

            response = model.invoke(final_prompt)

            st.write("📋 Preparing movie report...")

            status.update(
                label="✅ Analysis Complete!",
                state="complete",
                expanded=False
            )


        # =================================================
        # RESULT
        # =================================================

        st.success(
            "🎉 Movie information extracted successfully!"
        )

        st.divider()

        st.subheader("📋 Movie Report")

        st.markdown(response.content)


        # =================================================
        # DOWNLOAD
        # =================================================

        st.divider()

        st.download_button(
            label="📥 Download Report",
            data=response.content,
            file_name="movie_report.txt",
            mime="text/plain",
            use_container_width=True
        )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "🎬 CineScope AI • Analyze movies. Discover stories. "
    "Extract what matters."
)
