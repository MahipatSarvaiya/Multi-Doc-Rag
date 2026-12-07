import streamlit as st

from backend.core.document_loader import add_document
from backend.core.rag import ask_question



# Page configuration
st.set_page_config(
    page_title="Multi Document RAG",
    page_icon="📚",
    layout="wide"
)


# Title
st.title("📚 Multi-Document RAG")

st.write(
    "Upload your documents and ask questions "
    "based on their content."
)


# Sidebar
with st.sidebar:

    st.header("📂 Upload Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX or TXT files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )

    if st.button(
        "🚀 Index Documents",
        use_container_width=True
    ):

        if not uploaded_files:

            st.warning(
                "Please upload at least one document."
            )

        else:

            progress = st.progress(0)

            for index, file in enumerate(
                uploaded_files
            ):

                try:

                    chunks = add_document(
                        file
                    )

                    st.success(
                        f"✅ {file.name} indexed "
                        f"({chunks} chunks)"
                    )

                except Exception as e:

                    st.error(
                        f"❌ Failed to process "
                        f"{file.name}: {e}"
                    )

                progress.progress(
                    (index + 1) /
                    len(uploaded_files)
                )


    st.divider()

    st.info(
        """
        Supported files:

        • PDF
        • DOCX
        • TXT

        Upload multiple documents and
        ask questions across all of them.
        """
    )



# Chat
st.header("💬 Ask Questions")


if "messages" not in st.session_state:

    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )


# Chat input
user_query = st.chat_input(
    "Ask something about your documents..."
)


if user_query:

    # User message
    st.session_state.messages.append({
        "role": "user",
        "content": user_query
    })


    with st.chat_message("user"):

        st.markdown(user_query)


    # Assistant
    with st.chat_message("assistant"):

        with st.spinner(
            "Searching documents..."
        ):

            try:

                result = ask_question(
                    user_query
                )

                answer = result["answer"]

                st.markdown(answer)


                # Sources
                st.divider()

                st.markdown(
                    "### 📌 Sources"
                )

                displayed_sources = set()

                for source in result["sources"]:

                    source_name = source["file"]
                    page = source["page"]

                    source_key = (
                        source_name,
                        page
                    )

                    if source_key not in displayed_sources:

                        st.write(
                            f"📄 **{source_name}** "
                            f"— Page {page}"
                        )

                        displayed_sources.add(
                            source_key
                        )


                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })


            except Exception as e:

                st.error(
                    f"Something went wrong: {e}"
                )