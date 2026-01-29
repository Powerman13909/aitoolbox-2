import streamlit as st
from google import genai
from google.genai import types
from PIL import Image
from io import BytesIO
import re
import io
import config_toolbox

client = genai.Client(api_key=config_toolbox.GEMINI_API_KEY)
st.sidebar.title("AI tools")
selected_tool = st.sidebar.selectbox("Select feature",["AI Teaching Assistant"])

def run_ai_teaching_mastermind():
    st.title("AI Teaching Assistant")
    st.write("Ask questions from any subject. I’ll explain it simply.")

    if "history_ata" not in st.session_state:
        st.session_state.history_ata = []

    col_clear, col_export = st.columns([1, 2])

    with col_clear:
        if st.button("Clear chat", key="clear_ata"):
            st.session_state.history_ata = []

    with col_export:
        if st.session_state.history_ata:
            export_text = ""
            for idx, qa in enumerate(st.session_state.history_ata, start=1):
                export_text += f"Q{idx}: {qa['question']}\n"
                export_text += f"A{idx}: {qa['answer']}\n\n"
            bio = io.BytesIO()
            bio.write(export_text.encode("utf-8"))
            bio.seek(0)
            st.download_button(
                label="Download chat",
                data=bio,
                file_name="ai_teaching_chat.txt",
                mime="text/plain"
            )

    user_input = st.text_input("Type your question", key="input_ata")

    if st.button("Ask", key="ask_ata"):
        if user_input.strip():
            with st.spinner("Thinking..."):
                response = generate_response(user_input.strip(), temperature=0.3)
            st.session_state.history_ata.append({
                "question": user_input.strip(),
                "answer": response
            })
            st.rerun()
        else:
            st.warning("Enter a question first")

    st.markdown("Chat history")
    for idx, qa in enumerate(st.session_state.history_ata, start=1):
        st.markdown(f"**Q{idx}:** {qa['question']}")
        st.markdown(f"**A{idx}:** {qa['answer']}")

def run_math_mastermind():
    st.title("Math Mastermind")
    st.write("Solve math problems step by step.")

    if "history_mm" not in st.session_state:
        st.session_state.history_mm = []

    if "input_key_mm" not in st.session_state:
        st.session_state.input_key_mm = 0

    col_clear, col_export = st.columns([1, 2])

    with col_clear:
        if st.button("Clear math history", key="clear_mm"):
            st.session_state.history_mm = []
            st.rerun()

    with col_export:
        if st.session_state.history_mm:
            export_text = ""
            for idx, qa in enumerate(st.session_state.history_mm, start=1):
                export_text += f"Q{idx}: {qa['question']}\n"
                export_text += f"A{idx}: {qa['answer']}\n\n"
            bio = io.BytesIO()
            bio.write(export_text.encode("utf-8"))
            bio.seek(0)
            st.download_button(
                label="Download solutions",
                data=bio,
                file_name="math_solutions.txt",
                mime="text/plain",
            )

    with st.form(key="math_form", clear_on_submit=True):
        user_input = st.text_area(
            "Enter math problem",
            height=100,
            placeholder="Example: Solve x^2+ 4x + 4 = 0",
            key=f"user_input_{st.session_state.input_key_mm}"
        )

        col1, col2 = st.columns([3, 1])

        with col1:
            submitted = st.form_submit_button("Solve")

        with col2:
            difficulty = st.selectbox("Level", ["Basic", "Intermediate", "Advanced"], index=1)

        if submitted and user_input.strip():
            enhanced_prompt = f"[{difficulty}] {user_input.strip()}"
            with st.spinner("Solving..."):
                response = generate_math_response(enhanced_prompt)
            st.session_state.history_mm.insert(0, {
                "question": user_input.strip(),
                "answer": response,
                "difficulty": difficulty
            })
            st.session_state.input_key_mm += 1
            st.rerun()
        elif submitted:
            st.warning("Enter a problem")

    if st.session_state.history_mm:
        st.markdown("Previous solutions")
        for idx, qa in enumerate(st.session_state.history_mm):
            num = len(st.session_state.history_mm) - idx
            st.markdown(f"**Problem {num} [{qa.get('difficulty')}]:** {qa['question']}")
            st.markdown(qa['answer'])

def run_safe_ai_image_generator():
    st.title("AI Image Generator")
    st.write("Describe an image. Unsafe prompts are blocked.")

    def is_prompt_safe(prompt: str) -> bool:
        forbidden_keywords = [
            "violence","weapon","gun","blood","nude","porn","drugs","hate","racism","sex",
            "terror","bomb","abuse","kill","death","suicide","self-harm","hate speech"
        ]
        pattern = re.compile("|".join(forbidden_keywords), re.IGNORECASE)
        return not bool(pattern.search(prompt))

    def generate_image(prompt: str):
        if not is_prompt_safe(prompt):
            return None,"Unsafe prompt. Change the description."
        try:
            model = "gemini-2.0-flash-preview-image-generation"
            contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]
            config_params = types.GenerateContentConfig(
                response_modalities=["IMAGE", "TEXT"],
                response_mime_type="text/plain"
            )
            for chunk in client.models.generate_content_stream(
                model=model,
                contents=contents,
                config=config_params,
            ):
                if chunk.candidates and chunk.candidates[0].content and chunk.candidates[0].content.parts:
                    part = chunk.candidates[0].content.parts[0]
                    if part.inline_data and part.inline_data.data:
                        image = Image.open(BytesIO(part.inline_data.data))
                        return image,None
            return None,"No image generated"
        except Exception as e:
            return None,str(e)

    with st.form(key="image_gen_form"):
        prompt = st.text_area(
            "Image description",
            height=120,
            placeholder="Describe the image clearly"
        )
        submit = st.form_submit_button("Generate")

        if submit:
            if not prompt.strip():
                st.warning("Enter a description")
            else:
                with st.spinner("Generating image..."):
                    image,error = generate_image(prompt.strip())
                if error:
                    st.error(error)
                elif image:
                    st.image(image,use_container_width=True)
                    st.session_state.generated_image = image

    if "generated_image" in st.session_state:
        buf = BytesIO()
        st.session_state.generated_image.save(buf, format="PNG")
        st.download_button(
            "Download image",
            buf.getvalue(),
            "generated_image.png",
            "image/png"
        )

def generate_response(prompt, temperature=0.3):
    try:
        contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]
        config_params = types.GenerateContentConfig(temperature=temperature)
        response = client.models.generate_content(
            model="gemini-2.0-flash", contents=contents, config=config_params)
        return response.text
    except Exception as e:
        return str(e)

def generate_math_response(prompt, temperature=0.1):
    system_prompt = "Solve math clearly. Show steps. Explain logic."
    try:
        full_prompt = f"{system_prompt}\n{prompt}"
        contents = [types.Content(role="user", parts=[types.Part.from_text(text=full_prompt)])]
        config_params = types.GenerateContentConfig(temperature=temperature)
        response = client.models.generate_content(
            model="gemini-2.0-flash", contents=contents, config=config_params)
        return response.text
    except Exception as e:
        return str(e)

def main():
    st.sidebar.title("Choose feature")
    option = st.sidebar.selectbox("", [
        "AI Teaching Assistant",
        "Math Mastermind",
        "Safe AI Image Generator"
    ])
    if option == "AI Teaching Assistant":
        run_ai_teaching_mastermind()
    elif option == "Math Mastermind":
        run_math_mastermind()
    elif option == "Safe AI Image Generator":
        run_safe_ai_image_generator()

if __name__ == "__main__":
    main()
