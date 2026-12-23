
import gradio as gr

from speechtotext import speech_to_text
from LLM import generate_text


def speech_llm(audio_file):

    if audio_file is None:
        return "Please upload an audio file", ""


    text = speech_to_text(audio_file)

    if text:
       
        result = generate_text(text)

        return text, result

    return "No speech detected", "No response generated"


with gr.Blocks(title="Speech LLM") as demo:

    gr.Markdown("# Speech LLM")

    audio_input = gr.Audio(
        sources=["upload"],
        type="filepath",
        label="Upload Audio (MP3 / WAV)"
    )

    btn = gr.Button("Process Audio", variant="primary")

    speech_output = gr.Textbox(
        label="Recognized Speech",
        lines=4
    )

    llm_output = gr.Textbox(
        label="LLM Response",
        lines=6
    )

    btn.click(
        fn=speech_llm,
        inputs=audio_input,
        outputs=[speech_output, llm_output]
    )

demo.launch()
