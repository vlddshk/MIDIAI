import gradio as gr
import os 
from pathlib import Path 
from src.generate import generate_music 

#base_dir = Path(__file__).resolve().parent

def get_checkpoints():
    Path("models/checkpoints").mkdir(exist_ok=True)
    checkpoints = [f.name for f in Path("models/checkpoints").glob("*.pth")]
    checkpoints.sort(key=lambda x: int(''.join(filter(str.isdigit, x)) or 0), reverse=True)
    return checkpoints if checkpoints else ["No checkpoints available"]

def ui_generate(checkpoint_name, duration_sec, temperature, top_k, file_name):
    if checkpoint_name == "No model found":
        return None, "Error: train model first (run train.py)"

    model_path = str(Path("models/checkpoints") / checkpoint_name)

    if not file_name.endswith(".mid"):
        file_name += ".mid"

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    output_path = str(output_dir / file_name)

    max_tokens = int(duration_sec * 15)

    try:
        generate_music(
            model_path=model_path,
            output_path=output_path,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k
        )
        return output_path, f"Success. \nGenerated file: {file_name} ({max_tokens} tokens)"
    except Exception as e:
        return None, f"Error: {str(e)}"

with gr.Blocks(theme=gr.themes.Soft()) as app:
    gr.Markdown("#  MIDI AI: Transformer-Based Music(MIDI) Generation")
    gr.Markdown("## Choose settings and click Generate")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Settings")
            checkpoint_dropdown = gr.Dropdown(
                choices=get_checkpoints(),
                value=get_checkpoints()[0] if get_checkpoints() else None,
                label="Choose Model Checkpoint",
                info="Model with more epochs usually gives better results"
            )

            file_name_input = gr.Textbox(
                value="AI_midi_track.mid",
                label="File name",
                info="Give name to your generated midi file"
            )

            duration_slider = gr.Slider(
                minimum=10,
                maximum=120,
                value=30,
                step=10,
                label="Duration (in seconds)",
                info="How long the generated piece should be(approximately)"
            )

            temp_slider = gr.Slider(
                minimum=0.5, 
                maximum=1.5,
                value=1.0,
                step=0.1,
                label="Level of model creativity",
                info="Higher value = more creative."
            )

            topk_slider = gr.Slider(
                minimum=5,
                maximum=50,
                value=15, 
                step=1,
                label="Filter of fake notes",
                info="How many popular notes model will consider for the 1 step"
            )

            generate_btn = gr.Button("Generate MIDI", variant="primary")

        with gr.Column(scale=1):
            gr.Markdown("### Result")
            output_status = gr.Textbox(label="Status", interactive=False)

            output_file = gr.File(label="Download your generated MIDI file")


    generate_btn.click(
        fn=ui_generate,
        inputs=[checkpoint_dropdown, duration_slider, temp_slider, topk_slider, file_name_input],
        outputs=[output_file, output_status]
    )

if __name__ == "__main__":
    app.launch(inbrowser=True, share=True)