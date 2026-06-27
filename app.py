import gradio as gr
from transformers import pipeline

# Load a small text-generation model. The weights are downloaded from the
# Hugging Face Hub on first run (public model, no token required).
generator = pipeline("text-generation", model="distilgpt2")


def generate(prompt, max_new_tokens, temperature):
    prompt = (prompt or "").strip()
    if not prompt:
        return "Please enter a prompt to get started."
    result = generator(
        prompt,
        max_new_tokens=int(max_new_tokens),
        temperature=float(temperature),
        do_sample=True,
        top_k=50,
        top_p=0.95,
        num_return_sequences=1,
        pad_token_id=generator.tokenizer.eos_token_id,
    )
    return result[0]["generated_text"]


demo = gr.Interface(
    fn=generate,
    inputs=[
        gr.Textbox(label="Prompt", lines=3, placeholder="Once upon a time..."),
        gr.Slider(10, 256, value=60, step=10, label="Max new tokens"),
        gr.Slider(0.1, 1.5, value=0.8, step=0.1, label="Temperature"),
    ],
    outputs=gr.Textbox(label="Generated text", lines=10),
    title="DistilGPT-2 Text Generation",
    description="A basic text-generation demo built with Gradio and 🤗 Transformers (distilgpt2).",
    examples=[
        ["Once upon a time", 60, 0.8],
        ["The future of artificial intelligence is", 80, 0.9],
        ["In a galaxy far, far away", 60, 1.0],
    ],
)

if __name__ == "__main__":
    demo.launch()
