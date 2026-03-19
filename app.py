"""
app.py — Gradio ChatInterface для OpenStack Expert Bot

Запуск: python app.py
"""

import gradio as gr

from agent import OpenStackFusionAgent, TYPE_EMOJI

# ── Инициализация агента (один раз при старте) ─────────────
print("Загружаем агента...")
agent = OpenStackFusionAgent()
print("Агент готов.\n")

# ── Примеры вопросов ────────────────────────────────────────
EXAMPLES = [
    "Why does Nova raise NoValidHost error?",
    "How does Cinder volume attachment work with iSCSI?",
    "Where in the code does Keystone validate tokens?",
    "What changed in Nova scheduler in recent releases?",
]


def _sources_markdown(sources: list) -> str:
    """Форматирует список источников в markdown для аккордеона."""
    if not sources:
        return "_Источники не найдены._"

    lines = []
    for i, s in enumerate(sources, 1):
        label = TYPE_EMOJI.get(s["type"], "📄")
        name_part = f" · `{s['name']}()`" if s.get("name") else ""
        rrf   = s.get("rrf_score", 0)
        sim   = s.get("sim_score", 0)
        lines.append(
            f"**{i}.** {label}{name_part}  \n"
            f"&nbsp;&nbsp;&nbsp;`{s['source']}`  \n"
            f"&nbsp;&nbsp;&nbsp;RRF: `{rrf:.5f}` · Sim: `{sim:.3f}`"
        )

    return "\n\n".join(lines)


# ── Gradio UI ───────────────────────────────────────────────

with gr.Blocks(title="OpenStack Expert Bot") as demo:
    gr.Markdown(
        """
# 🔶 OpenStack Expert Bot

Answers questions about **Nova, Cinder, Neutron, Keystone** —
searches documentation, bug reports, and source code simultaneously.
        """
    )

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(
                label="Диалог",
                height=500,
                show_copy_button=True,
            )

            with gr.Row():
                msg_box = gr.Textbox(
                    placeholder="Задайте вопрос об OpenStack...",
                    show_label=False,
                    scale=9,
                    container=False,
                )
                send_btn = gr.Button("Отправить", scale=1, variant="primary")

            gr.Examples(
                examples=EXAMPLES,
                inputs=msg_box,
                label="Примеры вопросов",
            )

        with gr.Column(scale=1):
            with gr.Accordion("📚 Источники (топ-5)", open=True):
                sources_display = gr.Markdown(
                    value="_Задайте вопрос, чтобы увидеть источники._"
                )

    # ── State ────────────────────────────────────────────────
    history_state = gr.State([])

    def on_submit(user_msg: str, history: list):
        if not user_msg.strip():
            return history, "", "_Введите вопрос._"

        # Добавляем сообщение пользователя
        history = history + [[user_msg, None]]
        yield history, "", "_Поиск по базе знаний..._"

        # Получаем ответ агента
        result      = agent.ask(user_msg)
        answer      = result["answer"]
        sources_md  = _sources_markdown(result["sources"])

        history[-1][1] = answer
        yield history, "", sources_md

    msg_box.submit(
        fn=on_submit,
        inputs=[msg_box, history_state],
        outputs=[chatbot, msg_box, sources_display],
    )
    send_btn.click(
        fn=on_submit,
        inputs=[msg_box, history_state],
        outputs=[chatbot, msg_box, sources_display],
    )

    # Синхронизируем state с chatbot
    chatbot.change(
        fn=lambda h: h,
        inputs=[chatbot],
        outputs=[history_state],
    )

    gr.Markdown(
        """
---
**Pipeline:** `collect_openstack.sh` → `preprocess.py` → `collect_code.py` → `build_index.py` → `app.py`
        """
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
    )
