"""
RAG 知识库问答系统
上传文档 → 向量化 → 存入向量数据库 → 提问 → LLM 检索并回答
"""
import os
import gradio as gr
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA

load_dotenv()

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    openai_api_key=os.getenv("API_KEY"),
    openai_api_base=os.getenv("BASE_URL"),
)

llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME", "deepseek-chat"),
    openai_api_key=os.getenv("API_KEY"),
    openai_api_base=os.getenv("BASE_URL"),
    temperature=0.3,
)

DB_DIR = "vector_db"


def load_and_index(file_path):
    """加载文档，切片，向量化，存入数据库"""
    if file_path.endswith(".txt"):
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        loader = PyPDFLoader(file_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50, separators=["\n\n", "\n", "。", ".", " "]
    )
    chunks = splitter.split_documents(docs)

    db = Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)
    db.persist()
    return f"已处理 {len(chunks)} 个文本块，可以开始提问", db


def ask(question, history, db=None):
    """根据已加载的文档回答问题"""
    if db is None:
        return history + [["请先上传文档", ""]]
    qa = RetrievalQA.from_chain_type(
        llm=llm, chain_type="stuff", retriever=db.as_retriever(search_kwargs={"k": 3})
    )
    answer = qa.run(question)
    return answer


def create_ui():
    """用 Gradio 创建 Web 界面"""
    with gr.Blocks(title="RAG 知识库问答") as app:
        gr.Markdown("# RAG 知识库问答")
        gr.Markdown("上传文档后提问，系统从文档中检索相关内容并生成回答。")

        db_state = gr.State()

        with gr.Row():
            file_input = gr.File(label="上传文档（TXT/PDF）", file_types=[".txt", ".pdf"])
            status = gr.Textbox(label="处理状态", interactive=False)

        file_input.upload(
            fn=load_and_index,
            inputs=[file_input],
            outputs=[status, db_state],
        )

        chatbot = gr.Chatbot(label="对话", height=400)
        question = gr.Textbox(label="提问", placeholder="输入问题后按回车...")

        question.submit(
            fn=ask, inputs=[question, chatbot, db_state], outputs=[chatbot]
        ).then(lambda: "", outputs=[question])

    return app


if __name__ == "__main__":
    app = create_ui()
    app.launch()
