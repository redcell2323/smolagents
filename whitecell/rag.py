# from huggingface_hub import login

# login()
import os
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever

from smolagents import Tool, CodeAgent, OpenAIModel

pdf_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "docs", "1457744312692867072.pdf")
pdf_reader = PdfReader(pdf_path)

source_docs = []
for page_num, page in enumerate(pdf_reader.pages):
    text = page.extract_text()
    if text.strip():
        source_docs.append(
            Document(page_content=text, metadata={"source": f"1457744312692867072.pdf", "page": page_num + 1})
        )

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    add_start_index=True,
    strip_whitespace=True,
    separators=["\n\n", "\n", ".", " ", ""],
)
docs_processed = text_splitter.split_documents(source_docs)


class RetrieverTool(Tool):
    name = "retriever"
    description = "Uses lexical search to retrieve the parts of PDF documentation that could be most relevant to answer your query."
    inputs = {
        "query": {
            "type": "string",
            "description": "The query to perform. This should be lexically close to your target documents. Use the affirmative form rather than a question.",
        }
    }
    output_type = "string"

    def __init__(self, docs, **kwargs):
        super().__init__(**kwargs)
        self.retriever = BM25Retriever.from_documents(docs, k=10)

    def forward(self, query: str) -> str:
        assert isinstance(query, str), "Your search query must be a string"

        docs = self.retriever.invoke(
            query,
        )
        return "\nRetrieved documents:\n" + "".join(
            [f"\n\n===== Document {str(i)} =====\n" + doc.page_content for i, doc in enumerate(docs)]
        )


model = OpenAIModel(
    model_id="qwen3-max-2026-01-23",
    api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key="sk-2969027155014ccdaf367283b885049d",
)

retriever_tool = RetrieverTool(docs_processed)
agent = CodeAgent(
    tools=[retriever_tool],
    model=model,
    max_steps=4,
    verbosity_level=2,
    stream_outputs=True,
)

agent_output = agent.run("爱弥斯是什么属性")

print("最终输出：")
print(agent_output)
