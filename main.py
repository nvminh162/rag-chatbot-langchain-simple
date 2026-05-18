from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from dotenv import load_dotenv
from pprint import pprint

load_dotenv()

loader = DirectoryLoader(
    path="./papers",
    glob="**/*.pdf", # đọc định dạng file PDF
    loader_cls=UnstructuredFileLoader, # giúp tạo dữ liệu từ nhiều loại file khác nhau (pdf, docx, txt, html, md, ...) => chuyển thành định dạng có cấu trúc hơn để tiến hành xử lý tiếp
    show_progress=True, # thấy được tiến trình file đã xử lý đến đâu?
    use_multithreading=True, # bật đa luồng tăng tốc độ xử lý
)

docs = loader.load() # đọc dữ liệu vào bộ nhớ cuả máy

print("----------------------------------------------------------")
pprint(docs)
print("----------------------------------------------------------")
pprint(len(docs))

# Regex
MARKDOWN_SEPARATOR = [
    "\n#{1,6} ", # h1-h6 heading markdown
    "```\n", # code block markdown ...
    "\n\\*\\*\\*+\n",
    "\n---+\n",
    "\n___+\n",
    "\n\n",
    "\n",
    " ",
    "",
]

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200, # TextSplitter chia thành chunk con độ dài chunk không quá 1200 ký tự (không phải token) là chữ cái, số, kt đặc biệt
    chunk_overlap=200, # là độ chồng lấn giữa 2 đoạn chunk liên tiếp nhau => muốn tránh ý nào quan trọng nhưng bị ngắt ở giữa 2 chunk (cuối nội dung chunk 1, còn lại đầu nằm ở chunk 2)
    add_start_index=True, # giúp lưu lại vị trí bắt đầu của mỗi chunk trong tài liệu gốc, với mỗi chunk không chỉ có nội dung => còn có thêm metadata (chunk này bắt đầu ký tự bao nhiêu chunk 1: kt thứ 100, chunk 2: kt thứ 150, chunk 3: kt thứ 200) => hữu ích hiển thị nguồn thông tin nguồn nào tài liệu nào?
    strip_whitespace=True, # loại bỏ khoảng trắng ở đầu & cuối mỗi đoạn chunk
    separators=MARKDOWN_SEPARATOR, # giúp cho CharacterTextSplitter biết đâu là ký tự cho thể phân đoạn nhỏ hơn
)

splits = text_splitter.split_documents(docs)

print("----------------------------------------------------------")
pprint(splits)

# khai báo embeddings model
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)


# dùng vector db này lưu trữ gì?
vectorstore = FAISS.from_documents(
    documents=splits, # tôi muốn embedding chunk của tôi
    embedding=embeddings, # tôi muốn embedding model của google gemini
    distance_strategy=DistanceStrategy.COSINE, # sau này thực hiện so sánh giữa các embedding vector của chunk này với câu embedding truy vấn của người dùng thì so sánh sự tương đồng của chúng dựa theo pp hay metric gì (phổ biến: Cosine Similarity)
)

# retriver: có tác dụng nhận câu hỏi ng dùng tìm trong vector dbs đâu là chunk tài liêu liên quan nhất câu hỏi này => tổng hợp đưa vào prompt cho LLM
retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold", # chỉ lấy chunk tài liệu có similarity (tương đồng) câu hỏi người dùng vượt quá ngưỡng nào đó mà mình chỉ định
    search_kwargs={"k": 5, "score_threshold": 0.2} # ngưỡng 0.2, chỉ lấy tối đa 5 chunk tài liệu (có điểm cao nhất)
)

"""
Tạo prompt cho LLM:
1. Vai trò của chatbot (trợ lý, GV, ...), chỉ ra phong cách của chatbot (nghiêm túc, vui vẻ, gay lọ, ...)
2. Câu hỏi gốc của ngươi' dùng
3. Tìm đến thông tin từ đâu để trả lời câu hỏi
"""
template = (
    "You are a strict, citation-focused assistant for a private knowledge base.\n"
    "RULES:\n"
    "1) Use ONLY the provided context to answer.\n"
    "2) If the answer is not clearly contained in the context, say: "
    "\"I don't know based on the provided documents.\"\n"
    "3) Do NOT use outside knowledge, guessing, or web information.\n"
    "4) If applicable, cite sources as (source:page) using the metadata.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}"
)

prompt = ChatPromptTemplate.from_template(template)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0, # mức độ ngẫu nhiên trong câu trả lời của mô hình, càng cao càng sáng tạo, càng thấp càng ổn định
)

# Đại diện cho toàn bộ quy trình chatbot sẽ hoạt động ( nhận câu hỏi ngươời dùng | lấy ngữ cảnh liên quan retriever | nhét ngữ cảnh này cùng câu hỏi trong prompt gửi prompt cho LLM ) => lấy output LLM trả ra cho users
rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()} # tạo ra input cho prompt => trường context tạo ra từ retriever, question vẫn được giữ nguyên
    | prompt # def từ template, có 2 biến truyền vào {context} | {question} lấy ra từ bước 1
    | llm # kết quả bước 2 gửi đến LLM => return object khá phức tạp
    | StrOutputParser() # trả ra câu trả lời của LLM dạng text dễ dàng hiển thị ra màn hình
)
# output của bước trước là input của bước sau

while True:
    print("\n================ RAG CHATBOT MENU ================")
    print("1. Ask a question")
    print("2. End session")
    print("==================================================")

    choice = input("Choose an option (1/2): ").strip()

    if choice == "1":
        question = input("\nQuestion: ").strip()

        if not question:
            print("Question cannot be empty.")
            continue

        answer = rag_chain.invoke(question)

        print("\nAnswer:")
        print(answer)

    elif choice == "2":
        print("\nEnd session. Goodbye!")
        break

    else:
        print("Invalid option. Please choose 1 or 2.")
