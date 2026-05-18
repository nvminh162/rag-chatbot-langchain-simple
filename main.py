from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pprint import pprint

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
