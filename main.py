from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader

loader = DirectoryLoader(
    path="./papers",
    glob="**/*.pdf", # đọc định dạng file PDF
    loader_cls=UnstructuredFileLoader, # giúp tạo dữ liệu từ nhiều loại file khác nhau (pdf, docx, txt, html, md, ...) => chuyển thành định dạng có cấu trúc hơn để tiến hành xử lý tiếp
    show_progress=True, # thấy được tiến trình file đã xử lý đến đâu?
    use_multithreading=True, # bật đa luồng tăng tốc độ xử lý
)

docs = loader.load() # đọc dữ liệu vào bộ nhớ cuả máy

print(docs)
print(len(docs))