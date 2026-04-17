# Kế hoạch Triển khai: Hệ thống Demo Đếm Đối tượng

## Tổng quan

Triển khai hệ thống microservices đếm đối tượng trong ảnh gồm 5 thành phần: Frontend (Streamlit), Backend Gateway (FastAPI), và 3 Child Backend (FastAPI) cho CLIP-Count, Florence-2, Grounding DINO (± CLIP). Thứ tự triển khai: shared schemas → child backends → gateway → frontend, đảm bảo mỗi bước build trên bước trước và không có code orphan.

## Tasks

- [x] 1. Tạo shared schemas và cấu trúc dự án
  - [x] 1.1 Tạo file `shared/schemas.py` chứa tất cả Pydantic models dùng chung
    - Tạo thư mục `shared/` với file `__init__.py`
    - Định nghĩa `PredictRequest` (image_b64, method Literal, object_name)
    - Định nghĩa `ClipCountRequest`, `ClipCountResponse` (count float, heatmap_b64, density_map_b64)
    - Định nghĩa `Florence2Request`, `Florence2Response` (count int, bboxes, labels)
    - Định nghĩa `GDinoRequest` (image_b64, object_name, use_clip bool), `GDinoResponse` (count, bboxes, scores, time_ms, clip_removed)
    - Định nghĩa `ErrorResponse` (detail str)
    - _Yêu cầu: 3.1, 4.1, 5.1, 6.1, 7.1_

  - [x] 1.2 Tạo file `backend_gateway/config.py` chứa cấu hình Gateway
    - Định nghĩa `GatewayConfig` với URL các child service (localhost:8001, 8002, 8003)
    - Định nghĩa `SERVICE_MAP` mapping method → URL
    - Cấu hình `REQUEST_TIMEOUT = 120.0` seconds
    - _Yêu cầu: 3.2, 3.3, 3.4, 11.1_

  - [x] 1.3 Tạo file `requirements.txt` cho từng service
    - Tạo `backend_gateway/requirements.txt` (fastapi, uvicorn, httpx, pydantic)
    - Tạo `clipcount_service/requirements.txt` dựa trên `requirements_clipcount.txt` (thêm fastapi, uvicorn, gdown)
    - Tạo `florence2_service/requirements.txt` dựa trên `requirements_florence2.txt` (thêm fastapi, uvicorn)
    - Tạo `gdino_service/requirements.txt` dựa trên `requirements_gdinoclip.txt` (thêm fastapi, uvicorn)
    - Tạo `frontend/requirements.txt` (streamlit, requests, Pillow)
    - _Yêu cầu: 10.1, 10.2, 10.3, 10.4_

- [x] 2. Triển khai ClipCount_Service
  - [x] 2.1 Tạo file `clipcount_service/inference.py` chứa logic inference CLIP-Count
    - Implement hàm `download_weights_if_needed()`: kiểm tra checkpoint `clipcount_pretrained.ckpt`, tải từ Google Drive (file ID: 17Dj0tjd29lPGOGYEF5IrE8aPClXUjTrR) bằng gdown nếu chưa có
    - Implement hàm `clone_repo_if_needed()`: clone repo CLIP-Count từ github.com/songrise/CLIP-Count nếu chưa tồn tại, thêm vào sys.path
    - Implement hàm `load_clipcount_model(ckpt_path, device)`: khởi tạo CLIPCount với config cố định (fim_depth=4, fim_num_heads=8, use_coop=True, use_vpt=True, coop_width=2, vpt_width=20, vpt_depth=10, backbone='b16', use_fim=False, use_mixed_fim=True), load state_dict từ Lightning checkpoint (bỏ prefix "model."), strict=False
    - Implement hàm `predict_clipcount(model, image: PIL.Image, prompt, stride=128)`: resize ảnh về 384px, sliding window inference, trả về (count float, heatmap numpy, density_map numpy)
    - Implement hàm `encode_array_to_b64(array)`: convert numpy array sang PNG base64 string
    - Tham khảo logic từ `clipcount_inference.ipynb`
    - _Yêu cầu: 4.1, 4.2, 4.3, 9.1, 9.2_

  - [x] 2.2 Tạo file `clipcount_service/main.py` chứa FastAPI app
    - Implement lifespan event: gọi `clone_repo_if_needed()`, `download_weights_if_needed()`, `load_clipcount_model()`, lưu model vào `app.state.model`
    - Nếu load model thất bại: log lỗi chi tiết và `sys.exit(1)`
    - Implement endpoint `POST /infer`: nhận `ClipCountRequest`, decode base64 → PIL Image, gọi `predict_clipcount`, encode kết quả, trả về `ClipCountResponse`
    - Xử lý lỗi: ảnh không đọc được → HTTP 400 với `ErrorResponse`
    - Service chạy trên port 8001
    - _Yêu cầu: 4.1, 4.4, 9.1, 9.2, 9.5_

  - [ ]* 2.3 Viết unit tests cho ClipCount_Service
    - Test decode base64 image hợp lệ và không hợp lệ
    - Test encode_array_to_b64 trả về string base64 hợp lệ
    - Test endpoint /infer trả về HTTP 400 khi ảnh bị hỏng
    - _Yêu cầu: 4.4_

- [x] 3. Triển khai Florence2_Service
  - [x] 3.1 Tạo file `florence2_service/inference.py` chứa logic inference Florence-2
    - Implement hàm `load_florence2_model(model_id="microsoft/Florence-2-large")`: load model và processor từ HuggingFace, model.eval().cuda(), trust_remote_code=True, torch_dtype='auto'
    - Implement hàm `predict_florence2(model, processor, image: PIL.Image, object_name)`: chạy task CAPTION_TO_PHRASE_GROUNDING, config generate: max_new_tokens=512, early_stopping=False, do_sample=False, num_beams=3, post_process_generation, trả về dict với count (int), bboxes, labels
    - Tham khảo logic từ `florence2_inference.ipynb`
    - _Yêu cầu: 5.1, 5.2, 9.3_

  - [x] 3.2 Tạo file `florence2_service/main.py` chứa FastAPI app
    - Implement lifespan event: gọi `load_florence2_model()`, lưu model và processor vào `app.state`
    - Nếu load model thất bại: log lỗi chi tiết và `sys.exit(1)`
    - Implement endpoint `POST /infer`: nhận `Florence2Request`, decode base64 → PIL Image, gọi `predict_florence2`, trả về `Florence2Response`
    - Xử lý lỗi: ảnh không đọc được → HTTP 400 với `ErrorResponse`
    - Service chạy trên port 8002
    - _Yêu cầu: 5.1, 5.3, 9.3, 9.5_

  - [ ]* 3.3 Viết unit tests cho Florence2_Service
    - Test decode base64 image hợp lệ và không hợp lệ
    - Test endpoint /infer trả về HTTP 400 khi ảnh bị hỏng
    - _Yêu cầu: 5.3_

- [x] 4. Triển khai GDino_Service
  - [x] 4.1 Tạo file `gdino_service/inference.py` chứa logic inference Grounding DINO và CLIP reranking
    - Implement hàm `download_gdino_weights(weights_path)`: tải weights GroundingDINO SwinT từ GitHub releases nếu chưa có
    - Implement hàm `load_gdino_model(config_path, weights_path, device)`: load GroundingDINO SwinT model
    - Implement hàm `load_clip_model(model_name="ViT-B/32", device)`: load CLIP model và preprocess function
    - Implement `DISTRACTOR_MAP` dict chứa mapping category → distractor list (bird, butterfly, dog, cat, people, duck, apple, v.v.)
    - Implement hàm `get_distractors(category, top_k=3)`: tra cứu distractor map, hỗ trợ fuzzy matching
    - Implement hàm `clip_verify_boxes(clip_model, clip_preprocess, image, boxes_xyxy, query_text, distractors, margin=0.01, min_sim=0.15)`: contrastive CLIP scoring, trả về boolean keep_mask
    - Implement hàm `count_image(gdino_model, clip_model, clip_preprocess, image: PIL.Image, query, use_clip, config)`: detection + NMS + optional CLIP reranking, config mặc định: box_threshold=0.23, text_threshold=0.20, nms_iou=0.50, clip_margin=0.01, clip_top_k=2, clip_min_sim=0.15, trả về dict với count, bboxes, scores, time_ms, clip_removed
    - Tham khảo logic từ `inference_gdino_clip.ipynb`
    - _Yêu cầu: 6.1, 6.2, 7.1, 7.2, 7.3, 9.4_

  - [x] 4.2 Tạo file `gdino_service/main.py` chứa FastAPI app
    - Implement lifespan event: gọi `download_gdino_weights()`, `load_gdino_model()`, `load_clip_model()`, lưu tất cả vào `app.state`
    - Nếu load model thất bại: log lỗi chi tiết và `sys.exit(1)`
    - Implement endpoint `POST /infer`: nhận `GDinoRequest`, decode base64 → PIL Image, gọi `count_image` với `use_clip` từ request, trả về `GDinoResponse`
    - Xử lý lỗi: ảnh không đọc được → HTTP 400 với `ErrorResponse`
    - Service chạy trên port 8003
    - _Yêu cầu: 6.1, 6.3, 7.1, 9.4, 9.5_

  - [ ]* 4.3 Viết unit tests cho GDino_Service
    - Test get_distractors trả về đúng distractor cho các category đã biết
    - Test get_distractors trả về list rỗng cho category không có trong map
    - Test endpoint /infer trả về HTTP 400 khi ảnh bị hỏng
    - _Yêu cầu: 6.3, 7.3_

- [x] 5. Checkpoint — Đảm bảo tất cả child backends hoạt động
  - Đảm bảo tất cả tests pass, hỏi người dùng nếu có thắc mắc.

- [x] 6. Triển khai Backend Gateway
  - [x] 6.1 Tạo file `backend_gateway/main.py` chứa FastAPI Gateway app
    - Import config từ `config.py` (SERVICE_MAP, REQUEST_TIMEOUT)
    - Implement endpoint `POST /predict`: nhận `PredictRequest`, xác định target URL từ SERVICE_MAP dựa trên method
    - Xây dựng request body phù hợp cho từng child service: với gdino/gdino_clip thêm field `use_clip` (True nếu method là gdino_clip, False nếu gdino)
    - Sử dụng `httpx.AsyncClient` để forward request đến child service với timeout cấu hình
    - Xử lý lỗi: child không khả dụng → HTTP 503, timeout → HTTP 504, child trả lỗi → forward mã lỗi và message
    - Service chạy trên port 8000
    - _Yêu cầu: 3.1, 3.2, 3.3, 3.4, 3.5, 11.1, 11.2_

  - [ ]* 6.2 Viết unit tests cho Backend Gateway
    - Test routing logic: method clipcount → port 8001, florence2 → port 8002, gdino/gdino_clip → port 8003
    - Test xử lý lỗi: mock child service không khả dụng → 503, timeout → 504
    - Test field use_clip được thêm đúng cho gdino vs gdino_clip
    - _Yêu cầu: 3.2, 3.3, 3.4, 3.5, 11.1, 11.2_

- [x] 7. Triển khai Frontend Streamlit
  - [x] 7.1 Tạo file `frontend/app.py` chứa Streamlit app
    - Implement sidebar: upload ảnh (file_uploader cho JPEG/PNG), nhập URL ảnh (text_input), chọn phương pháp (radio: CLIP-Count, Florence-2, Grounding DINO, Grounding DINO + CLIP), nhập tên đối tượng (text_input), nút Predict
    - Implement hàm `validate_image()`: validate file upload hoặc URL, trả về PIL Image + raw bytes, hiển thị lỗi nếu file không phải ảnh hoặc URL không hợp lệ
    - Implement hàm `encode_image_b64()`: encode raw bytes sang base64 string
    - Implement hàm `send_predict_request()`: gửi POST request đến Gateway (localhost:8000/predict) với image_b64, method, object_name
    - Validate: không cho nhấn Predict nếu chưa có ảnh hoặc chưa nhập tên đối tượng
    - Hiển thị spinner/loading khi đang chờ kết quả
    - _Yêu cầu: 1.1, 1.2, 1.3, 1.4, 2.1, 2.2, 2.3, 3.1, 8.5_

  - [x] 7.2 Implement hiển thị kết quả trong `frontend/app.py`
    - Implement hàm `render_clipcount_result()`: hiển thị count (float), ảnh gốc, density heatmap overlay (decode base64 → image), raw density map
    - Implement hàm `render_bbox_result()`: hiển thị count, ảnh gốc với bounding boxes vẽ lên (dùng PIL ImageDraw), điểm confidence, metadata tùy method
    - Với Florence-2: hiển thị count + ảnh với bboxes
    - Với Grounding DINO: hiển thị count + ảnh với bboxes + confidence + thời gian xử lý
    - Với Grounding DINO + CLIP: hiển thị count + ảnh với bboxes + confidence + thời gian xử lý + số box bị CLIP loại bỏ
    - Hiển thị thông báo lỗi rõ ràng khi nhận response lỗi từ Gateway
    - _Yêu cầu: 8.1, 8.2, 8.3, 8.4, 11.3_

- [x] 8. Tích hợp và kiểm tra toàn bộ hệ thống
  - [x] 8.1 Tạo script khởi động `run_all.sh`
    - Script tạo/activate virtual environment cho từng child service
    - Cài đặt dependencies từ requirements.txt tương ứng
    - Khởi động lần lượt: clipcount_service (port 8001), florence2_service (port 8002), gdino_service (port 8003), backend_gateway (port 8000), frontend (port 8501)
    - _Yêu cầu: 10.1, 10.2, 10.3, 10.4_

  - [ ]* 8.2 Viết integration tests cho luồng end-to-end
    - Test gửi request predict qua Gateway đến từng child service (mock child responses)
    - Test Gateway forward lỗi đúng từ child service
    - Test Frontend gửi request đúng format đến Gateway
    - _Yêu cầu: 3.1, 3.5, 11.1, 11.2, 11.3_

- [x] 9. Checkpoint cuối — Đảm bảo tất cả tests pass
  - Đảm bảo tất cả tests pass, hỏi người dùng nếu có thắc mắc.

## Ghi chú

- Các task đánh dấu `*` là tùy chọn và có thể bỏ qua để triển khai MVP nhanh hơn
- Mỗi task tham chiếu đến yêu cầu cụ thể để đảm bảo truy vết
- Checkpoint giúp kiểm tra tiến độ tại các mốc quan trọng
- Mỗi child backend cần GPU để chạy inference — đảm bảo môi trường có CUDA
- Thứ tự triển khai: shared → child backends → gateway → frontend đảm bảo không có code orphan
