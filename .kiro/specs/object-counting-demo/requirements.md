# Tài liệu Yêu cầu — Hệ thống Demo Đếm Đối tượng

## Giới thiệu

Hệ thống demo cho phép người dùng đếm đối tượng trong ảnh bằng 4 phương pháp: CLIP-Count, Florence-2, Grounding DINO, và Grounding DINO + CLIP. Kiến trúc gồm một Frontend (Streamlit), một Backend Gateway (FastAPI), và 3 Child Backend (FastAPI) chạy trong các virtual environment riêng biệt để tránh xung đột thư viện.

## Thuật ngữ

- **Frontend**: Ứng dụng Streamlit cho phép người dùng tải ảnh lên, nhập tên đối tượng, chọn phương pháp dự đoán và hiển thị kết quả.
- **Backend_Gateway**: Dịch vụ FastAPI trung tâm nhận request từ Frontend, định tuyến đến Child Backend phù hợp và trả kết quả về Frontend.
- **ClipCount_Service**: Dịch vụ FastAPI chạy model CLIP-Count trong virtual environment riêng, thực hiện đếm đối tượng bằng density map.
- **Florence2_Service**: Dịch vụ FastAPI chạy model Florence-2 trong virtual environment riêng, thực hiện đếm đối tượng bằng phrase grounding.
- **GDino_Service**: Dịch vụ FastAPI chạy model Grounding DINO và Grounding DINO + CLIP trong virtual environment chung, thực hiện đếm đối tượng bằng object detection.
- **Phương_pháp_dự_đoán**: Một trong 4 lựa chọn: CLIP-Count, Florence-2, Grounding DINO, Grounding DINO + CLIP.
- **Density_Map**: Bản đồ mật độ pixel-level do CLIP-Count tạo ra, biểu diễn phân bố đối tượng trong ảnh.
- **Bounding_Box**: Hình chữ nhật bao quanh đối tượng được phát hiện, dùng bởi Florence-2, Grounding DINO và Grounding DINO + CLIP.
- **CLIP_Reranking**: Bước lọc false positive bằng contrastive CLIP scoring, chỉ áp dụng cho phương pháp Grounding DINO + CLIP.
- **Model_Weights**: File trọng số đã huấn luyện sẵn của từng model, cần tải về trước khi chạy inference.

## Yêu cầu

### Yêu cầu 1: Tải ảnh đầu vào

**User Story:** Là người dùng, tôi muốn tải ảnh lên hoặc dán URL ảnh, để hệ thống có ảnh đầu vào cho việc đếm đối tượng.

#### Tiêu chí chấp nhận

1. WHEN người dùng tải lên một file ảnh (JPEG, PNG), THE Frontend SHALL hiển thị ảnh đã tải và cho phép tiếp tục chọn phương pháp dự đoán.
2. WHEN người dùng nhập một URL ảnh hợp lệ, THE Frontend SHALL tải ảnh từ URL, hiển thị ảnh và cho phép tiếp tục chọn phương pháp dự đoán.
3. IF người dùng tải lên file không phải ảnh hợp lệ, THEN THE Frontend SHALL hiển thị thông báo lỗi mô tả định dạng file không được hỗ trợ.
4. IF người dùng nhập URL không trả về ảnh hợp lệ, THEN THE Frontend SHALL hiển thị thông báo lỗi mô tả URL không hợp lệ hoặc không thể tải ảnh.

### Yêu cầu 2: Chọn phương pháp dự đoán và nhập tên đối tượng

**User Story:** Là người dùng, tôi muốn chọn một trong 4 phương pháp đếm và nhập tên đối tượng cần đếm, để hệ thống biết dùng model nào và đếm gì.

#### Tiêu chí chấp nhận

1. THE Frontend SHALL hiển thị 4 lựa chọn phương pháp dự đoán: CLIP-Count, Florence-2, Grounding DINO, Grounding DINO + CLIP.
2. THE Frontend SHALL cung cấp ô nhập text để người dùng nhập tên đối tượng cần đếm (ví dụ: "birds", "apples", "people").
3. IF người dùng nhấn nút Predict mà chưa chọn phương pháp hoặc chưa nhập tên đối tượng, THEN THE Frontend SHALL hiển thị thông báo yêu cầu hoàn thành các trường bắt buộc.

### Yêu cầu 3: Gửi request dự đoán qua Backend Gateway

**User Story:** Là người dùng, tôi muốn nhấn nút Predict để gửi yêu cầu đếm đối tượng, để nhận kết quả từ model đã chọn.

#### Tiêu chí chấp nhận

1. WHEN người dùng nhấn nút Predict với ảnh, phương pháp và tên đối tượng hợp lệ, THE Frontend SHALL gửi request chứa ảnh, tên phương pháp và tên đối tượng đến Backend_Gateway.
2. WHEN Backend_Gateway nhận request với phương pháp CLIP-Count, THE Backend_Gateway SHALL chuyển tiếp request đến ClipCount_Service.
3. WHEN Backend_Gateway nhận request với phương pháp Florence-2, THE Backend_Gateway SHALL chuyển tiếp request đến Florence2_Service.
4. WHEN Backend_Gateway nhận request với phương pháp Grounding DINO hoặc Grounding DINO + CLIP, THE Backend_Gateway SHALL chuyển tiếp request đến GDino_Service kèm tham số xác định chế độ (có hoặc không dùng CLIP reranking).
5. IF Backend_Gateway không thể kết nối đến Child Backend tương ứng, THEN THE Backend_Gateway SHALL trả về mã lỗi HTTP 503 kèm thông báo dịch vụ không khả dụng.

### Yêu cầu 4: Inference bằng CLIP-Count

**User Story:** Là người dùng, tôi muốn đếm đối tượng bằng phương pháp CLIP-Count, để nhận kết quả đếm dựa trên density map.

#### Tiêu chí chấp nhận

1. WHEN ClipCount_Service nhận request chứa ảnh và tên đối tượng, THE ClipCount_Service SHALL chạy inference bằng model CLIPCount với sliding window (stride=128) và trả về số lượng dự đoán (float), density heatmap (ảnh overlay) và raw density map.
2. THE ClipCount_Service SHALL sử dụng cấu hình model: fim_depth=4, fim_num_heads=8, use_coop=True, use_vpt=True, coop_width=2, vpt_width=20, vpt_depth=10, backbone='b16', use_fim=False, use_mixed_fim=True.
3. THE ClipCount_Service SHALL resize ảnh đầu vào về kích thước 384 pixel trước khi chạy inference.
4. IF ảnh đầu vào không thể đọc hoặc bị hỏng, THEN THE ClipCount_Service SHALL trả về mã lỗi HTTP 400 kèm thông báo mô tả lỗi.

### Yêu cầu 5: Inference bằng Florence-2

**User Story:** Là người dùng, tôi muốn đếm đối tượng bằng phương pháp Florence-2, để nhận kết quả đếm dựa trên phrase grounding.

#### Tiêu chí chấp nhận

1. WHEN Florence2_Service nhận request chứa ảnh và tên đối tượng, THE Florence2_Service SHALL chạy inference bằng model Florence-2-large với task CAPTION_TO_PHRASE_GROUNDING và trả về danh sách bounding box, nhãn tương ứng, và số lượng đối tượng (bằng số bounding box).
2. THE Florence2_Service SHALL sử dụng cấu hình generate: max_new_tokens=512, early_stopping=False, do_sample=False, num_beams=3.
3. IF ảnh đầu vào không thể đọc hoặc bị hỏng, THEN THE Florence2_Service SHALL trả về mã lỗi HTTP 400 kèm thông báo mô tả lỗi.

### Yêu cầu 6: Inference bằng Grounding DINO

**User Story:** Là người dùng, tôi muốn đếm đối tượng bằng phương pháp Grounding DINO, để nhận kết quả đếm dựa trên object detection với NMS.

#### Tiêu chí chấp nhận

1. WHEN GDino_Service nhận request ở chế độ GDINO-only chứa ảnh và tên đối tượng, THE GDino_Service SHALL chạy detection bằng GroundingDINO (SwinT), áp dụng NMS, và trả về số lượng dự đoán, danh sách bounding box (xyxy pixel), điểm confidence, và thời gian xử lý (ms).
2. THE GDino_Service SHALL sử dụng ngưỡng mặc định: box_threshold=0.23, text_threshold=0.20, nms_iou=0.50.
3. IF ảnh đầu vào không thể đọc hoặc bị hỏng, THEN THE GDino_Service SHALL trả về mã lỗi HTTP 400 kèm thông báo mô tả lỗi.

### Yêu cầu 7: Inference bằng Grounding DINO + CLIP

**User Story:** Là người dùng, tôi muốn đếm đối tượng bằng phương pháp Grounding DINO + CLIP, để nhận kết quả đếm chính xác hơn nhờ lọc false positive bằng CLIP.

#### Tiêu chí chấp nhận

1. WHEN GDino_Service nhận request ở chế độ GDINO+CLIP chứa ảnh và tên đối tượng, THE GDino_Service SHALL chạy detection bằng GroundingDINO, áp dụng NMS, sau đó áp dụng CLIP_Reranking để lọc false positive, và trả về số lượng dự đoán, danh sách bounding box, điểm confidence, thời gian xử lý (ms), và số box bị CLIP loại bỏ (clip_removed).
2. THE GDino_Service SHALL sử dụng CLIP model ViT-B/32 với cấu hình mặc định: clip_margin=0.01, clip_top_k=2, clip_min_sim=0.15.
3. THE GDino_Service SHALL sử dụng distractor map để tạo negative text prompt cho contrastive scoring khi category có trong danh sách distractor.

### Yêu cầu 8: Hiển thị kết quả

**User Story:** Là người dùng, tôi muốn xem kết quả đếm trực quan trên giao diện, để dễ dàng đánh giá độ chính xác của từng phương pháp.

#### Tiêu chí chấp nhận

1. WHEN Frontend nhận kết quả từ phương pháp CLIP-Count, THE Frontend SHALL hiển thị số lượng dự đoán, ảnh gốc, density heatmap overlay, và raw density map.
2. WHEN Frontend nhận kết quả từ phương pháp Florence-2, THE Frontend SHALL hiển thị số lượng dự đoán và ảnh gốc với bounding box được vẽ lên.
3. WHEN Frontend nhận kết quả từ phương pháp Grounding DINO, THE Frontend SHALL hiển thị số lượng dự đoán, ảnh gốc với bounding box và điểm confidence, và thời gian xử lý.
4. WHEN Frontend nhận kết quả từ phương pháp Grounding DINO + CLIP, THE Frontend SHALL hiển thị số lượng dự đoán, ảnh gốc với bounding box và điểm confidence, thời gian xử lý, và số box bị CLIP loại bỏ.
5. WHILE Frontend đang chờ kết quả từ Backend_Gateway, THE Frontend SHALL hiển thị trạng thái loading (spinner hoặc progress bar).

### Yêu cầu 9: Tải và nạp Model Weights khi khởi động

**User Story:** Là quản trị viên hệ thống, tôi muốn mỗi Child Backend tự động tải và nạp model weights khi khởi động, để dịch vụ sẵn sàng phục vụ inference ngay khi chạy.

#### Tiêu chí chấp nhận

1. WHEN ClipCount_Service khởi động, THE ClipCount_Service SHALL kiểm tra sự tồn tại của checkpoint CLIP-Count (clipcount_pretrained.ckpt), tải từ Google Drive (file ID: 17Dj0tjd29lPGOGYEF5IrE8aPClXUjTrR) nếu chưa có, và nạp model vào bộ nhớ trước khi chấp nhận request.
2. WHEN ClipCount_Service khởi động, THE ClipCount_Service SHALL clone repo CLIP-Count từ github.com/songrise/CLIP-Count nếu chưa tồn tại, để có source code model.
3. WHEN Florence2_Service khởi động, THE Florence2_Service SHALL tải model microsoft/Florence-2-large từ HuggingFace (nếu chưa có trong cache) và nạp model vào bộ nhớ trước khi chấp nhận request.
4. WHEN GDino_Service khởi động, THE GDino_Service SHALL kiểm tra sự tồn tại của weights GroundingDINO (groundingdino_swint_ogc.pth), tải từ GitHub releases nếu chưa có, và nạp cả model GroundingDINO và CLIP ViT-B/32 vào bộ nhớ trước khi chấp nhận request.
5. IF quá trình tải hoặc nạp Model_Weights thất bại, THEN THE Child Backend tương ứng SHALL ghi log lỗi chi tiết và dừng khởi động với exit code khác 0.

### Yêu cầu 10: Tách biệt Virtual Environment

**User Story:** Là quản trị viên hệ thống, tôi muốn mỗi Child Backend chạy trong virtual environment riêng, để tránh xung đột thư viện giữa các model.

#### Tiêu chí chấp nhận

1. THE ClipCount_Service SHALL chạy trong virtual environment riêng với dependencies từ requirements_clipcount.txt (bao gồm torch==2.10.0, torchvision==0.25.0, timm==1.0.25, CLIP từ OpenAI).
2. THE Florence2_Service SHALL chạy trong virtual environment riêng với dependencies từ requirements_florence2.txt (bao gồm transformers==4.41.2, peft==0.10.0, flash_attn).
3. THE GDino_Service SHALL chạy trong virtual environment chung cho cả Grounding DINO và Grounding DINO + CLIP với dependencies từ requirements_gdinoclip.txt (bao gồm transformers==4.35.2, tokenizers==0.14.1, groundingdino-py, CLIP từ OpenAI).
4. THE ClipCount_Service, Florence2_Service và GDino_Service SHALL sử dụng 3 virtual environment tách biệt, không chia sẻ thư viện giữa các environment (ngoại trừ GDino_Service phục vụ cả 2 phương pháp GDINO và GDINO+CLIP trong cùng một environment).

### Yêu cầu 11: Xử lý lỗi và timeout

**User Story:** Là người dùng, tôi muốn nhận thông báo lỗi rõ ràng khi có sự cố, để biết nguyên nhân và cách khắc phục.

#### Tiêu chí chấp nhận

1. IF Backend_Gateway không nhận được phản hồi từ Child Backend trong thời gian timeout cấu hình được, THEN THE Backend_Gateway SHALL trả về mã lỗi HTTP 504 kèm thông báo timeout.
2. IF Child Backend trả về lỗi, THEN THE Backend_Gateway SHALL chuyển tiếp mã lỗi và thông báo lỗi từ Child Backend về Frontend.
3. WHEN Frontend nhận được phản hồi lỗi từ Backend_Gateway, THE Frontend SHALL hiển thị thông báo lỗi mô tả vấn đề cho người dùng.
