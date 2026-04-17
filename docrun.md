- Thue may Vast AI, phai dung template
- PyTorch (cuDNN Devel)
- Cuda 12.8
- https://hub.docker.com/r/pytorch/pytorch/
- https://cloud.vast.ai/?ref_id=170803&creator_id=170803&name=PyTorch%20(cuDNN%20Devel)

- 1 RTX 4090

Tự cài thủ công từng môi trường ảo rồi chạy từng service cũng được. chứ để 1 đoạn script chạy all khó fix lỗi.
1. Cài đặt và chạy service cho model clip
- Tạo môi trường ảo: conda create -n clipcount_service python=3.12 -y
- kích hoạt venv
- di chuyển vào folder của model clip: cd ./clipcount_service
- cài thư viện: pip install -r ./requirements.txt
- cài thêm gói: apt-get update && apt-get install libgl1
- chạy service: python main.py

2. Cài đặt và chạy service cho gdino/gdino+clip
- Mở terminal mới (process mới)
- Tạo môi trường ảo: conda create -n gdino_service python=3.12 -y
- di chuyển vào folder của model clip: cd ./gdino_service
- kích hoạt venv
- cài thư viện: pip install -r requirements.txt
- chạy service: python main.py

3. Cài đặt và chạy service cho florence2
- Tạm thời đang lỗi khi cài flash-attn, nhưng mà cách chạy cũng tương tự như 2 cái trên

4. Cài đặt và chạy service backend gateway
- Mở terminal mới (process mới)
- Tạo môi trường ảo: conda create -n backend_gateway python=3.12 -y
- di chuyển vào folder của model clip: cd ./backend_gateway
- kích hoạt venv
- cài thư viện: pip install -r requirements.txt
- chạy service: python main.py

5. Cài đặt và chạy service frontend
- Mở terminal mới (process mới)
- Tạo môi trường ảo: conda create -n frontend python=3.12 -y
- di chuyển vào folder của model clip: cd ./frontend
- kích hoạt venv
- cài thư viện: pip install -r requirements.txt
- chạy service: streamlit run app.py
- Mở link trong terminal lên là có web dùng
