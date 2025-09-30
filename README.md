# wsns_broadcast_gnn
A semi-supervised broadcast scheduling approach using GNN
# 📘 README: Hướng Dẫn Sử Dụng Jupyter Notebook (FFSS-GCN)

Notebook này triển khai thuật toán **Fact-Forcing Self-Supervision (FFSS)** sử dụng mô hình **Graph Convolutional Network (GCN)**. Mục tiêu là dự đoán **Timeslot Truyền Tải (Transmission Timeslot)** cho từng node trong một Mạng Cảm Biến Không Dây (WSN) dựa trên Cây Truyền Tải **Conflict-Free** đã được xây dựng trước.

Mô hình học theo cơ chế Teacher-Student, nơi GCN Student học cách gán nhãn timeslot cho các node chưa có nhãn (tập test) dựa trên việc tự học hỏi và thông tin từ mô hình Teacher.

---

## 1. Cấu Trúc Notebook và Chức Năng Từng Cell

Notebook được phân chia thành các bước logic rõ ràng như sau:

| Cell Block | Mô Tả Chức Năng | Output Chính |
| :--- | :--- | :--- |
| **I. Khởi tạo & Topo** | Định nghĩa các lớp và hàm cơ bản (`Node`, `distance`, `set_seed`). Tạo một topology mạng hợp lệ (luôn connected) và xây dựng Cây BFS thông thường. | `node_list`, đồ thị mạng. |
| **II. Xây dựng Conflict Graph** | Tính toán ma trận liền kề **A** (Communication Graph) và ma trận xung đột **AC_edge** (Conflict Graph) dựa trên các cạnh truyền có hướng (parent $\to$ child) trong Cây BFS thông thường. | Ma trận `A`, `AC_node`, `AC_edge`. |
| **III. Xây dựng Cây Truyền Conflict-Free** | Triển khai thuật toán Greedy ưu tiên để xây dựng Cây Truyền Tải **Conflict-Free** (mỗi timeslot không có xung đột). | `node_list` (cập nhật `parent_conflict_free`, `level_conflict_free`). |
| **IV. Trực quan hóa Cây Conflict-Free** | Vẽ đồ thị Cây Truyền Tải Conflict-Free, hiển thị Timeslot (T) được gán cho mỗi cạnh. | Đồ thị mạng có hướng. |
| **V. Chuẩn bị Dữ liệu (X, y, Mapping)** | Tạo **Đặc trưng X** (features) và **Nhãn y** (timeslot nhận tin: `level_conflict_free`) cho GCN. Ánh xạ nhãn `y` (bao gồm `-1` cho node không nhận tin) sang các chỉ mục lớp liên tục (`y_mapped`). | `X`, `y`, `y_mapped`, `num_classes_for_model`. |
| **VI. Chuẩn hóa và Chia Train/Test** | Chuẩn hóa đặc trưng **X** và tạo **train\_mask / test\_mask** bằng cách đảm bảo mỗi lớp có ít nhất 1 mẫu trong tập huấn luyện (stratified sampling). | `X_tensor_scaled`, `train_mask`, `test_mask`. |
| **VII. Tạo Edge Index & Edge Weight** | Chuyển ma trận liền kề `A` thành `edge_index` và tính `edge_weight` (khoảng cách Euclidean) cho GCN. Tương tự cho Cây Conflict-Free. **(Lưu ý: Cell này và các cell xung quanh được dùng để thử nghiệm các biến thể khác nhau của ma trận liền kề.)** | Các tensor `edge_index`, `edge_weight_...`. |
| **Cell VIII, IX** | tạo các edge_index và edge_weight khác để theo dõi trong quá trình thực hiện nghiên cứu.
| **X. Cài đặt Thư viện PyG** | Cài đặt các thư viện cần thiết (`torch_scatter`, `torch_sparse`, `torch_geometric`). **(Cần chạy lại khi khởi động môi trường mới)** | Thông báo cài đặt. |
| **XI. Định nghĩa Mô hình GCN** | Định nghĩa kiến trúc mô hình **GCNModel** (3 lớp GCN + 2 lớp FC). | Lớp `GCNModel`. |
| **XII. Huấn luyện FFSS (Single Run)** | Triển khai huấn luyện **Teacher-Student (FFSS)** với Teacher Pre-train, vòng lặp FFSS chính và **Early Stopping** để kiểm tra tính năng và lưu model tốt nhất. | Kết quả độ chính xác tốt nhất, file `best_student_model.pth`. |
| **XIII. Huấn luyện FFSS (Multiple Runs - Thay đổi Split & Khởi tạo)** | Lặp lại quá trình huấn luyện **30 lần** với **seed thay đổi** trong mỗi lần chạy, dẫn đến **train/test mask và khởi tạo mô hình đều ngẫu nhiên**. **Mục đích:** Tìm ra cặp mask/trọng số khởi tạo tốt nhất và hiệu suất trung bình tổng quát. | Độ chính xác tốt nhất toàn cục và seed tương ứng. |
| **XIV. Huấn luyện FFSS (Multiple Runs - Cố định Split)** | Lặp lại quá trình huấn luyện **30 lần** trên cùng một **train/test mask cố định** (được chọn từ seed tốt nhất của Cell XIII), trong khi **khởi tạo mô hình thay đổi** ngẫu nhiên. **Mục đích:** Đánh giá **độ ổn định** của thuật toán đối với sự thay đổi của trọng số khởi tạo. | Kết quả **trung bình** và **độ lệch chuẩn** ($\mu \pm \sigma$) của độ chính xác Test. |

Lưu ý: Kết quả ở cell XII chỉ để kiểm tra logic huấn luyện, nên theo dõi kết quả ở cell XIII và cell XIV.
---

## 2. Hướng Dẫn Sử Dụng


1.  **Chạy Cell I đến XI:** Thực hiện việc tạo topology, xây dựng cây, chuẩn bị dữ liệu và định nghĩa mô hình.
2.  **Chạy Cell XII:** Chạy thử nghiệm đơn để kiểm tra chức năng Early Stopping.
3.  **Chạy Cell XIII và XIV:** Thực hiện thí nghiệm lặp lại 30 lần để có kết quả thống kê. **Đây là các bước quan trọng nhất để đánh giá hiệu năng thuật toán.**

### Lưu ý Quan Trọng Về Chạy Lại Mã

* **Thay đổi `num_node` (Cell I):** Cần **chạy lại toàn bộ notebook** (từ Cell I đến cuối) để tái tạo lại topology mạng và cây Conflict-Free.
* **Thay đổi `N_train`, `hidden_dim`, `fc_dim`:** Chỉ cần **chạy lại các cell từ Cell XI (Định nghĩa Mô hình GCN) trở đi** để áp dụng tham số mới vào mô hình và quá trình huấn luyện.

---

## 3. Các Tham Số Cấu Hình Chính

Bạn có thể tinh chỉnh các tham số sau trong các Cell tương ứng để thay đổi kịch bản thử nghiệm:

| Tham số | Cell Block | Mô tả | Giá trị Mặc định (Tham khảo) |
| :--- | :--- | :--- | :--- |
| `num_node` | I | Số lượng node trong mạng. | 100 |
| `comm_range` | I | Bán kính truyền thông. | 20 |
| `hidden_dim` | XI | Số chiều ẩn trong GCN. | 64 |
| `fc_dim` | XI | Số chiều ẩn trong lớp Fully Connected. | 64 |
| `ffss_iterations` | XIII, XIV | Số vòng lặp Fact-Forcing Self-Supervision. | 1000 |
| `teacher_lr` | XIII, XIV | Learning rate cho Teacher Model. | 0.01 |
| `student_lr` | XIII, XIV | Learning rate cho Student Model. | 0.01 |
| `alpha_ff` | XIII, XIV | Hệ số điều chỉnh Loss Consistency (mất mát nhất quán) trong FFSS. | 0.3 |
| `N_train` | VI, XIII, XIV | Kích thước tập huấn luyện. | Tùy chỉnh (ví dụ: 150) |
| `NUM_RUNS` | XIII, XIV | Số lần chạy lặp lại để lấy kết quả thống kê. | 30 |

### Ví dụ về Thay đổi Tham số

Nếu muốn kiểm tra với tỉ lệ **train/test = 50/50** và `num_node = 100`:
1.  Giữ nguyên `num_node = 100` trong **Cell I**.
2.  Chỉnh sửa **Cell VI** (Chuẩn hóa và Chia Train/Test) để thiết lập `N_train = 50`.
3.  Sau đó, chạy lại các cell từ **Cell XI** (Định nghĩa Mô hình GCN) trở đi.

Nếu muốn thay đổi fc_dim, hidden_dim:
1. Chỉnh sửa trong cell XI fc_dim, hidden_dim
2. Chạy lại cell từ cell XI.