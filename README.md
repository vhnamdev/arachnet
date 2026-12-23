# ArachNet

ArachNet là dự án tái tạo **cấu trúc hệ thần kinh và cách vận động của nhện *Cupiennius salei*** trên robot tám chân, 24 bậc tự do. Hệ thống được phát triển và kiểm tra trong MuJoCo trước khi đưa xuống robot thật.

## Vision hoạt động thế nào

Hai loại cảm biến chia việc theo cách tương ứng với hai nhóm mắt của nhện, và ghi vào cùng một bộ nhớ.

| Ở nhện | Ở robot | Nhiệm vụ |
|---|---|---|
| Mắt chính | Camera RGB-D | Nhìn chi tiết và xác nhận danh tính vật |
| Mắt phụ | LiDAR 360° | Theo dõi vị trí và chuyển động xung quanh |

Đây là phép tương ứng về chức năng. LiDAR đo khoảng cách, còn mắt phụ của nhện thu ánh sáng.

```mermaid
flowchart LR
    CAM["Camera RGB-D"] --> M["MotionDetector · phát hiện thay đổi"]
    LIDAR["LiDAR 360°"] --> T["ShapeTracks · vị trí và vận tốc"]
    CAM -->|"màu, vân"| MEM["SharedVisionMemory · chọn, giữ và bắt lại mục tiêu"]
    M --> MEM
    T --> MEM
    MEM -->|"vùng cần nhìn"| P["PrimaryVision · mã hóa chi tiết"]
    MEM -->|"vị trí, hướng cần quay"| OUT["Đầu ra vision"]
    P --> OUT
```

Bộ nhớ chung là tùy chọn của `VisualIntergration`. Tự chọn mục tiêu được bật bằng `SharedVisionMemory(..., select_moving=True)`.

## Cấu trúc thư mục

| Thư mục | Nội dung |
|---|---|
| `nervous_system/optic_neuroplis` | Vision |
| `nervous_system/arcuate_body` | Chiếu không gian và chọn hướng |
| `nervous_system/subesophageal_ganglion` | Nhịp bước, quỹ đạo chân và động học ngược |
| `simulation` | Robot tám chân và cảm biến trong MuJoCo |
| `experiments` | Các bài thử và số liệu |

## Cài đặt

```bash
python3 -m venv arachenv
arachenv/bin/pip install -r requirements.txt
```

## Chạy thử

Tự chọn mục tiêu theo chuyển động:

```bash
MUJOCO_GL=egl OMP_NUM_THREADS=1 arachenv/bin/python -m experiments.target_selection
```

Giữ và bắt lại mục tiêu qua che khuất:

```bash
MUJOCO_GL=egl OMP_NUM_THREADS=1 arachenv/bin/python -m experiments.shared_memory
```

Mỗi bài thử chạy tối đa 3 tiến trình, mỗi tiến trình có thể cần khoảng 1 GB RAM. Đổi bằng `--workers`.

## Tài liệu

- [Mục tiêu dự án](PROJECT_GOAL.md)
- [Tiến độ và kết quả](PROJECT_STATUS.md)
