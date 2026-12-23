# Mục tiêu dự án

**Mục tiêu dài hạn** là tái tạo cấu trúc, kết nối và chức năng của các mạch thần kinh, cùng cách tám chân phối hợp khi nhện di chuyển, sát với *C. salei* nhất trong phạm vi dữ liệu có thể kiểm chứng. Mỗi phần triển khai cần chỉ rõ dữ liệu sinh học làm căn cứ, phần ánh xạ sang robot và phần còn thiếu dữ liệu.

- **Phạm vi hiện tại là thị giác.** Đối chiếu đường mắt chính và mắt phụ của *C. salei* với luồng thị giác đang chạy. Kiểm tra riêng khả năng phát hiện thay đổi, chuyển vùng nhìn chi tiết và giữ dấu vết vật thể. Camera RGB-D gắn cố định vào thân trong bản phần cứng đầu tiên.
- **Bộ não mô phỏng nhện săn mồi, lấy *C. salei* làm loài chính.** Chỗ *C. salei* còn thiếu dữ liệu có thể mượn từ loài nhện khác, ưu tiên nhện săn mồi như *Pardosa* và *Marpissa* hơn nhện giăng lưới. Mỗi phần mượn phải ghi rõ lấy từ loài nào.
- **Quyết định thiết kế thuộc về chủ dự án.** Chủ dự án chọn kiến trúc thần kinh và cách ánh xạ từng mạch. Trợ lý hỗ trợ code, chạy thử, giải thích kết quả và nêu ý kiến khi được hỏi. Các khoảng trống về dữ liệu sinh học cần được ghi rõ trước khi chọn cách triển khai.

## Lộ trình

1. **Vision:** thấy, tự chọn, giữ và bắt lại mục tiêu.
2. **Bộ não:** nhận mục tiêu từ vision rồi quyết định hành động.
3. **Cảm nhận rung ở chân:** giác quan thứ ba, ghi vào cùng bộ nhớ với camera và LiDAR.
4. **Đưa xuống robot thật** tám chân, 24 khớp.

Kết quả của dự án sẽ được viết thành bài báo. Vì vậy mỗi phần cần được kiểm tra trên nhiều cảnh ngẫu nhiên, và số liệu cuối phải lấy từ cảnh chưa dùng khi chỉnh code.
