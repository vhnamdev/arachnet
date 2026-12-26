# Tiến độ dự án

Cập nhật: 26/12/2026

| Phần | Trạng thái |
|---|---|
| **Vision** | Đã chạy cả chuỗi trong mô phỏng: tự chọn mục tiêu, giữ qua che khuất, bắt lại |
| **Bộ não** | Đang làm trên nhánh `brain`. Xong lõi 512 nơ-ron, phần nối vision vào não và phần đổi nơ-ron đi xuống thành lệnh đi. Đã có sân tập 2D, luật học riêng và PPO để so. Não nhận thêm cảm giác từ chân. Học được bài quay, giữ khoảng cách và né vật to, bài săn đạt khoảng 68%, bài tìm mồi đã mất dấu đạt khoảng 100%. Chưa chạy cả vòng trên robot |
| **Vận động** | Có nguyên mẫu CPG, quỹ đạo chân và IK chạy trong MuJoCo |
| **Cảm nhận rung ở chân** | Ý tưởng, làm sau vision |
| **Robot thật** | Chưa bắt đầu |

## Kết quả vision mới nhất

Đo trên cảnh mới, không dùng khi chỉnh code. Vision tự chọn mục tiêu, không cần mô phỏng chỉ định.

| Bài thử | Kết quả |
|---|---|
| Chọn đúng một vật đang động | **160/160** cảnh |
| Không chọn gì khi mọi vật đứng yên | **40/40** cảnh |
| Bắt lại mục tiêu sau khi bị che lâu | **143/160** cảnh |
| Bắt lại mục tiêu sau khi robot quay đi rồi quay lại | **78/80** cảnh |

## Giới hạn đã biết

- **Hai vật giống hệt nhau:** đúng 5/40 cảnh, sai 1/40, còn lại báo "chưa chắc".
- **Vật nhái hẹp hơn mục tiêu:** đúng 32/40 cảnh.
- **Chưa bật trong vòng tự hành:** bộ nhớ chung và tự chọn mục tiêu đang là tùy chọn.
- **Mới thử trong mô phỏng** với vật đơn giản. Phần lớn bài thử dùng tư thế robot chính xác.
- **Mức khớp với mạch thật của *C. salei*** chưa được đối chiếu.

## Việc tiếp theo

Tìm xem lệnh "đứng yên" bị mất ở đâu trong não, vì bài né vật to và bài săn đều kẹt ở lúc quyết định dừng. Sau đó đo lần cuối trên seed và cảnh mới.

## Phần đã đóng băng

Chốt ngày 26/12/2026. Thiết kế của các phần này giữ nguyên, não vẫn học bình thường. Muốn đổi thì phải bàn lại trước, và phải đo lại mọi baseline.

| Phần | Lý do | Điều được giữ |
|---|---|---|
| **Mắt và cảm giác chân** | Im khi không có tín hiệu nên không báo mồi giả | [Cách mã hóa](interfaces/sensory.py), đầu vào không học ngưỡng riêng |
| **Thể vòng cung** | Bài tìm mồi đạt khoảng 100% | [Dây nối và độ mạnh của la bàn](core/connectivity.py), không học |
| **Cách tập quay** | Quay chậm 0,7 lần vẫn tìm đúng mồi 91% | Tốc độ quay thay đổi và mức dừng 7° trong [sân tập](training/arena.py) |
| **Luật học** | Ổn định giữa các lượt học | [Luật học riêng](training/trace_rl.py) và cách dạy năm bài |

**Còn mở:** nhóm chọn hành động, nhóm ra lệnh đi xuống và số nơ-ron của não.

[Bài kiểm tra](tests/test_frozen_parts.py) báo lỗi khi la bàn, cách mã hóa giác quan, cách tập quay hoặc các hằng số của luật học bị đổi.

## Lõi bộ não

| Phần | Nội dung |
|---|---|
| [Dây nối](core/connectivity.py) | 8 vùng, 13 đường nối giữa và trong các vùng, mỗi đường ghi rõ có căn cứ ở *C. salei* hay là giả định. Đổi cỡ não bằng `size`. Có bản đối chứng nối ngẫu nhiên |
| [Nơ-ron](core/neuron.py) | Tín hiệu liên tục từ 0 đến 1, có rò theo thời gian. Hằng số thời gian là siêu tham số chỉnh tay |
| [Khớp nối](core/synapse.py) | Độ mạnh được huấn luyện, hai nửa trái phải dùng chung |
| [Mạng](core/network.py) | Ghép các phần trên và chạy theo bước 20 ms |

**Thể nấm:** mỗi bên có 56 tế bào nhỏ gom vào 16 nơ-ron đầu ra. Chỉ nhóm đầu ra nối sang vùng khác và sang bên kia.

**Cảm giác từ chân:** mỗi bên có 8 nơ-ron nhận tốc độ đi và tốc độ xoay hiện tại, không nhận góc đã xoay. Chúng nối vào thể nấm và thể vòng cung, theo Babu và Barth (1984). Cách mã hóa và sai số 10% là giả định.

**Thể vòng cung là một la bàn bẩm sinh:** 16 cột, mỗi cột canh một hướng 22,5°. Tín hiệu từ mắt đặt một "ngọn đồi" hoạt động vào đúng cột theo hướng mồi, và ngọn đồi còn lại sau khi mồi khuất. Trong mỗi cột, hai trên sáu nơ-ron mỗi bên nghe tốc độ xoay từ chân và đẩy ngọn đồi sang cột kế bên, nên nó vẫn chỉ đúng chỗ mồi khi robot xoay (góc = tốc độ xoay × thời gian). Độ mạnh được [chỉnh sẵn một lần](experiments/compass/compass_fit.py) chỉ để bám hướng, không dùng điểm thưởng hay bài tập nào, rồi giữ cố định. Não chỉ học cách đọc nó. Mạch này mượn từ ruồi giấm, **chưa ai chứng minh ở nhện**, nên bài báo phải ghi là giả định và là phần có sẵn, không phải học được.

**Giác quan im khi không có tín hiệu:** nơ-ron đầu vào của mắt và chân không được học ngưỡng riêng. Trước đây chúng học thành tự sáng trong bóng tối và báo mồi giả.

**Đầu ra:** mỗi bên có 8 nơ-ron đi xuống, [chia đều](interfaces/motor.py) thành bốn nhóm: tiến, lùi, rẽ, đứng lại. Nhóm rẽ ở nửa trái ra lệnh rẽ trái, ở nửa phải ra lệnh rẽ phải. Nhóm hoạt động mạnh nhất quyết định lệnh, tất cả im thì robot đứng yên. Cách chia này là giả định, chưa có số liệu của nhện. Trong MuJoCo, robot tiến, lùi, rẽ trái và rẽ phải đúng theo mức hoạt động đặt sẵn.

Bản 512 nơ-ron có **13.928** độ mạnh, trong đó **8.408** được học và phần còn lại là la bàn bẩm sinh. [Bài thử học](experiments/brain_learning.py) dùng tín hiệu nhân tạo, yêu cầu nhớ bên và loại tín hiệu 0,4 giây sau khi tắt. Trên 1.000 mẫu mới, cấu trúc nhện đạt **100%** và **100%** ở seed 0 và 1, nối ngẫu nhiên đạt **100%** và **77,1%** (đoán bừa 12,5%). Số này đo trước khi có cảm giác từ chân và la bàn. Hai seed là quá ít để kết luận cấu trúc nào tốt hơn.

Số nơ-ron từng vùng, hằng số thời gian, tỉ lệ 56/16, luật cột gần và xa, cách mã hóa đầu ra, vị trí khối chọn hành động và sự ức chế giữa các hành động đều là giả định.

## Nối vision vào não

[Bộ mã hóa](interfaces/sensory.py) đổi từng vật trong bộ nhớ chung thành tín hiệu nơ-ron theo hướng. Vùng chuyển động nhận tốc độ, tốc độ lại gần, gần hay xa và bề rộng ở mọi hướng. Vùng chi tiết chỉ nhận mục tiêu đang nằm trong khung hình, gồm độ chắc chắn, độ nghi ngờ, gần hay xa và bề rộng.

[Luật hành động](core/action_rules.py) dùng làm nhãn huấn luyện, xét theo thứ tự từ trên xuống:

| Điều kiện | Hành động |
|---|---|
| Lao về phía robot từ 0,25 m/s, hoặc rộng hơn 30 cm | Tránh |
| Ngoài khung hình, độ chắc chắn dưới 0,5, hoặc chưa đo được bề rộng | Quay lại nhìn |
| Xa hơn 0,6 m | Tiến tới |
| Từ 0,6 m trở lại | Đứng rình |

Các ngưỡng là lựa chọn thiết kế, chưa có số liệu của *C. salei*.

Trên 20 cảnh MuJoCo ngẫu nhiên (seed **30000–30019**, 395 khung, LiDAR nhiễu 1 cm, tư thế robot chính xác), sai số trung vị so với giá trị thật là 0,2° về hướng, 4,6 cm về khoảng cách, 0,005 m/s về tốc độ và 2,6 cm về bề rộng. Hành động suy từ số đo trùng với hành động suy từ giá trị thật ở **395/395** khung. Các cảnh này chỉ gặp "tiến tới" và "quay lại nhìn", chưa có cảnh cho "đứng rình" và "tránh". Trạng thái trong khung hình và độ chắc chắn lấy từ vision ở cả hai phía. [Bài đo](experiments/brain_inputs.py)

**Giới hạn:** vật ngoài khung hình mà camera chưa từng thấy và không phải mục tiêu thì chưa được đưa vào não.

## Huấn luyện não

[Sân tập 2D](training/arena.py) có một robot và một vật nhỏ. Tốc độ đi (12,5 cm/s) và rẽ (23,5°/s) đo từ robot MuJoCo. Mỗi 0,2 giây não chọn một lệnh. Có năm bài, dạy lần lượt, và khi học bài mới thì ôn xen kẽ các bài cũ. Bài nào còn yếu thì được tập nhiều hơn. Ở chặng cuối, bước học nhỏ dần còn một phần mười. Mọi cách học đều được dạy như vậy:

1. **Quay:** đưa vật vào tầm camera và giữ ở đó.
2. **Khoảng cách:** vật quá gần thì lùi, vừa tầm thì đứng yên, xa thì đi tới.
3. **Né vật to:** vật rộng thì lùi ra xa, vật nhỏ thì lại gần rồi đứng rình. Vật nhỏ mà quá gần thì lùi, giống bài khoảng cách. Bề rộng và khoảng cách là giả định.
4. **Tìm mồi đã mất dấu:** mồi lệch 45 đến 150°, hiện ra 1 giây rồi biến mất. Não phải xoay về đúng hướng đó, lệch không quá 15°, rồi dừng. Quay ra xa mồi bị trừ điểm. Khi tập, mỗi lượt robot quay nhanh chậm khác nhau (0,65 đến 1,2 lần tốc độ đo được) và chỉ được trả điểm dừng khi lệch dưới 7°. Khi chấm vẫn dùng tốc độ thường và mức 15°.
5. **Săn:** tiến lại vật nhỏ đang đi 2 đến 5 cm/s, rồi đứng rình trong vòng 60 cm.

Phần thưởng và phạt có sáu loại, giống nhau cho mọi cách học: điểm của bài, chạm vào vật, đổi lệnh, quay đúng phía, để mất vật và đứng không khi vật còn xa.

[Luật học riêng](training/trace_rl.py) chỉnh mỗi đường nối theo dấu vết × bất ngờ × lỗi × độ tỉnh táo, ngay trong lúc chơi. Lời nhắn về lệnh đã chọn đi ngược qua các nơ-ron và ngược cả thời gian, qua hai lệnh gần nhất (0,4 giây). Nơ-ron rò chậm nên điều nó nghe trước đó vẫn còn ảnh hưởng tới lệnh bây giờ. Cách này tương đương lan truyền ngược qua thời gian cắt ngắn ở hai lệnh, thêm một độ dốc nhỏ cho nơ-ron đang im. Lỗi được chấm hai tầng: vùng sai từ 8/10 trở lên bị phạt đủ mức, rồi từng nơ-ron trong vùng bị phạt theo bình phương lỗi của nó. Vùng đúng vẫn được chỉnh bằng 0,3 mức đó. Não chỉ hài lòng khi đạt điểm tối đa. Khi còn thiếu điểm mà kết quả cứ lặp lại, não chán và thử nhiều lệnh hiếm hơn. Lời nhắn đi ngược theo đúng độ mạnh đường nối và đi ngược thời gian đều là giả định.

Bản **tự lắng** (`settles=True`, đang là tùy chọn) nhớ riêng điểm thường gặp của từng bài. Bài nào đã tốt thì não chỉnh nhẹ tay ở bài đó.

[Bài so sánh](experiments/brain_rl.py) cho luật riêng và [PPO](training/ppo.py) dạy cùng một não 512 nơ-ron, cùng số lượt chơi, cùng 8 lần chỉnh mỗi 64 lượt và cùng phần thưởng. Tham số chỉnh trên seed 0–9, chấm trên seed não 50–59 và 1.000 cảnh. Các cảnh chấm này cũng đã được dùng khi chọn bản nháp, nên số liệu cho bài báo cần chấm lại trên cảnh mới. Các bảng ghi trung vị / trung bình / thấp nhất của 10 seed.

**Các bảng dưới đây đo trước khi lời nhắn đi ngược thời gian** và trước khi phần đoán điểm thưởng đọc toàn bộ não. Trên 12 seed thử nghiệm (6–17), hai thay đổi này đưa bài săn từ khoảng 52% lên 56,5% rồi 60,5%. Lần thay đổi sau tăng 4,0 điểm (khoảng tin cậy 95%: 1,1 đến 6,9). Khi não chỉ được hài lòng lúc đạt điểm tối đa thay vì ở mức 50 đến 75%, bài săn lên tiếp 66,2%, tăng 5,6 điểm (3,7 đến 7,5), cả 12 seed đều tăng. Số liệu cho bài báo sẽ đo lại trên seed và cảnh mới.

**Bài khoảng cách từng có lỗi và đã sửa.** Trước đây vật quá gần luôn lao tới, còn vật ở khoảng cách đẹp gần như đứng yên, nên não trả lời theo tốc độ mà không cần đọc khoảng cách. Giờ hai loại có cùng dải tốc độ. Bảng này đo trên bài đã sửa, 12 seed thử nghiệm (6–17), trung bình / thấp nhất. GRU đã được chỉnh tham số, não ArachNet chưa chỉnh theo bài mới.

| | Quay | Khoảng cách | Săn |
| --- | --- | --- | --- |
| ArachNet, nối kiểu nhện | 99,6 / 98,9% | 82,8 / 77,9% | **67,8 / 65,2%** |
| ArachNet, nối ngẫu nhiên toàn não | 99,7 / 99,4% | **88,1 / 83,9%** | 65,5 / 60,5% |
| GRU dạy bằng PPO | 97,3 / 93,0% | 85,2 / 78,8% | 64,2 / 59,0% |

Ở bài săn, nối kiểu nhện hơn GRU 3,6 điểm (khoảng tin cậy 95%: 1,6 đến 5,6) và hơn nối ngẫu nhiên 2,3 điểm (0,5 đến 4,1). Ở bài khoảng cách, nối kiểu nhện kém nối ngẫu nhiên 5,3 điểm (2,8 đến 7,7), còn so với GRU thì chưa phân biệt được.

**Khoảng cách an toàn.** Bài khoảng cách giờ theo luật mới: khi vật đã tới quá gần, lùi vẫn đúng cho tới 50 cm rồi mới đứng yên. Trước đó phải ngừng lùi đúng ở 40 cm. Luật được đổi sau khi đã thấy nối kiểu nhện thua ở mốc 40 cm, và nó dễ hơn cho mọi cách, nên bài báo phải ghi cả hai cách chấm. Bảng này dạy lại từ đầu với luật mới, cùng 12 seed thử nghiệm (6–17), trung bình / thấp nhất.

| | Quay | Khoảng cách | Săn |
| --- | --- | --- | --- |
| ArachNet, nối kiểu nhện | 99,7 / 99,3% | 96,4 / 94,3% | 66,1 / 63,5% |
| ArachNet, nối ngẫu nhiên toàn não | 99,8 / 99,7% | 97,1 / 94,7% | 66,2 / 62,6% |
| GRU dạy bằng PPO | 98,2 / 94,8% | 91,8 / 83,1% | 65,8 / 59,1% |

Nối kiểu nhện hơn GRU 4,5 điểm ở bài khoảng cách (khoảng tin cậy 95%: 2,1 đến 7,0). So với nối ngẫu nhiên thì không phân biệt được ở bài nào: khoảng cách -0,8 (-1,8 đến 0,2), săn 0,0 (-1,7 đến 1,7). Mức hơn 2,3 điểm ở bài săn trong bảng trước không lặp lại. Nếu chấm chính các não này ở mốc 40 cm cũ (cảnh 31337), nối kiểu nhện được 85,8% và nối ngẫu nhiên 90,6%.

**Năm bài, kết quả mới nhất.** Cả ba loại học 36.864 lượt ở chặng cuối, bước học nhỏ dần, trung bình của ba lần chấm cuối, 12 seed thử nghiệm (6–17), mỗi seed chạy hai lần với may rủi khác nhau. Đây là số lúc phát triển, chưa phải số cho bài báo.

| | Quay | Khoảng cách | Né vật to | Tìm mồi mất dấu | Săn | Trung bình |
| --- | --- | --- | --- | --- | --- | --- |
| **ArachNet hiện tại**, thêm cách tập quay mới | 99,0% | 96,5% | 90,1% | **100%** | 67,5% | **90,6%** |
| ArachNet, giác quan im và la bàn | 99,1% | 96,1% | 88,6% | 99,4% | 67,5% | 90,1% |
| Như dòng trên, nối ngẫu nhiên nhưng giữ la bàn | 98,7% | 93,7% | 87,9% | 99,7% | 66,5% | 89,3% |
| ArachNet, chỉ giác quan im | 99,0% | 95,5% | 87,6% | 86,1% | 66,6% | 87,0% |
| ArachNet trước đó, nối kiểu nhện | 99,2% | 96,2% | 88,3% | 67,7% | 67,1% | 83,7% |
| ArachNet trước đó, nối ngẫu nhiên toàn não | 99,4% | 95,8% | 85,3% | 40,2% | 66,3% | 77,4% |
| GRU dạy bằng PPO | 97,3% | 91,8% | 81,7% | 70,2% | 64,3% | 81,1% |

So với bản trước đó, bản có giác quan im và la bàn hơn 6,5 điểm trung bình (khoảng tin cậy 95%: 4,7 đến 8,2) và 31,7 điểm ở bài tìm mồi (23,3 đến 40,0). Bốn bài còn lại không khác rõ. Trong 24 lượt học, lượt thấp nhất ở bài tìm mồi đạt 96%. Tắt cảm giác từ chân lúc chấm thì điểm bài này còn khoảng 12%.

**Phần hơn đến từ la bàn, chưa thấy ở các đường nối khác.** Nối ngẫu nhiên nhưng giữ nguyên la bàn chỉ kém 0,8 điểm (-0,1 đến 1,8), chưa phân biệt được. Riêng bài khoảng cách, nối kiểu nhện hơn 2,4 điểm (0,4 đến 4,3). GRU không có la bàn có sẵn, bài báo phải ghi rõ. GRU và nối ngẫu nhiên trong bảng chưa học theo cách tập quay mới, nên chưa so được với dòng đầu.

**Quay khác tốc độ thường.** Điểm tìm mồi khi robot quay ở tốc độ khác hoặc bị kẹt 1,2 giây, trung bình hai lượt học:

| Tốc độ quay | 0,7 lần | 0,85 lần | 1,0 lần | 1,2 lần | Bị kẹt |
| --- | --- | --- | --- | --- | --- |
| Trước khi đổi cách tập | 10,4% | 63,9% | 99,5% | 99,4% | 54,2% |
| Cách tập mới | 91,1% | 99,9% | 100% | 85,2% | 89,8% |

Trước đây não dừng khi còn lệch khoảng 19°, vì tập xong là được trả điểm ngay từ 15°. Dải tốc độ này nằm trong dải đã tập, còn việc bị kẹt thì não chưa từng tập. **Điểm yếu còn lại** là quay nhanh 1,2 lần, chưa rõ nguyên nhân.

Hai điều trong bài học đã được sửa sau khi thấy kết quả cũ, nên bài báo phải ghi rõ: bài tìm mồi trước đây trả điểm cho việc quay qua quay lại, và bài né vật to từng dạy ngược với bài khoảng cách khi mồi ở quá gần.

**Dây nào làm nên khác biệt.** Khi học 12.288 lượt với bước học đều, xáo riêng từng đường nối trong não nhện rồi dạy lại từ đầu, điểm tìm mồi (48,7% khi nguyên vẹn) thay đổi như sau. Bốn đường được thử, chưa hiệu chỉnh cho việc thử nhiều lần. Các đường khác nối đầy đủ nên xáo cũng không đổi gì.

| Đường bị xáo | Thay đổi | Khoảng tin cậy 95% |
| --- | --- | --- |
| Mắt chuyển động → thể vòng cung | -14,0 | -25,8 đến -2,2 |
| Bên trong thể vòng cung | -10,6 | -17,4 đến -3,9 |
| Mắt chi tiết → thể vòng cung | -7,3 | -15,2 đến 0,6 |
| Bên trong vùng chọn hành động | +2,6 | -8,1 đến 13,3 |

**Năm bài với cảm giác từ chân, đo trước các thay đổi trên.** Cùng 12 seed thử nghiệm (6–17), trung bình của các lần chấm từ 8.192 lượt, bước học 0,0015.

| | Quay | Khoảng cách | Né vật to | Tìm mồi mất dấu | Săn |
| --- | --- | --- | --- | --- | --- |
| ArachNet, nối kiểu nhện | 99,1% | 95,3% | 82,1% | 24,0% | 66,5% |
| ArachNet, nối ngẫu nhiên toàn não | 99,7% | 93,6% | 81,3% | 18,7% | 67,9% |

Trung bình năm bài, nối kiểu nhện hơn 1,2 điểm (khoảng tin cậy 95%: -0,9 đến 3,4), chưa phân biệt được. Bài tìm mồi hơn 5,3 điểm (-2,9 đến 15,3). Xoay cùng một góc cho mọi con mồi đã được tối đa khoảng 29%.

Khi chỉ học bài quay và bài tìm mồi, nối kiểu nhện đạt 42,1%, nối ngẫu nhiên 18,0% (hơn 24,0 điểm, 17,0 đến 31,5, cả 12 seed) và GRU 34,0%. Bước học của nối kiểu nhện và GRU được chọn trên seed 6–11. Khi tắt cảm giác từ chân, nối kiểu nhện đạt 0% (mới thử 1 seed).

### Bài quay và bài gần/xa

Sau 12.288 lượt dạy trộn. Cột "Đạt cả hai" là số seed có từ 85% ở cả hai bài sau 3.072 / 6.144 / 9.216 / 12.288 lượt.

| Cách | Bài quay | Bài gần/xa | Đạt cả hai (trên 10) |
|---|---|---|---|
| **Luật riêng, tự lắng** | 98,7 / 97,4 / 88,0% | 99,2 / 98,1 / 93,2% | **7 / 10 / 10 / 10** |
| Luật riêng | 91,5 / 86,0 / 52,2% | 99,0 / 94,1 / 50,7% | 4 / 6 / 7 / 7 |
| Luật riêng, không chấm lỗi | 98,0 / 94,6 / 82,1% | 95,9 / 70,6 / 0,0% | 2 / 6 / 5 / 4 |
| PPO | 98,6 / 87,7 / 10,4% | 100 / 99,4 / 95,6% | 0 / 5 / 8 / 8 |
| Chưa dạy | 27,1 / 31,1 / 9,4% | 49,3 / 31,1 / 0,0% | 0 |

Luật riêng hay tụt điểm vì các bài dùng chung một mức "điểm thường gặp". Đổi bài làm điểm nhảy, não tưởng có chuyện mới nên luôn chỉnh mạnh và làm hỏng bài đã thuộc. Trên 8 seed thử nghiệm, bản tự lắng giảm số lần tụt từ 18 xuống 2. [Số liệu](experiments/results/brain_rl_near_far.csv)

### Bài săn

Sau 6.144 lượt cho mỗi bài trước và 12.288 lượt bài săn. Luật viết tay đạt khoảng 76 đến 79% khi đọc khoảng cách nhiễu như não.

| Cách | Bài săn | Bài quay | Bài gần/xa | Còn giữ cả hai bài cũ |
|---|---|---|---|---|
| Luật riêng, tự lắng | 47,7 / 46,0 / 29,9% | 99,4 / 98,8 / 96,5% | 98,2 / 98,0 / 94,8% | 10/10 |
| PPO | 50,4 / 41,1 / 0,0% | 90,9 / 92,0 / 79,9% | 99,7 / 91,0 / 49,1% | 7/10 |
| Chưa dạy | 0,2 / 1,3 / 0,0% | 27,1 / 31,1 / 9,4% | 49,3 / 31,1 / 0,0% | 0/10 |

Hai cách học ngang nhau ở bài săn: chênh trung bình 4,9 điểm nghiêng về luật riêng, p = 0,52. PPO có 2 seed hỏng (0% và 11%), luật riêng không có seed nào dưới 29%. [Số liệu](experiments/results/brain_rl_hunt.csv)

Phân tích trên 6 não thử nghiệm (seed 0–5), mỗi não 300 đến 1.000 cảnh:

- **Dừng ngay trên vạch 60 cm.** 34 đến 62% số lượt hỏng kết thúc trong khoảng 5 cm quanh vạch. Nới vạch chấm thành 65 cm thì điểm tăng 5 đến 15 điểm.
- **Không biết lùi.** Vật tự đi vào sát robot mà não không lùi. Nơ-ron "lùi" gần như im hẳn và lệnh lùi được thử dưới 1% số lần. Bỏ lệnh lùi khỏi luật viết tay làm nó mất 10 điểm.
- **Tín hiệu gần/xa đổi từ từ quanh vạch.** Cho nơ-ron gần/xa đổi vai trong khoảng 4 cm thay vì 10 cm thì trung bình tăng từ 46% lên 52%. 5/6 seed tăng 5 đến 16 điểm, một seed học chậm hẳn và giảm 17 điểm.
- **Không phải nguyên nhân chính:** bỏ nhiễu khoảng cách (3 seed), làm yếu mạch thể vòng cung (6 seed) và tăng lên 1.024 nơ-ron đều không giúp rõ rệt.

### Nối dây kiểu nhện so với nối dây ngẫu nhiên

Cùng số đường nối, cùng dấu và cùng độ mạnh ban đầu. "Xáo trong vùng" giữ đường nối giữa các vùng và chỉ xáo bên trong. "Xáo toàn não" bỏ cả sơ đồ vùng. Bài quay dạy riêng 3.072 lượt bằng luật riêng, hai bài sau 12.288 lượt bằng bản tự lắng.

| Nối dây | Chỉ dạy bài quay | Gần/xa, đạt cả hai bài | Bài săn |
|---|---|---|---|
| Kiểu nhện | 96,7 / 96,0 / 90,1% | 10/10 | 47,7 / 46,0 / 29,9% |
| Xáo trong vùng | 99,5 / 98,9 / 96,0% | 10/10 | 50,4 / 47,8 / 35,4% |
| Xáo toàn não | 99,5 / 98,5 / 95,9% | 10/10 | 41,4 / 38,6 / 7,0% |

**Chưa chứng minh được nối dây kiểu nhện có ích.** Ở bài quay, nó kém bản xáo trong vùng trên 8/10 seed. Ở bài săn, nó hơn bản xáo toàn não 7,4 điểm (p = 0,20) và ngang bản xáo trong vùng (p = 0,71). [Số liệu bài quay](experiments/results/brain_rl_turning.csv)

Lý do thua ở bài quay nằm ở mạch nối giữa các cột của thể vòng cung, đo trên seed 0–9. Độ mạnh của mạch này đặt tay và quá lớn, nên não giữ hướng cũ quá lâu. Khi vật nhảy sang phía bên kia, não mất 1,56 giây mới đổi chiều quay, so với 0,46 giây khi chỉ xáo mạch này. Giữ nguyên cách nối và giảm độ mạnh còn một phần tư thì bài quay lên 99,7 / 99,2 / 96,0%. Bản này chưa đưa vào não và chưa làm bài săn khá hơn.

# Chi tiết

File ghi bằng `chữ thế này` thay cho liên kết là file chưa đưa vào git. Bảng kết quả xếp theo quá trình phát triển, nên dòng cũ có thể mô tả bản đã được thay thế.

## Hạ tầng MuJoCo và các thử nghiệm đã có

Các vòng CPG, IK, phản hồi chân, chọn hướng và Arcuate Body dưới đây là hạ tầng hoặc nguyên mẫu đã chạy để thử nghiệm. Kết quả của chúng mô tả ứng xử trong từng cảnh MuJoCo. Kiến trúc phần não và mô hình vận động theo *C. salei* vẫn thuộc phần thiết kế của chủ dự án.

```mermaid
flowchart TD
    SIM["MuJoCo · robot 8 chân, 24 khớp"] --> S["MuJoCoVisionSensors · RGB-D, LiDAR 360°, tư thế camera"]
    S -->|"RGB-D + tư thế camera"| M["MotionDetector · căn ảnh rồi đo thay đổi"]
    S -->|"RGB"| P["PrimaryVision · cắt vùng chú ý và tạo embedding"]
    M -->|"Gợi ý vùng chú ý"| MEM["AttentionMemory · lưu và xác nhận lại mục tiêu"]
    MEM -->|"Gợi ý vùng chú ý"| P
    S -->|"Depth"| D["DepthEncoder · khoảng cách trái, giữa, phải"]
    S -->|"LiDAR"| L["SecondaryVision · khoảng cách 8 hướng"]
    P --> V["VisualIntergration · gom kết quả"]
    M --> V
    D --> V
    L --> V
    V -->|"Khoảng cách depth và LiDAR"| A["DirectionSelector · tiến, rẽ, lùi, dừng"]
    V -->|"Điểm RGB-D trong hệ thân"| B["Spatial attention · hướng và số đo LiDAR cùng cung"]
    B -.->|"Bài thử Arcuate Body"| AB["Tám cung · hướng chú ý và lệnh di chuyển"]
    AB -.-> C
    AB -.->|"Hướng sắp rẽ · vùng cắt riêng"| P
    A --> C["LegController · CPG → quỹ đạo → hiệu chỉnh tiếp xúc → IK"]
    SIM -->|"Lực tiếp xúc của 8 chân"| C
    C -->|"24 góc khớp mục tiêu"| SIM
```

1. Vòng tự hành (`simulation/autonomous_navigation.py`) lấy quan sát cảm biến mỗi **0,2 giây**. [Bộ đọc cảm biến](simulation/vision_sensors.py) lấy ảnh BGR, depth đã căn với ảnh màu, scan 360° và tư thế camera từ cùng trạng thái MuJoCo.
2. [VisualIntergration](nervous_system/optic_neuroplis/visual_integration.py) điều phối các nhánh. MotionDetector căn ảnh theo tư thế camera và depth, rồi tìm vùng thay đổi trong phần trùng lấp. [AttentionMemory](nervous_system/optic_neuroplis/attention_memory.py) lấy một gợi ý chuyển động làm dấu vết ban đầu, lưu ngoại hình và vị trí RGB-D, rồi xác nhận lại dấu vết qua các khung hình. PrimaryVision dùng Laplacian khi thiếu gợi ý phù hợp.
3. [DirectionSelector](nervous_system/arcuate_body/direction_selector.py) chọn lệnh từ khoảng cách depth và LiDAR. Vòng tự hành giữ lệnh này đến lần quan sát tiếp theo.
4. [LegController](nervous_system/subesophageal_ganglion/leg_controller.py) cập nhật mục tiêu ở mỗi bước vật lý **2 ms**. CPG tạo pha, quỹ đạo đổi pha thành tọa độ chân, phản xạ tiếp xúc hạ chân đang chống nếu chưa chạm đất, và IK đổi tọa độ đã hiệu chỉnh thành góc khớp. Lực tiếp xúc ở bước vật lý tiếp theo đóng vòng phản hồi.

[Bước chiếu không gian](nervous_system/arcuate_body/spatial_projection.py) xuất thêm `spatial_attention` khi có hiệu chuẩn camera theo thân. Kết quả giữ riêng vị trí và khoảng cách ngang từ RGB-D với khoảng cách LiDAR gần nhất trong cùng cung. Trong bài thử vật cố định, khi thân xoay trái **27°**, hướng chú ý chuyển từ cung `front_left` sang `front`.

Arcuate Body (`nervous_system/arcuate_body/arcuate_body.py`) có hai nhóm hoạt động theo tám cung, một nhóm cho hướng chú ý và một nhóm cho ý định di chuyển. Tín hiệu chú ý có thể giữ một cung bên trái hoạt động dù số đo LiDAR loại cung đó khỏi các hướng có thể đi. Bài thử riêng nối đầu ra di chuyển với LegController. Vòng tự hành gốc vẫn dùng DirectionSelector làm đối chứng.

## Kết quả đã kiểm tra

| Bài thử MuJoCo | Kết quả |
|---|---|
| **Tránh một vật cản trong sân phẳng, 15 giây** | Robot tự rẽ, đi tiếp và vượt vật cản với **0 bước chạm vật cản hoặc tường**. Vị trí cuối theo trục tiến là **1,547 m**. Đối chứng ép đi thẳng chạm vật cản và kết thúc ở khoảng **0,668 m** theo trục tiến. |
| **Tiến trên địa hình gồ ghề, 8 giây** | Bật phản hồi tiếp xúc đi được **0,880 m** so với **0,743 m** khi tắt. Tỷ lệ mẫu chân đang ở pha chống nhưng thiếu tiếp xúc là **28,75%** so với **40,45%**. |
| **Chuyển chú ý với ba cảnh, 8 khung mỗi cảnh** | Khi vật di chuyển và camera đứng yên, bù quay giữ kết quả **8/8** khung hướng chú ý đúng vật. Khi camera quay tại chỗ và vật đứng yên, số khung chuyển chú ý nhầm giảm từ **8/8 xuống 0/8**. Khi cả hai chuyển động trong cùng cảnh thử, số khung hướng chú ý đúng vật tăng từ **0/8 lên 8/8**. |
| **Robot xoay quanh tâm thân, camera lệch tâm** | Bù quay giảm số khung chuyển chú ý nhầm từ **8/8 xuống 5/8**. Camera còn bị dịch vị trí khi thân xoay, nên kết quả này là động lực cho bước thử căn ảnh bằng depth. |
| **Bù quay so với căn RGB-D, ba cảnh mới** | Khi camera quay và dịch vị trí trước vật tĩnh, số khung chuyển chú ý nhầm giảm từ **7/8 xuống 0/8**. Với vật di chuyển, cả hai chế độ hướng chú ý đúng **8/8** khi camera đứng yên và **8/8** khi camera cũng di chuyển trong cảnh thử. |
| **Đi theo đường cong qua cảnh nhiều lớp che khuất** | Trên cùng 20 khung cảnh tĩnh, căn RGB-D giảm chuyển chú ý nhầm từ **9/20 xuống 0/20** so với chỉ bù quay. Với mục tiêu động, tâm chú ý do nhánh chuyển động dẫn tới đúng mục tiêu ở **2/11** khung còn thấy rõ một phần, so với **0/11** khi chỉ bù quay. [Bài thử che khuất](experiments/motion_occlusion.py) |
| **Bộ nhớ chú ý trong cùng bài che khuất** | Bản có điểm tin cậy bắt lại **3/3** lần, so với **1/3** khi tắt bộ nhớ. Độ trễ là **0,4 s**, **0,2 s** và **0,2 s**. Số khung có gợi ý bám nhầm giảm từ **1 xuống 0**. Cả hai chế độ đều dùng căn RGB-D. |
| **Giữ danh tính với vật gây nhiễu gần giống** | Hai chế độ đều chọn đúng mục tiêu trước khi bị che. Trong 20 khung sau khung khởi tạo, bật bộ nhớ tăng số khung chọn đúng từ **1 lên 7**, đồng thời tăng số khung chọn nhầm sang vật gây nhiễu từ **1 lên 12**. Đặc trưng màu và độ sâu hiện tại chưa đủ để duy trì danh tính khi hai vật giống nhau. [Bài thử danh tính](experiments/attention_identity.py) |
| **Thêm dấu hiệu quỹ đạo trong cùng bài danh tính** | Với cùng dữ liệu, bộ nhớ màu và độ sâu có **12/20** khung bám nhầm. Thêm kiểm tra hướng chuyển động trong tọa độ thế giới giảm xuống **0/20**. Số khung chọn đúng thay đổi từ **7 xuống 6**, vì mạch từ chối các quan sát còn mơ hồ. |
| **Thêm hướng vân bề mặt** | Trong cảnh bổ sung vạch dọc trên mục tiêu và vạch ngang trên vật gây nhiễu, các bộ theo dõi được khởi tạo cùng một điểm trên mục tiêu. Trong 18 khung kế tiếp, thêm vân vào màu và depth giảm bám nhầm từ **11 xuống 0**, giữ **5 khung chọn đúng**. Cảnh hai vật trơn giữ kết quả cũ vì không có vân rõ để so. |
| **Tìm lại mục tiêu bằng vân sau che khuất** | Trên đúng 18 khung cảnh hai vật có vân, mở rộng vùng tìm và chỉ chấp nhận ứng viên có vân khớp chặt giúp tăng số khung chọn đúng từ **5 lên 9**, giữ **0 khung bám nhầm** và giảm số khung không chọn từ **13 xuống 9**. |
| **Hai vật giống vân đi cắt ngang** | Trong 18 khung sau khởi tạo, bản trước và bản tìm lại bằng vân đều **chọn đúng 8, bám nhầm 9, không chọn 1**. Dấu vết chuyển sang vật gần hơn khi mục tiêu bị che hoàn toàn. Chế độ tìm lại chưa giải quyết được trường hợp phép khớp thường vẫn nhận nhầm vật khác. |
| **Giữ ID qua che khuất trong cùng cảnh cắt ngang** | Mục tiêu giữ ID qua khung **11–12** ở trạng thái bị che và được xác nhận lại ở khung **13**. Bản có ID **chọn đúng 16, bám nhầm 0, không chọn 2** trên cùng 18 khung. |
| **Hai vật giống nhau, che lâu và đổi chiều** | Camera đứng yên. Mục tiêu đổi chiều khi bị che hoàn toàn trong các khung **6–16**. Trong 23 khung chấm điểm, bản cũ **đúng 3, nhầm 20, không chọn 0**. Bản có ID **đúng 3, nhầm 10, không chọn 10**. ID gốc hết hạn ở khung **14**, trước khi vật xuất hiện lại ở khung **17**. Sau khi giữ ID lâu hơn lúc depth còn thấy vật che: **đúng 11, nhầm 0, không chọn 12**, bắt lại đúng ID gốc ở khung **18**. [Bài thử danh tính](experiments/attention_identity.py) |
| **160 cảnh ngẫu nhiên, hai vật giống nhau** | Seed **1000–1159**, đổi ngẫu nhiên thời gian che, tốc độ, hướng, độ sâu, camera đứng yên hoặc robot đang đi. Kết thúc cảnh trên đúng mục tiêu: không ID **28/160**, có ID **47/160**, giữ ID lâu hơn **86/160** (KTC 95%: **46–61%**). Tỷ lệ khung bám nhầm trung bình ± SD: **43,7 ± 36,1%**, **18,9 ± 26,4%**, **13,4 ± 25,9%**. Bản giữ ID lâu hơn đúng **37/40** khi che 1–5 khung, **30/40** khi 6–11, **18/40** khi 12–16 và **1/40** khi 17–24. Mục tiêu được khởi tạo một lần từ nhãn mô phỏng ở khung 2, và vật che được đặt trên đường nhìn tới mục tiêu trong lúc che. [Bài thử ngẫu nhiên](experiments/random_occlusion.py), số liệu từng cảnh (`experiments/results/random_occlusion.csv`) |
| **LiDAR theo dõi vị trí bằng đặc trưng chung với camera** | Camera chỉ trao vị trí và bề rộng của mục tiêu ở khung 2. LiDAR theo dõi tiếp bằng vị trí, vận tốc, bề rộng và giữ vật bị che theo vật đang che nó. Mã được chỉnh trên seed **1000–1159** và **51000–51079**, rồi chạy một lần trên seed mới **5000–5159** và **55000–55079**. Khi bị che, kết thúc đúng mục tiêu: bộ nhớ camera **93/160**, LiDAR **159/160** với nhiễu 0 và 1 cm, **147/160** với nhiễu 2 cm. Khi robot quay đi rồi quay lại: **0/80**, **78/80** và **69/80**. LiDAR không kết thúc trên vật nhiễu ở cảnh nào. Tư thế robot lấy chính xác từ mô phỏng, chuyển động quay được đặt trực tiếp, và chưa thử vật khác xuất hiện từ sau vật che. Luồng vision dùng bộ theo dõi này qua bộ nhớ chung tùy chọn ở dưới. [Bộ theo dõi](nervous_system/optic_neuroplis/shape_tracks.py), [bài thử](experiments/lidar_tracking.py), số liệu từng cảnh (`experiments/results/lidar_tracking.csv`) |
| **LiDAR khi vị trí robot bị trôi** | Cùng 240 cảnh seed **5000–5159** và **55000–55079**, nhiễu LiDAR 1 cm. Kết thúc đúng mục tiêu: **236/240** khi không trôi, **237**, **237**, **236** và **231/240** khi sai số odometry là 2%, 5%, 10% và 20% mỗi bước chuyển động. Ở mức 20%, cảnh robot quay có sai số hướng lớn nhất trung vị **27,3°** và đúng **72/80**. [Bài thử](experiments/lidar_stress.py), số liệu (`experiments/results/lidar_drift.csv`) |
| **Vật khác ló ra từ sau vật che** | Seed **70000–70039**, camera đứng yên, tấm che rộng 34–46 cm. LiDAR kết thúc đúng **38/40** khi không có vật khác, nhưng chỉ **1/40** khi vật ló ra trước có cùng bề rộng và **1/40** khi vật đó hẹp hơn (8 cm so với 15 cm). Bộ theo dõi nhận vật đầu tiên ló ra cạnh tấm che và chưa kiểm tra bề rộng. [Bài thử](experiments/lidar_stress.py), số liệu (`experiments/results/lidar_decoy.csv`) |
| **Bộ nhớ chung camera và LiDAR** | Camera giữ màu, vân và độ tự tin danh tính. LiDAR giữ vị trí xung quanh và không được tăng độ tự tin danh tính. Vật ló ra chỉ là ứng viên cho đến khi camera xác nhận. Chỉnh trên seed **1000–1159**, **51000–51079**, **70000–70039**, rồi chạy một lần trên seed mới **9000–9159**, **59000–59079**, **80000–80039**, nhiễu LiDAR 1 cm. Kết thúc đúng mục tiêu theo thứ tự camera / LiDAR / bộ nhớ chung: bị che **86 / 159 / 153 trên 160**; robot quay đi **0 / 79 / 72 trên 80**; không có vật khác ló ra **0 / 40 / 37 trên 40**; vật ló ra khác màu **0 / 0 / 37**, khác vân **4 / 0 / 37**, hẹp hơn **0 / 0 / 35**, giống hệt **0 / 0 / 7**. Trừ cảnh giống hệt, bộ nhớ chung không kết thúc trên vật nhiễu ở cảnh nào trong 400 cảnh; với vật giống hệt, nó kết thúc sai **6/40** và không chọn **27/40**. Năm loại cảnh vật ló ra dùng chung 40 seed. Mục tiêu được mô phỏng chỉ định ở khung 2 và tư thế robot là chính xác. Tính năng này là tùy chọn, chưa bật trong vòng tự hành. [Bộ nhớ chung](nervous_system/optic_neuroplis/shared_memory.py), [bài thử](experiments/shared_memory.py), số liệu (`experiments/results/shared_memory.csv`) |
| **Tự chọn mục tiêu theo chuyển động** | Có 2–4 vật hình trụ quanh robot, vật động đi 1,2–3 cm mỗi khung (0,2 giây). Seed mới **12000–12199**, mỗi cảnh chạy ở ba điều kiện: LiDAR nhiễu 1 cm, nhiễu 2 cm, và odometry sai 10% với nhiễu 1 cm. Ở cả ba điều kiện, bộ nhớ chung chọn một vật đang động làm mục tiêu đầu tiên trong **160/160** cảnh có vật động, giữ đến cuối **159/160**, và không chọn gì trong **40/40** cảnh mọi vật đứng yên. Thời gian chọn trung vị 5–5,5 khung (1,0–1,1 giây), lâu nhất 18 khung. Cách cũ theo thay đổi ảnh chọn đúng **57**, **57** và **59/160**, không chọn vật đứng yên lần nào. Sai số hướng cần nhìn khi mục tiêu ngoài khung hình: trung vị **0,2°**, lớn nhất **3,5°** (trung vị từng lượt). Bài thử chưa chấm việc chọn vật nào tốt hơn khi có hai vật cùng động, và chưa ghép với cảnh mục tiêu bị che lâu. Bật bằng `select_moving=True`, chưa bật trong vòng tự hành. [Bài thử](experiments/target_selection.py), [số liệu](experiments/results/target_selection.csv) |
| **Cả chuỗi: tự chọn, bị che, bắt lại** | Bộ nhớ chung sau khi sửa cách so khớp, chạy một lần trên seed mới **21000–21159**, **71000–71079**, **90000–90039**. Khi mô phỏng chỉ định mục tiêu, 400 cảnh không có vật giống hệt kết thúc đúng **377** (bản trước **372** trên cùng cảnh, 5 cảnh được sửa, 0 cảnh hỏng), không chọn **23**, sai **0**. Khi vision tự chọn: ở 160 cảnh mục tiêu bị tấm che che lâu (không có vật khác, khác màu, khác vân, hẹp hơn; dùng chung 40 seed), nhìn đúng mục tiêu ở cuối **143/160**, nhớ đúng vị trí (sai dưới 10 cm) **151/160**; ở 80 cảnh robot quay đi, **78/80** cho cả hai. Ở 160 cảnh hai vật che nhau, vision chọn vật phía trước trong **154** cảnh nên vật được chọn không bị che; nhớ đúng vị trí **156/160**, và một cảnh kết thúc trên vật sai. Với vật giống hệt: đúng **5**, sai **1**, không chọn **34** trên 40. Các dòng về bộ nhớ chung ở trên đo bằng bản trước khi sửa. [Bài thử](experiments/shared_memory.py), [số liệu](experiments/results/shared_memory_chain.csv) |
| **Arcuate Body, vật động bên trái và lối trái bị chắn** | Cả hai chế độ nhìn thấy vật ở `front_left` và chọn rẽ phải lúc đầu. Trong lượt thử 15 giây, Arcuate Body có **0 bước chạm rào hoặc tường**, còn DirectionSelector có **3.254 bước vật lý có chạm**. Bài thử Arcuate Body (`experiments/arcuate_avoidance.py`) |
| **Tách tác động của tích lũy qua thời gian** | Giữ nguyên điểm đầu vào, kết nối giữa các cung và điều kiện khoảng trống. Bản giữ trạng thái rẽ đến **2,4 s** và có **0 bước chạm**. Bản tính cân bằng độc lập từng khung tiến từ **1,4 s** và có **3.292 bước vật lý có chạm**. Trên cùng khung ở **1,4 s**, điểm cung trước/phải là **0,362/0,746** khi giữ trạng thái và **0,828/0,808** khi tắt. |
| **Phản hồi nhìn theo hướng sắp rẽ** | Giữ tích lũy bật ở cả hai lượt. Phản hồi tạo **13 vùng cắt dẫn hướng** trước lệnh rẽ. Tâm vùng nhìn đang dùng nằm trên vật ở **0/3** khung còn thấy vật, so với **2/3** khi tắt phản hồi. Vùng chú ý theo vật vẫn đúng **2/3** và bộ nhớ còn dấu vết trong **7 khung** ở cả hai lượt. Lệnh đi và số bước chạm rào giống nhau. |
| **Xác nhận bằng depth khi LiDAR bỏ sót vật thấp** | Có hay không có khối cao **11,5 cm**, cả **360 tia LiDAR** ở tư thế ban đầu giống nhau. Arcuate Body đề xuất rẽ phải ở cả hai lượt. Khi bật xác nhận, depth phát hiện vật ở **0,529 m** trong hành lang nhìn trước và đổi sang trái, với **0** bước chạm so với **3.913** bước chạm vật thấp khi tắt. Bài thử dùng mặt sàn phẳng và đo né va chạm. |
| **Tới đích sau vật cản thấp** | Cùng sân MuJoCo, đích tọa độ thế giới **(1,30; 0,00) m**, bán kính đến đích **0,18 m**. Cả hai lượt dùng tư thế MuJoCo để quy đổi hướng đích. Tắt xác nhận RGB-D tới đích sau **18,328 s** với **1.429** bước chạm vật thấp. Bật xác nhận tới đích sau **18,938 s** với **0** bước chạm vật cản hoặc tường. |

Các số liệu trên dùng mô hình robot và cảnh thử cụ thể. Chúng ghi nhận kết quả kỹ thuật của các nguyên mẫu. Phần đối chiếu với hệ thần kinh và dáng đi thực của *C. salei* vẫn cần dữ liệu sinh học tương ứng.

Bộ nhớ bỏ dấu vết khi điểm tin cậy xuống dưới **0,22** hoặc mất dấu đủ lâu. Trong bản trước khi có ID, điểm tin cậy vẫn nằm trong **0,948–1,000** ở các khung bám nhầm. Bản hiện tại dùng thêm depth để nhận biết che khuất và lưu riêng các ứng viên cạnh tranh.

## Chạy lại

```bash
arachenv/bin/python -m pytest tests
MUJOCO_GL=egl OMP_NUM_THREADS=1 arachenv/bin/python -m experiments.brain_inputs
arachenv/bin/python -m experiments.brain_learning
arachenv/bin/python -m experiments.brain_learning --shuffled
# Mỗi lệnh ghi một phần của file kết quả: bảng gốc ghép các lượt chạy khác --wiring và --methods.
arachenv/bin/python -m experiments.brain_rl --wiring spider random_inside random --methods arachnet untrained --csv experiments/results/brain_rl_turning.csv
arachenv/bin/python -m experiments.brain_rl --lesson near_far --batches 192 --methods arachnet arachnet_settles arachnet_not_judged ppo untrained --csv experiments/results/brain_rl_near_far.csv
arachenv/bin/python -m experiments.brain_rl --lesson hunt --earlier-batches 96 --batches 192 --wiring spider random_inside random --methods arachnet_settles --csv experiments/results/brain_rl_hunt.csv
MUJOCO_GL=egl OMP_NUM_THREADS=2 arachenv/bin/python -m simulation.autonomous_navigation --seconds 15
MUJOCO_GL=egl OMP_NUM_THREADS=2 arachenv/bin/python -m experiments.motion_occlusion
MUJOCO_GL=egl OMP_NUM_THREADS=2 arachenv/bin/python -m experiments.motion_occlusion --attention-memory
MUJOCO_GL=egl OMP_NUM_THREADS=2 arachenv/bin/python -m experiments.attention_identity
MUJOCO_GL=egl OMP_NUM_THREADS=2 arachenv/bin/python -m experiments.attention_identity --textured
MUJOCO_GL=egl OMP_NUM_THREADS=2 arachenv/bin/python -m experiments.attention_identity --crossing
MUJOCO_GL=egl OMP_NUM_THREADS=2 arachenv/bin/python -m experiments.attention_identity --long-occlusion
MUJOCO_GL=egl OMP_NUM_THREADS=1 arachenv/bin/python -m experiments.random_occlusion --csv experiments/results/random_occlusion.csv
MUJOCO_GL=egl OMP_NUM_THREADS=1 arachenv/bin/python -m experiments.lidar_tracking --seed 5000 --csv experiments/results/lidar_tracking.csv
MUJOCO_GL=egl OMP_NUM_THREADS=1 arachenv/bin/python -m experiments.lidar_stress --per-cell 0 --turning 0 --csv experiments/results/lidar_decoy.csv
MUJOCO_GL=egl OMP_NUM_THREADS=1 arachenv/bin/python -m experiments.lidar_stress --decoy-scenes 0 --csv experiments/results/lidar_drift.csv
MUJOCO_GL=egl OMP_NUM_THREADS=1 arachenv/bin/python -m experiments.shared_memory --csv experiments/results/shared_memory.csv
MUJOCO_GL=egl OMP_NUM_THREADS=1 arachenv/bin/python -m experiments.shared_memory --seed 21000 --decoy-seed 90000 --csv experiments/results/shared_memory_chain.csv
MUJOCO_GL=egl OMP_NUM_THREADS=1 arachenv/bin/python -m experiments.target_selection --csv experiments/results/target_selection.csv
MUJOCO_GL=egl OMP_NUM_THREADS=2 arachenv/bin/python -m experiments.arcuate_avoidance
MUJOCO_GL=egl OMP_NUM_THREADS=2 arachenv/bin/python -m experiments.arcuate_avoidance --temporal-ablation
MUJOCO_GL=egl OMP_NUM_THREADS=2 arachenv/bin/python -m experiments.arcuate_avoidance --gaze-ablation
MUJOCO_GL=egl OMP_NUM_THREADS=2 arachenv/bin/python -m experiments.low_obstacle_confirmation
MUJOCO_GL=egl OMP_NUM_THREADS=2 arachenv/bin/python -m experiments.low_obstacle_confirmation --goal
arachenv/bin/python -m simulation.octopod --terrain rough --action forward --seconds 8
arachenv/bin/python -m simulation.octopod --terrain rough --action forward --seconds 8 --no-contact-feedback
```
