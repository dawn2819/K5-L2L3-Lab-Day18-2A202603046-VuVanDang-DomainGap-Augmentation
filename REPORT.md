# Báo cáo Day 18

Mã số: 2A202603046
Link fork GitHub: https://github.com/dawn2819/K5-L2L3-Lab-Day18-2A202603046-VuVanDang-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân Windows, CPU (13th Gen Intel Core i5-1335U)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Sau khi rà nhãn thủ công hai tập ảnh thật bằng `offline/label_test.html` và `offline/label_train.html` rồi chạy `python scripts/lab.py labels`, kết quả xuất ra ở `results/test_labels.jpg` và `results/train_labels.jpg` như sau:

- Tập `test_real` (24 ảnh, lưu tại `results/test_labels.xml`): **92 `car`**, **25 `person`** — so với nhãn gán sẵn: **giữ nguyên 112, chỉnh 3, thêm 2, xóa 28**.
- Tập `real_train` (30 ảnh, lưu tại `results/train_labels.xml`): **128 `car`**, **13 `person`** — so với nhãn gán sẵn: **giữ nguyên 139, chỉnh 0, thêm 2, xóa 38**.

Các lỗi phổ biến của bộ nhãn YOLO26x gán sẵn gồm: (1) gán nhầm phần phản chiếu viền nắp ca-pô của xe đang chạy ở mép dưới khung hình (`ytl=266..271`) thành `car` trên nhiều ảnh train như `r045.jpg`, `r047.jpg`, `r050.jpg`, `r054.jpg`, `r061.jpg`, `r068.jpg` (đều đã xóa ở tập train; riêng `test_real` khi soát lại `results/test_labels.jpg` vẫn còn sót 2 khung mép dưới ở `r019.jpg` và `r030.jpg`); (2) gán nhầm người đi xe đạp thành `person` ở `r011.jpg` (2 box bên lề phải), `r014.jpg`, `r031.jpg`, `r034.jpg`; (3) gán dư khung xe quá nhỏ/nhòe sát biên dưới ngưỡng ở `r029.jpg` và `r068.jpg`; (4) bỏ sót người đi bộ đứng gần nhau hoặc ở vùng tối nên phải thêm 2 box `person` ở `r027.jpg` và 2 box `person` ở `r058.jpg`, đồng thời chỉnh lại biên box ở `r026.jpg`, `r028.jpg` và `r031.jpg`.

Trường hợp khó quyết định khi rà là các xe đỗ từ xa bị thân cây hoặc xe phía trước che khuất một phần và có kích thước sát ngưỡng 12×12 px (như các xe ở góc xa bên trái trong `r028.jpg` và `r068.jpg`), cũng như người đi bộ đứng dưới bóng cây tối dễ lẫn với cột/biển báo (như bên lề phải `r027.jpg`) hoặc xe tải thùng như ở `r011.jpg` (giữ là `car` theo quy tắc, phân biệt với xe buýt).

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 51.4

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 49.4 | 70.4 | 28.3 | 80.4 |
| synth_only | 48.6 | 55.5 | 41.7 | 100.0 |

Model `synth_only` đạt **100.0** AP50 trên 24 ảnh kiểm tra mô phỏng (`test_synth`) nhưng chỉ đạt **48.6** AP50 trên `test_real`, tạo ra domain gap lên tới **51.4 điểm AP50** (với Recall rất thấp **35.0%** dù Precision đạt **85.4%**). Ngược lại, `real_only` đạt **70.4** ở lớp `car` nhưng lớp `person` chỉ đạt **28.3** do `real_train` chỉ có 13 mẫu `person` kích thước nhỏ (18–46 px): quan sát `results/real_only_misses.jpg` cho thấy `real_only` bỏ sót hoàn toàn hai người đi bộ kích thước lớn ngay trên vạch sang đường ở `r024.jpg`.

Trong `results/synth_only_misses.jpg`, `synth_only` bỏ sót hàng loạt ô tô đỗ xa và người đi bộ trong bóng tối ở `r028.jpg`, bỏ sót xe tải thùng trắng (`car`) cùng các xe nhỏ phía sau ở `r011.jpg`, và bỏ sót toàn bộ các xe lẫn người đi bộ hai bên vùng tối ở `r032.jpg` (chỉ bắt được 1 xe giữa đường). Nguyên nhân chính của sự chênh lệch domain là: (1) ảnh thật có độ tương phản mạnh giữa trời sáng gắt và bóng râm cây cối cùng nhiều chi tiết rối (cây, biển báo, phản xạ kính lái), trong khi ảnh CARLA có mặt đường phẳng mịn và một nửa tập là ban đêm/mưa/sương mù (`night=1`, `rain=1`, `fog=1`); (2) người đi bộ trong `synth` thường lớn và đứng gần camera (trung vị cao 70 px so với 25 px ở `real_train`), đồng thời nhiều ảnh CARLA bị xe buýt không gán nhãn chắn ngang khung hình (`m001.jpg`, `train-s-03-0011.jpg`).

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

1. **`thu1` (`real=1`, `synth.count=200`, không aug — 30+200+0):**
   - *Giả thuyết:* Trộn thêm 200 ảnh synthetic sẽ bổ sung đa dạng mẫu `person` cho `real_only` để tăng AP50 trên ảnh thật.
   - *Kết quả:* AP50 thật tăng từ **49.4** lên **56.8** (`car` 68.6, `person` tăng vọt từ 28.3 lên **45.1**; Recall 60.7, Precision 74.0; AP50 synth 100.0).
   - *Quan sát & quyết định:* Nhìn `results/thu1_misses.jpg`, model đã phát hiện được hai người đi bộ lớn ở `r024.jpg`, nhưng `car` giảm nhẹ (`70.4 -> 68.6`) vì 200 ảnh synthetic (trong `results/thu1_batch.jpg` có nhiều ảnh đêm/sương mù và xe buýt) áp đảo 30 ảnh thật theo tỉ lệ gần 7:1. Lượt sau giảm `synth.count` xuống 100.

2. **`thu2` (`real=1`, `synth.count=100`, không aug — 30+100+0):**
   - *Giả thuyết:* Giảm số lượng synthetic từ 200 xuống 100 sẽ giúp tín hiệu từ ảnh thật không bị lấn át, kéo AP50 `car` lên lại.
   - *Kết quả:* AP50 thật tăng lên **58.0** (`car` tăng mạnh lên **75.8**, `person` 40.1; Recall 65.0, Precision 73.8; AP50 synth 99.8).
   - *Quan sát & quyết định:* Trên `results/thu2_misses.jpg`, các xe ở `r015.jpg` và `r019.jpg` được bắt tốt hơn hẳn, nhưng `person` giảm từ 45.1 xuống 40.1 khi giảm một nửa ảnh synthetic và `results/thu2_batch.jpg` vẫn còn nhiều ảnh đêm/xe buýt CARLA (`train-s-03-0009.jpg` có box `car` mảnh kẹp dưới gầm xe buýt). Lượt sau giữ cấu hình `thu2` và chỉ bật `fliplr=0.5`.

3. **`thu3` (Augmentation đơn giản riêng: `thu2` + `augment.fliplr=0.5` — 30+100+0):**
   - *Giả thuyết:* Lật ngang ngẫu nhiên giúp nhân đôi biến thiên hướng di chuyển/góc đứng của người đi bộ và xe trên cả hai miền dữ liệu.
   - *Kết quả:* AP50 thật đạt **58.2** (`car` 70.8, `person` tăng trở lại lên **45.7**; Recall 64.1, Precision 72.8; AP50 synth 100.0).
   - *Quan sát & quyết định:* Trong `results/thu3_batch.jpg`, ảnh và box lật ngang khớp chính xác (chữ trên xe buýt lật ngược), nhưng `results/thu3_misses.jpg` vẫn sót người đi bộ nhỏ dưới bóng râm (`r015.jpg`, `r027.jpg`, `r028.jpg`). Cần lọc bỏ ảnh synthetic đêm/lỗi và tăng tỉ lệ ảnh thật kết hợp biến đổi kích thước/ánh sáng.

4. **`thu4` (Lọc synthetic sạch + `real=3` + augmentation đơn giản `fliplr=0.5, scale=0.4, translate=0.1, hsv_s=0.3, hsv_v=0.3` — 90+90+0):**
   - *Cách lọc synthetic:* Đặt `night=0` và `min_car=1` để loại bỏ ảnh ban đêm và ảnh trống không có ô tô; đồng thời lập `experiments/synth_exclude.txt` loại 37 ảnh lỗi (31 ảnh có box `car` mảnh cao < 12 px hoặc tỉ lệ rộng/cao > 3.5 bị che sau xe buýt như `train-s-03-0009.jpg`, `train-s-03-0011.jpg`, `m045.jpg`, và 6 ảnh ban ngày còn lại có xe buýt CARLA lớn chắn khung hình như `train-s-03-0015.jpg`, `val-s-03-0005.jpg`). Trong 91 ảnh ban ngày sạch còn lại, lấy **90 ảnh** trộn với `real=3` (90 lượt ảnh thật).
   - *Giả thuyết:* Cân bằng 50/50 ảnh thật với ảnh CARLA ban ngày sạch kèm biến đổi độ sáng/màu sắc và `scale=0.4` sẽ thu hẹp domain gap cả về màu sắc lẫn kích thước.
   - *Kết quả:* AP50 thật đạt **56.8** (`car` 71.0, `person` 42.5; Recall 59.8, Precision 72.2; AP50 synth 97.7).
   - *Quan sát & quyết định:* Kiểm tra `results/thu4_batch.jpg` cho thấy nguyên nhân tụt điểm là `scale=0.4` thu nhỏ ảnh quá mạnh (`train-s-03-0010.jpg`, `mix-s-04-0025.jpg`, `r069.jpg`), biến các xe vốn đã nhỏ trên ảnh thật thành kích thước dưới ~10 px rất khó học. Lượt sau giảm `scale` xuống `0.15` và chuyển sang augmentation nâng cao.

5. **`thu5` (Augmentation nâng cao: `style="fda"`, `paste_car=3`, `paste_person=3`, `blur/noise/jpeg/brightness/contrast/saturation` trên `apply_to="all"`, kèm `mosaic=0.5, mixup=0.1` — 90+90+120):**
   - *Giả thuyết:* Chuyển biên độ tần số thấp (FDA) từ `real_train`, dán thêm vật thể nhỏ từ `data/objects/` và ghép `mosaic=0.5` giúp đồng nhất tông màu thật–mô phỏng và tăng số lượng người/xe ở thang kích thước thật.
   - *Kết quả:* AP50 thật đạt **56.9** (`car` 73.2, `person` 40.6; Recall 61.5, Precision giảm còn 68.6; AP50 synth 100.0).
   - *Quan sát & quyết định:* Quan sát `results/thu5_augmented.jpg` và `results/thu5_batch.jpg` phát hiện FDA tạo các vệt loang màu hồng/xanh và quầng tối bất thường quanh đường chân trời (do bầu trời sáng gắt của ảnh thật), đồng thời làm vật thể dán bị mờ tối; kết quả trong `results/thu5_misses.jpg` (`r032.jpg`) cho thấy Recall `person` đạt mức cao nhất lúc đó (48.0%) nhưng số báo động giả tăng vọt lên 16 FP (model nhầm cột đèn/thùng rác tối thành `person`, kéo Precision `person` xuống 42.9%). Lượt sau cần **bỏ FDA**, chỉ dán vật thể sắc nét lên nền ảnh thật, tăng `imgsz=640` và mở khóa backbone (`freeze=0`).

6. **`thu6` (Cấu hình tổng hợp: bỏ FDA, `real=2`, 90 ảnh synth lọc sạch, `offline` chỉ `apply_to="real"` với `paste_person=2, paste_car=1`, `blur=0.3`, `mosaic=0.4`, `mixup=0.1`, `scale=0.1`, `fliplr=0.5`, `imgsz=640`, `freeze=0`, `iterations=480` — 60+90+30):**
   - *Giả thuyết:* Loại bỏ nhiễu màu của FDA, giữ vật thể dán sắc nét trên 30 ảnh thật để bổ sung mẫu `person` đa dạng trên bối cảnh đường phố thật, kết hợp độ phân giải `imgsz=640` và mở khóa backbone (`freeze=0`) sẽ phát hiện chính xác các xe và người kích thước nhỏ trong bóng râm.
   - *Kết quả:* AP50 thật vọt lên **64.5** (`car` **79.5**, `person` **49.4**; Recall **68.4**, Precision **73.4**; AP50 synth **98.9**).
   - *Quan sát:* Trong `results/thu6_augmented.jpg` (`r045.jpg`, `r065.jpg`), ảnh sạch tự nhiên, không còn vệt màu giả, người và xe được dán đúng phối cảnh mặt đường; trong `results/thu6_batch.jpg` (`r067.jpg`, `r069_c1.jpg`, `r057_c1.jpg`), `mosaic=0.4` trộn tốt giữa tile thật và tile CARLA ban ngày với khung box ôm sát chính xác. Trong `results/thu6_misses.jpg`, `r026.jpg` và `r020.jpg` đã bắt được cả người đi bộ bên trái lẫn nhiều xe xa trước đây bị sót.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 49.4 | 70.4 | 28.3 | 59.8 | 72.2 | 80.4 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 48.6 | 55.5 | 41.7 | 35.0 | 85.4 | 100.0 |
| thu6 | 60+90+30 | 480 | 640 | 0 | 64.5 | 79.5 | 49.4 | 68.4 | 73.4 | 98.9 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 58.2 | 70.8 | 45.7 | 64.1 | 72.8 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 58.0 | 75.8 | 40.1 | 65.0 | 73.8 | 99.8 |
| thu5 | 90+90+120 | 400 | 480 | 10 | 56.9 | 73.2 | 40.6 | 61.5 | 68.6 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 56.8 | 68.6 | 45.1 | 60.7 | 74.0 | 100.0 |
| thu4 | 90+90+0 | 400 | 480 | 10 | 56.8 | 71.0 | 42.5 | 59.8 | 72.2 | 97.7 |

Cấu hình được chọn là **`thu6`**, đạt **64.5 điểm AP50** trên tập `test_real`, cải thiện **+15.1 điểm AP50** so với baseline `real_only` (`49.4`), trong đó AP50 lớp `car` tăng **+9.1 điểm** (`70.4 -> 79.5`) và AP50 lớp `person` tăng **+21.1 điểm** (`28.3 -> 49.4`), đồng thời Recall tăng từ `59.8%` lên `68.4%` và Precision tăng từ `72.2%` lên `73.4%`.

Giới hạn quan trọng của kết luận này là toàn bộ 8 cấu hình đều được so sánh và chọn lọc trực tiếp trên cùng một tập cố định chỉ gồm 24 ảnh `test_real` (chỉ có 25 box `person` và 92 box `car`) với duy nhất một `seed=0`. Do số lượng mẫu kiểm thử nhỏ—đặc biệt ở lớp `person` nơi mỗi 1–2 dự đoán đúng hoặc sai làm AP50 biến động tới 4–8 điểm—việc tinh chỉnh qua nhiều vòng trên cùng tập `test_real` có nguy cơ khớp quá mức vào đặc thù của 24 ảnh này (selection bias), khiến mức cải thiện trên tập chấm riêng của Coach có thể chênh lệch so với +15.1 điểm quan sát được.
