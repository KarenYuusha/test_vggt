# Tóm tắt kết quả

**Chỉ số:**
- **AUC@30 / AUC@5:** độ chính xác tư thế camera trên mọi cặp frame. Cao hơn là tốt hơn.
- **Tốc độ:** đo cùng máy (NVIDIA T4 16 GB), cùng kernel, có warm-up.

**Quy trình:** mọi số dưới đây là **test một lần**. Cấu hình được chốt trên tập dev, giả thuyết được đăng ký trước khi chạy bất kỳ mô hình nào trên tập test, không tinh chỉnh sau khi thấy kết quả, và giả thuyết sai cũng được báo. Tổng cộng 11 lần test trên 10 bộ dữ liệu (danh sách trong `danh_sach_tap_test.json`).

## 1. Tăng tốc không train (VGGT, π³)

**Test 1: 11 chuỗi 7-Scenes/TUM, AUC@30 và tốc độ so với VGGT**

| Phương pháp | Cần train | N=50 | N=100 | N=200 |
|---|---|---|---|---|
| VGGT | – | 81.5 (1.0×) | 80.4 (1.0×) | 78.2 (1.0×) |
| FastVGGT | không | 78.6 (2.1×) | 78.7 (3.0×) | hết bộ nhớ |
| FlashVGGT | fine-tune | 73.0 (2.1×) | 73.7 (3.4×) | 72.8 (5.6×) |
| π³ | train lại | 83.2 (1.3×) | 83.1 (1.2×) | 83.0 (1.1×) |
| **VGGT + tiên nghiệm đồng thuận** | không | +0.46 so với VGGT (1.0×) | +1.58 (1.0×) | +2.22 (1.0×) |
| **π³ + AVU** | không | **84.0** (2.3×) | **83.5** (2.9×) | **83.4** (3.4×) |
| **π³ + CoFi + AVU** | không | 82.9 (**2.8×**) | 82.5 (**3.8×**) | 82.7 (4.6×) |

**Tầng nhanh (π³ 75% + AVU) so với FlashVGGT (SOTA tốc độ), test 7-Scenes/TUM lần 2 (22 chuỗi):**

| N | FlashVGGT | Tầng nhanh | Nhanh hơn | ΔAUC@30 |
|---|---|---|---|---|
| 50 | 17.3 s, 74.3 | 7.5 s, 82.3 | 2.32× | +8.0 |
| 100 | 38.8 s, 75.0 | 19.1 s, 82.1 | 2.03× | +7.1 |
| 200 | 84.7 s, 75.1 | 54.0 s, 82.3 | 1.57× | +7.2 |

Trên ETH3D lần 2 (24 chuỗi), tầng nhanh cũng nhanh hơn 1.56–2.28× và hơn 6.5–8.0 điểm AUC@30.

**So với π³ dense (mô hình nền):**
- π³ + AVU nhanh hơn 1.4–3.1×. Độ chính xác lệch khoảng ±1 điểm AUC@30:
  - 7-Scenes/TUM: +0.4 đến +0.8 (AUC@5 +1.6 đến +2.0);
  - NRGBD: −0.4 đến −0.6;
  - ETH3D: −0.5 đến −1.2 (không có ý nghĩa thống kê).
- CoFi v2 nhanh hơn 2.2–4.6×, kém 1–2 điểm AUC@30.

**So với đối thủ không train:**
- **AVU so với Block-Sparse (CVPR'26)**, cài lại, ở cùng độ thưa (S50):
  - NRGBD: +2.9 AUC@30 và +15.0 AUC@5, thắng 9/9 cảnh;
  - ETH3D: +3.3 AUC@30;
  - dev: khoảng +3 AUC@30.
- **CoFi v2 so với FastVGGT:** chính xác hơn (+0.2 trên NRGBD, +3.0 trên ETH3D) và nhanh hơn 1.4×.
- **Chuỗi dài:** N = 400–800 chạy được trên GPU 16 GB nhờ forward streaming. VGGT, FlashVGGT, FastVGGT và π³X ở mã chính thức đều hết bộ nhớ. Lợi thế này phần lớn đến từ kỹ thuật cài đặt.

## 2. Độ chính xác: đồng thuận đa tham chiếu trên Depth Anything 3 (DA3-Giant)

Mốc so sánh là **cả 8 cấu hình chính thức** của DA3-G: 4 cách chọn tham chiếu (first, sb, mid, ssr) × 2 đầu tư thế (camera, ray). Cột cuối là AUC@30 so với cấu hình chính thức tốt nhất của tập đó.

| Lần test | Loại cảnh | Biến thể | Kết quả | Chi phí so với DA3 |
|---|---|---|---|---|
| Bonn RGB-D Dynamic (26 chuỗi) | trong nhà, có vật động | A5 (5 tham chiếu) | **thắng cả 8**; +0.84 so với tốt nhất (ray-ssr), +1.72 so với ray-mid | ~4.6–4.8× |
| Replica + ICL-NUIM (16 chuỗi) | trong nhà | A3m (3 tham chiếu × 2 đầu) | **thắng cả 8**; +1.29 so với tốt nhất (ray-mid); AUC@5 +6.4 | ~2.2× |
| 12-Scenes + ETH3D-E2 (61 chuỗi) | trong nhà | bản trước (MP), so với 6 cấu hình đã chạy | thắng first, sb, ssr, ray; ray-sb +1.16 nhưng p = 0.075; kém mid −0.32 | – |
| KITTI (21 cửa sổ) | ngoài trời | A3m | không hơn mid có ý nghĩa (+0.65, p = 0.40) | ~2.2× |
| Argoverse 2 (24 log) | ngoài trời | A3m | kém ray-mid −0.85 | ~2.2× |
| Argoverse 2 | ngoài trời | A3mR: định tuyến sang π³X | **thất bại**, −5.7. π³X sai phép quay trên AV2 | ~1× |

Thêm hai kết quả của tầng chính xác:
- **Tầng chính xác so với FlashVGGT:** DA3-G 75% độ phân giải (ở N = 100 dùng bản thưa @G) hơn khoảng 14 điểm AUC@30 và nhanh hơn 1.15–1.31× ở N ≤ 100.
- **Gần như miễn phí:** DA3-G 88% chỉ kém DA3-G dense 0.15 điểm AUC@30 mà nhanh hơn 1.54×.

## 3. Kết quả âm, ghi để báo cáo trung thực

- "Thưa ≥ dense" chỉ đúng trên 7-Scenes/TUM, không đúng trên NRGBD và ETH3D.
- Tiên nghiệm đồng thuận cho VGGT không lặp lại được có ý nghĩa trên NRGBD, và phụ thuộc thứ tự ảnh.
- Trộn π³ với DA3 và chọn chuyên gia không nhãn đều thất bại khi một chuyên gia sụp.
- Đồng thuận đa tham chiếu không giúp ở cảnh lái xe ngoài trời (KITTI, AV2).
- Quy tắc chọn mô hình theo miền, chọn trên một tập dev ngoài trời, bị quá khớp (AV2).
- Ở N = 200, nếu so trên cùng mô hình nền VGGT, FlashVGGT (fine-tune) vẫn nhanh hơn chế độ nhanh của nhóm.
- Thời gian chỉ đo trên T4, chưa có FlashAttention. Trên A100/H100, thứ tự có thể khác.

## 4. Mượn ý tưởng từ đâu, và điểm mới

| Phần | Ý tưởng gốc | Nhóm thêm | Mức mới |
|---|---|---|---|
| AVU | AVGGT (CVPR'26): K/V lưới thưa, giữ đường chéo | Frame mốc full-res, lưới lệch pha (quy tắc phủ), query đặc biệt chính xác | Biến thể; hơn bản cài lại của AVGGT 2–3 điểm AUC@30 trên 6 chuỗi chưa dùng, nhưng chậm hơn |
| CoFi | Gộp token (FastVGGT, HTTM: chỉ trong attention; Co-Me: qua MLP nhưng phải train) | Gộp cả khối (frame attention, global attention, MLP) không train; RoPE toạ độ thật; trả chi tiết | **Chưa thấy bài nào làm** |
| Quy tắc phủ | LMSA, AVGGT có quan sát gần | Phát biểu thành nguyên lý, nhiều bằng chứng âm, so trực tiếp với Block-Sparse | Đóng góp phân tích |
| Đồng thuận đa tham chiếu | Tuỳ chọn tham chiếu của DA3; trùng ý **Free Geometry** (2604.14048, dùng đồng thuận làm thầy để fine-tune) | Không train, 6 thành viên, dùng cả hai đầu tư thế. Chi phí khoảng 2.2× một lần chạy, so với khoảng 150× theo số họ báo (khác thiết lập) | Biến thể rẻ; phải trích dẫn; chưa so độ chính xác trực tiếp |
| Tiên nghiệm đồng thuận | – | Bias log 4 cho frame mốc | Mới, nhưng yếu |
| Quy trình đánh giá | – | 11 test một lần có đăng ký trước, đo cùng máy | Khác biệt rõ nhất |
