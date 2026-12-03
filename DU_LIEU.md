# Dữ liệu chạy được

Gói này **không kèm dữ liệu**. Mỗi chuỗi được loader trong `source_code/tfvggt/src/tfvggt/datasets/` tự tải từ trang gốc khi chạy lần đầu, rồi chuyển về chung một định dạng (dạng 7-Scenes):

```
<TFVGGT_DATA>/<scene>/<seq>/frame-XXXXXX.color.png   ảnh 640x480
                            frame-XXXXXX.depth.png   uint16, milimét, 0 = không hợp lệ
                            frame-XXXXXX.pose.txt    ma trận 4x4 camera-to-world (trục OpenCV)
                            intrinsics.txt           fx fy cx cy ở 640x480
                            done                     đánh dấu đã chuẩn bị xong
```

- Với các kho nén lớn, loader dùng **HTTP range request** để chỉ đọc đúng các khung cần đánh giá, không tải cả kho (Replica 12.4 GB, NRGBD 7.8 GB, 12-Scenes 1.5–6.3 GB).
- Mỗi chuỗi lấy khoảng 200 khung trải đều. Khi đánh giá, chọn tiếp N ∈ {50, 100, 200} khung trải đều trong số đó.
- Đặt `TFVGGT_DATA` tới ổ còn nhiều chỗ trống.
- Nếu một chuỗi đã có sẵn đúng định dạng trong `TFVGGT_DATA` (hoặc trong `/kaggle/input` trên Kaggle) thì loader dùng luôn, không tải lại.

**Kiểm tra ground truth không cần mô hình:** khi chiếu depth từ khung này sang khung khác bằng tư thế ground truth, depth phải khớp. Các loader Bonn, Replica và ICL-NUIM đã được kiểm theo cách này. Cách kiểm tra này đã phát hiện và sửa quy ước trục sai của Bonn và ICL.

## Bảng dữ liệu

Mọi bộ dưới đây đều đã chạy thành công trên Kaggle T4 trong các lần test.

| Bộ dữ liệu | Cú pháp `--seqs` | Loại cảnh | Nguồn tải | Giấy phép / điều khoản | Dùng trong test |
|---|---|---|---|---|---|
| 7-Scenes | `7scenes:<scene>/<seq>`, ví dụ `7scenes:office/seq-10` | trong nhà, video thật | download.microsoft.com | Microsoft, chỉ nghiên cứu phi thương mại | Test 1, 7S/TUM lần 2, đồng thuận (mục 26) |
| TUM RGB-D | `tum:<name>`, ví dụ `tum:fr1_desk` | trong nhà, video thật | cvg.cit.tum.de | CC BY 4.0 | như trên |
| Neural RGB-D (NRGBD) | `nrgbd:<scene>`, ví dụ `nrgbd:kitchen` | trong nhà, tổng hợp | kaldir.vc.in.tum.de | theo trang gốc | NRGBD |
| ETH3D SLAM | `eth3d:<name>`, ví dụ `eth3d:cables_1` | trong nhà, video thật | eth3d.net | theo trang gốc | ETH3D lần 1, lần 2, đồng thuận, 12-Scenes + ETH3D-E2 |
| Stanford 12-Scenes | `12scenes:<scene>/<room>/<k>`, ví dụ `12scenes:apt1/kitchen/0` | trong nhà, video thật | graphics.stanford.edu | CC BY-NC-SA 4.0 | 12-Scenes + ETH3D-E2 |
| Bonn RGB-D Dynamic | `bonn:<name>`, ví dụ `bonn:balloon` | trong nhà, có người hoặc vật chuyển động | ipb.uni-bonn.de | theo trang gốc | Bonn |
| Replica (bản render của NICE-SLAM) | `replica:<scene>`, ví dụ `replica:room0` | trong nhà, tổng hợp | cvg-data.inf.ethz.ch | theo trang gốc | Replica + ICL |
| ICL-NUIM | `icl:<living\|office><k>`, ví dụ `icl:office1` | trong nhà, tổng hợp | doc.ic.ac.uk | theo trang gốc | Replica + ICL |
| KITTI odometry | `kitti:<seq>/<k>`, ví dụ `kitti:00/1` (cửa sổ 200 khung liên tiếp, 21 cửa sổ chọn theo quy tắc cố định) | ngoài trời, lái xe | S3 avg-kitti | theo trang gốc | KITTI |
| Argoverse 2 Sensor | `av2:<k>`, k = 0..23 (log thứ k của tập validation, chọn theo quy tắc cố định) | ngoài trời, lái xe | S3 công khai `argoverse` | CC BY-NC-SA 4.0 | Argoverse 2 |

## Lưu ý khi chạy

- **Replica:** máy chủ `cvg-data.inf.ethz.ch` đôi khi trả lời rất chậm hoặc hết thời gian chờ. Trên tập dev đã mất 4 chuỗi vì lỗi này. Nếu bị lỗi, chạy lại đúng chuỗi đó.
- **KITTI:** depth ground truth là scan LiDAR chiếu vào ảnh, nên rất thưa (khoảng 2–3% điểm ảnh). Chỉ số depth ở đây chỉ để tham khảo.
- **Argoverse 2:** ảnh dọc 1550×2048 được khử méo, cắt dải 4:3 ở giữa rồi đổi cỡ về 640×480. Lấy 10 Hz (cách một khung lấy một).
- Danh sách chính xác các chuỗi, giá trị N và tên cấu hình của từng lần test nằm trong `danh_sach_tap_test.json`. Mỗi chuỗi trong đó là một giá trị đưa thẳng vào `--seqs`.
- Mỗi bộ chỉ được dùng làm test một lần. Sau đó nó chỉ còn được dùng làm dev cho các thiết kế mới, và không bao giờ làm test lại.
