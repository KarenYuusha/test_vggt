# Mã nguồn các cải tiến của nhóm: suy luận không train cho mô hình hình học đa view (VGGT, π³, Depth Anything 3)

Thư mục này chỉ chứa **mã do nhóm viết**. Không có mã hay trọng số của bên thứ ba, dữ liệu, kết quả thô, hay hạ tầng chạy Kaggle. Mã bên thứ ba được lấy về theo commit cố định (mục 3).

| Tệp | Nội dung |
|---|---|
| `README.md` | Tệp này: cấu trúc, cài đặt, cách chạy, bản đồ cải tiến → mã |
| `KET_QUA.md` | Tóm tắt kết quả và so sánh |
| `DU_LIEU.md` | Các bộ dữ liệu chạy được, cách lấy, giấy phép |
| `danh_sach_tap_test.json` | Danh sách chính xác các chuỗi, số khung N và cấu hình của 11 lần test |
| `source_code/tfvggt/` | Thư viện `tfvggt` (cài bằng pip): attention nén cho VGGT, tiên nghiệm đồng thuận, forward bộ nhớ thấp, đánh giá, loader 10 bộ dữ liệu |
| `source_code/pilot/` | Harness chạy thực nghiệm, cải tiến trên π³ và DA3, đồng thuận đa tham chiếu, script phân tích các lần test |

## 1. Bản đồ cải tiến → mã

| Cải tiến | Áp lên | Tệp / hàm chính | Tên cấu hình khi chạy |
|---|---|---|---|
| **AVU**: global attention nhìn K/V trên lưới thưa của mọi frame (phủ đủ), giữ nguyên frame mốc và frame của chính query | VGGT | `tfvggt/core.py`: `configure`, `_grid_attention_core`, `grid_phase`, `uniform_extra`; `tfvggt/configs.py` | `AVU-u5`, `AVE-s4e36` |
| AVU trên π³ | π³ | `pilot/ext_baselines.py`: `_pi3_attn`, `_pi3_global_cfgs`, `_pi3_keyframes` | `ext:pi3@AVU-u5` |
| **CoFi**: ở các lớp ngữ cảnh, cả khối (frame attention, global attention, MLP) chạy trên token gộp 2×2; RoPE theo toạ độ thật; trả chi tiết khi về full-res | VGGT | `pilot/mixres_pilot.py`: `band_forward`, `_band_forward`, `mixres_forward`, `parse_cfg` | `A10-band9-24@AVU-u5` |
| **CoFi v2**: thêm gộp lệch pha (`-po`), điểm chuyển theo probe | π³, DA3 | `pilot/ext_baselines.py`: `_pi3_band`, `_phase_pool_ops`, `_da3_band` | `ext:pi3@A10-band12-24-po@AVU-u5` |
| **Tầng nhanh**: π³ ở 75% độ phân giải + AVU | π³ | `pilot/ext_baselines.py`: `_eff_hw`, `_pi3_attn` | `ext:pi3-r75@AVU-u5` |
| **Tiên nghiệm đồng thuận**: cộng log 4 vào logit key của frame mốc ở lớp 9–23 | VGGT | `tfvggt/core.py`: `_full_prior_attention`, `_sdpa_key_bias`; `pilot/mixres_pilot.py` (`FULL-kb*`) | `tf:FULL-kb4` |
| Query chính xác cho token camera/register | VGGT, FlashVGGT | `tfvggt/core.py` (tuỳ chọn `spq`) | hậu tố `-spqs` |
| Forward streaming bộ nhớ thấp (N đến 800 trên GPU 16 GB) | VGGT | `tfvggt/longseq.py`: `lowmem_forward` | `--lowmem` |
| **Đồng thuận đa tham chiếu**: chạy DA3 với nhiều frame tham chiếu, căn Sim(3), hợp nhất trung vị / trung bình chordal | DA3 | `pilot/ext_baselines.py`: `_da3_forward_mref`; `pilot/mref.py`: `consensus`, `median_fuse`, `align`, `rot_mean` | A3m: `ext:da3g-h16-rayp8-mrefmid-aux88.25.75-vr-wv-tau1-medall`; A5: `ext:da3g-h16-rayp8-mref0.25.mid.75.100-vr-wv-tau1` |
| Giải ray của DA3 có gộp (nhanh hơn) | DA3 | `pilot/ext_baselines.py`: `_pool_ray` | hậu tố `-rayp8` |
| Bộ định tuyến quy mô sang π³X (**kết quả âm**) | DA3 + π³X | `pilot/mref.py`: `scale_route`, `cross_family`; `_pi3x_head_lm` (đầu π³X bộ nhớ thấp) | `ext:pi3x-lm` + phân tích `analyze_t32.py` |
| Chọn chuyên gia không nhãn (**kết quả âm**) | π³ / DA3 | `pilot/arbiter_scores.py`, `pilot/analyze_arb.py` | `--arb-scores` |
| Cài lại Block-Sparse (đối thủ, để so cùng độ thưa) | π³ | `pilot/ext_baselines.py`: `_block_sparse` | `ext:pi3@BS<ρ·100>[t<τ·100>]`, ví dụ `ext:pi3@BS50` |
| Đánh giá: AUC@30/AUC@5 (mọi cặp frame), ATE, AbsRel, Chamfer | – | `tfvggt/evaluation.py`; `pilot/mixres_pilot.py`: `pose_metrics_multi` | – |

Chú thích "section N" trong mã trỏ tới sổ thí nghiệm nội bộ của nhóm (không kèm ở đây). `KET_QUA.md` tóm tắt các mục đó.

## 2. Cài đặt

Yêu cầu: Python ≥ 3.9, PyTorch có CUDA. Mọi kết quả đo trên NVIDIA T4 16 GB (Kaggle), với PyTorch SDPA, không có FlashAttention.

```bash
# 1) PyTorch đúng bản CUDA của máy, rồi thư viện của nhóm
pip install torch torchvision            # chọn bản CUDA phù hợp
pip install -e source_code/tfvggt         # tfvggt + numpy, scipy, einops, huggingface_hub, torch_kmeans, remotezip
pip install addict omegaconf safetensors  # cần cho Depth Anything 3

# 2) Mã bên thứ ba (chỉ cần cho cấu hình ext:...), đúng commit đã kiểm tra
mkdir baselines && cd baselines
git clone https://github.com/yyfz/Pi3.git                        && git -C Pi3 checkout a65e87e
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git && git -C Depth-Anything-3 checkout 3d835ec
git clone https://github.com/mystorm16/FastVGGT.git              && git -C FastVGGT checkout 6526e27
cd .. && export BASELINES_ROOT=$PWD/baselines
```

- Mã mô hình VGGT/FlashVGGT được `tfvggt/_flash.py` tự tải về lần đầu, theo commit cố định `93efde6` của `github.com/wzpscott/flashvggt`. Có thể trỏ tới bản có sẵn bằng `FLASHVGGT_ROOT`.
- Trọng số tự tải từ Hugging Face: `facebook/VGGT-1B`, `ZipW/FlashVGGT`, `yyfz233/Pi3`, `yyfz233/Pi3X`, `depth-anything/DA3-GIANT-1.1`. DA3 dùng giấy phép CC BY-NC, chỉ cho nghiên cứu.
- Biến môi trường: `TFVGGT_DATA` (nơi lưu dữ liệu, mặc định `./data`), `TFVGGT_CACHE`, `TFVGGT_CKPT_DIR`.

Kiểm tra nhanh, không cần GPU hay mạng: `pytest source_code/tfvggt/tests`.

## 3. Chạy

Mỗi lần chạy ghi một dòng JSON cho mỗi (cấu hình, chuỗi, N) vào tệp `--out`. Dữ liệu được tải về khi cần (xem `DU_LIEU.md`).

```bash
cd source_code/pilot

# VGGT gốc, VGGT + tiên nghiệm đồng thuận, CoFi + AVU trên VGGT
python mixres_pilot.py --seqs 7scenes:office/seq-10 tum:fr1_desk --frames 50 100 \
    --configs B1 tf:FULL-kb4 A10-band9-24-dpt-h16@AVU-u5-spqs --warmup 8 --out ../results/vggt.jsonl

# π³ dense, π³ + AVU, CoFi v2, tầng nhanh, so với FlashVGGT và FastVGGT
python mixres_pilot.py --seqs eth3d:cables_1 nrgbd:kitchen --frames 50 100 200 \
    --configs ext:pi3 ext:pi3@AVU-u5 ext:pi3@A10-band12-24-po@AVU-u5 ext:pi3-r75@AVU-u5 ext:flashvggt ext:fastvggt \
    --warmup 8 --out ../results/pi3.jsonl

# DA3-G: 8 cấu hình chính thức và đồng thuận đa tham chiếu (A3m, A5)
python mixres_pilot.py --no-vggt --warmup 8 --save-poses --seqs replica:room0 icl:office1 bonn:balloon --frames 50 100 \
    --configs ext:da3g-na-h16 ext:da3g-na-h16-sb ext:da3g-na-h16-mid ext:da3g-na-h16-ssr \
              ext:da3g-h16-rayp8 ext:da3g-h16-rayp8-sb ext:da3g-h16-rayp8-mid ext:da3g-h16-rayp8-ssr \
              ext:da3g-h16-rayp8-mrefmid-aux88.25.75-vr-wv-tau1-medall ext:da3g-h16-rayp8-mref0.25.mid.75.100-vr-wv-tau1 \
    --out ../results/da3.jsonl
```

- `ext:da3g-na-h16[-sb|-mid|-ssr]` là 4 cấu hình chính thức dùng đầu camera của DA3 (first, sb, mid, ssr).
- `ext:da3g-h16-rayp8[-sb|-mid|-ssr]` là 4 cấu hình chính thức dùng đầu ray.
- `--warmup K`: trước khi đo, mỗi cấu hình chạy một lần trên chuỗi đầu với K frame, không tính giờ và không ghi kết quả.
- FastVGGT hết bộ nhớ ở N = 200 trên T4, và DA3-G hết bộ nhớ ở N = 200.
- `--save-poses` lưu tư thế để hợp nhất và phân tích lại offline.

**Phân tích các lần test.** Mỗi `analyze_*.py` đọc các dòng kết quả theo tiền tố thư mục (ví dụ `t29-*/**/*.jsonl`) và in đúng các giả thuyết đã đăng ký trước. Ví dụ: `python analyze_t29.py <thư mục kết quả>`. Kết quả thô (khoảng 200 MB) không kèm trong gói này.

| Script | Lần test |
|---|---|
| `analyze_test.py` | Test 1: 7-Scenes/TUM (VGGT, π³, FlashVGGT, FastVGGT) |
| `analyze_nrgbd.py`, `analyze_eth3d.py` | NRGBD, ETH3D lần 1 |
| `analyze_fresh.py`, `analyze_tum.py` | ETH3D lần 2, 7-Scenes/TUM lần 2 (tầng nhanh và tầng chính xác so với FlashVGGT) |
| `analyze_mt.py`, `analyze_t27.py` | Đồng thuận đa tham chiếu: 7-Scenes/TUM + ETH3D, 12-Scenes + ETH3D-E2 |
| `analyze_t28.py`, `analyze_t29.py` | Bonn; Replica + ICL-NUIM (thắng cả 8 cấu hình chính thức) |
| `analyze_t30.py`, `analyze_t32.py` | KITTI; Argoverse 2 (ngoài trời, kết quả âm) |
| `analyze_timing.py` | Đo thời gian cùng máy |

## 4. Mã bên thứ ba và trích dẫn

Gói này không chứa mã bên thứ ba. Khi báo cáo cần trích dẫn:
- VGGT (Wang et al., CVPR'25);
- FlashVGGT;
- FastVGGT (2509.02560);
- π³ (Wang et al., arXiv 2507.13347);
- Depth Anything 3 (ICLR'26);
- Block-Sparse / Faster VGGT (2509.07120);
- AVGGT (2512.02541, CVPR'26): ý tưởng gốc của AVU;
- Free Geometry (2604.14048): ý đồng thuận đa tham chiếu gần nhất;
- FreeView (2610.33656).
