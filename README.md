# Tree Detection (Tiling -> Detect -> Merge)

Dự án này phục vụ bài toán phát hiện cây (tree detection) trên ảnh độ phân giải lớn bằng cách:

1. Cắt ảnh lớn thành các patch (tile) 640x640 có overlap
2. Chạy YOLO detect trên từng patch (hiển thị bbox + chấm đỏ tâm bbox)
3. Ghép lại (merge/stitch) các patch đã detect thành 1 ảnh duy nhất tương ứng ảnh gốc

Pipeline này giúp xử lý ảnh rất lớn mà vẫn dùng được mô hình YOLO input nhỏ, đồng thời giảm lỗi khi object nằm ở rìa patch nhờ overlap.

## Mục lục

- Giới thiệu
- Thuật ngữ và ý tưởng chính
- Cấu trúc thư mục
- Yêu cầu hệ thống
- Cài đặt
- Naming convention
- Bước 1 - Cắt ảnh (Crop/Tiling)
- Bước 2 - Detect bằng app PyQt + YOLO
- Bước 3 - Ghép ảnh (Merge/Stitch)
- Cách hoạt động ghép overlap
- Lỗi thường gặp
- Gợi ý cải tiến
- License

## Giới thiệu

Ảnh drone/satellite/ảnh chụp trên cao thường rất lớn (vài nghìn đến hàng chục nghìn pixel). YOLO thường hoạt động tốt nhất trên ảnh kích thước giới hạn (ví dụ 640x640).

Vì vậy, dự án dùng chiến lược:

- Overlapping sliding-window tiling: cắt ảnh theo cửa sổ trượt có overlap
- Patch detection: chạy YOLO detect từng patch
- Tile stitching (known offsets): ghép các patch theo tọa độ đã biết về ảnh gốc

## Thuật ngữ và ý tưởng chính

- Tiling / patch extraction / sliding window: cắt ảnh lớn thành nhiều patch nhỏ
- Overlap: patch chồng lấn nhau để giảm lỗi khi object nằm ở rìa patch
- Stitching / reconstruction from tiles: ghép patch về lại ảnh lớn
- Overlap blending:
  - Mean blending (trung bình) -> có thể gây mờ nét bbox
  - Weighted blending / feathering
  - Max-weight compositing (winner-takes-all) -> ưu tiên pixel từ vùng giữa patch để tránh nhòe bbox (đang dùng)

## Cấu trúc thư mục

Ví dụ cấu trúc khuyến nghị:

project/
  img/                     # ảnh gốc (input lớn)
  cropped/
    images/                # patch sau khi cắt
    manifests/             # manifest json mapping idx -> (x,y)
  detected/                # patch sau khi detect (vẽ bbox + chấm đỏ tâm)
  merged/                  # ảnh đã ghép lại thành ảnh gốc
  app/                     # code PyQt detect
  README.md

## Yêu cầu hệ thống

- Python 3.9+ (khuyến nghị 3.10/3.11)
- Windows/Linux đều được
- CUDA (tuỳ chọn) để detect nhanh hơn

Các thư viện chính:
- opencv-python
- numpy
- ultralytics
- PyQt5

## Cài đặt

### 1) Tạo môi trường ảo (khuyến nghị)

Windows (venv)
python -m venv .venv
.venv\Scripts\activate

Conda
conda create -n tree_det python=3.10 -y
conda activate tree_det

### 2) Cài dependencies
pip install ultralytics opencv-python numpy PyQt5

## Naming convention

Dự án dùng quy ước tên file để dễ map patch và ảnh gốc:

Ảnh gốc
- 100_0215_0002.jpg (stem = 100_0215_0002)

Patch sau khi crop
- crop_100_0215_0002.1.jpg
- crop_100_0215_0002.2.jpg
- ...

Patch sau khi detect
- detected_crop_100_0215_0002.1.jpg
- detected_crop_100_0215_0002.2.jpg
- ...

Manifest mapping (quan trọng để merge đúng)
- cropped/manifests/crop_100_0215_0002.json

Manifest lưu thông tin:
- kích thước ảnh gốc
- patch size, overlap, step
- mapping idx -> (x, y) trong ảnh gốc

## Bước 1 - Cắt ảnh (Crop/Tiling)

Cắt ảnh lớn thành patch 640x640, overlap 20%, có thể lọc patch ít cây bằng green ratio.

Thông số quan trọng
- PATCH_SIZE = 640
- OVERLAP = 0.2 -> STEP = 512
- GREEN_THRESHOLD: tỷ lệ pixel xanh tối thiểu để giữ patch (có thể set 0.0 nếu không lọc)

Kết quả:
- patch lưu vào cropped/images/
- manifest lưu vào cropped/manifests/

Lưu ý: Nếu có lọc xanh, số patch giữ lại sẽ không theo full grid -> manifest là bắt buộc để merge đúng.

## Bước 2 - Detect bằng app PyQt + YOLO

App PyQt thực hiện:
- chọn file model .pt
- chọn folder ảnh patch (cropped/images/)
- chạy YOLO predict
- lưu ảnh ra folder detected/

Output detect:
- bbox YOLO (do results[0].plot())
- dấu chấm đỏ nhỏ ở tâm bbox (đã thêm vào code)

Gợi ý: để merge tâm bbox chính xác trong ảnh gốc, nên lưu thêm label .txt YOLO (nếu cần post-processing).

## Bước 3 - Ghép ảnh (Merge/Stitch)

Mục tiêu:
- Nhận các patch đã detect (ví dụ detected_crop_100_0215_0002.1.jpg)
- Dựa vào manifest để biết patch đó nằm tại tọa độ nào (x,y) trong ảnh gốc
- Ghép các patch theo đúng vị trí để tạo ảnh full-size và lưu vào merged/

Kết quả:
- merged/100_0215_0002_merged.jpg

## Cách hoạt động ghép overlap

Vì patch có overlap, một pixel của ảnh gốc có thể xuất hiện trong nhiều patch. Có nhiều cách xử lý:

1) Mean blending (trung bình)
Trộn pixel từ nhiều patch.
Ưu: mượt.
Nhược: làm nhòe bbox nếu patch đã vẽ bbox.

2) Weighted blending / feathering
Trộn pixel có trọng số lớn ở giữa patch, nhỏ ở biên.
Ưu: giảm đường seam.
Nhược: vẫn có thể nhòe nét bbox.

3) Max-weight compositing (winner-takes-all) (đang dùng)
Tạo bản đồ trọng số trong patch (giữa cao, biên thấp).
Tại mỗi pixel, chọn patch có trọng số cao nhất để lấy pixel.
Ưu: không nhòe bbox, giữ nét.
Nhược: có thể seam nhẹ nếu màu patch khác nhau (thường không đáng kể).

## Lỗi thường gặp

1) Không tìm thấy ảnh gốc cho orig/base
Nguyên nhân: script merge đi tìm sai stem ảnh gốc (ví dụ tìm crop_... thay vì 100_...).
Cách xử lý: đảm bảo parse đúng: detected_crop_{orig}.{idx} -> orig phải khớp tên ảnh gốc trong img/.

2) Merge lệch patch
Nguyên nhân: không dùng manifest hoặc khác config crop (PATCH_SIZE/OVERLAP/GREEN_THRESHOLD) so với lúc tạo patch.
Cách xử lý: luôn tạo và dùng manifest.json. Nếu rebuild mapping bằng scan-order thì config phải giống hệt lúc crop.

3) Patch bị thiếu / không đủ số lượng
Nguyên nhân: crop có filter xanh (GREEN_THRESHOLD) -> patch bị loại.
Cách xử lý: dùng manifest để ghép chuẩn.

## Ví dụ cụ thể   
   
1)Ảnh cắt  (cắt 1 ảnh to thành rất nhiều ảnh nhỏ nên đây chỉ là ví dụ thôi)
<img width="775" height="781" alt="image" src="https://github.com/user-attachments/assets/70b46ede-698c-48de-a637-de18940ca497" />
2)Ảnh detect (cắt 1 ảnh to thành rất nhiều ảnh nhỏ nên đây chỉ là ví dụ thôi)
<img width="785" height="783" alt="image" src="https://github.com/user-attachments/assets/8c06263b-00d5-4876-9a00-842cddc58054" />
3)Ảnh ghép lại thành ảnh lớn
<img width="1147" height="772" alt="image" src="https://github.com/user-attachments/assets/f0a8e293-c6e2-48cb-84b9-ac3dbba27bbf" />
## Drive ảnh kết quả và file best.pt
https://drive.google.com/drive/folders/15Jul2CvJedP5KzN14YH5DQD-umGN8WRe?usp=sharing

