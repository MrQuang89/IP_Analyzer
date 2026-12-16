# IP Analyzer – Phân tích điều chế nội xung radar

Phần mềm **chạy độc lập trên PC** (giao diện PySide6) để phân tích **điều chế nội xung (MOP)** của tín hiệu radar đã số hóa, kèm **bộ sinh dữ liệu giả lập** và **tài liệu thiết kế**.

* Phát hiện xung; đo TOA, PW, PRI/PRF, biên độ, SNR.
* Phân loại: **CW, LFM, NLFM, SFM, FSK (BFSK/MFSK/Costas), BPSK (Barker, chuỗi m), QPSK, Frank/P1, P3/P4**.
* Ước lượng tham số theo từng dạng: băng thông, tốc độ quét tần, chỉ số điều chế, độ rộng chip, mã pha, chuỗi nhảy tần…
* **Chế độ phân tích thủ công**: ép loại tín hiệu và chỉnh tham số (băng lọc, cửa sổ f(t), ngưỡng nhảy pha, độ rộng chip, số mức FSK/M…) ngay trên giao diện.
* Đồ thị: chuỗi xung, f(t), pha, STFT, phổ, nén xung; xuất báo cáo JSON/TXT; đánh giá hàng loạt.
* Dữ liệu giả lập: 15 dạng điều chế, độ lệch tần, ADC 12 bit, định dạng IQ hoặc trung tần thực; **dữ liệu sạch hoặc trộn nhiễu/tạp nhiễu tùy chọn** (nhiễu nền trắng/hồng/thông thấp, đơn tần, băng hẹp, nhiễu xung, xung radar lạ, đa đường, fading, nhiễu pha, lệch I/Q, DC, bão hòa ADC) – khi sinh mới hoặc trộn vào bản ghi có sẵn.

📄 **Tài liệu thiết kế (phân loại điều chế & nguyên lý phân tích tham số):** [`docs/Thiet_ke_phan_mem.md`](docs/Thiet_ke_phan_mem.md)

## Cài đặt & chạy

```bash
pip install -r requirements.txt
python -m ip_analyzer                      # mở giao diện (tự nạp thư mục data/ nếu có)
```

Dòng lệnh:

```bash
python -m ip_analyzer generate --out data  # sinh lại bộ dữ liệu mẫu (50 bản ghi)
python -m ip_analyzer generate --clean --out data_clean   # bộ dữ liệu SẠCH
python -m ip_analyzer generate --hard --out data_hard     # bộ dữ liệu KHÓ (nhiễu/méo ngẫu nhiên)
python -m ip_analyzer degrade data_clean/LFM_UP_clean.bin ra.bin --snr 8 --tone-sir 10   # trộn nhiễu vào bản ghi sạch
python scripts/stress_test.py 3            # độ bền theo từng loại nhiễu
python -m ip_analyzer analyze data/COSTAS_snr15.bin          # báo cáo văn bản (--json cho JSON)
python -m ip_analyzer evaluate data        # chấm độ chính xác trên dữ liệu có nhãn
python -m pytest -q                        # kiểm thử
python scripts/benchmark.py 6              # Monte-Carlo độ chính xác theo SNR
```

## Đóng gói thành phần mềm độc lập (.exe)

```bash
pip install -r requirements-dev.txt
python scripts/build_exe.py                # -> dist/IP_Analyzer/IP_Analyzer(.exe)
```

Workflow GitHub Actions (`.github/workflows/build.yml`) tự chạy kiểm thử và dựng bản Windows/Linux/macOS (tải ở mục *Actions ▸ Artifacts*).

## Định dạng dữ liệu

`<tên>.bin` – `int16` little-endian: IQ xen kẽ (`I,Q,I,Q…`) hoặc thực trung tần; `<tên>.json` – siêu dữ liệu `fs`, `format` (`iq_int16`/`real_int16`), `if_freq`, `adc_bits`, và khối `truth` (nhãn thật dùng để chấm điểm). Nếu thiếu `.json`, nhập fs/định dạng ở khung bên trái giao diện. Cũng đọc được `.npy`.

## Kết quả kiểm thử

Bộ `data/`: 50/50 bản ghi đúng. Monte-Carlo (15 dạng, xung đúng họ): 96 % @6 dB, 98.6 % @8 dB, 99.7 % @10 dB, 100 % @≥15 dB (SNR mỗi mẫu toàn băng, fs = 100 MHz). Chi tiết ở §9 tài liệu thiết kế.

## Cấu trúc

```
ip_analyzer/   signals (sinh) · recio · dsp · classify (lõi nhận dạng) · analyzer · report · cli · gui/
data/          bộ dữ liệu mẫu      tests/   pytest      docs/   tài liệu thiết kế      scripts/   benchmark, build_exe
```
