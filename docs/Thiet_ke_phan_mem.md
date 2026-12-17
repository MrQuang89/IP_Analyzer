# IP Analyzer – Tài liệu thiết kế phần mềm

**Phân tích điều chế nội xung (Intra-Pulse Modulation – MOP) của tín hiệu radar số hóa**

| | |
|---|---|
| Phiên bản tài liệu | 1.0 |
| Ngôn ngữ / nền tảng | Python 3.10+, NumPy/SciPy, PySide6 (Qt), Matplotlib – chạy độc lập trên Windows/Linux/macOS |
| Mã nguồn | `ip_analyzer/` (xem §3.2) |

---

## Mục lục

1. [Giới thiệu và phạm vi](#1-giới-thiệu-và-phạm-vi)
2. [Yêu cầu](#2-yêu-cầu)
3. [Kiến trúc phần mềm](#3-kiến-trúc-phần-mềm)
4. [Mô hình tín hiệu và dữ liệu giả lập](#4-mô-hình-tín-hiệu-và-dữ-liệu-giả-lập)
5. [Phân loại các dạng điều chế nội xung (phân tích chuyên sâu)](#5-phân-loại-các-dạng-điều-chế-nội-xung)
6. [Nguyên lý phân tích và ước lượng tham số tín hiệu](#6-nguyên-lý-phân-tích-và-ước-lượng-tham-số)
7. [Thuật toán nhận dạng – cây quyết định](#7-thuật-toán-nhận-dạng--cây-quyết-định)
8. [Thiết kế giao diện](#8-thiết-kế-giao-diện)
9. [Kiểm thử và kết quả](#9-kiểm-thử-và-kết-quả)
10. [Đóng gói, triển khai](#10-đóng-gói-triển-khai)
11. [Hạn chế và hướng phát triển](#11-hạn-chế-và-hướng-phát-triển)
12. [Tài liệu tham khảo](#12-tài-liệu-tham-khảo)

---

## 1. Giới thiệu và phạm vi

Trong trinh sát điện tử (ESM/ELINT) và trong thiết kế/kiểm thử radar, việc nhận biết **cách một xung radar được điều chế bên trong chính nó** (điều chế nội xung – MOP) cho biết rất nhiều về radar: khả năng nén xung (độ phân giải cự ly), khả năng chống nhiễu/khó bị chặn bắt (LPI), loại nhiệm vụ (tìm kiếm, bám sát, ảnh SAR…) và thậm chí là loại/đời radar.

**IP Analyzer** là phần mềm chạy độc lập trên PC, nhận **dữ liệu số hóa (ADC)** của chuỗi xung radar, thực hiện:

1. Phát hiện xung và đo các tham số "ngoài xung": TOA, PW, PRI/PRF, biên độ, SNR.
2. Phân tích "trong xung": tần số tức thời, pha tức thời, phổ, phổ–thời gian, tự tương quan (nén xung).
3. **Phân loại dạng điều chế nội xung** và **ước lượng tham số đặc trưng** của từng dạng (băng thông, tốc độ quét tần, chỉ số điều chế, độ rộng chip, mã pha, chuỗi nhảy tần…).
4. Hiển thị bằng giao diện đồ họa, xuất báo cáo JSON/TXT, đánh giá hàng loạt.

Kèm theo là **bộ sinh dữ liệu giả lập** (15 dạng điều chế, mô hình ADC, nhiễu, độ lệch tần, trung tần thực/IQ) và bộ dữ liệu mẫu 50 bản ghi trong thư mục `data/`.

Các dạng được nhận dạng: **CW** (không điều chế), **LFM**, **NLFM**, **SFM**, **FSK** (BFSK/MFSK/Costas), **BPSK** (Barker, chuỗi m, mã bất kỳ), **QPSK** (4 pha), **Frank/P1**, **P3/P4**.

---

## 2. Yêu cầu

### 2.1 Yêu cầu chức năng

| Mã | Yêu cầu |
|---|---|
| FR-1 | Đọc bản ghi số hóa: IQ int16 xen kẽ, thực trung tần int16, `.npy`; siêu dữ liệu `.json` (fs, định dạng, f_IF, số bit ADC). |
| FR-2 | Tự động phát hiện xung trong bản ghi, đo TOA, PW, biên độ, SNR, PRI (cố định/jitter/stagger). |
| FR-3 | Phân loại điều chế nội xung từng xung và kết luận cho cả bản ghi (bỏ phiếu). |
| FR-4 | Ước lượng tham số đặc trưng theo từng dạng điều chế (§6). |
| FR-5 | Hiển thị: chuỗi xung, f(t), φ(t), STFT, phổ, nén xung; bảng tham số; báo cáo văn bản. |
| FR-6 | Sinh tín hiệu giả lập có kiểm soát và lưu thành bản ghi; sinh bộ dữ liệu mẫu. |
| FR-7 | Đánh giá hàng loạt trên thư mục có nhãn thật, hiển thị đúng/sai. |
| FR-8 | Xuất báo cáo JSON/TXT; có giao diện dòng lệnh (`generate`, `analyze`, `evaluate`). |
| FR-10 | **Trộn nhiễu/tạp nhiễu/méo** vào dữ liệu: khi sinh mới hoặc trộn vào bản ghi sạch có sẵn (§4.5). |
| FR-9 | **Chế độ phân tích thủ công:** người dùng ép loại tín hiệu và chỉnh tham số phân tích cho từng loại (§8.1). |

### 2.2 Yêu cầu phi chức năng

* Chạy **độc lập, không cần cài Python** khi đóng gói (PyInstaller, §10); một bản ghi ~25k mẫu được phân tích trong < 1 s.
* Độ chính xác phân loại ≥ 98 % ở SNR ≥ 8 dB/mẫu (đo thực tế ở §9).
* Mã nguồn tách lớp, có kiểm thử tự động (`pytest`).

---

## 3. Kiến trúc phần mềm

### 3.1 Sơ đồ khối

```mermaid
flowchart TB
    subgraph SRC[Nguồn dữ liệu]
      G[signals.py<br/>Bộ sinh tín hiệu + ADC]
      F[(.bin/.json/.npy)]
    end
    G --> F
    F --> IO[recio.py<br/>Đọc/ghi, Hilbert + hạ tần]
    IO --> X["x[n] phức băng gốc"]
    X --> D1[dsp.detect_pulses<br/>phát hiện xung]
    D1 --> NM[dsp.NoiseModel<br/>phổ nhiễu từ khoảng nghỉ]
    D1 --> P[Từng xung]
    NM --> P
    P --> OB[dsp.occupied_band<br/>dải chiếm dụng]
    OB --> BF[dsp.band_filter<br/>lọc tăng SNR]
    BF --> FI[tần số tức thời f t]
    FI --> BR{R / B_h lớn?}
    BR -- có --> FM[Nhánh điều tần<br/>FSK / LFM / NLFM / SFM]
    BR -- không --> PM[Nhánh sóng mang không đổi<br/>CW / BPSK / QPSK / đa pha]
    FM --> RES[PulseResult]
    PM --> RES
    RES --> REC[analyzer.py<br/>PRI + bỏ phiếu]
    REC --> GUI[gui/ PySide6 + Matplotlib]
    REC --> CLI[cli.py / report.py]
```

### 3.2 Cấu trúc mã nguồn

```
ip_analyzer/
├── ip_analyzer/
│   ├── signals.py      # sinh xung MOP, chuỗi xung, nhiễu, ADC (FR-6)
│   ├── recio.py        # đọc/ghi bản ghi; trung tần thực -> IQ bằng Hilbert (FR-1)
│   ├── dsp.py          # phát hiện xung, phổ, băng chiếm dụng, lọc, f(t), STFT, tự tương quan
│   ├── classify.py     # phân tích/phân loại nội xung một xung (lõi, FR-3, FR-4)
│   ├── analyzer.py     # mức bản ghi: PRI, bỏ phiếu, JSON (FR-2)
│   ├── report.py       # định dạng đơn vị SI, báo cáo text
│   ├── cli.py          # generate / analyze / evaluate / gui
│   └── gui/            # main_window.py, plots.py, generator_dialog.py (FR-5, FR-7)
├── data/               # 50 bản ghi mẫu (.bin + .json có nhãn thật)
├── tests/              # pytest
├── scripts/            # benchmark.py, build_exe.py
├── docs/               # tài liệu này
└── .github/workflows/  # CI + build exe Windows/Linux/macOS
```

### 3.3 Thành phần & trách nhiệm

| Module | Lớp/hàm chính | Trách nhiệm |
|---|---|---|
| `signals` | `make_pulse`, `make_record`, `mseq`, `BARKER` | Tạo xung đơn vị theo mô hình toán (§4), ghép chuỗi, AWGN, lượng tử hóa ADC |
| `recio` | `load_record`, `save_record` | Chuẩn hóa dữ liệu về `x[n]` phức, thang full-scale = 1 |
| `dsp` | `detect_pulses`, `NoiseModel`, `occupied_band`, `band_filter`, `inst_freq`, `spectrogram`, `autocorr_mag` | Các khối xử lý tín hiệu dùng chung |
| `classify` | `analyze_pulse`, `_analyze_fm`, `_analyze_psk` | Cây quyết định + ước lượng tham số |
| `analyzer` | `analyze_record`, `pri_analysis` | Ghép toàn bộ chuỗi |
| `gui` | `MainWindow`, `plots` | Giao diện 5 thẻ |

Luồng dữ liệu một chiều, các lớp trên không phụ thuộc GUI nên có thể dùng độc lập (thư viện/CLI/kiểm thử).

---

## 4. Mô hình tín hiệu và dữ liệu giả lập

### 4.1 Mô hình tổng quát

Xung radar băng gốc phức:

$$ s(t)=a(t)\,e^{j\phi(t)},\qquad 0\le t\le \tau $$

* Đường bao $a(t)$: chữ nhật có sườn lên/xuống ngắn (4 mẫu, raised-cosine).
* **Pha $\phi(t)$ mang điều chế nội xung**; tần số tức thời $f(t)=\dfrac1{2\pi}\dfrac{d\phi}{dt}$.

Tín hiệu thu số hóa (băng gốc):

$$ x[n]=\sum_{k} A\,s\!\left(\tfrac{n}{f_s}-T_k\right)e^{j(2\pi f_{\mathrm{off}} n/f_s+\theta_k)}+w[n] $$

với $T_k$ là TOA của xung thứ $k$ (PRI cố định hoặc jitter), $f_{\mathrm{off}}$ độ lệch sóng mang so với tâm số hóa, $\theta_k$ pha đầu ngẫu nhiên mỗi xung, $w[n]$ nhiễu Gauss phức trắng với phương sai đặt theo
$\text{SNR}=A^2/\sigma_w^2$ (trên **mỗi mẫu**, trong toàn băng $f_s$).

**Số hóa (ADC):** $x$ được nhân hệ số về $\approx 0.5$ full-scale, làm tròn tới số nguyên $b$ bit (mặc định 12 bit) và cắt (clip), lưu `int16`.

* Định dạng **IQ**: `I0,Q0,I1,Q1,…` – mô phỏng thu đồng bộ I/Q.
* Định dạng **real IF**: $r[n]=\Re\{x[n]e^{j2\pi f_{\mathrm{IF}}n/f_s}\}$ với $f_{\mathrm{IF}}=f_s/4$ (ADC lấy mẫu trực tiếp trung tần). Nhiễu băng gốc được giới hạn $\pm0.24f_s$ để tránh gập phổ. Khi đọc, phần mềm tạo tín hiệu giải tích bằng biến đổi Hilbert rồi hạ tần về băng gốc.

### 4.2 Siêu dữ liệu `.json`

```json
{ "format": "iq_int16", "fs": 1e8, "adc_bits": 12, "if_freq": 0.0,
  "pri": 4.8e-05, "n_pulses": 6, "toas": [...], "snr_db": 15,
  "truth": { "mod": "COSTAS", "family": "FSK", "pw": 1.1e-05, "chip": 1.9e-06, "hop_seq": [1,3,2,6,4,5], ... } }
```

Khối `truth` là nhãn thật dùng để chấm điểm; phần mềm phân tích **không** đọc nó để phân loại.

### 4.3 Các dạng điều chế được sinh

| Khóa | Mô hình pha / tần số | Tham số |
|---|---|---|
| `CW` | $\phi=0$ | – |
| `LFM_UP/DOWN` | $f(t)=k(t-\tau/2)$, $k=\pm B/\tau$ | B |
| `NLFM` | $f(t)=\dfrac B2\dfrac{\tan(a u)}{\tan a}$, $u\in[-1,1]$, $a=1.3$ | B |
| `SFM` | $\phi=\dfrac{\Delta f}{f_m}\sin(2\pi f_m t)$ | $\Delta f=B/2$, 2.5 chu kỳ/xung |
| `BPSK_BARKER13` | $\phi_k\in\{0,\pi\}$ theo mã Barker-13 | Tc = τ/13 |
| `BPSK_MSEQ31` | mã m (LFSR $x^5+x^3+1$), 31 chip | |
| `QPSK` | $\phi_k=\tfrac{\pi}{2}m_k$, $m_k\in\{0..3\}$ ngẫu nhiên | 32 chip |
| `FRANK` | $\phi_{i,j}=\tfrac{2\pi}{N}\,i\,j$ (i: mẫu, j: nhóm) | N=6 → 36 chip |
| `P1` | $\phi_{i,j}=-\tfrac{\pi}{N}[N-(2j-1)]\,[(j-1)N+(i-1)]$ | N=6 |
| `P3` / `P4` | $\phi_k=\tfrac{\pi k^2}{N_c}$ / $\tfrac{\pi k^2}{N_c}-\pi k$ | Nc=64 |
| `BFSK` | 2 tần số $\pm\Delta/2$, 8 bước, pha liên tục | |
| `COSTAS` | Costas Welch bậc 6 (1,3,2,6,4,5), 6 bước, tách tông đều | |
| `MFSK4` | 4 mức, 8 bước ngẫu nhiên | |

Các dạng mã pha dùng chip hình chữ nhật, ≥ 8 mẫu/chip.

### 4.4 Bộ dữ liệu mẫu (`data/`)

`python -m ip_analyzer generate --out data` tạo 50 bản ghi: 15 dạng × 3 mức SNR (25/15/10 dB) + 5 bản ghi trung tần thực. Mỗi bản ghi: fs = 100 MHz, 6 xung, PW 8–15 µs, PRI 40–60 µs, B 8–25 MHz, lệch tần ±6 MHz; ~100–140 kB.

### 4.5 Trộn nhiễu và tạp nhiễu (dữ liệu sạch → dữ liệu phức tạp)

Mặc định có thể sinh **dữ liệu sạch** (bỏ chọn mọi nhiễu, `snr_db=None`) rồi **trộn nhiễu** theo hai cách:

* **Khi sinh mới:** hộp thoại *Sinh tín hiệu giả lập* → thẻ *Nhiễu và tạp nhiễu*; hoặc `make_record(..., imp=Impairments(...))`.
* **Trộn vào bản ghi có sẵn:** *Công cụ ▸ Trộn nhiễu vào bản ghi đang mở…* (giao diện) hoặc `python -m ip_analyzer degrade sach.bin ra.bin --snr 8 --tone-sir 10 …`. Công suất tín hiệu để đặt SNR/SIR được đo từ các xung phát hiện được trong bản ghi.

Lớp `impairments.Impairments` mô tả các thành phần; thứ tự áp dụng: **kênh → cộng thêm → máy thu → ADC**.

| Nhóm | Thành phần | Tham số | Mô hình |
|---|---|---|---|
| Kênh | Đa đường (echo) | biên độ tương đối, trễ | $x(t)+g\,e^{j\varphi}x(t-\Delta)$ → nhiễu xuyên chip (ISI) |
| | Fading biên độ | σ (dB) | nhân mỗi xung hệ số $10^{N(0,\sigma)/20}$ |
| | Nhiễu pha | σ bước (rad/mẫu) | $x\,e^{j\theta[n]}$, $\theta$ = bước ngẫu nhiên (random walk) |
| Cộng thêm | Nhiễu nền | SNR; trắng / hồng 1/f / thông thấp | Gauss phức, công suất $P_s/\text{SNR}$ |
| | Nhiễu đơn tần | SIR, tần số | sóng mang liên tục |
| | Nhiễu băng hẹp | SIR, tâm, băng thông | Gauss lọc thông dải |
| | Nhiễu xung | INR, mật độ (xung/ms) | gai ngẫu nhiên dài 3 mẫu |
| | Xung radar lạ | SIR, dạng điều chế, PW, PRI, lệch tần | chuỗi xung khác, bất đồng bộ, chồng lẫn |
| Máy thu | Mất cân bằng I/Q | lệch biên độ (dB), lệch pha (°) | $Q' = g(Q\cos\varphi + I\sin\varphi)$ |
| | Lệch DC | % full-scale | cộng hằng |
| ADC | Quá tải/bão hòa | hệ số tăng ích | cắt đỉnh (clipping) trước khi lượng tử |

Siêu dữ liệu `.json` lưu khối `impairments` và cờ `clean`; `python -m ip_analyzer generate --clean` sinh bộ **sạch** (`data_clean/`), `--hard` sinh bộ **khó** (`data_hard/`: mỗi dạng × 2 bản ghi, tổ hợp ngẫu nhiên 1–2 loại nhiễu/méo cộng nhiễu nền 10–16 dB).

**Điều chỉnh phía phân tích để chịu được tạp nhiễu** (đã đưa vào §6): nền nhiễu đo **từ khoảng nghỉ** (không giả thiết trắng); vạch phổ dừng (đơn tần) bị loại khỏi bao lồi và được khoét (notch) khi nằm trong băng; ngưỡng phát hiện xung thêm điều kiện $\ge 4\sigma$ của nền đã làm trơn và loại các đỉnh có đường bao không phẳng (CV > 0.6) để không nhận nhầm nhiễu băng hẹp là xung. Xung radar lạ được phát hiện và phân loại như xung bình thường; `evaluate` ghép xung theo TOA thật và báo riêng số "xung lạ".

**Độ bền đo được** (`python scripts/stress_test.py 3`; mỗi điều kiện: 15 dạng × 3 lần × 4 xung; sai gồm cả xung bị bỏ sót):

| Điều kiện (cộng thêm AWGN 15 dB trừ khi ghi khác) | Đúng |
|---|---|
| Sạch / AWGN 15 dB | 100 % / 100 % |
| Nhiễu hồng 1/f (12 dB) · thông thấp ±10 MHz (10 dB) | 89 % · 89 % |
| Đơn tần SIR 5 dB · băng hẹp SIR 12 dB | 98 % · 91 % |
| Nhiễu xung INR 10 dB | 100 % |
| Radar lạ SIR 5 dB | 82 % |
| Đa đường −8 dB, trễ 1.5 µs | 77 % |
| Fading 2 dB · nhiễu pha 0.02 rad/mẫu · I/Q 1 dB/5° · DC 3 % · ADC ×1.6 | 100 % cho từng loại |

Họ nhạy nhất với nhiễu nền màu và đa đường là **Frank/P1** (mã pha có bước nhỏ). Bộ `data_hard/`: 25/30 bản ghi đúng hoàn toàn (nhiễu pha mạnh làm tần số tức thời trôi, nên NLFM bị nhận nhầm FSK ở một số xung).

---

## 5. Phân loại các dạng điều chế nội xung

### 5.1 Vì sao phải điều chế nội xung? – Khái niệm nền

Độ phân giải cự ly của radar xung đơn tần bị giới hạn bởi PW: $\Delta R=c\tau/2$. Muốn **phát nhiều năng lượng (τ lớn) mà vẫn phân giải tốt**, người ta nới băng thông $B\gg1/\tau$ bằng điều chế nội xung, rồi **nén xung** bằng bộ lọc phối hợp:

$$ \Delta R=\frac{c}{2B},\qquad \text{hệ số nén}\ \approx B\tau \ (\text{tích thời gian–băng thông, TB}) $$

Hàm bất định (ambiguity function) $\chi(\tau_d,f_d)=\int s(t)s^*(t-\tau_d)e^{j2\pi f_d t}dt$ mô tả hành vi của dạng sóng:

* **Dạng "đinh" (thumbtack):** FSK Costas, mã pha ngẫu nhiên – ít nhập nhằng Doppler–cự ly, nhưng sườn thùy phụ rộng.
* **Dạng "sườn núi" (ridge):** LFM – chịu Doppler tốt (nén xung vẫn hoạt động, chỉ dịch đỉnh), nhưng có kết hợp cự ly–Doppler (range–Doppler coupling).

Cách phân loại bên dưới dựa trên **cái được điều chế**: *tần số* (FM-họ), hoặc *pha rời rạc* (PM-họ).

### 5.2 Tổng quan phân loại

```mermaid
flowchart TD
  A[Điều chế nội xung] --> B[Không điều chế<br/>CW đơn tần]
  A --> C[Điều chế TẦN SỐ<br/>f t biến thiên]
  A --> D[Điều chế PHA rời rạc<br/>pha hằng trong chip, nhảy ở biên chip]
  C --> C1[Liên tục: LFM, NLFM, SFM]
  C --> C2[Rời rạc: FSK, Costas, bước tần]
  D --> D1[Nhị phân: BPSK Barker, m-seq]
  D --> D2[Đa mức: QPSK, mã polyphase]
  D2 --> D3[Frank, P1 – tần số bậc thang]
  D2 --> D4[P3, P4 – tần số tuyến tính rời rạc]
```

### 5.3 Điều chế tần số liên tục

#### 5.3.1 LFM (Linear FM – "chirp")

$$ f(t)=f_c+k\left(t-\tfrac\tau2\right),\qquad \phi(t)=2\pi\!\left[f_c t+\tfrac k2\left(t-\tfrac\tau2\right)^2\right] $$

* **Đặc trưng nhận dạng:** $f(t)$ là đường thẳng, hệ số góc $k=\pm B/\tau$; phổ gần chữ nhật bề rộng $B$ (có gợn Fresnel khi $B\tau$ nhỏ); STFT là một đường chéo.
* **Tham số:** B, k (dấu → tăng/giảm tần), $B\tau$, $f_c$.
* **Nén xung:** đầu ra $\approx\sqrt{B\tau}\,\text{sinc}(\pi B t)$; độ rộng −3 dB ≈ $0.886/B$; thùy phụ đầu −13.3 dB (hạ bằng cửa sổ).

#### 5.3.2 NLFM (Non-linear FM)

Luật tần số đơn điệu nhưng phi tuyến (tan, đa thức, hyperbol…): $f(t)$ cong hình chữ S. Mục đích: **tự hạ thùy phụ** không cần cửa sổ (không mất SNR do cửa sổ), thường bằng cách quét chậm ở giữa và nhanh ở hai đầu (hoặc ngược lại).

* **Nhận dạng:** $f(t)$ đơn điệu, *độ lệch hệ thống* so với đường thẳng lớn (rms/B vượt ngưỡng), không có cực trị; mật độ phổ có dạng không phẳng.
* **Tham số:** B, độ phi tuyến, tỉ số độ dốc đầu/giữa.

#### 5.3.3 SFM (Sinusoidal FM)

$$ f(t)=f_c+\Delta f\cos(2\pi f_m t),\qquad \phi(t)=\frac{\Delta f}{f_m}\sin(2\pi f_m t)=\beta\sin(2\pi f_m t) $$

* Phổ là dãy vạch cách nhau $f_m$ với biên độ $J_n(\beta)$ (hàm Bessel); băng thông theo Carson: $B\approx 2(\Delta f+f_m)$.
* **Nhận dạng:** $f(t)$ **có nhiều hơn một cực trị nổi bật** (dao động), tần số dao động chính là $f_m$.
* Thường gặp ở nhiễu giả/lừa hoặc radar cũ; ít dùng làm dạng sóng nén xung.

### 5.4 Điều chế tần số rời rạc (FSK / nhảy tần)

Xung chia thành $N_h$ bước (hop) độ rộng $T_h$; mỗi bước dùng một tần số $f_i$ (pha liên tục hoặc không).

* **BFSK / MFSK:** $M=2,4,\dots$ mức tần số.
* **Bước tần (stepped frequency):** $f_i=f_0+i\Delta f$ tuần tự.
* **Costas:** hoán vị tần số sao cho **các vectơ hiệu (khoảng dịch thời gian, dịch tần) đôi một khác nhau** → hàm bất định dạng đinh, thùy phụ cực đại ≤ 1/N. Tính chất Costas: với mọi độ trễ $d$, các hiệu $c_{i+d}-c_i$ đều khác nhau. Dùng dựng Welch: $c_i=g^i \bmod p$ (p nguyên tố, g căn nguyên thủy), bậc $p-1$.
* **Nhận dạng:** $f(t)$ là hàm bậc thang; **biểu đồ phân bố của f** gồm vài đỉnh tách rời với vùng trống giữa. Hoán vị đầy đủ + hiệu khác nhau → Costas.
* **Tham số:** số mức, các tần số, khoảng cách mức, độ rộng bước, chuỗi nhảy, độ rộng tổng.

### 5.5 Điều chế pha nhị phân – BPSK

$$ s(t)=\sum_{k=0}^{N_c-1} c_k\,\text{rect}\!\left(\tfrac{t-kT_c}{T_c}\right),\qquad c_k\in\{+1,-1\}\ (\phi_k\in\{0,\pi\}) $$

* **Phổ:** $\propto\text{sinc}^2(fT_c)$ có thùy chính rộng $2/T_c$; băng thông $B\approx1/T_c$; TB $\approx N_c$.
* **Mã Barker** (độ dài 2,3,4,5,7,11,13): biên độ thùy phụ tự tương quan không chu kỳ ≤ 1 → PSL $=-20\log_{10}N_c$ (13 → −22.3 dB). Chỉ có 7 mã này.
* **Chuỗi m (LFSR)**: độ dài $2^n-1$, tự tương quan **tuần hoàn** hai trị: $N$ tại 0 và $-1$ ở mọi độ lệch khác → ứng dụng spread-spectrum/ LPI.
* **Nhận dạng:** f(t) hầu như hằng (chỉ có xung nhọn ở biên chip), pha chỉ nhảy 0/π. Giải mã sai phân → mã, đối chiếu bảng Barker / kiểm tra tính chất m-seq.

### 5.6 Điều chế pha đa mức

#### 5.6.1 QPSK (mã 4 pha)

Pha mỗi chip $\in\{0,\tfrac\pi2,\pi,\tfrac{3\pi}2\}$. Mã 4 pha cho sườn tự tương quan thấp hơn nhị phân cùng độ dài, khó bị phát hiện hơn. Nhận dạng bằng sai phân pha chip nằm trên mạng $\tfrac{2\pi}{4}$ và **không** có cấu trúc bậc hai.

#### 5.6.2 Mã đa pha (polyphase) – xấp xỉ LFM bằng pha bậc thang

Là loại mã **xấp xỉ điều tần tuyến tính** nhưng thực hiện bằng pha rời rạc (dễ số hóa, chịu Doppler tốt hơn mã nhị phân):

* **Frank** ($N_c=N^2$): $\phi_{i,j}=\dfrac{2\pi}{N}(i-1)(j-1)$. Gồm N nhóm; nhóm $j$ có tần số $\propto (j-1)$ → **tần số bậc thang N mức**.
* **P1:** $\phi_{i,j}=-\dfrac{\pi}{N}[N-(2j-1)][(j-1)N+(i-1)]$ – giống Frank nhưng tần số **đối xứng quanh 0** (chịu sai lệch Doppler tốt hơn).
* **P3** ($N_c$ bất kỳ): $\phi_k=\dfrac{\pi k^2}{N_c}$; **P4:** $\phi_k=\dfrac{\pi k^2}{N_c}-\pi k$ – xấp xỉ LFM bằng chip đều, chịu Doppler tốt; P4 đối xứng quanh 0.
* Bước pha giữa chip: Frank/P1 $\Delta\phi_k$ là **bậc thang** (hằng trong nhóm, tăng $2\pi/N$ mỗi nhóm); P3/P4 $\Delta\phi_k$ **tuyến tính theo k** với độ dốc $2\pi/N_c$.

### 5.7 Bảng đặc trưng nhận dạng tổng hợp

| Dạng | f(t) | Phổ | Pha sai phân giữa chip | Số mức | Dấu hiệu quyết định trong phần mềm |
|---|---|---|---|---|---|
| CW | hằng | sinc, ≈1/τ | – | – | $R/B_h$ nhỏ và **không có điểm nhảy pha** |
| LFM | thẳng | chữ nhật rộng B | – | – | $R/B_h$ lớn, phần dư tuyến tính nhỏ (< 1.5 %) |
| NLFM | đơn điệu cong | không phẳng | – | – | $R/B_h$ lớn, phần dư tuyến tính lớn, < 2 cực trị |
| SFM | dao động | vạch Bessel | – | – | ≥ 2 cực trị nổi bật |
| FSK | bậc thang | vài đỉnh tách rời | – | M | histogram f có vùng trống, cụm ≥ 2 |
| Costas | bậc thang, hoán vị | đều | – | N | thêm: hoán vị + hiệu khác nhau |
| BPSK | hằng + xung nhọn | sinc² | {0, π} | 2 | mạng $2\pi/2$; mã Barker/m-seq |
| QPSK | hằng + xung nhọn | sinc² | {0,±π/2,π} | 4 | mạng $2\pi/4$, không bậc hai |
| Frank/P1 | hằng + xung nhọn | gần chữ nhật | bậc thang mỗi N chip | N | $N_c=N^2$, N−1 bước nhảy cách đều N |
| P3/P4 | hằng + xung nhọn | gần chữ nhật | tuyến tính theo k | $N_c$ | độ dốc $\approx 2\pi/N_c$, dư nhỏ |

> **Lưu ý:** Mã pha chip chữ nhật có f(t) *trung bình bằng hằng* (pha không đổi trong chip), chỉ nhọn lên tại biên chip. Do đó chúng được phân biệt khỏi FM-họ ngay từ bước đo $R/B_h$ (§7).

---

## 6. Nguyên lý phân tích và ước lượng tham số

### 6.1 Chuẩn hóa đầu vào

* **IQ:** $x[n]=(I+jQ)/2^{b-1}$.
* **Real IF:** $x_a=\text{Hilbert}(r)$ (tín hiệu giải tích, loại phổ âm) rồi $x[n]=x_a[n]e^{-j2\pi f_{\mathrm{IF}}n/f_s}$.

### 6.2 Phát hiện xung và tham số ngoài xung (`dsp.detect_pulses`)

1. Công suất tức thời $p[n]=|x[n]|^2$, làm trơn trung bình trượt $L=8$ mẫu: $\bar p$.
2. **Nền nhiễu** $\hat\sigma^2=\text{median}(\bar p)$ (bền vững khi chu kỳ làm việc < 50 %). Mức đỉnh $=P_{99}(\bar p)$. Nếu đỉnh < 4×nền → không có xung.
3. Ngưỡng $thr=\hat\sigma^2+0.25(P_{99}-\hat\sigma^2)$; ghép các đoạn vượt ngưỡng (gộp khe hở < 2L), loại đoạn quá ngắn.
4. **Tinh chỉnh sườn:** mức phẳng $P_{pl}$ = trung vị phần lõi xung; sườn lên/xuống tại mức **nửa công suất (−3 dB)** giữa nền và $P_{pl}$ → **TOA** (sườn lên) và **PW**.
5. **Biên độ** $A=\sqrt{P_{pl}-\hat\sigma^2}$, **SNR** $=(P_{pl}-\hat\sigma^2)/\hat\sigma^2$.
6. **PRI** = hiệu TOA liên tiếp; jitter $=\sigma_{PRI}/\overline{PRI}$. < 0.5 % → cố định; nếu mẫu lặp chu kỳ L (2…6) → stagger; ngược lại jitter. PRF $=1/\overline{PRI}$.

Độ chính xác đo được (§9): PW sai ≈ −0.5 % (1 chu kỳ lấy mẫu quanh sườn), TOA ≈ 30 ns, PRI ≈ 5·10⁻⁵ tương đối.

### 6.3 Mô hình nhiễu và dải chiếm dụng (`NoiseModel`, `occupied_band`)

Phép đo f(t) và pha rất nhạy với nhiễu ngoài băng (SNR trên toàn băng $f_s$ thấp, nhưng tín hiệu chỉ chiếm một phần băng). Cách khắc phục: **lọc thông dải thích nghi** theo dải chiếm dụng của chính xung.

1. Đo **phổ nhiễu** $N(f)$ từ các khoảng nghỉ giữa xung (trung bình tối đa 8 chu kỳ đồ cùng độ dài, cửa sổ Tukey 0.25). Nhờ vậy nền nhiễu *không cần trắng* (đúng với IF thực/lọc anti-alias).
2. Chu kỳ đồ xung $P(f)=|\text{FFT}(w\cdot x)|^2/\sum w^2$, làm trơn $k\ge8$ bin $\to \bar P$.
3. Ngưỡng: $\bar P(f)>\max(5\,\bar N(f),\ 3\cdot10^{-4}\max\bar P)$ (5× nhiễu cục bộ **và** > −35 dB so với đỉnh để loại rò phổ).
4. Đóng khe hở < 8 % fs, gán nhãn các miền, giữ miền có khối lượng ≥ 2 % miền lớn nhất (gồm cả các tông FSK tách rời), lấy **bao lồi** $[f_{lo},f_{hi}]$ + lề.
5. Đầu ra: băng thông chiếm dụng $B_h$, tâm phổ (trọng tâm), SNR trong băng $=\dfrac{\sum_{band}(P-N)}{\sum_{band}N}$.
6. Lọc: nhân phổ FFT với cửa sổ thông dải có sườn cos mềm rộng $\max(0.1B_h,4f_s/N)$, IFFT. Xử lý trên đoạn mở rộng ±48 mẫu để giảm hiệu ứng biên.

Tăng ích: SNR trong băng cao hơn SNR toàn băng khoảng $10\log_{10}(f_s/B_h)$ (ví dụ +9 dB khi B_h = 12.5 MHz ở fs = 100 MHz). Đây là điều kiện để nhận dạng tốt ở SNR 8–10 dB.

### 6.4 Tần số tức thời (`dsp.inst_freq`)

Từ pha sai phân bậc 1:

$$ \hat f[n]=\frac{f_s}{2\pi}\,\angle\!\left(y[n+1]\,y^*[n]\right) $$

Lấy **trung vị 9 điểm** (loại bỏ xung nhọn do nhảy pha π ở biên chip mã pha – điểm mấu chốt để mã pha xuất hiện "phẳng") rồi trung bình trượt 9 điểm. Độ lệch chuẩn ước lượng (một mẫu) $\sigma_f\approx\dfrac{f_s}{2\pi\sqrt{\text{SNR}}}$; trung vị/trung bình giảm đáng kể. Bỏ 5 % hai đầu xung (hiệu ứng sườn và lọc).

Độ rộng phân vị $R=P_{95}-P_5$ của $\hat f$ được dùng làm thước đo "độ biến thiên tần số".

### 6.5 Quyết định nhánh: điều tần hay sóng mang không đổi

$$ \frac{R}{B_h}>0.35\ \wedge\ R>\frac{2}{\tau}\ \Rightarrow\ \text{nhánh FM};\qquad \text{ngược lại}\ \Rightarrow\ \text{nhánh CW/PM} $$

Chia $R$ cho $B_h$ làm phép đo **không phụ thuộc thang** và tự hiệu chỉnh theo nhiễu (vì $B_h$ đã co lại theo băng thật của tín hiệu).

### 6.6 Nhánh điều tần (`_analyze_fm`)

**(a) Phát hiện FSK bằng biểu đồ tần số.** Lập histogram 48 bin của $\hat f$; bin "trống" nếu < 4 % bin cao nhất; cụm = chuỗi bin không trống liên tiếp (cho phép hở 1 bin); giữ cụm có ≥ 3 % mẫu. FSK nếu có ≥ 2 cụm và các cụm chứa ≥ 85 % mẫu (phần còn lại là chuyển tiếp). Liên tục (LFM/NLFM/SFM) không có vùng trống.

*Tham số FSK:* tần số mức = trọng tâm cụm; gán mỗi mẫu cho mức gần nhất, mã hóa độ dài chạy, loại run quá ngắn, gộp run kề cùng mức; $T_h$ = run trong ngắn nhất (bỏ run đầu/cuối bị cắt) → số bước $N_h=\text{round}(\tau/T_h)$; chuỗi nhảy lấy mẫu giữa mỗi bước. **Costas** nếu số mức = số bước ≥ 4, các mức cách đều, chuỗi là hoán vị và thỏa tính chất hiệu khác nhau.

**(b) LFM / NLFM / SFM (liên tục)** – lấy $f(t)$ ($\Delta$-trơn), ba phép đo:

1. **Hồi quy tuyến tính** $f=kt+f_0$ → hệ số góc $k$.
2. **Độ phi tuyến hệ thống:** phần dư $e=f-(kt+f_0)$ được **làm trơn rộng** (cửa sổ τ/10) để triệt nhiễu rồi lấy rms chia cho độ rộng $P_{98}-P_2$. LFM: ≲ 0.5 %; NLFM luật tan: ≈ 3.5 %; ngưỡng 1.5 %.
3. **Số cực trị nổi bật** (đỉnh/đáy với độ nổi ≥ 30 % độ rộng, sau làm trơn τ/14): ≥ 2 ⇒ SFM.

Ước lượng tham số:

* **LFM:** $B=|k|\tau$, hướng quét theo dấu $k$, $B\tau$, độ phân giải $1/B$.
* **SFM:** $f_m$ = đỉnh FFT (zero-pad ×16) của $f-\bar f$; bình phương tối thiểu $f\approx a\cos 2\pi f_mt+b\sin2\pi f_mt+c$ → $\Delta f=\sqrt{a^2+b^2}$, $\beta=\Delta f/f_m$, số chu kỳ $f_m\tau$, Carson.
* **NLFM:** $B=P_{98}-P_2$, độ phi tuyến, tỉ số độ dốc đầu/giữa $\big|\dot f_{\mathrm{ends}}\big|/\big|\dot f_{\mathrm{mid}}\big|$ (tan: > 1).

### 6.7 Nhánh sóng mang không đổi (`_analyze_psk`)

Các bước:

1. **Tần số mang** $f_0$ = trung vị của pha sai phân (bền với các bước nhảy thưa). Hạ tần: $z[n]=y[n]e^{-j2\pi f_0n/f_s}$.
2. **Dò điểm nhảy pha:** tại mỗi $n$, so pha trung bình 3 mẫu phía trước và phía sau:
   $$ s[n]=\left|\angle\!\left(\sum_{i=0}^{2}z[n+i]\ \Big(\sum_{i=1}^{3}z[n-i]\Big)^{\!*}\right)\right| $$
   Đỉnh cục bộ $s>0.6$ rad (cách nhau ≥ 3 mẫu) là biên chip. Nếu có < 3 điểm nhảy ⇒ **CW** (hoặc "không điều chế").
3. **Chu kỳ chip $T_c$:** các vị trí nhảy $J_i$ là bội của $T_c$ ⇒ quét $T$ và tính độ kết hợp
   $$ S(T)=\frac1{|J|}\left|\sum_i e^{j2\pi J_i/T}\right| $$
   (periodogram của tập điểm). Mỗi bội $T_c/m$ cũng cho đỉnh ⇒ chọn $T$ **lớn nhất** có $S\ge0.9\max S$. Tinh chỉnh ±1 % bằng lưới mịn. Pha lưới $b_0=\arg\sum e^{j2\pi J_i/T_c}\cdot T_c/2\pi$; $N_c=\text{round}\!\left(\dfrac{N-b_0}{T_c}\right)$.
   Độ chính xác thực tế (§9): sai số $T_c$ < 0.1 %.
4. **Pha mỗi chip:** trung bình phức $c_k$ phần giữa chip (25–75 %), tránh vùng chuyển tiếp. **Sai phân** $\Delta_k=\angle(c_{k+1}c_k^*)$ — *không phụ thuộc pha tuyệt đối và sai lệch sóng mang nhỏ* (chỉ cộng một hằng nhỏ vào mọi $\Delta_k$).
5. **Kiểm tra mạng M mức:** với $M\in\{2,4,8,16\}$, hằng số lệch $b=\angle\,\overline{e^{jM\Delta}}/M$, phần dư $r=\Delta-b-\tfrac{2\pi}{M}\text{round}(\cdot)$; chấp nhận M nhỏ nhất nếu rms$(r)<\min(0.4,\,0.17\cdot2\pi/M)$ và độ kết hợp $|\overline{e^{jM\Delta}}|>0.6$.
6. **BPSK (M=2):** giải mã tích lũy dấu $c_{k+1}=c_k\cdot\text{sign}\cos(\Delta_k-b)$ → mã ±1 (bất định dấu toàn cục). Nhận dạng: bảng Barker (kể cả đảo/đảo dấu); độ dài $2^n-1$ và tự tương quan chu kỳ $=-1$ mọi độ lệch ⇒ chuỗi m; còn lại "mã nhị phân bất kỳ". Tính PSL tự tương quan không chu kỳ.
7. **Cấu trúc bậc hai** (thử trước QPSK vì Frank N=4 cũng có M=4):
   * **Frank/P1:** $\Delta^2_k=\angle e^{j(\Delta_{k+1}-\Delta_k)}$ gần 0 trừ N−1 bước nhảy cỡ $2\pi/N$ cách đều N chip, với $N_c=N^2$. Phân biệt Frank/P1: nhóm đầu của Frank có $\Delta\approx0$; P1 thì $\Delta_{1}=-\pi(N-1)/N\neq0$.
   * **P3/P4:** $\Delta_k$ (đã `unwrap`) tuyến tính theo $k$ với độ dốc $\approx2\pi/N_c$, phần dư nhỏ.
8. **QPSK:** M=4 và không có cấu trúc bậc hai → pha chip (so chip 0) lượng tử $\times\pi/2$.

### 6.8 Nén xung và các chỉ tiêu chất lượng dạng sóng

Phần mềm tính đầu ra bộ lọc phối hợp với chính xung: $R(\tau_d)=\big|\mathcal F^{-1}\{|X(f)|^2\}\big|$ → độ rộng −3 dB (độ phân giải), hệ số nén thực $\tau/\Delta t_{-3dB}$, PSL; hiển thị ở thẻ "Phổ & nén xung".

---

## 7. Thuật toán nhận dạng – cây quyết định

```mermaid
flowchart TD
  S[Xung đã tách + lọc dải] --> R{R/B_h > 0.35<br/>và R > 2/τ?}
  R -- Có: tần số biến thiên --> H{Histogram f có<br/>≥2 cụm tách rời?}
  H -- Có --> FSK[FSK: BFSK / MFSK / Costas]
  H -- Không --> E{≥ 2 cực trị<br/>nổi bật?}
  E -- Có --> SFM
  E -- Không --> L{phi tuyến hệ thống<br/>< 1.5 % ?}
  L -- Có --> LFM
  L -- Không --> NLFM
  R -- Không: sóng mang hằng --> J{Số điểm nhảy pha ≥ 3?}
  J -- Không --> CW
  J -- Có --> M{Mạng pha M?}
  M -- M=2 --> BPSK
  M -- khác --> Q{Cấu trúc bậc hai?}
  Q -- Δ² bậc thang, Nc=N² --> FR[Frank / P1]
  Q -- Δ tuyến tính --> P34[P3 / P4]
  Q -- không, M=4 --> QPSK
```

**Độ tin cậy** (`confidence`) mỗi xung là hàm biên độ quyết định (độ lệch so với ngưỡng): ví dụ LFM $=1-0.5\,\text{rel}/0.015$; BPSK $=1-\text{rms}/0.4$; FSK 0.9 cố định. Kết luận bản ghi: dạng nhiều phiếu nhất; tên chi tiết nhiều nhất trong dạng đó.

**Các ngưỡng** nằm ngay trong mã (`classify.py`), có chú thích; được chỉnh bằng bộ sinh dữ liệu giả lập và kiểm chứng bằng Monte-Carlo (`scripts/benchmark.py`).

---

## 8. Thiết kế giao diện

Giao diện PySide6 (Qt 6) + Matplotlib (backend Qt, thanh công cụ zoom/pan/lưu ảnh).

```
┌────────────┬──────────────────────────────────────────────────────────┐
│ Bản ghi    │ [1 Chuỗi xung][2 Nội xung][3 Phổ & nén xung][4 Kết quả][5 Hàng loạt]│
│ (danh sách │                                                          │
│  file)     │      Vùng đồ thị / bảng của thẻ đang chọn                │
│ fs, định   │                                                          │
│ dạng (khi  │                                                          │
│ thiếu json)│                                                          │
│ [Phân tích │                                                          │
│  lại]      │                                                          │
└────────────┴──────────────────────────────────────────────────────────┘
 Thanh trạng thái: số xung – dạng điều chế – (nhãn thật nếu có)
```

| Thẻ | Nội dung |
|---|---|
| 1. Chuỗi xung | I/Q theo thời gian, vùng xung phát hiện được (đánh số), đường bao dBFS và nền nhiễu |
| 2. Nội xung | Chọn xung số k: đường bao; **f(t)** (kèm mức FSK/biên chip); **pha** đã bỏ sóng mang; **STFT**; nhãn kết luận + độ tin cậy |
| 3. Phổ & nén xung | Phổ công suất + dải chiếm dụng + tâm phổ; tự tương quan (nén xung) với độ phân giải và hệ số nén |
| 4. Kết quả | Bảng tham số của xung đang chọn và báo cáo văn bản cho toàn bản ghi |
| 5. Đánh giá hàng loạt | Chạy trên cả thư mục: nhãn thật, kết quả, xung đúng/tổng, ĐÚNG/SAI |

Menu: **Tệp** (mở bản ghi/thư mục, xuất JSON/TXT, thoát), **Công cụ** (hộp thoại *Sinh tín hiệu giả lập*, *Sinh bộ dữ liệu mẫu*, *Đánh giá hàng loạt*), **Trợ giúp**.

*Quy trình người dùng điển hình:* mở thư mục `data/` → chọn file trong danh sách → phần mềm tự phân tích → xem thẻ 2/3 → xuất báo cáo. Hoặc *Công cụ ▸ Sinh tín hiệu giả lập*, đổi SNR/B/PW và xem phần mềm nhận dạng ra sao.

### 8.1 Chế độ phân tích thủ công

Bảng **Phân tích thủ công** (dock bên phải) bật bằng ô *Bật chế độ phân tích thủ công*. Các lựa chọn được gói trong lớp `classify.Options` và chuyển xuống toàn bộ chuỗi xử lý (`analyze_record → analyze_pulse`); mặc định của `Options` chính là chế độ tự động nên hai chế độ cho kết quả như nhau khi chưa chỉnh gì. Mỗi thay đổi tự phân tích lại (có thể tắt *Tự áp dụng*), giữ nguyên xung đang xem; nút *Mặc định* đặt lại.

| Nhóm | Tham số | Tác dụng |
|---|---|---|
| **Loại tín hiệu** | Tự động / CW / LFM / NLFM / SFM / FSK / BPSK / QPSK / Frank-P1 / P3-P4 | Ép chọn nhánh (FM hoặc điều pha) và bộ ước lượng của họ đó, **bỏ qua cây quyết định**; vẫn tính đủ tham số của họ được chọn (vd. ép LFM cho NLFM → vẫn cho k, B, độ phi tuyến). |
| Tiền xử lý | Băng lọc: tự động / thủ công (f thấp, f cao; nút *Lấy băng từ xung hiện tại*) / tắt | Đặt băng thông của bộ lọc tăng SNR; tắt để xem ảnh hưởng của nhiễu ngoài băng. |
| | Cửa sổ trung vị, trung bình của f(t); % cắt đầu/cuối | Đánh đổi giữa nhiễu và độ phân giải thời gian của f(t). Trung vị lớn che các bước nhảy ngắn. |
| | Ngưỡng phát hiện xung | Hệ số ngưỡng giữa nền nhiễu và đỉnh (§6.2). |
| Điều tần (LFM/NLFM/SFM/FSK) | Ngưỡng R/B_h | Ranh giới nhánh điều tần/sóng mang không đổi (chỉ khi Tự động). |
| | Ngưỡng phi tuyến | Ranh giới LFM ↔ NLFM (§6.6). |
| | Độ nổi cực trị | Số đỉnh/đáy của f(t) để kết luận SFM. |
| | Số mức FSK (0 = tự động), ngưỡng bin rỗng | Ép số mức bằng k-means khi histogram không tách rõ. |
| Điều pha (BPSK/QPSK/đa pha) | Ngưỡng nhảy pha (rad) | Độ lớn bước nhảy tối thiểu để tính là biên chip. |
| | Độ rộng chip (µs) | Ép $T_c$ khi dò tự động sai (vd. mã có chuỗi dài cùng dấu). |
| | Số mức pha M (2/4/8/16) | Ép mạng pha thay cho dò tự động. |

Chỉ các tham số liên quan tới loại tín hiệu đang chọn được mở (các ô còn lại mờ đi) và có chú giải khi rê chuột. *Đánh giá hàng loạt* luôn chạy ở chế độ tự động để kết quả so sánh được.

Mọi thao tác nặng chạy tuần tự trong luồng GUI với con trỏ chờ (một bản ghi < 1 s); phân tích hàng loạt dùng hộp thoại tiến trình, có thể hủy.

---

## 9. Kiểm thử và kết quả

### 9.1 Kiểm thử tự động (`pytest -q tests`)

* 15 dạng × 2 mức SNR (12, 20 dB): phân loại đúng tất cả 6 xung.
* 5 dạng trên IF thực (đường Hilbert).
* Độ chính xác tham số (băng thông LFM, mã Barker-13, số bước Costas, PRI).
* Bản ghi chỉ có nhiễu → không phát hiện xung.

### 9.2 Monte-Carlo độ chính xác phân loại (`scripts/benchmark.py`)

Mỗi ô: 15 dạng × 6 lần × 4 xung; PW 8–15 µs, B 8–25 MHz ngẫu nhiên, lệch tần ±6 MHz, fs = 100 MHz; SNR = **mỗi mẫu trong toàn băng**; số liệu là tỉ lệ **xung** đúng họ.

| Họ | 6 dB | 8 dB | 10 dB | 15 dB | 25 dB |
|---|---|---|---|---|---|
| BPSK | 100% | 100% | 100% | 100% | 100% |
| CW | 100% | 100% | 100% | 100% | 100% |
| FRANK_P1 | 75% | 94% | 100% | 100% | 100% |
| FSK | 100% | 100% | 100% | 100% | 100% |
| LFM | 100% | 100% | 100% | 100% | 100% |
| NLFM | 96% | 92% | 96% | 100% | 100% |
| P3_P4 | 98% | 100% | 100% | 100% | 100% |
| QPSK | 100% | 100% | 100% | 100% | 100% |
| SFM | 100% | 100% | 100% | 100% | 100% |
| **Tổng** | **96.1%** | **98.6%** | **99.7%** | **100.0%** | **100.0%** |

Bộ dữ liệu mẫu `data/`: **50/50** bản ghi đúng tất cả xung (`python -m ip_analyzer evaluate data`).

### 9.3 Độ chính xác ước lượng tham số (SNR 10 → 20 dB)

| Tham số | Sai số trung bình | Độ lệch chuẩn |
|---|---|---|
| Băng thông LFM B | −1.2 % → −0.6 % | 0.25 % → 0.05 % |
| Tần số điều chế SFM $f_m$ | +0.1 % | < 0.01 % |
| Độ lệch tần SFM $\Delta f$ | −1.3 % → −0.3 % | 0.2 % → 0.05 % |
| Độ rộng chip (BPSK/QPSK/P4) | ≤ 0.02 % | ≤ 0.1 % |
| Độ rộng bước nhảy Costas | −0.5 % | 0.1 % |
| Khoảng cách mức Costas | −1.2 % → −0.3 % | 0.6 % |
| PW | −0.5 % | – |
| TOA | ≈ 30 ns (độ trễ nửa sườn) | – |
| PRI | 5·10⁻⁵ tương đối | – |

*(Sai số B hơi âm do $f(t)$ bị làm trơn/bỏ 5 % hai đầu — có thể hiệu chỉnh nếu cần.)*

---

## 10. Đóng gói, triển khai

* **Chạy từ mã nguồn:**
  ```bash
  pip install -r requirements.txt
  python -m ip_analyzer            # giao diện
  python -m ip_analyzer generate --out data
  python -m ip_analyzer analyze data/LFM_UP_snr15.bin
  python -m ip_analyzer evaluate data
  ```
* **Phần mềm độc lập (không cần Python):** `python scripts/build_exe.py` dùng PyInstaller tạo `dist/IP_Analyzer/` (Windows: `IP_Analyzer.exe`). Workflow `.github/workflows/build.yml` dựng sẵn bản Windows/Linux/macOS và đính kèm vào artifact (và vào Release khi đẩy thẻ `v*`).
* Yêu cầu: Windows 10+/Linux/macOS, RAM ≥ 4 GB.

---

## 11. Hạn chế và hướng phát triển

**Hạn chế hiện tại**

* Phân tích **từng xung độc lập**; chưa gộp nhiều xung để tăng SNR/đo ổn định pha giữa các xung (coherent integration).
* Giả thiết tín hiệu băng đơn và **≥ 8 mẫu/chip**; bước nhảy pha nhỏ (< 0.6 rad) không được dò → chip có pha gần nhau có thể bị gộp.
* P3 và P4 chỉ phân biệt được khi biết sóng mang tuyệt đối (chúng khác nhau một độ dịch tần = nửa tốc độ chip) → báo là "P3/P4"; tương tự Frank/P1 dựa vào nhóm đầu.
* SNR < 6 dB/mẫu: tỉ lệ đúng giảm (Frank/P1 và NLFM nhạy nhất).
* Chưa xử lý xung chồng lấn thời gian, đa tín hiệu đồng thời, hay biên độ điều chế nội xung (AM/ASK).
* Dữ liệu giả lập là mô hình lý tưởng: chưa có méo phi tuyến PA, mất cân bằng I/Q, jitter lấy mẫu, đa đường.

**Hướng phát triển**

1. Thêm dạng: Zadoff–Chu, mã Golay/bù, P1–P2 đủ, Taylor/T1–T4, bước tần-chirp, điều chế lai (LFM+BPSK), ASK.
2. Bộ phân loại học máy (CNN trên STFT/CWD) làm đối chứng, kết hợp với bộ luật hiện tại.
3. Phân tích đa xung (coherent): ước lượng ổn định pha, jitter PRI nhỏ, quét ăng-ten.
4. Hỗ trợ đọc dữ liệu thực: SigMF, WAV IQ, định dạng ADC thông dụng; dòng dữ liệu liên tục (streaming) với bộ đệm vòng.
5. Hiệu chỉnh sai số hệ thống (bù bias băng thông), ước lượng cực đại hợp lý (ML) cho tham số LFM/SFM, ước lượng bằng biến đổi Wigner/Hough.

---

## 12. Tài liệu tham khảo

1. M. A. Richards, *Fundamentals of Radar Signal Processing*, McGraw-Hill – nén xung, hàm bất định, mã pha.
2. N. Levanon, E. Mozeson, *Radar Signals*, Wiley – LFM, NLFM, Barker, polyphase (Frank, P1–P4), Costas.
3. B. L. Lewis, F. F. Kretschmer, "Linear frequency modulation derived polyphase pulse compression codes", *IEEE Trans. AES*, 1982 (P3, P4); "A new class of polyphase pulse compression codes and techniques" (P1, P2), 1981.
4. R. L. Frank, "Polyphase codes with good nonperiodic correlation properties", *IEEE Trans. IT*, 1963.
5. J. P. Costas, "A study of a class of detection waveforms having nearly ideal range–Doppler ambiguity properties", *Proc. IEEE*, 1984.
6. P. E. Pace, *Detecting and Classifying Low Probability of Intercept Radar*, Artech House – nhận dạng điều chế nội xung LPI.
7. R. G. Wiley, *ELINT: The Interception and Analysis of Radar Signals*, Artech House – phân tích tham số xung.
8. S. M. Kay, *Fundamentals of Statistical Signal Processing: Estimation Theory* – ước lượng tần số/pha, giới hạn Cramér–Rao.
