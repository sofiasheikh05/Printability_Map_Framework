# RHEA-AM Codebase 종합 분석 보고서

## 개요
이 문서는 Sofia Sheikh et al.의 npj Computational Materials 논문에 기반한 Additive Manufacturing Printability Map 생성 코드의 종합적인 분석입니다.

---

## 1. 코드 구조 및 워크플로우

### 1.1 전체 파이프라인 실행 흐름

```
┌─────────────────────────────────────────────────────────────────┐
│                    MAIN ENTRY POINT                             │
│                  05_Print_Package.py:1229                       │
└─────────────────────┬───────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 1: Input Loading (Lines 1237-1259)                        │
│  - Thermo-Calc CSV (THERMOCALC_Cantor.csv)                      │
│  - Composition CSV (Cantor.csv)                                 │
│  - Process Parameters (Power, Velocity, etc.)                   │
└─────────────────────┬───────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 2: Composition Processing (Lines 1279-1412)               │
│  - at% ↔ wt% 변환                                              │
│  - CBFV Feature 생성 (Oliynyk dataset, 132 features)            │
│  - Formula string 생성                                          │
└─────────────────────┬───────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 3: ROM_THERMO() - Lines 41-123                            │
│  - Rule of Mixtures 열물성 계산                                 │
│  - Molecular weight, Density, Tm, Tb, Tsint                     │
└─────────────────────┬───────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 4: melt_pool_dimensionless() - Lines 129-402              │
│  - 무차원 파라미터 계산 (B, p)                                  │
│  - Energy density (VED, SED, LED)                               │
│  - Absorptivity (Drude model)                                   │
└─────────────────────┬───────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 5: E-T Thermal Model Selection (Lines 1442-1477)          │
│  ┌─────────────┬─────────────┬─────────────────────────┐        │
│  │   scaled    │     NN      │      analytical         │        │
│  │ Lines 406-490│ Lines 494-638│ Lines 647-883         │        │
│  └─────────────┴─────────────┴─────────────────────────┘        │
└─────────────────────┬───────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 6: Post-Processing                                        │
│  - cooling_rate() - Lines 1028-1043                             │
│  - keyholing_normalized() - Lines 995-1026                      │
│  - keyholing_criteria() - Lines 1047-1078                       │
│  - GS_depth() - Lines 981-992 (Keyhole depth correction)        │
│  - lof_criteria() - Lines 1081-1131                             │
│  - balling() - Lines 1134-1196                                  │
└─────────────────────┬───────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 7: Defect Classification (Lines 1551-1727)                │
│  - 12 criteria combinations 평가                                │
│  - failure_mode 분류 (Success/LOF/Keyholing/Balling)            │
└─────────────────────┬───────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 8: Output Generation (Lines 1756-1758)                    │
│  - Package_output_*.csv (Main output)                           │
│  - Material_PROP_*.csv                                          │
│  - ET_*.csv                                                     │
│  - parameters_*.csv                                             │
└─────────────────────────────────────────────────────────────────┘
```

### 1.2 파일 구조

```
RHEA-AM/
├── 05_Print_Package.py          # Main script (1,760 lines)
├── Cantor.csv                   # Sample composition input
├── THERMOCALC_Cantor.csv        # Thermo-Calc properties
├── requirements.txt             # Dependencies
├── README.md                    # Documentation
├── cbfv/                        # CBFV package (external)
│   └── composition.py
└── ET_Models/
    ├── Analytical_ET/
    │   ├── matfile.py           # Material database (33 alloys)
    │   ├── sasha.c              # C integration kernel
    │   ├── libsasha.so          # Linux compiled library
    │   └── libsasha.dylib       # Mac compiled library
    └── ET_NN_Nov11/             # Neural Network models
        ├── classifier_4_classes_119.pkl
        ├── scaler_x_all_119.pkl
        ├── Class_1_regression/Class_1_regression.h5
        ├── Class_2_regression/Class_2_regression.h5
        ├── Class_3_regression/Class_3_regression.h5
        ├── Tmin_Tmax/Regression_Tmin_Tmax.h5
        └── Y_*_transformation_*.pkl (scalers)
```

### 1.3 실행 방법

```bash
# 1. 의존성 설치
pip install -r requirements.txt

# 2. CBFV 패키지 설치 (별도)
# https://github.com/kaaiian/CBFV 에서 다운로드

# 3. 실행
python 05_Print_Package.py
```

---

## 2. Input 요구사항

### 2.1 필수 Input 파일

#### A. Composition File (예: `Cantor.csv`)
**위치**: `05_Print_Package.py:1242-1243`
```python
file_name = 'Cantor'
composition_df = pd.read_csv(file_name + '.csv')
```

**형식**:
| Column | 설명 | 예시 |
|--------|------|------|
| Comp_point | 조성 식별 번호 | 178 |
| Fe, Co, Cr, Mn, Ni... | 원소별 함량 | 20 |
| Unit [at% or wt%] | 단위 | at% |

**현재 Cantor alloy 예시**:
```csv
,Fe,Co,Cr,Mn,Ni,Comp_point,Unit [at% or wt%]
178,20,20,20,20,20,,at%
```

#### B. THERMOCALC 파일 (예: `THERMOCALC_Cantor.csv`)
**위치**: `05_Print_Package.py:1240`
```python
thermo_calc_df = pd.read_csv('THERMOCALC_Cantor.csv')
```

**필수 열 (56개 properties)**:
| Column Name | 단위 | 설명 |
|-------------|------|------|
| PROP LT (K) | K | Liquidus Temperature |
| PROP ST (K) | K | Solidus Temperature |
| Prop RT Density (g/cm3) | g/cm³ | Room Temp Density |
| Prop Liquidus Density (g/cm3) | g/cm³ | Liquidus Density |
| Prop Liquidus Thermal diffusivity (m2/s) | m²/s | Thermal Diffusivity |
| Prop Liquidus Thermal conductivity (W/(mK)) | W/(m·K) | Thermal Conductivity |
| Prop Liquidus Heat capacity (J/(mol K)) | J/(mol·K) | Heat Capacity |
| Prop Liquidus Electric resistivity (Ohm m) | Ω·m | Electric Resistivity |
| EQUIL Liquidus Surface Tension (N/m) | N/m | Surface Tension |
| EQUIL Liquidus H (J/mol) | J/mol | Enthalpy at Liquidus |
| EQUIL RT H (J/mol) | J/mol | Enthalpy at RT |
| Latent Heat Fusion (J) | J | Latent Heat |
| Kou Criteria | - | Hot Cracking |

### 2.2 Cantor Alloy (FCC) 하드코딩 위치

| 항목 | 파일 | 라인 | 현재 값 |
|------|------|------|---------|
| 조성 파일명 | 05_Print_Package.py | 1242 | `'Cantor'` |
| Thermo-Calc 파일 | 05_Print_Package.py | 1240 | `'THERMOCALC_Cantor.csv'` |
| 출력 파일명 | 05_Print_Package.py | 678 | `'ET_Cantor_package.csv'` |
| Database 설정 | THERMOCALC_Cantor.csv | Column 'Database' | `TCHEA6` |

### 2.3 RHEA 원소로 변경 시 수정 파일

**필수 수정 파일**:

1. **새 조성 CSV 파일 생성** (예: `RHEA.csv`)
```csv
,W,Mo,Ta,Nb,V,Comp_point,Unit [at% or wt%]
1,20,20,20,20,20,,at%
```

2. **새 THERMOCALC CSV 파일** (예: `THERMOCALC_RHEA.csv`)
   - Thermo-Calc 또는 CALPHAD 소프트웨어로 계산 필요
   - RHEA용 데이터베이스 필요 (예: TCHEA6 또는 TCNI)

3. **05_Print_Package.py 수정**:
```python
# Line 1240
thermo_calc_df = pd.read_csv('THERMOCALC_RHEA.csv')

# Line 1242
file_name = 'RHEA'
```

---

## 3. 4가지 핵심 모듈 분석

### 3.A CALPHAD & Rule-of-Mixtures

#### 열물성 계산 코드 위치

| 함수 | 위치 | 역할 |
|------|------|------|
| `ROM_THERMO()` | Lines 41-123 | Rule of Mixtures 기반 열물성 계산 |

**계산되는 물성**:
```python
# 05_Print_Package.py:117-121
results_df['ROM_Molecular_Weight [g/mol]'] = mol_weight
results_df['ROM_Density_ROM kg/m3'] = density_list
results_df['ROM_Melting_Temp_[K]'] = T_m
results_df['ROM_Boiling_Temp_[K]'] = T_b
results_df['ROM_Sintering_Temp_[K]'] = T_sint  # 0.3 × Tm
```

**Input/Output 형식**:
```python
# Input
results_df: DataFrame with columns ['Elements_active', 'atomic_per']

# Output
results_df: DataFrame with added columns:
  - ROM_Molecular_Weight [g/mol]
  - ROM_Density_ROM kg/m3
  - ROM_Melting_Temp_[K]
  - ROM_Boiling_Temp_[K]
  - ROM_Sintering_Temp_[K]
```

**melt_pool_dimensionless() 추가 계산** (Lines 129-402):
```python
# Enthalpy calculations (Lines 147-156)
results_df['equil_SR_K'] = results_df['PROP LT (K)'] - results_df["PROP ST (K)"]
results_df['H_total_Jmol'] = results_df['EQUIL Liquidus H (J/mol)'] - results_df['EQUIL RT H (J/mol)']
results_df['eff_Cp_(J/molK)'] = results_df['H_total_Jmol']/T_liquidus_298
results_df['H_boiling_(J/mol)'] = 10*R*results_df['PROP LT (K)']

# Specific enthalpy & normalized enthalpy (Lines 251-252)
H_specific = (absorp_drude_calc * P)/((np.pi)*(np.sqrt(thermal_diff*v*(beam_rad**3))))
H_normalized = H_specific/h_s
```

#### 열역학 데이터베이스 교체 방법

**현재 사용 데이터베이스**: TCHEA6 (Thermo-Calc HEA database)

**교체 방법**:
1. Thermo-Calc/Pandat 등에서 RHEA용 데이터베이스 사용 (예: TCHEA6, TCNI, MOBHEA)
2. 새 CSV 파일 생성 (동일한 56개 열 구조 유지)
3. 주요 물성값 확인:
   - Liquidus/Solidus 온도
   - 각 온도에서의 열전도도, 밀도, 비열
   - Surface tension, Electric resistivity

**RHEA 원소 특성 고려사항**:
- W, Mo, Ta, Nb, V 등은 BCC 구조 → FCC Cantor alloy와 다른 물성
- 높은 융점 (>2000°C) → 더 높은 레이저 파워 필요
- PyMatGen/Mendeleev 데이터 확인 필요 (Lines 73-104)

---

### 3.B 고속 열 모델 (Thermal Models)

#### 3가지 E-T 모델 구현

| 모델 | 함수 | 위치 | 특징 |
|------|------|------|------|
| Scaled | `scaled_ET()` | Lines 406-490 | 가장 빠름, p≤1 제한 |
| Neural Network | `ET_NN()` | Lines 494-638 | 정확, pre-trained |
| Analytical | `analytical_ET()` | Lines 647-883 | 가장 정확, 느림 |

#### E-T 모델 선택
**위치**: `05_Print_Package.py:1235`
```python
e_t_model_type = 'NN'  # Options: 'analytical', 'NN', 'scaled'
```

#### A. Scaled E-T Model (Lines 406-490)

**핵심 수식**:
```python
# Peak Temperature (Line 416)
T_max_scaled = T_liquidus*(2.1-1.9*p+0.67*(p**2))*B  # Valid for p<1

# Melt Pool Dimensions (Lines 426-442)
# Depth
s = (a/np.sqrt(p))*(0.008-0.0048*B-0.047*p-0.099*B*p+...)

# Length
l = (a/(p**2))*(0.0053-0.21*p+1.3*(p**2)+...)

# Width
w = (a/(B*(p**3)))*(0.0021-0.047*p+0.34*(p**2)-...)
```

**제약 조건**: `p ≤ 1` (Line 415)
```python
if dimensionless_df.loc[i,'p'] <= 1:
    # Calculate
else:
    T_max_scaled = np.NAN
```

#### B. Neural Network Model (Lines 494-638)

**모델 파일 위치**: `/ET_Models/ET_NN_Nov11/`

| 파일 | 용도 | 크기 |
|------|------|------|
| classifier_4_classes_119.pkl | 4-class classifier | 46 KB |
| scaler_x_all_119.pkl | Input scaler | 732 B |
| Class_1_regression.h5 | Class 1 LSTM | 3.3 MB |
| Class_2_regression.h5 | Class 2 LSTM | 3.3 MB |
| Class_3_regression.h5 | Class 3 LSTM | 3.3 MB |
| Regression_Tmin_Tmax.h5 | Temperature prediction | 3.3 MB |

**Input Features** (8개, Line 517-524):
```python
data['v'] = dimensionless_df['Velocity_m/s']
data['P'] = dimensionless_df['Power']
data['twoSigma'] = dimensionless_df["Beam_diameter_m"]
data['A'] = dimensionless_df['Absorptivity']
data['tMelt'] = dimensionless_df['T_liquidus']
data['rho'] = dimensionless_df["Density_kg/m3"]
data['k'] = dimensionless_df['thermal_cond_liq']
data['cp'] = dimensionless_df['Cp_J/kg']
```

**Output**: length, width, depth, Tmax, Tmin

**재훈련 필요 여부**:
- **RHEA에 대해 재훈련 권장**
- 현재 모델은 다른 합금 데이터로 훈련됨
- RHEA의 높은 융점과 다른 열물성 때문에 정확도 저하 가능
- 대안: Analytical 모델 사용 (범용적)

#### C. Analytical E-T Model (Lines 647-883)

**핵심 구조**:
```python
# Simulation Domain (Lines 684-687)
domain = np.array([1200.0, 1200.0, 1000.0])  # microns [x, y, z]
spatialRes = 1.0  # microns

# Integration Kernel (Lines 923-927) - sasha.c
def sasha_int(t, x, y, z, p):
    intpre = 1.0/((4*p*t + 1)*np.sqrt(t))
    intexp = (-(z**2)/(4*t))-(((y**2)+(x-t)**2)/(4*p*t + 1))
    return intpre * np.exp(intexp)
```

**C 라이브러리 사용** (Lines 808-816):
```python
if osType == 'darwin':
    libpath = 'libsasha.dylib'
elif osType in 'linux2':
    libpath = './libsasha.so'
```

#### 레이저 파워/스캔 속도 설정 위치

**위치**: `05_Print_Package.py:1249-1255`
```python
power_w = list(np.arange(20,401,1))           # 20-400 W, 1W step
vel_ms = list(np.arange(0.02,3.001,0.001))    # 0.02-3.0 m/s
powder_thickness = [40]                        # 40 μm
hatch_spacing = [80]                           # 80 μm
d_laser = [80]                                 # 80 μm beam diameter
powder_grain_size = [20]                       # 20 μm
laser_wavelength_nm = [1070]                   # 1070 nm (Yb laser)
```

---

### 3.C 결함 판별 기준 (Defect Criteria)

#### 12가지 결함 기준 구현 위치

| 결함 | 기준 | 함수/위치 | 수식 |
|------|------|-----------|------|
| **Lack-of-Fusion** | LOF1 | Lines 1647, 1674, etc. | `D ≤ t` (depth ≤ powder thickness) |
| | LOF2 | `lof_criteria()` Lines 1081-1131 | `(h/W)² + t/(t+D) ≥ 1` |
| **Keyholing** | KH1 | `keyholing_criteria()` Lines 1071-1076 | `D ≥ W/threshold` (aspect ratio) |
| | KH2 | Lines 1059-1062 | `ΔH/hs > π × Tb/Tm` |
| | KH3 | Lines 1065-1068 | `Ke ≥ 6` |
| **Balling** | Ball1 | Lines 1575, 1602, etc. | `L/W ≥ threshold` |
| | Ball2 | Lines 1559, 1588, etc. | `πW/L < √(2/3)` |

#### 각 기준의 Threshold 값

**현재 기본값** (Lines 1258-1259):
```python
dim_key_value = [1.8]    # KH1: W/D threshold
dim_ball_value = [2.0]   # Ball1: L/W threshold
```

**고정 Threshold**:
| 기준 | Threshold | 위치 |
|------|-----------|------|
| KH2 | `π × Tb/Tm` | Line 1057 |
| KH3 | `Ke ≥ 6.0` | Line 1065 |
| Ball2 | `πW/L < √(2/3) ≈ 0.816` | Lines 1559, 1588 |
| LOF2 | `≥ 1` | Line 1091 |

#### Keyholing Normalized Enthalpy 계산 (Lines 995-1026)

```python
# Ke number calculation (Lines 1010-1013)
Ke_num = absorp*P
Ke_denom = (T_liquidus - T_sub)*np.pi*density*Cp*np.sqrt(thermal_diff*vel*beam_rad**3)
Ke = Ke_num/Ke_denom
```

#### Gladush-Smurov Depth Correction (Lines 981-992)

```python
def GS_depth(dimensionless_df_row):
    # Keyhole depth correction
    gs_d = ((A*P)/(2*np.pi*T_b))*(np.log((beam_size + (thermal_diff/v))/(beam_size)))
    return gs_d
```

#### Balling Criteria 상세 (Lines 1134-1196)

**Physics-based 계산**:
```python
# Solidification time (Lines 1162-1168)
tau_1 = ((a**2 * k) / (3 * A * ka)) * np.log((To - Ta) / (Tf - Ta))  # Superheat removal
tau_2 = ((a**2 * k) / (3 * A * ka)) * (1 + ka/(2*k)) * (L/(c*(Tf-Ta)))  # Latent heat
t_solid = 2 * (tau_1 + tau_2)

# Spreading time (Line 1171)
t_spread = (p * a**3 / s)**0.5

# Base radius after solidification (Line 1174)
radius_b = a * 2.4 * (1 - np.exp(-0.9 * t_solid * (p * a**3 / s)**-0.5))

# Balling criterion (Lines 1184-1189)
if radius_b/a < 1.2599:  # Threshold
    Balling = 1.0  # True
```

#### 기준 조정 방법

```python
# 05_Print_Package.py 수정

# KH1 threshold 조정 (Line 1258)
dim_key_value = [2.5]  # Default: 1.8, 논문 기준: 2.5

# Ball1 threshold 조정 (Line 1259)
dim_ball_value = [2.3]  # Default: 2.0, 논문 기준: 2.3

# KH3 threshold 조정 (Line 1065)
if Ke >= 6.0:  # 이 값을 변경
```

---

### 3.D Printability Index 계산

#### 계산 로직 및 함수 위치

**위치**: Lines 1551-1727

**12가지 Criteria Combinations**:
```
Set 1:  LOF1 + KH1 + Ball1  (Lines 1713-1726)
Set 2:  LOF1 + KH1 + Ball2  (Lines 1695-1707)
Set 3:  LOF1 + KH2 + Ball1  (Lines 1681-1691)
Set 4:  LOF1 + KH2 + Ball2  (Lines 1666-1677)
Set 5:  LOF1 + KH3 + Ball1  (Lines 1654-1664)
Set 6:  LOF1 + KH3 + Ball2  (Lines 1639-1650)
Set 7:  LOF2 + KH1 + Ball1  (Lines 1623-1636)
Set 8:  LOF2 + KH1 + Ball2  (Lines 1609-1621)
Set 9:  LOF2 + KH2 + Ball1  (Lines 1596-1607)
Set 10: LOF2 + KH2 + Ball2  (Lines 1582-1593)
Set 11: LOF2 + KH3 + Ball1  (Lines 1568-1580)
Set 12: LOF2 + KH3 + Ball2  (Lines 1551-1564)
```

#### Process Window 정의 방법

```python
# 예시: Set 12 (LOF2 + KH3 + Ball2) - Lines 1556-1564
for i in range(len(index)):
    if dimensionless_df.at[i,'Keyholing_KH3'] == 1:
        failure_mode = 'Keyholing'
    elif ((np.pi*width)/length) < (np.sqrt(2/3)):
        failure_mode = 'Balling'
    elif dimensionless_df.at[i,'LOF2_KH3'] == 1:
        failure_mode = 'LOF'
    else:
        failure_mode = 'Success'  # Printable window
```

**분류 우선순위**: Keyholing > Balling > LOF > Success

#### 출력 형식

**Main Output Column** (failure_mode_*):
| 값 | 의미 |
|----|------|
| 'Success' | Printable (Process window 내) |
| 'LOF' | Lack-of-Fusion 결함 |
| 'Keyholing' | Keyholing 결함 |
| 'Balling' | Balling 결함 |

---

## 4. 조정 가능한 Parameters

### 4.1 Process Parameters

| Parameter | 현재값 | 위치 | 권장 범위 (RHEA) | 단위 |
|-----------|--------|------|------------------|------|
| `power_w` | 20-400 | Line 1249 | 100-500+ | W |
| `vel_ms` | 0.02-3.0 | Line 1250 | 0.1-2.0 | m/s |
| `powder_thickness` | 40 | Line 1251 | 30-60 | μm |
| `hatch_spacing` | 80 | Line 1252 | 60-120 | μm |
| `d_laser` | 80 | Line 1253 | 50-100 | μm |
| `powder_grain_size` | 20 | Line 1254 | 15-45 | μm |
| `laser_wavelength_nm` | 1070 | Line 1255 | 1060-1080 | nm |
| `T_amb` | 288 | Line 1256 | 288-473 | K |

### 4.2 Defect Criteria Thresholds

| Parameter | 현재값 | 위치 | 논문 기준 | 조정 범위 |
|-----------|--------|------|-----------|-----------|
| `dim_key_value` | [1.8] | Line 1258 | 2.5 | 1.5-3.0 |
| `dim_ball_value` | [2.0] | Line 1259 | 2.3 | 1.8-2.5 |
| KH3 Ke threshold | 6.0 | Line 1065 | 6 | 4-10 |
| Ball composition | 1.2599 | Line 1184 | 1.26 (∛2) | - |

### 4.3 Simulation Parameters

| Parameter | 현재값 | 위치 | 설명 |
|-----------|--------|------|------|
| `domain` | [1200,1200,1000] μm | Line 684 | 시뮬레이션 도메인 크기 |
| `spatialRes` | 1.0 μm | Line 687 | 공간 해상도 |
| `t0` | 300 K | Line 900 | 기판 초기 온도 |

### 4.4 E-T Model Selection

| Parameter | 옵션 | 위치 |
|-----------|------|------|
| `e_t_model_type` | 'analytical', 'NN', 'scaled' | Line 1235 |

### 4.5 RHEA 적용 시 필수 변경 사항

| 항목 | 현재 | RHEA용 | 이유 |
|------|------|--------|------|
| `power_w` 범위 | 20-400 | 100-600 | 높은 융점 |
| `vel_ms` 범위 | 0.02-3.0 | 0.1-1.5 | 열전도도 차이 |
| `e_t_model_type` | 'NN' | 'analytical' | NN 재훈련 필요 |
| Thermo-Calc DB | TCHEA6 | MOBHEA/적절한 DB | BCC phase 계산 |

---

## 5. Output 형식

### 5.1 생성되는 결과물

| 파일 | 형식 | 내용 | 위치 |
|------|------|------|------|
| `parameters_*.csv` | CSV | Process parameters, Energy densities | Line 1435 |
| `ET_*.csv` | CSV | E-T model results (L, W, D, T) | Line 1476 |
| `Material_PROP_*.csv` | CSV | All material properties | Line 1758 |
| `Package_output_*.csv` | CSV | **Main output**: All data + 12 failure modes | Line 1757 |

### 5.2 Package_output 주요 열

```
[조성 열]
- Fe, Co, Cr, Mn, Ni (또는 W, Mo, Ta, Nb, V)

[Process 열]
- Power, Velocity_m/s, Hatch_spacing_m, Powder_thick_m, Beam_diameter_m

[Melt Pool 열]
- length, width, depth, Tmax, Tmin

[Energy Density 열]
- VED_J/mm3, SED_J/mm2, LED_J/mm

[Defect Criteria 열]
- Keyholing_KH2, Keyholing_KH3, Keyholing_*
- LOF2_KH2, LOF2_KH3, LOF2_KH1_*
- Balling (composition-based)

[Failure Mode 열] (12개)
- failure_mode_LOF1KH1Ball1_*
- failure_mode_LOF1KH1Ball2_*
- failure_mode_LOF2KH2Ball1_*
- ...
```

### 5.3 Visualization 방법

**권장 시각화 (외부 도구 필요)**:
```python
import matplotlib.pyplot as plt
import pandas as pd

# Load results
df = pd.read_csv('Package_output_Cantor_NN.csv')

# Printability Map 생성
plt.figure(figsize=(10,8))
scatter = plt.scatter(df['Velocity_m/s'], df['Power'],
                     c=df['failure_mode_LOF2KH3Ball2'].map({
                         'Success': 0, 'LOF': 1, 'Balling': 2, 'Keyholing': 3
                     }),
                     cmap='RdYlGn_r', alpha=0.5)
plt.xlabel('Scan Velocity (m/s)')
plt.ylabel('Laser Power (W)')
plt.colorbar(scatter, label='Defect Type')
plt.title('Printability Map')
plt.savefig('printability_map.png', dpi=300)
```

---

## 6. RHEA 적용 체크리스트

### Phase 1: 데이터 준비 (CALPHAD)

- [ ] **Step 1.1**: RHEA 조성 결정
  - 예: W20-Mo20-Ta20-Nb20-V20 (at%)

- [ ] **Step 1.2**: RHEA.csv 파일 생성
  ```csv
  ,W,Mo,Ta,Nb,V,Comp_point,Unit [at% or wt%]
  1,20,20,20,20,20,,at%
  ```

- [ ] **Step 1.3**: Thermo-Calc/CALPHAD 계산 수행
  - 사용 DB: TCHEA6, MOBHEA, 또는 맞춤 DB
  - 계산 항목:
    - Liquidus/Solidus 온도
    - 각 온도에서의 열물성 (k, Cp, ρ, α)
    - Surface tension, Electric resistivity
    - Latent heat

- [ ] **Step 1.4**: THERMOCALC_RHEA.csv 생성
  - 56개 열 구조 유지
  - 단위 확인 (특히 g/cm³, W/(m·K), J/(mol·K))

### Phase 2: 코드 수정

- [ ] **Step 2.1**: 파일명 변경 (Lines 1240, 1242)
  ```python
  thermo_calc_df = pd.read_csv('THERMOCALC_RHEA.csv')
  file_name = 'RHEA'
  ```

- [ ] **Step 2.2**: Process parameter 조정 (Lines 1249-1256)
  ```python
  # RHEA는 높은 융점 → 더 높은 power 필요
  power_w = list(np.arange(100,601,2))      # 100-600 W
  vel_ms = list(np.arange(0.1,1.501,0.005)) # 0.1-1.5 m/s
  powder_thickness = [40]                    # 유지 또는 30-50
  hatch_spacing = [80]                       # 유지
  d_laser = [80]                             # 유지
  ```

- [ ] **Step 2.3**: E-T 모델 선택 (Line 1235)
  ```python
  e_t_model_type = 'analytical'  # NN 재훈련 전까지 analytical 사용
  ```

- [ ] **Step 2.4**: Threshold 검토 (Lines 1258-1259)
  ```python
  dim_key_value = [2.5]   # 논문 기준
  dim_ball_value = [2.3]  # 논문 기준
  ```

### Phase 3: 원소 데이터 확인

- [ ] **Step 3.1**: PyMatGen 원소 데이터 확인
  ```python
  from pymatgen.core.periodic_table import Element
  elements = ['W', 'Mo', 'Ta', 'Nb', 'V']
  for el in elements:
      e = Element(el)
      print(f"{el}: Tm={e.melting_point}, Tb={e.boiling_point}, ρ={e.density_of_solid}")
  ```

- [ ] **Step 3.2**: Mendeleev 데이터 확인 (ROM_THERMO에서 사용)
  ```python
  from mendeleev import element
  for el in ['W', 'Mo', 'Ta', 'Nb', 'V']:
      e = element(el)
      print(f"{el}: density={e.density}")
  ```

### Phase 4: 실행 및 검증

- [ ] **Step 4.1**: 테스트 실행 (소규모 grid)
  ```python
  power_w = list(np.arange(200,401,50))    # 5 points
  vel_ms = list(np.arange(0.2,1.01,0.2))   # 5 points
  ```

- [ ] **Step 4.2**: 출력 파일 검증
  - Melt pool dimensions 확인 (물리적 타당성)
  - Temperature 확인 (Tm < Tmax for melting)
  - Failure mode 분포 확인

- [ ] **Step 4.3**: Full scale 실행

### Phase 5: (선택) NN 모델 재훈련

- [ ] **Step 5.1**: RHEA 데이터로 Analytical E-T 시뮬레이션 수행
- [ ] **Step 5.2**: Training data 생성
- [ ] **Step 5.3**: Classifier + Regression 모델 재훈련
- [ ] **Step 5.4**: 새 모델 파일 저장
  ```
  ET_Models/ET_NN_RHEA/
  ├── classifier_4_classes_RHEA.pkl
  ├── scaler_x_all_RHEA.pkl
  ├── Class_*_regression_RHEA.h5
  └── Y_*_transformation_RHEA.pkl
  ```

### Phase 6: matfile.py 업데이트 (Analytical 모델용)

- [ ] **Step 6.1**: RHEA 물성 추가 (ET_Models/Analytical_ET/matfile.py)
  ```python
  # Line 33 또는 새 라인 추가
  mat_const = np.append(mat_const, np.array([
      (3200., 50., 1.5e-5, 1., "RHEA_WMoTaNbV")
  ], dtype=mat_const.dtype))
  # (tMelt K, k W/mK, alpha m²/s, delta_h J/m³, name)
  ```

---

## 7. 주의사항 및 권장사항

### 7.1 RHEA 특수 고려사항

1. **높은 융점**: RHEA는 2500-3500K의 융점을 가짐
   - Power range 확장 필요
   - Keyholing threshold 재검토

2. **BCC 구조**: FCC Cantor alloy와 다른 물성
   - Thermal conductivity가 일반적으로 더 높음
   - 다른 결함 메커니즘 가능

3. **산화 민감성**: W, Mo, Ta 등은 고온에서 산화
   - 실험과의 비교 시 고려

### 7.2 데이터베이스 제한

- Thermo-Calc TCHEA6는 일부 RHEA 시스템에 대해 제한적
- 가능하면 실험 데이터로 검증

### 7.3 성능 고려

- Analytical 모델: ~1-10 min/composition (전체 P-V grid)
- NN 모델: ~1-5 sec/composition
- Full grid (381 P × 2981 V = 1.13M points)는 상당한 시간 소요

---

## 8. 핵심 함수 Quick Reference

| 함수 | 위치 | Input | Output |
|------|------|-------|--------|
| `ROM_THERMO()` | 41-123 | DataFrame | DataFrame + ROM properties |
| `melt_pool_dimensionless()` | 129-402 | {par, mat} | params, dimensionless_df |
| `scaled_ET()` | 406-490 | dimensionless_df | dimensionless_df + L,W,D |
| `ET_NN()` | 494-638 | dimensionless_df | Results_ET_NN |
| `analytical_ET()` | 647-883 | dimensionless_df | results |
| `keyholing_normalized()` | 995-1026 | dimensionless_df | dimensionless_df + Ke |
| `keyholing_criteria()` | 1047-1078 | dimensionless_df | dimensionless_df + KH flags |
| `GS_depth()` | 981-992 | row | corrected depth |
| `lof_criteria()` | 1081-1131 | dimensionless_df | dimensionless_df + LOF flags |
| `balling()` | 1134-1196 | dimensionless_df | dimensionless_df + Ball flags |
| `cooling_rate()` | 1028-1043 | dimensionless_df | dimensionless_df + cooling rate |

---

*분석 완료일: 2026-01-29*
*분석 대상: RHEA-AM Repository (Sofia Sheikh et al.)*
