# ================================================================
# Wrapped RGB  →  Unwrapped RGB
#  - 목표: unwrapped RGB를 GT처럼 재현 (색 반복 제거/구조 보존은 SSIM이 보조)
#  - 손실: L1 + SSIM
#  - 모델: 경량 Dense U-Net (3→3)
#  - 부가: 모든 레이어 Grad-CAM을 "한 장" 그리드로 저장해서 한눈에 분석
# ================================================================

import os                                           # OS 환경변수 설정/경로 조작을 위해 사용
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"         # (Windows) OpenMP 중복 로드 충돌 우회

from pathlib import Path                             # 경로를 플랫폼 독립적으로 다루기 위함
from glob import glob                                # 파일 패턴 매칭으로 이미지 목록 수집
from typing import Optional, Tuple, List, OrderedDict as OD  # 타입 힌트(가독성/IDE 도움)
from collections import OrderedDict                  # 레이어 순서를 보장하며 훅 관리

import numpy as np                                   # 수치 연산/배열 조작
from PIL import Image                                # 이미지 로드/저장
import matplotlib.pyplot as plt                      # 시각화(샘플/그리드 저장)

import torch                                         # PyTorch 메인
import torch.nn as nn                                # 신경망 모듈
import torch.nn.functional as F                      # 함수형 API(Conv 연산, 활성함수 등)
from torch.utils.data import Dataset, DataLoader     # 데이터셋/로더
import math                                          # ★추가: RMSE 계산을 위한 sqrt

# ─────────────────────────────────────────────────────────────
# 0) ★★ 하이퍼파라미터로 바꿔서 사용 ★★
# ─────────────────────────────────────────────────────────────
WRAPPED_DIR   = r"C:\Users\ADMIN\Desktop\wrapped"  # 입력: 래핑된 RGB 폴더(파일명 기준 매칭)
UNWRAPPED_DIR = r"C:\Users\ADMIN\Desktop\unwrapped" # GT : 언래핑된 RGB 폴더(파일명 동일해야 매칭)

RESIZE_TO     = 320                               # 학습시 통일 해상도(해상도를 키우면 엣지/미세 구조를 더 배울수 있지만 시간↑)
BATCH_SIZE    = 4                                 # 배치크기,한번에 처리할수 있는 샘플 수(배치가 크면 수렴이 매끄럽다.)
EPOCHS        = 120                               # 학습 epoch 수
LR            = 1e-4                              # 초기 학습률(값을 높이면 빨리 수렴할수도 있지만 발산된 위험 증가)
VAL_RATIO     = 0.20                              # 검증 데이터 비율
NUM_WORKERS   = 0                                 # Windows는 0 권장(멀티프로세스 이슈 회피)
SEED          = 42                                # 재현성을 위한 시드 고정

LAMBDA_L1     = 0.5                               # 픽셀 절대오차,색/밝기 정확도에 직접적(크게하면 평활화,경계가 무를 수 있음,작게하면 엣지를 강조 할수 있지만 노이즈에 약할수 있다.)
LAMBDA_SSIM   = 0.12                              # ssim 구조보존,지역 대비 유사도(크게하면 구조가 유지되지만 무를 수 있고,작게하면 구조제약되지만,색/엣지↑)

# Grad-CAM 그리드 시각화 옵션(분석용)
GRID_STRIDE       = 1                             # 레이어가 많을 때 2로 주면 한 칸 건너 표시
GRID_COLS         = 5                             # 한 행에 표시할 패널 개수
GRID_ALPHA        = 0.45                          # 입력 RGB 위 히트맵 오버레이 강도
GRID_FIGSIZE_COL  = 3.0                           # 컬럼당 가로 크기(그림 전체 크기 조절)
GRID_TITLE_FSIZE  = 9                             # 타일 제목 글자 크기

LAMBDA_EDGE   = 0.8                         # 엣지(소벨 그레디언트),경계 또렷함의 핵심(크게하면 윤곽/경계가 선명해지지만 노이즈가 커진다)
LAMBDA_HUE    = 0.4                          # Hue(색상각) (크게하면 경계 색상 정확도↑)
LAMBDA_TV     = 1e-4                          # TV 규제 가중치(아주 작게): 평탄부 잡티 억제(크게하면 점 잡음,과평활화),(작게하면 샤프하지만 노이즈↑)
USE_ADAMW     = True                          # 옵티마이저: AdamW 사용 여부(일반 Adam보다 일반화↑)
WEIGHT_DECAY  = 1e-4                          # AdamW의 weight decay(과적합/엣지 흐림 방지)
USE_SCHEDULER = True                          # 학습 중 Plateau시 학습률 낮추기

# ─────────────────────────────────────────────────────────────
# 1) 유틸 & 시드
# ─────────────────────────────────────────────────────────────
def set_seed(seed: int = SEED):
    """파이썬/넘파이/파이토치의 난수 시드를 모두 고정해서 실험 재현성을 확보."""
    import random                                  # 표준 난수
    random.seed(seed)                              # 파이썬 시드
    np.random.seed(seed)                           # NumPy 시드
    torch.manual_seed(seed)                        # PyTorch CPU 시드
    torch.cuda.manual_seed_all(seed)               # 모든 GPU 시드

def load_rgb_f32(path: Path) -> np.ndarray:
    """이미지를 RGB로 강제 변환 후 [0,1] float32로 정규화해서 반환."""
    arr = np.array(Image.open(path).convert('RGB'), dtype=np.float32)  # PIL→RGB→ndarray
    return arr / 255.0                                # 8bit 범위를 0~1로 스케일

def maybe_resize(img: np.ndarray, size: Optional[int]) -> np.ndarray:
    """학습 해상도 통일: 성능/VRAM/속도 균형을 위해 크기를 맞춤(옵션)."""
    if size is None:                                  # None이면 원본 유지
        return img
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)) # float→uint8→PIL
    pil = pil.resize((size, size), resample=Image.BILINEAR)            # 양선형 보간
    return np.array(pil, dtype=np.float32) / 255.0                     # 다시 [0,1]로

# ─────────────────────────────────────────────────────────────
# 2) 데이터셋: (wrapped RGB, unwrapped RGB) 쌍
# ─────────────────────────────────────────────────────────────
class ColorPairDataset(Dataset):
    """파일명(stem) 기준으로 두 폴더에서 이미지 쌍을 만들어 (x=wrapped, y=unwrapped) 텐서를 반환."""
    def __init__(self, wrapped_dir, unwrapped_dir, resize_to=RESIZE_TO,
                 exts: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")):
        self.wdir = Path(wrapped_dir)                # 입력 폴더 경로 객체
        self.udir = Path(unwrapped_dir)              # GT  폴더 경로 객체
        if not self.wdir.is_dir():                   # 폴더 존재 확인(명확한 에러 메시지)
            raise FileNotFoundError(self.wdir)
        if not self.udir.is_dir():
            raise FileNotFoundError(self.udir)

        ws = []                                      # wrapped 파일들의 전체 경로 리스트
        for e in exts:                               # 지원 확장자 순회
            ws += glob(str(self.wdir / f"*{e}"))     # 해당 확장자 매칭
        ws = sorted(map(Path, ws), key=lambda p: p.stem)  # stem(파일명) 기준 정렬

        pairs, miss = [], []                         # 매칭된 쌍/누락된 stem 기록
        for wf in ws:                                # wrapped 파일 하나씩
            b = wf.stem                              # 파일명(확장자 제외)
            cand = None                              # GT 후보 경로
            for e in exts:                           # 같은 stem의 GT 파일 찾기(확장자 무관)
                p = self.udir / f"{b}{e}"
                if p.is_file():                      # 존재하면 매칭 성공
                    cand = p; break
            if cand is None:                         # 없다면 누락 목록에
                miss.append(b)
            else:
                pairs.append((wf, cand))             # (wrapped, unwrapped) 한 쌍

        if miss:                                     # 일부 매칭 실패 시 경고 출력(디버깅 편의)
            print(f"[경고] 매칭 실패 {len(miss)}개 (예시): {miss[:8]}")
        if not pairs:                                # 아무 쌍도 없으면 학습 불가 → 에러
            raise RuntimeError("매칭된 쌍이 없습니다. 파일명(확장자 제외)을 맞춰주세요.")
        self.pairs = pairs                           # 쌍 목록 저장
        self.resize_to = resize_to                   # 리사이즈 설정 저장
        print(f"[INFO] 매칭된 쌍 개수 = {len(self.pairs)}")  # 데이터 개수 로그

    def __len__(self) -> int:
        return len(self.pairs)                       # DataLoader가 길이를 알 수 있게

    def __getitem__(self, idx: int):
        wpath, upath = self.pairs[idx]               # idx번째 쌍의 경로
        w = load_rgb_f32(wpath)                      # 입력 이미지를 [0,1]로 로드
        u = load_rgb_f32(upath)                      # GT 이미지를 [0,1]로 로드
        w = maybe_resize(w, self.resize_to)          # 필요시 리사이즈
        u = maybe_resize(u, self.resize_to)
        w = torch.from_numpy(w.transpose(2, 0, 1))   # (H,W,3)→(3,H,W) PyTorch 표준
        u = torch.from_numpy(u.transpose(2, 0, 1))
        return w, u                                  # (입력 텐서, GT 텐서)

# ─────────────────────────────────────────────────────────────
# 3) 모델: 경량 Dense U-Net (3→3)
# ─────────────────────────────────────────────────────────────
class DenseLayer(nn.Module):
    """Conv→ReLU→Dropout 후 입력과 concat(채널 증대). BN은 소데이터에서 불안정해 생략."""
    def __init__(self, in_ch: int, growth: int, drop: float = 0.1):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)            # 비선형성(음수 컷) + 메모리 절약(inplace)
        self.conv = nn.Conv2d(in_ch, growth, 3, padding=1, bias=False)  # 3×3 특징 추출
        self.drop = nn.Dropout2d(drop)               # 과적합 방지(특징 맵 일부 무작위 제거)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.drop(self.relu(self.conv(x)))       # 새 특징 y 생성
        return torch.cat([x, y], dim=1)              # 입력 x와 y를 채널 방향으로 결합(Dense)

class DenseBlock(nn.Module):
    """DenseLayer를 n개 쌓아 채널을 점진적으로 늘리는 블록."""
    def __init__(self, n_layers: int, in_ch: int, growth: int, drop: float = 0.1):
        super().__init__()
        ch = in_ch                                   # 현재 채널 수 트래킹
        layers = []                                  # 레이어 리스트
        for _ in range(n_layers):                    # n회 반복
            layers.append(DenseLayer(ch, growth, drop))  # 새 DenseLayer 추가
            ch += growth                             # concat으로 채널 증가
        self.block = nn.Sequential(*layers)          # 순차 모듈로 묶기
        self.out_ch = ch                             # 블록 출력 채널 수 기록(다음 모듈 연결용)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)                         # 내부 Sequential 실행

class TDown(nn.Module):
    """해상도 ↓: 1×1 Conv로 채널 정리 후 MaxPool(2)로 공간 해상도 절반."""
    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 1, bias=False)  # 채널 정리(연산량↓)
        self.pool  = nn.MaxPool2d(2, 2)                # 2배 다운샘플

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.conv1(x))             # Conv→Pool 순서

class TUp(nn.Module):
    """해상도 ↑: ConvTranspose2d(stride=2)로 공간 해상도 두 배."""
    def __init__(self, ch: int):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(ch, ch, 3, stride=2, padding=1, output_padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.deconv(x)                        # 업샘플(학습 가능한 보간)

class DenseUNetRGB(nn.Module):
    """U-Net 형태에 Dense 블록을 결합. 입력/출력 채널=3(RGB)."""
    def __init__(self, g0: int = 32, growth: int = 16, block_config: Tuple[int, ...] = (2, 2, 2)):
        super().__init__()
        self.stem = nn.Conv2d(3, g0, 3, padding=1, bias=False)   # 초기 3×3로 저수준 특징 추출

        enc, downs, ch = [], [], g0                              # 인코더/TD 목록 + 현재 채널
        for nl in block_config:                                   # 각 단계별 DenseBlock 수(nl)
            db = DenseBlock(nl, ch, growth)                       # Dense 블록
            enc.append(db)                                        # 인코더 리스트에 추가
            ch = db.out_ch                                        # 출력 채널 갱신
            downs.append(TDown(ch))                               # 다운샘플 모듈 추가
        self.enc = nn.ModuleList(enc)                             # 리스트를 모듈리스트로 등록
        self.downs = nn.ModuleList(downs)

        bott = ch                                                 # bottleneck 채널 기록

        skips, c = [], g0                                         # 스킵 연결의 채널 수 추적
        for nl in block_config:                                   # 인코더에서 누적 증가한 채널 기록
            c += nl * growth
            skips.append(c)

        ups, dec, ch = [], [], bott                               # 업/디코더 구성 시작
        for nl, sc in zip(reversed(block_config), reversed(skips)):
            ups.append(TUp(ch))                                    # 업샘플 모듈
            in_ch = ch + sc                                       # 업샘플 결과 + 스킵 concat 채널
            db = DenseBlock(nl, in_ch, growth)                    # 디코더 Dense 블록
            dec.append(db)
            ch = db.out_ch                                        # 채널 갱신
        self.ups = nn.ModuleList(ups)
        self.dec = nn.ModuleList(dec)
        self.head = nn.Conv2d(ch, 3, kernel_size=1)               # 최종 1×1로 RGB 회귀

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)                                          # stem 통과
        saves = []                                                # 스킵 연결을 위해 저장
        for db, td in zip(self.enc, self.downs):                  # 인코더 단계 반복
            x = db(x)                                             # Dense 특징 누적
            saves.append(x)                                       # 스킵 저장
            x = td(x)                                             # 다운샘플
        for tu, db, s in zip(self.ups, self.dec, reversed(saves)):# 디코더 단계 반복(역순 스킵)
            x = tu(x)                                             # 업샘플
            # 업샘플/스킵 간 공간 크기 불일치 보정(패딩 후 crop)
            dh = s.size(-2) - x.size(-2); dw = s.size(-1) - x.size(-1)
            if dh or dw:
                x = F.pad(x, (0, max(0, dw), 0, max(0, dh)))     # 오른쪽/아래쪽 패딩
                x = x[..., :s.size(-2), :s.size(-1)]             # 정확히 스킵 크기로 크롭
            x = torch.cat([x, s], dim=1)                         # 스킵 concat으로 디테일 주입
            x = db(x)                                            # 디코더 Dense
        return torch.sigmoid(self.head(x))                       # [0,1]로 스케일 고정(안정적인 학습)

# ─────────────────────────────────────────────────────────────
# 4) SSIM (구조 보존 보조 손실)
# ─────────────────────────────────────────────────────────────
def _gaussian_window(ch: int, ksize: int = 11, sigma: float = 1.5,
                     device: str = "cpu", dtype=torch.float32) -> torch.Tensor:
    """채널별(depthwise) 2D 가우시안 커널 생성 → Conv2d groups=C로 지역 통계(평균/분산) 계산."""
    ax = torch.arange(ksize, dtype=dtype, device=device) - (ksize - 1) / 2  # 대칭 좌표축
    gauss = torch.exp(-(ax**2) / (2 * sigma**2))                            # 1D 가우시안
    gauss = (gauss / gauss.sum()).unsqueeze(0)                              # 정규화 & (1,K)로
    w = (gauss.t() @ gauss).unsqueeze(0).unsqueeze(0)                       # 외적→2D커널, (1,1,K,K)
    return w.repeat(ch, 1, 1, 1)                                            # (C,1,K,K)로 채널별 커널

def ssim(img1: torch.Tensor, img2: torch.Tensor, ksize: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """SSIM 지도 평균값(스칼라)을 계산. 1에 가까울수록 유사(좋음)."""
    C1, C2 = 0.01**2, 0.03**2                                               # 안정화 상수(논문 기본)
    _, C, _, _ = img1.shape                                                 # 채널 수
    w = _gaussian_window(C, ksize, sigma, device=img1.device, dtype=img1.dtype)  # 가우시안 커널
    mu1 = F.conv2d(img1, w, padding=ksize // 2, groups=C)                   # 지역 평균 μ1
    mu2 = F.conv2d(img2, w, padding=ksize // 2, groups=C)                   # 지역 평균 μ2
    mu1_sq, mu2_sq = mu1.pow(2), mu2.pow(2)                                 # 평균 제곱
    mu1_mu2 = mu1 * mu2                                                     # 평균의 곱
    sigma1_sq = F.conv2d(img1 * img1, w, padding=ksize // 2, groups=C) - mu1_sq  # 분산 σ1²
    sigma2_sq = F.conv2d(img2 * img2, w, padding=ksize // 2, groups=C) - mu2_sq  # 분산 σ2²
    sigma12   = F.conv2d(img1 * img2, w, padding=ksize // 2, groups=C) - mu1_mu2 # 공분산 σ12
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()                                                  # 지도 평균(스칼라)

def _rgb_to_luma(x: torch.Tensor) -> torch.Tensor:
    """RGB(0..1) → 휘도(Y)로 변환. 그래디언트는 보통 휘도 기준이 안정적."""
    # x: (B,3,H,W) 범위 [0,1]
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]         # 채널 분리
    y = 0.299 * r + 0.587 * g + 0.114 * b             # 표준 가중합(ITU-R BT.601)
    return y                                          # (B,1,H,W)

def _sobel_kernels(device, dtype):
    """3x3 소벨 커널(Gx, Gy) 생성. 상수이므로 grad 불필요."""
    # 수평/수직 에지 검출 필터
    gx = torch.tensor([[1, 0, -1],
                       [2, 0, -2],
                       [1, 0, -1]], dtype=dtype, device=device).view(1,1,3,3) / 4.0
    gy = torch.tensor([[1, 2,  1],
                       [0, 0,  0],
                       [-1,-2,-1]], dtype=dtype, device=device).view(1,1,3,3) / 4.0
    return gx, gy                                      # (1,1,3,3), (1,1,3,3)

def _grad_mag(y: torch.Tensor) -> torch.Tensor:
    """입력 스칼라 맵(y)의 그래디언트 크기 |∇y| 계산."""
    # y: (B,1,H,W)
    gx, gy = _sobel_kernels(y.device, y.dtype)         # 소벨 커널 준비
    dx = F.conv2d(y, gx, padding=1)                    # 수평 미분
    dy = F.conv2d(y, gy, padding=1)                    # 수직 미분
    g  = torch.sqrt(dx*dx + dy*dy + 1e-12)             # 크기 sqrt(dx^2+dy^2)
    return g                                           # (B,1,H,W)

def edge_aware_l1(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """엣지 가중 L1: |∇Y_pred - ∇Y_gt| * w_edge,  w_edge는 GT엣지에 비례."""
    # 휘도 변환(채널→1채널)로 잡색성 영향↓
    y_pred = _rgb_to_luma(pred)                        # (B,1,H,W)
    y_gt   = _rgb_to_luma(gt)                          # (B,1,H,W)
    # 그래디언트 크기
    g_pred = _grad_mag(y_pred)                         # 예측 엣지
    g_gt   = _grad_mag(y_gt)                           # GT 엣지
    # 엣지 가중치: GT 엣지가 클수록 가중↑, 평균으로 정규화하고 상한(3배)로 클립
    w = g_gt / (g_gt.mean(dim=(2,3), keepdim=True) + 1e-8)  # 상대 중요도
    w = torch.clamp(w, 0.0, 3.0)                       # 지나친 폭주 방지
    # 가중 L1
    loss = (w * torch.abs(g_pred - g_gt)).mean()       # 전체 평균
    return loss                                        # 스칼라

def rgb_to_hue01(pred: torch.Tensor) -> torch.Tensor:
    """미분가능한 RGB→Hue(0..1) 변환. (torch 연산만 사용)"""
    # pred: (B,3,H,W) in [0,1]
    r, g, b = pred[:,0:1], pred[:,1:2], pred[:,2:3]    # 채널 분리
    cmax = torch.max(pred, dim=1, keepdim=True).values # 채널 최대
    cmin = torch.min(pred, dim=1, keepdim=True).values # 채널 최소
    delta = cmax - cmin                                # 채널 범위
    eps = 1e-6                                         # 0 나눗셈 방지

    # 각 구간별 Hue 계산(0..6 범위), delta=0이면 0
    # max=r
    hr = ((g - b) / (delta + eps)) % 6.0               # r가 최대인 경우
    # max=g
    hg = ((b - r) / (delta + eps)) + 2.0               # g가 최대인 경우
    # max=b
    hb = ((r - g) / (delta + eps)) + 4.0               # b가 최대인 경우

    # 마스크로 결합
    max_r = (cmax == r).float()                        # r가 최대인 위치
    max_g = (cmax == g).float()                        # g가 최대인 위치
    max_b = (cmax == b).float()                        # b가 최대인 위치

    h6 = max_r*hr + max_g*hg + max_b*hb               # 0..6
    h6 = torch.where(delta < eps, torch.zeros_like(h6), h6)  # 무채색(채도≈0)은 0으로
    hue01 = (h6 / 6.0) % 1.0                           # 0..1로 정규화(원형)
    return hue01                                       # (B,1,H,W)

def circular_hue_l1(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """원형 Hue 차이의 L1. Δh = wrap(h_pred - h_gt, 1.0) 기준 최소 원거리."""
    h_pred = rgb_to_hue01(pred)                        # 예측 Hue(0..1)
    h_gt   = rgb_to_hue01(gt)                          # GT Hue(0..1)
    dh     = torch.remainder((h_pred - h_gt) + 0.5, 1.0) - 0.5  # 원형 최소 거리(-0.5..0.5)
    return torch.abs(dh).mean()                        # 평균 L1

def tv_loss(x: torch.Tensor) -> torch.Tensor:
    """Total Variation(작게): 평탄부 잡티 억제, 엣지는 유지(가중치 매우 작게 사용)."""
    # x: (B,3,H,W)
    dh = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]).mean()    # 세로 차분의 평균 L1
    dw = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]).mean()    # 가로 차분의 평균 L1
    return (dh + dw)                                           # 스칼라

# ─────────────────────────────────────────────────────────────
# 4.5) 랩 카운트(k-map) 계산 유틸 (HSV Hue 기반, 통계만 출력용)
#  - Hue(0~1) ↔ φ_mod = Hue·2π  : 모듈로 위상
#  - 예측 φ를 2D unwrap 후 입력 φ와 비교해 k = round((φ_un − φ_w)/2π)
# ─────────────────────────────────────────────────────────────
def _rgb01_to_hue01_np(rgb: np.ndarray) -> np.ndarray:
    """RGB([0,1]) → Hue([0,1]) 변환. 채도가 거의 0인 픽셀은 0으로 둠."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.max(rgb, axis=-1)
    cmin = np.min(rgb, axis=-1)
    delta = cmax - cmin + 1e-8

    hue = np.zeros_like(cmax, dtype=np.float32)
    mask = (delta > 1e-7)

    idx = (cmax == r) & mask
    hue[idx] = ((g[idx] - b[idx]) / delta[idx]) % 6.0
    idx = (cmax == g) & mask
    hue[idx] = ((b[idx] - r[idx]) / delta[idx]) + 2.0
    idx = (cmax == b) & mask
    hue[idx] = ((r[idx] - g[idx]) / delta[idx]) + 4.0

    hue = (hue / 6.0).astype(np.float32)  # [0,6) → [0,1)
    hue[~mask] = 0.0
    return np.mod(hue, 1.0)

def _unwrap_2d(phase_wrapped: np.ndarray) -> np.ndarray:
    """2D 위상 언랩(np.unwrap): 가로→세로 순서로 연속화."""
    p = np.unwrap(phase_wrapped, axis=1)
    p = np.unwrap(p, axis=0)
    return p

def estimate_wrap_k_map_from_wrapped_and_pred(
    wrapped_rgb01: np.ndarray, pred_rgb01: np.ndarray
) -> np.ndarray:
    """입력(래핑) RGB와 예측 RGB로 k-map 정수 배열을 계산."""
    hue_w = _rgb01_to_hue01_np(wrapped_rgb01)
    hue_p = _rgb01_to_hue01_np(pred_rgb01)
    phi_w = hue_w * (2.0 * np.pi)
    phi_p = hue_p * (2.0 * np.pi)
    phi_p_un = _unwrap_2d(phi_p)  # 예측 위상 언랩
    k_map = np.rint((phi_p_un - phi_w) / (2.0 * np.pi)).astype(np.int32)
    return k_map

# ─────────────────────────────────────────────────────────────
# 5) 학습/평가/기본 시각화
# ─────────────────────────────────────────────────────────────
def split_indices(n: int, val_ratio: float, seed: int = SEED):
    """무작위 셔플 후 학습/검증 인덱스 분할."""
    idx = np.arange(n)                                    # 0..n-1 인덱스
    rng = np.random.default_rng(seed)                     # NumPy 난수 생성기
    rng.shuffle(idx)                                      # 셔플
    n_val = max(1, int(n * val_ratio))                    # 검증 개수(최소 1)
    return idx[n_val:].tolist(), idx[:n_val].tolist()     # (train_idx, val_idx)

def train_one_epoch(model: nn.Module, loader: DataLoader, opt: torch.optim.Optimizer, device: torch.device):
    """한 epoch 학습: L1 + SSIM + 엣지 + Hue + (아주 작은)TV 손실을 결합."""
    model.train()                                             # 학습 모드
    l_sum = 0.0                                               # 평균 손실 누적
    for x, y in loader:                                       # 미니배치 반복
        x = x.to(device); y = y.to(device)                    # 디바이스 이동
        pred = model(x)                                       # 순전파

        # (1) 기존 손실
        l1   = F.l1_loss(pred, y)                             # 색/밝기 절대오차
        ssim_loss = 1.0 - ssim(pred, y)                       # 구조 보존(1-SSIM)

        # (2) 추가 손실: 엣지/색상각/TV
        le   = edge_aware_l1(pred, y)                         # 엣지 정합
        lh   = circular_hue_l1(pred, y)                       # 색상각(원형) 정합
        ltv  = tv_loss(pred)                                   # 미세 잡티 억제

        # (3) 총손실 가중합
        loss = (LAMBDA_L1   * l1
              + LAMBDA_SSIM * ssim_loss
              + LAMBDA_EDGE * le
              + LAMBDA_HUE  * lh
              + LAMBDA_TV   * ltv)

        opt.zero_grad(set_to_none=True)                       # 그래디언트 초기화
        loss.backward()                                       # 역전파
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)  # 폭주 방지
        opt.step()                                            # 업데이트

        l_sum += loss.item() * x.size(0)                      # 배치 가중 누적
    return l_sum / len(loader.dataset)                        # 평균 반환


@torch.no_grad()                                          # 평가 중 autograd 비활성화(속도/메모리 이점)
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    """검증: L1+SSIM 손실과 PSNR, 그리고 ★MAE/RMSE/MSE★를 함께 계산/반환."""
    model.eval()                                          # 평가 모드
    l_sum, psnr_sum = 0.0, 0.0                            # 누적 값 초기화
    mae_sum, mse_sum = 0.0, 0.0                           # ★추가: MAE/MSE 누적(표본수 가중 평균)
    for x, y in loader:                                   # 검증 배치 반복
        x = x.to(device); y = y.to(device)                # 디바이스 이동
        pred = model(x)                                   # 순전파

        # (1) 손실 계산
        l1 = F.l1_loss(pred, y)                           # L1 → 손실에도 쓰이고, MAE에도 그대로 사용
        s  = 1.0 - ssim(pred, y)                          # 1-SSIM
        loss = LAMBDA_L1 * l1 + LAMBDA_SSIM * s           # 총손실

        # (2) 품질지표
        mse  = F.mse_loss(pred, y)                        # MSE(평균제곱오차)
        psnr = -10.0 * torch.log10(mse + 1e-8)            # PSNR(dB), 높을수록 좋음

        # (3) 배치 가중 평균 누적 (샘플 수 기준으로 가중)
        bs = x.size(0)
        l_sum   += loss.item() * bs
        psnr_sum += psnr.item() * bs
        mae_sum += l1.item() * bs                          # ★추가: MAE 누적
        mse_sum += mse.item() * bs                          # ★추가: MSE 누적

    n = len(loader.dataset)                                # 표본 수
    mae_mean = mae_sum / n                                  # ★추가: 평균 MAE
    mse_mean = mse_sum / n                                  # ★추가: 평균 MSE
    rmse_mean = math.sqrt(mse_mean + 1e-12)                 # ★추가: RMSE = sqrt(MSE)
    return l_sum / n, psnr_sum / n, mae_mean, rmse_mean, mse_mean  # ★추가: 지표 함께 반환

@torch.no_grad()
def visualize_rgb(model: nn.Module, dataset: Dataset, indices: List[int], device: torch.device, save_dir="viz_rgb"):
    """(분석용) 샘플들을 [입력/예측/GT] 3분할로 저장."""
    model.eval()                                          # 평가 모드
    Path(save_dir).mkdir(parents=True, exist_ok=True)     # 저장 폴더 생성
    for i in indices:                                     # 선택된 인덱스 순회
        x, y = dataset[i]                                 # 단일 샘플 로드(3,H,W)
        pred = model(x.unsqueeze(0).to(device)).cpu().squeeze(0).clamp(0, 1)  # 배치화→예측→0~1
        x_np = (x.permute(1, 2, 0).numpy() * 255).astype(np.uint8)            # 시각화용 uint8
        y_np = (y.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        p_np = (pred.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        fig, axs = plt.subplots(1, 3, figsize=(12, 4))    # 1행 3열
        axs[0].imshow(x_np); axs[0].set_title("Wrapped (RGB)"); axs[0].axis('off')
        axs[1].imshow(p_np); axs[1].set_title("Pred Unwrapped (RGB)"); axs[1].axis('off')
        axs[2].imshow(y_np); axs[2].set_title("GT Unwrapped (RGB)"); axs[2].axis('off')
        plt.tight_layout()                                 # 레이아웃 정리
        out = Path(save_dir) / f"viz_{i:03d}.png"          # 저장 경로
        plt.savefig(out.as_posix(), dpi=130)                # 파일 저장
                # --- 랩 카운트(k-map) 계산 & 통계 출력 (샘플별) ---
        # k = round((unwrap(pred_hue) - wrapped_hue) / 2π)
        x_f = x.permute(1, 2, 0).numpy().clip(0, 1).astype(np.float32)            # 입력 [0,1] float
        p_f = pred.permute(1, 2, 0).cpu().numpy().clip(0, 1).astype(np.float32)   # 예측 [0,1] float
        k_map = estimate_wrap_k_map_from_wrapped_and_pred(x_f, p_f)               # 정수 k 맵
        uniq, cnt = np.unique(k_map, return_counts=True)                          # 값-픽셀수
        stats = ", ".join([f"k={int(u)}:{int(c)}px" for u, c in zip(uniq, cnt)])  # 보기 좋은 문자열
        print(f"[K-MAP] sample {i:03d} → {stats}")                                # 예: k=-1:20572px, k=0:80623px ...

        print(f"[SAVE] {out}")                             # 로그
        plt.show()                                         # 화면 표시(원하면 주석 처리 가능)

# ─────────────────────────────────────────────────────────────
# 6) 레이어별 Grad-CAM 그리드(손실에 기여한 위치 시각화)
# ─────────────────────────────────────────────────────────────
class FeatureHook:
    """forward 시 activation, backward 시 해당 activation의 gradient(∂L/∂A)를 캡처."""
    def __init__(self, module: nn.Module, name: str):
        self.name = name                                   # 레이어 식별용 이름
        self.activation = None                              # (B,C,H,W) forward 출력 저장
        self.gradient   = None                              # (B,C,H,W) backward gradient 저장
        self._fh = module.register_forward_hook(self._forward_hook)  # 훅 등록

    def _forward_hook(self, module, inp, out):
        self.activation = out.detach()                      # 순전파 출력 저장(autograd 그래프 분리)
        def _bh(g):                                         # backward 시 호출되는 훅
            self.gradient = g.detach()                      # ∂L/∂A 저장(그래프 분리)
        out.register_hook(_bh)                              # forward 출력 텐서에 backward 훅 부착

    def close(self):
        """훅 해제(메모리 릭 방지)."""
        try:
            self._fh.remove()
        except:
            pass

def register_feature_hooks(model: nn.Module) -> OD[str, FeatureHook]:
    """네트워크 주요 지점에 훅을 달고 이름→훅 객체 딕셔너리로 반환."""
    hooks: OD[str, FeatureHook] = OrderedDict()             # 순서 보장
    hooks["stem"] = FeatureHook(model.stem, "stem")         # 초기 stem
    for i, m in enumerate(model.enc):   hooks[f"enc{i}"]  = FeatureHook(m, f"enc{i}")   # 인코더 블록들
    for i, m in enumerate(model.downs): hooks[f"down{i}"] = FeatureHook(m, f"down{i}")  # 다운샘플
    for i, m in enumerate(model.ups):   hooks[f"up{i}"]   = FeatureHook(m, f"up{i}")    # 업샘플
    for i, m in enumerate(model.dec):   hooks[f"dec{i}"]  = FeatureHook(m, f"dec{i}")   # 디코더 블록들
    hooks["head"] = FeatureHook(model.head, "head")         # 최종 1×1
    return hooks

def _to_numpy_img(t: torch.Tensor) -> np.ndarray:
    """(3,H,W)[0,1] 텐서를 (H,W,3) uint8로 변환(시각화 편의)."""
    t = t.detach().clamp(0, 1).cpu()                        # 안전 클램프+CPU 이동
    return (t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)

def _normalize01(x: np.ndarray) -> np.ndarray:
    """1~99 분위수 기반 정규화로 히트맵 대비 개선."""
    x = x.astype(np.float32)
    lo, hi = np.nanpercentile(x, 1), np.nanpercentile(x, 99) # 이상치 영향 감소
    if hi <= lo: hi = lo + 1e-6
    x = (x - lo) / (hi - lo)
    return np.clip(x, 0, 1)

def _gradcam_from_act_grad(act: torch.Tensor, grad: torch.Tensor) -> np.ndarray:
    """Grad-CAM: ReLU(Σ_k α_k A_k), α_k = GAP(∂L/∂A_k). 결과를 0..1 numpy로."""
    A = act[0]                                              # (C,H,W) 배치 제거
    G = grad[0]                                             # (C,H,W) 배치 제거
    alpha = G.mean(dim=(1, 2), keepdim=True)                # 채널별 평균 gradient = 가중치
    cam = (alpha * A).sum(dim=0).clamp(min=0).cpu().numpy() # 채널 합, 음수 제거(ReLU)
    return _normalize01(cam)                                # 0..1 정규화

def _compose_panel(input_rgb: np.ndarray, cam_up: np.ndarray, alpha: float = GRID_ALPHA) -> np.ndarray:
    """입력 RGB에 히트맵(turbo)을 오버레이(좌), 히트맵만(우)을 합쳐 하나의 패널로."""
    import matplotlib
    cmap = (matplotlib.colormaps['turbo'](cam_up)[..., :3] * 255).astype(np.uint8)  # (H,W,3)
    overlay = ((1 - alpha) * input_rgb.astype(np.float32) + alpha * cmap.astype(np.float32)).astype(np.uint8)
    return np.concatenate([overlay, cmap], axis=1)          # (H, 2W, 3)

def visualize_layers_grid(model: nn.Module,
                          dataset: Dataset,
                          sample_index: int,
                          device: torch.device,
                          save_path: str = "viz_feature_grad/grid_sample0.png",
                          layers_to_show: List[str] | None = None,
                          stride: int = GRID_STRIDE,
                          ncols: int = GRID_COLS,
                          alpha: float = GRID_ALPHA,
                          figsize_per_col: float = GRID_FIGSIZE_COL,
                          title_fontsize: int = GRID_TITLE_FSIZE):
    """한 장의 샘플로 forward→L1 backward 후, 모든(혹은 일부) 레이어 Grad-CAM을 큰 그리드로 저장."""
    model.eval()                                            # 평가 모드
    hooks = register_feature_hooks(model)                   # 훅 설치

    x, y = dataset[sample_index]                            # 단일 샘플 로드
    x = x.unsqueeze(0).to(device)                           # (1,3,H,W)
    y = y.unsqueeze(0).to(device)

    model.zero_grad(set_to_none=True)                       # Grad 초기화
    pred = model(x)                                         # 순전파
    loss = F.l1_loss(pred, y)                               # 간단히 L1을 타깃(“GT에 가까워져라”)
    loss.backward()                                         # 역전파 → 각 레이어 grad 채움

    x_np = _to_numpy_img(x[0])                              # 입력/예측/GT를 시각화 포맷으로
    p_np = _to_numpy_img(pred[0])
    y_np = _to_numpy_img(y[0])

    all_names = list(hooks.keys())                          # 등록된 레이어 이름 순서
    if layers_to_show is None:
        selected = all_names                                # 전부 선택
    else:
        selected = [n for n in layers_to_show if n in all_names]  # 유효한 것만
    selected = selected[::max(1, stride)]                   # stride 적용(간격 샘플링)

    panels = []                                             # (제목, 패널이미지) 목록
    for idx, name in enumerate(selected):                   # 선택된 레이어 순회
        h = hooks[name]                                     # 훅 객체
        if h.activation is None or h.gradient is None:      # 일부 레이어는 훅이 안 잡힐 수 있음
            continue
        cam = _gradcam_from_act_grad(h.activation, h.gradient)               # (hH,hW)
        cam_t = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0).float().to(device)  # (1,1,hH,hW)
        cam_up = F.interpolate(cam_t, size=x.shape[-2:], mode='bilinear', align_corners=False)  # 입력 크기로 업샘플
        cam_up = cam_up.squeeze().detach().cpu().numpy()                       # (H,W)
        panel = _compose_panel(x_np, cam_up, alpha=alpha)                      # 오버레이|히트만 패널
        c, hh, ww = h.activation.shape[1], h.activation.shape[2], h.activation.shape[3]  # 채널/해상도
        title = f"{idx:02d}:{name} (C={c}, {hh}×{ww})"                         # 타일 제목
        panels.append((title, panel))                                          # 목록에 추가

    import math                                                                # 그리드 배치 계산
    items = [("Input", np.concatenate([x_np, x_np], axis=1)),                  # Input/Pred/GT도 동일 폭(2W)로
             ("Pred",  np.concatenate([p_np, p_np], axis=1)),
             ("GT",    np.concatenate([y_np, y_np], axis=1))] + panels

    total_cols = max(ncols, 3)                                                 # 최소 3열(Input/Pred/GT)
    nrows = math.ceil(len(items) / total_cols)                                 # 필요 행 수
    fig_w = figsize_per_col * total_cols                                       # 그림 가로 크기
    fig_h = figsize_per_col * nrows * 0.85                                     # 그림 세로 크기

    fig, axes = plt.subplots(nrows, total_cols, figsize=(fig_w, fig_h))        # 큰 그리드 생성
    if nrows == 1:                                                             # 1행일 때 모양 통일
        axes = np.array([axes])

    for i, (title, img) in enumerate(items):                                   # 각 타일 플로팅
        r = i // total_cols; c = i % total_cols
        ax = axes[r, c]
        ax.imshow(img)
        ax.set_title(title, fontsize=title_fontsize)
        ax.axis('off')

    for j in range(len(items), nrows * total_cols):                            # 남는 칸은 비우기
        r = j // total_cols; c = j % total_cols
        axes[r, c].axis('off')

    plt.tight_layout()                                                         # 여백 정리
    out = Path(save_path); out.parent.mkdir(parents=True, exist_ok=True)       # 저장 폴더 생성
    plt.savefig(out.as_posix(), dpi=160)                                       # 파일 저장
    plt.show()                                                                 # 화면 표시
    print(f"[SAVE] one-shot layer grid → {out}")                               # 로그

    for h in hooks.values(): h.close()                                         # 훅 해제(메모리 릭 방지)

# ─────────────────────────────────────────────────────────────
# 7) 메인: 학습→평가→시각화→레이어 그리드
# ─────────────────────────────────────────────────────────────
def main():
    set_seed(SEED)                                                             # 재현성 고정
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')      # GPU 사용 가능 여부
    print("[INFO] device:", device)                                            # 디바이스 로그
    print("[INFO] wrapped =", WRAPPED_DIR)                                     # 경로 확인
    print("[INFO] unwrapped =", UNWRAPPED_DIR)

    full = ColorPairDataset(WRAPPED_DIR, UNWRAPPED_DIR, resize_to=RESIZE_TO)   # 전체 쌍 데이터셋
    n = len(full)                                                              # 전체 개수
    tr_idx, va_idx = split_indices(n, VAL_RATIO, SEED)                         # 학습/검증 분할
    tr_ds = torch.utils.data.Subset(full, tr_idx)                               # 서브셋 구성
    va_ds = torch.utils.data.Subset(full, va_idx)

    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True,         # 학습 로더
                           num_workers=NUM_WORKERS, pin_memory=(device.type == 'cuda'))
    va_loader = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False,        # 검증 로더
                           num_workers=NUM_WORKERS, pin_memory=(device.type == 'cuda'))

    model = DenseUNetRGB(g0=32, growth=16, block_config=(3, 3, 3)).to(device)   # 모델 생성 및 디바이스 배치

    # === [3) 옵티마이저/스케줄러 교체 시작] =========================================
    # ─────────────────────────────────────────────────────────────
    # 옵티마이저 생성부 (이전과 동일, 맥락용)
    # ─────────────────────────────────────────────────────────────
    if USE_ADAMW:                                                      # AdamW 사용 플래그
        opt = torch.optim.AdamW(                                       # AdamW 생성
            model.parameters(),                                        # 파라미터 집합
            lr=LR,                                                     # 초기 학습률
            weight_decay=WEIGHT_DECAY                                  # 가중 감쇠
        )
    else:                                                              # Adam 대안
        opt = torch.optim.Adam(                                        # Adam 생성
            model.parameters(),                                        # 파라미터 집합
            lr=LR                                                      # 초기 학습률
        )

    # ─────────────────────────────────────────────────────────────
    # [교체] ReduceLROnPlateau 스케줄러 (구버전 완전 호환)
    #  - verbose 절대 넣지 않음(구버전 에러)
    #  - min_lr도 구버전에선 미지원일 수 있어 try/except 2단계
    # ─────────────────────────────────────────────────────────────
    scheduler = None                                                   # 기본값: 스케줄러 없음
    if USE_SCHEDULER:                                                  # 플래그로 사용 여부 결정
        try:                                                           # (신버전 경로) min_lr 지원 시
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(    # Plateau 감지형 스케줄러
                opt,                                                   # 대상 옵티마이저
                mode='min',                                            # '작을수록 좋음'(val loss)
                factor=0.5,                                            # 감소 배율(1/2)
                patience=4,                                            # 인내 에폭
                min_lr=1e-6                                           # 하한(지원되는 버전에서만)
                # verbose 인자는 절대 넣지 말 것!                             # ← 핵심
            )
        except TypeError:                                              # (구버전 경로) min_lr 미지원 시
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(    # 축소 인자 세트로 생성
                opt,                                                   # 대상 옵티마이저
                mode='min',                                            # '작을수록 좋음'
                factor=0.5,                                            # 감소 배율
                patience=4                                             # 인내 에폭
                # verbose/min_lr 생략                                    # ← 구버전 안전
            )

    # === [3) 옵티마이저/스케줄러 교체 끝] ===========================================


    best = 1e9                                                                    # 최저 검증 손실 트래킹
    for epoch in range(1, EPOCHS + 1):                                            # 에폭 반복
        tr_loss = train_one_epoch(model, tr_loader, opt, device)                  # 한 에폭 학습 수행
        va_loss, va_psnr, va_mae, va_rmse, va_mse = evaluate(model, va_loader, device)  # 검증 수행

           # ───────── 스케줄러 생성(구버전 호환) ─────────
           # ───────── 스케줄러 스텝 & LR 감축 로깅 ─────────
        if USE_SCHEDULER:                                                    # 스케줄러 사용 시에만
            prev_lr = opt.param_groups[0]['lr']                              # 스텝 전 현재 LR 저장
            scheduler.step(va_loss)                                          # 검증 손실로 Plateau 판단/감축
            new_lr  = opt.param_groups[0]['lr']                              # 스텝 후 LR 확인
            if new_lr < prev_lr:                                             # 실제로 LR이 줄었으면
                print(f"    ↳ LR reduced: {prev_lr:.6e} → {new_lr:.6e}")     # 감축 로그 출력(수동 verbose)



        if va_loss < best:                                                        # 성능 갱신 시
            best = va_loss                                                        # 최고 성능 업데이트
            torch.save(model.state_dict(), "best_dense_unet_rgb.pt")              # 가중치 저장
                    # 현재 학습률 모니터링(옵션)
        cur_lr = opt.param_groups[0]['lr']                                      # 첫 파라미터 그룹의 LR 조회
        print(f"    ↳ lr = {cur_lr:.6e}")                                       # 지수 표기로 표시


        print(f"[Epoch {epoch:02d}] train={tr_loss:.4f} | val={va_loss:.4f} "     # 에폭 로그 출력
              f"(PSNR={va_psnr:.2f} dB, MAE={va_mae:.6f}, RMSE={va_rmse:.6f}, MSE={va_mse:.6f}) "
              f"best={best:.4f}")


    show = (va_idx[:3] + tr_idx[:3]) if len(va_idx) >= 3 and len(tr_idx) >= 3 else list(range(min(6, n)))
    visualize_rgb(model, full, show, device, save_dir="viz_rgb")               # 기본 비교 시각화 저장

    sample_i = va_idx[0] if len(va_idx) > 0 else 0                             # 레이어 그리드 대상 샘플
    visualize_layers_grid(                                                     # 레이어 CAM 그리드 한 장 저장
        model, full, sample_i, device,
        save_path="viz_feature_grad/grid_sample0.png",
        layers_to_show=None,        # None이면 등록된 모든 레이어
        stride=GRID_STRIDE,         # 레이어가 너무 많으면 2로(간격 샘플링)
        ncols=GRID_COLS,
        alpha=GRID_ALPHA,
        figsize_per_col=GRID_FIGSIZE_COL,
        title_fontsize=GRID_TITLE_FSIZE
    )

if __name__ == "__main__":                                                     # 스크립트 직접 실행 시
    main()                                                                     # 메인 호출